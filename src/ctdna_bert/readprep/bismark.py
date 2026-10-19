from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ctdna_bert.genomics.blacklist import GenomeBlacklistFilter
from ctdna_bert.methylation.tokens import methylation_string
from ctdna_bert.readprep.cigar import project_query_string_to_reference
from ctdna_bert.readprep.schema import MethylatedReadRecord
from ctdna_bert.readprep.validation import validate_integer


@dataclass(frozen=True)
class BismarkReadExtractor:
    """Extract methylation-aware read records from Bismark-aligned reads."""

    min_cpgs: int = 1
    terminal_context_bases: int = 6
    skip_duplicates: bool = True
    min_mapping_quality: int = 0
    paired_policy: str = "all"
    blacklist: GenomeBlacklistFilter | None = None
    max_non_cpg_methylation: float | None = None

    def __post_init__(self) -> None:
        validate_integer(self.min_cpgs, name="min_cpgs", minimum=0)
        validate_integer(self.min_mapping_quality, name="min_mapping_quality", minimum=0)
        if self.paired_policy not in {"all", "read1"}:
            raise ValueError("paired_policy must be all or read1")
        if self.max_non_cpg_methylation is not None and not 0 <= self.max_non_cpg_methylation <= 1:
            raise ValueError("max_non_cpg_methylation must be in [0, 1]")

    def record_from_alignment(
        self,
        read,
        *,
        reference_sequence: str,
        sample_id: str,
        group: str | None = None,
        source_bam: str | None = None,
    ) -> MethylatedReadRecord | None:
        if not self.accepts_alignment(read):
            return None
        try:
            xm_tag = read.get_tag("XM")
        except KeyError:
            return None
        if self.max_non_cpg_methylation is not None:
            called = sum(str(xm_tag).count(state) for state in "hHxX")
            methylated = str(xm_tag).count("H") + str(xm_tag).count("X")
            if called and methylated / called > self.max_non_cpg_methylation:
                return None

        sequence = reference_sequence.upper()
        if not sequence or "N" in sequence:
            return None
        projected_xm = project_query_string_to_reference(str(xm_tag), str(read.cigarstring))
        if len(projected_xm) != len(sequence):
            raise ValueError("XM/CIGAR reference span does not match the supplied reference sequence")
        methylation = methylation_mask_from_bismark_xm(sequence, projected_xm, read)
        cpg_count = _count_cpgs(sequence)
        if cpg_count < self.min_cpgs:
            return None

        strand = "-" if bool(getattr(read, "is_reverse", False)) else "+"
        paired = bool(int(getattr(read, "flag", 0)) & 1)
        read_id = str(getattr(read, "query_name", ""))
        if paired:
            read_id += "/1" if bool(getattr(read, "is_read1", False)) else "/2"
        modified = methylation_string(sequence, methylation)
        return MethylatedReadRecord(
            sample_id=sample_id,
            read_id=read_id,
            chrom=str(getattr(read, "reference_name", "")),
            start=int(getattr(read, "reference_start")),
            end=int(getattr(read, "reference_end")),
            strand=strand,
            sequence=sequence,
            methylation=methylation,
            terminal_context=terminal_context(modified, strand, self.terminal_context_bases),
            group=group,
            mapping_quality=int(getattr(read, "mapping_quality", 0)),
            source_bam=source_bam,
        )

    def accepts_alignment(self, read) -> bool:
        flag = int(getattr(read, "flag", 0))
        if flag & (4 | 256 | 512 | 2048):
            return False
        if self.skip_duplicates and (flag & 1024 or bool(getattr(read, "is_duplicate", False))):
            return False
        if int(getattr(read, "mapping_quality", 0)) < self.min_mapping_quality:
            return False
        if self.paired_policy == "read1" and flag & 1 and not bool(getattr(read, "is_read1", False)):
            return False
        if self.blacklist is not None and self.blacklist.should_exclude(
            str(read.reference_name), int(read.reference_start), int(read.reference_end)
        ):
            return False
        return True


def methylation_mask_from_bismark_xm(reference_sequence: str, projected_xm: str, read) -> str:
    methylation = ["0"] * len(reference_sequence)
    use_forward_cytosine = _uses_forward_cytosine(read)
    for idx in range(len(reference_sequence) - 1):
        if reference_sequence[idx : idx + 2] != "CG":
            continue
        state_idx = idx if use_forward_cytosine else idx + 1
        state = projected_xm[state_idx] if state_idx < len(projected_xm) else "."
        methylation[idx] = "1" if state == "Z" else "0"
    return "".join(methylation)


def terminal_context(sequence: str, strand: str, bases: int) -> str:
    if bases <= 0:
        return ""
    return sequence[-bases:] if strand == "+" else sequence[:bases]


def iter_bismark_read_records(
    bam_path: str | Path,
    *,
    sample_id: str,
    group: str | None = None,
    reference_fasta: str | Path | None = None,
    limit: int | None = None,
    extractor: BismarkReadExtractor | None = None,
) -> Iterator[MethylatedReadRecord]:
    """Iterate formal read records from a Bismark BAM without modifying source files."""

    if limit is not None:
        validate_integer(limit, name="limit", minimum=1)

    try:
        import pysam
    except ModuleNotFoundError as exc:
        raise RuntimeError("pysam is required for BAM extraction; install ctdna-bert[bio]") from exc

    extractor = extractor or BismarkReadExtractor()
    emitted = 0
    fasta = pysam.FastaFile(str(reference_fasta)) if reference_fasta is not None else None
    try:
        with pysam.AlignmentFile(str(bam_path), "rb") as bam:
            for read in bam.fetch(until_eof=True):
                if not extractor.accepts_alignment(read):
                    continue
                reference_sequence = _reference_sequence_for_read(read, fasta)
                if reference_sequence is None:
                    continue
                record = extractor.record_from_alignment(
                    read,
                    reference_sequence=reference_sequence,
                    sample_id=sample_id,
                    group=group,
                    source_bam=str(bam_path),
                )
                if record is None:
                    continue
                yield record
                emitted += 1
                if limit is not None and emitted >= limit:
                    break
    finally:
        if fasta is not None:
            fasta.close()


def _reference_sequence_for_read(read, fasta) -> str | None:
    if fasta is not None:
        return fasta.fetch(read.reference_name, read.reference_start, read.reference_end)
    try:
        reference_sequence = read.get_reference_sequence()
    except (AttributeError, ValueError):
        reference_sequence = None
    if reference_sequence:
        return reference_sequence
    return None


def _uses_forward_cytosine(read) -> bool:
    flag = int(getattr(read, "flag", 0))
    is_single_end = not bool(flag % 2)
    is_reverse = bool(getattr(read, "is_reverse", False))
    is_read1 = bool(getattr(read, "is_read1", False))
    return (not is_reverse and is_single_end) or (is_reverse != is_read1 and not is_single_end)


def _count_cpgs(sequence: str) -> int:
    return sum(1 for idx in range(len(sequence) - 1) if sequence[idx : idx + 2] == "CG")
