from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


METHYLATED_STATES = {"1", "M", "m", "Z"}


@dataclass(frozen=True)
class MethylatedReadRecord:
    """Normalized read record shared by BAM extraction, tokenization and Arrow export.

    Coordinates follow the BAM convention: 0-based inclusive ``start`` and
    0-based exclusive ``end``. Downstream feature columns additionally expose
    the strand-aware terminal position used by the legacy RRBS scripts.
    """

    sample_id: str
    read_id: str
    chrom: str
    start: int
    end: int
    strand: str
    sequence: str
    methylation: str
    terminal_context: str = ""
    group: str | None = None
    mapping_quality: int | None = None
    source_bam: str | None = None
    read_group: str | None = None

    def __post_init__(self) -> None:
        if self.strand not in {"+", "-"}:
            raise ValueError(f"Unsupported strand: {self.strand}")
        if int(self.end) <= int(self.start):
            raise ValueError("end must be greater than start")
        sequence = self.sequence.upper()
        methylation = str(self.methylation)
        if len(sequence) != len(methylation):
            raise ValueError("sequence and methylation must have equal length")
        object.__setattr__(self, "start", int(self.start))
        object.__setattr__(self, "end", int(self.end))
        object.__setattr__(self, "sequence", sequence)
        object.__setattr__(self, "methylation", methylation)
        object.__setattr__(self, "terminal_context", self.terminal_context.upper())

    @property
    def cpg_count(self) -> int:
        return sum(1 for idx in range(len(self.sequence) - 1) if self.sequence[idx : idx + 2] == "CG")

    @property
    def methylated_cpg_count(self) -> int:
        return sum(
            1
            for idx in range(len(self.sequence) - 1)
            if self.sequence[idx : idx + 2] == "CG" and self.methylation[idx] in METHYLATED_STATES
        )

    @property
    def alpha_value(self) -> float:
        cpg_count = self.cpg_count
        if cpg_count == 0:
            return 0.0
        return self.methylated_cpg_count / cpg_count

    @property
    def strand_id(self) -> int:
        return 0 if self.strand == "+" else 1

    @property
    def terminal_position(self) -> int:
        return self.end if self.strand == "+" else self.start + 1

    def modified_sequence(self, methylated_base: str = "M") -> str:
        bases = list(self.sequence)
        for idx in range(len(self.sequence) - 1):
            if self.sequence[idx : idx + 2] == "CG" and self.methylation[idx] in METHYLATED_STATES:
                bases[idx] = methylated_base
        return "".join(bases)

    def to_metadata(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "read_id": self.read_id,
            "seqnames": self.chrom,
            "start": self.start,
            "end": self.end,
            "strand": self.strand,
            "end_pos": self.terminal_position,
            "alpha_value": self.alpha_value,
            "group": self.group,
            "mapping_quality": self.mapping_quality,
            "source_bam": self.source_bam,
            "read_group": self.read_group,
        }


def record_from_mapping(
    row: Mapping[str, object],
    *,
    sample_id: str = "sample",
    group_column: str = "group",
    sequence_column: str = "sequence",
    methylation_column: str = "methylation",
) -> MethylatedReadRecord:
    """Build a normalized record from CSV/TSV rows used by legacy preprocessing.

    The preferred input is explicit ``sequence`` and ``methylation`` columns.
    For older T-MethBERT tables, ``modified_seq`` is also accepted; methylated
    CpG cytosines encoded as ``M`` are converted back to a sequence/methylation
    pair before feature encoding.
    """

    chrom = str(row.get("seqnames") or row.get("chrom") or row.get("chr"))
    strand = str(row.get("strand") or "+")
    if sequence_column in row and methylation_column in row:
        sequence = str(row[sequence_column])
        methylation = str(row[methylation_column])
    else:
        modified = str(row.get("modified_seq") or row.get("modified_sequence") or "")
        if not modified:
            raise ValueError("row must provide sequence/methylation columns or modified_seq")
        sequence, methylation = _split_modified_sequence(modified)

    terminal_context = str(row.get("end_f") or row.get("terminal_context") or "")
    read_id = str(row.get("read_id") or row.get("qname") or row.get("query_name") or f"{sample_id}:{chrom}:{row.get('end_pos', 0)}")

    start, end = _infer_coordinates(row, sequence_length=len(sequence), strand=strand)
    group_value = row.get(group_column)
    mapping_quality = row.get("mapping_quality")
    return MethylatedReadRecord(
        sample_id=str(row.get("sample_id") or sample_id),
        read_id=read_id,
        chrom=chrom,
        start=start,
        end=end,
        strand=strand,
        sequence=sequence,
        methylation=methylation,
        terminal_context=terminal_context,
        group=str(group_value) if group_value is not None and str(group_value) != "" else None,
        mapping_quality=int(mapping_quality) if mapping_quality not in (None, "") else None,
        source_bam=str(row.get("source_bam")) if row.get("source_bam") not in (None, "") else None,
        read_group=str(row.get("read_group")) if row.get("read_group") not in (None, "") else None,
    )


def _split_modified_sequence(modified_sequence: str) -> tuple[str, str]:
    sequence_chars: list[str] = []
    methylation_chars: list[str] = []
    for base in modified_sequence.upper():
        if base == "M":
            sequence_chars.append("C")
            methylation_chars.append("1")
        else:
            sequence_chars.append(base)
            methylation_chars.append("0")
    return "".join(sequence_chars), "".join(methylation_chars)


def _infer_coordinates(row: Mapping[str, object], *, sequence_length: int, strand: str) -> tuple[int, int]:
    if row.get("start") not in (None, "") and row.get("end") not in (None, ""):
        return int(row["start"]), int(row["end"])
    if row.get("reference_start") not in (None, "") and row.get("reference_end") not in (None, ""):
        return int(row["reference_start"]), int(row["reference_end"])
    end_pos = row.get("end_pos") or row.get("end_positions") or row.get("position") or sequence_length
    end_pos_int = int(float(end_pos))
    if strand == "-":
        return max(0, end_pos_int - 1), max(1, end_pos_int - 1 + sequence_length)
    return max(0, end_pos_int - sequence_length), end_pos_int
