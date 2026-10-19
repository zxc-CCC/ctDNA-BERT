"""Assign human/mouse alignment pairs to a species using explicit edit scores."""

from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import re
import tempfile
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

from ctdna_bert import __version__
from ctdna_bert.training.provenance import sha256_file, utc_now, write_manifest


@dataclass(frozen=True)
class SeparationOptions:
    mm_threshold: int = 4
    unmapped_penalty: int = 8
    min_mapq: int = 0
    threads: int = 1
    sort_memory: str = "256M"
    bisulfite: bool = False
    recalculate_nm: bool = False
    write_decisions: bool = False
    require_shared_names: bool = True
    index_format: str = "bai"

    def validate(self):
        for name in ("mm_threshold", "unmapped_penalty", "min_mapq", "threads"):
            value = getattr(self, name)
            minimum = 1 if name == "threads" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.min_mapq > 255:
            raise ValueError("min_mapq must be <=255")
        if not isinstance(self.sort_memory, str) or not re.fullmatch(r"[1-9][0-9]*[KMG]?", self.sort_memory):
            raise ValueError("sort_memory must be a positive size such as 256M or 1G")
        if self.index_format not in {"bai", "csi"}:
            raise ValueError("index_format must be bai or csi")
        for name in ("bisulfite", "recalculate_nm", "write_decisions", "require_shared_names"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")


def _identity(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {"path": str(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "device": stat.st_dev, "inode": stat.st_ino}


def _eligible(read, options: SeparationOptions) -> bool:
    return not (read.is_unmapped or read.is_secondary or read.is_supplementary) and read.mapping_quality >= options.min_mapq


def _recomputed_nm(read, reference, bisulfite: bool) -> int:
    sequence = read.query_sequence
    if sequence is None or not read.cigartuples:
        raise ValueError(f"Mapped read {read.query_name!r} needs sequence and CIGAR for NM recalculation")
    context = None
    if bisulfite:
        context = read.get_tag("XG") if read.has_tag("XG") else None
        if context not in {"CT", "GA"}:
            raise ValueError(f"Bisulfite read {read.query_name!r} requires XG:Z:CT or XG:Z:GA")
    query_position, reference_position, distance = 0, read.reference_start, 0
    for operation, length in read.cigartuples:
        if operation in {0, 7, 8}:  # M, =, X: compare bases even for an annotated match.
            observed = sequence[query_position:query_position + length].upper()
            expected = reference.fetch(read.reference_name, reference_position, reference_position + length).upper()
            if len(observed) != length or len(expected) != length:
                raise ValueError(f"Sequence/reference length disagrees with CIGAR for {read.query_name!r}")
            for query_base, reference_base in zip(observed, expected):
                match = query_base in "ACGT" and query_base == reference_base
                conversion = ((context == "CT" and reference_base == "C" and query_base == "T") or
                              (context == "GA" and reference_base == "G" and query_base == "A"))
                distance += int(not (match or conversion))
            query_position += length
            reference_position += length
        elif operation == 1:  # I
            distance += length
            query_position += length
        elif operation == 2:  # D
            distance += length
            reference_position += length
        elif operation == 3:  # N is a reference skip, not a deletion.
            reference_position += length
        elif operation == 4:  # S
            query_position += length
        elif operation not in {5, 6}:  # H and P consume neither sequence.
            raise ValueError(f"Unsupported CIGAR operation in {read.query_name!r}")
    if query_position != len(sequence):
        raise ValueError(f"Query length disagrees with CIGAR for {read.query_name!r}")
    return distance


def alignment_score(read, options: SeparationOptions, reference=None) -> int:
    """Return NM + inserted bases + soft-clipped bases; the cutoff is exclusive."""
    if not read.cigartuples:
        raise ValueError(f"Mapped read {read.query_name!r} has no CIGAR")
    if options.recalculate_nm or options.bisulfite:
        if reference is None:
            raise ValueError("NM recalculation requires the matching indexed FASTA")
        distance = _recomputed_nm(read, reference, options.bisulfite)
    else:
        distance = read.get_tag("NM") if read.has_tag("NM") else None
        if isinstance(distance, bool) or not isinstance(distance, int) or distance < 0:
            raise ValueError(f"Mapped read {read.query_name!r} requires a nonnegative integer NM tag")
    return distance + sum(length for operation, length in read.cigartuples if operation in {1, 4})


def classify_template(human: dict, mouse: dict, options: SeparationOptions, human_reference=None,
                      mouse_reference=None) -> dict[str, object]:
    """Compare mate sums without inferring cellular origin or a cancer label."""
    keys = set(human) | set(mouse)
    if 0 in keys and keys != {0}:
        raise ValueError("The same query name mixes paired and unpaired records")
    mates = (1, 2) if keys - {0} else (0,)
    mapped_human = {mate: read for mate, read in human.items() if _eligible(read, options)}
    mapped_mouse = {mate: read for mate, read in mouse.items() if _eligible(read, options)}
    human_scores = [alignment_score(mapped_human[mate], options, human_reference)
                    if mate in mapped_human else options.unmapped_penalty for mate in mates]
    mouse_scores = [alignment_score(mapped_mouse[mate], options, mouse_reference)
                   if mate in mapped_mouse else options.unmapped_penalty for mate in mates]
    if not mapped_human and not mapped_mouse:
        species, reason = "unmapped", "no_eligible_primary_alignment"
    elif not mapped_human:
        species, reason = "mouse", "mouse_alignment_only"
    elif not mapped_mouse:
        acceptable = any(score < options.mm_threshold for mate, score in zip(mates, human_scores) if mate in mapped_human)
        species, reason = (("human", "human_alignment_only") if acceptable else
                           ("quality_rejected", "human_score_cutoff"))
    elif any(score >= options.mm_threshold for score in human_scores):
        species, reason = "quality_rejected", "human_score_cutoff"
    elif sum(human_scores) < sum(mouse_scores):
        species, reason = "human", "lower_human_mate_sum"
    elif sum(mouse_scores) < sum(human_scores):
        species, reason = "mouse", "lower_mouse_mate_sum"
    else:
        species, reason = "ambiguous", "equal_mate_sums"
    return {"classification": species, "reason": reason,
            "human_score": sum(human_scores), "mouse_score": sum(mouse_scores)}


def _groups(path: Path, counts: dict):
    import pysam

    with pysam.AlignmentFile(str(path), "rb") as source:
        previous = None
        for name, group in itertools.groupby(source.fetch(until_eof=True), key=lambda read: read.query_name):
            if not name or name == "*":
                raise ValueError("Every BAM record requires a query name")
            if previous is not None and name <= previous:
                raise ValueError("Query-name groups are not strictly lexically ordered; species merging was stopped")
            previous = name
            primary = {}
            for read in group:
                counts["alignment_records"] += 1
                if read.is_secondary or read.is_supplementary:
                    counts["nonprimary_records"] += 1
                    continue
                if read.is_paired:
                    if read.is_read1 == read.is_read2:
                        raise ValueError(f"Paired read {name!r} must identify exactly one mate")
                    mate = 1 if read.is_read1 else 2
                else:
                    mate = 0
                if mate in primary:
                    raise ValueError(f"Multiple primary alignments for query {name!r}, mate {mate}; use one source library")
                primary[mate] = read
                counts["primary_records"] += 1
                counts["mapped_primary_records"] += int(not read.is_unmapped)
            yield name, primary


def separate_species(human_bam: str | Path, mouse_bam: str | Path, output_dir: str | Path, *,
                     options: SeparationOptions | None = None, human_reference: str | Path | None = None,
                     mouse_reference: str | Path | None = None, human_assembly: str | None = None,
                     mouse_assembly: str | None = None) -> dict[str, object]:
    """Write human/mouse BAMs, indexes and counts in a new result directory."""
    import pysam

    options = options or SeparationOptions()
    options.validate()
    if tuple(int(part) for part in pysam.__version__.split(".")[:3]) < (0, 23, 3):
        raise ValueError("Species separation requires pysam >=0.23.3 for lexical query-name sorting")
    paths = {"human": Path(human_bam).expanduser().resolve(), "mouse": Path(mouse_bam).expanduser().resolve()}
    references = {"human": human_reference, "mouse": mouse_reference}
    for species, reference in references.items():
        if reference is not None:
            references[species] = Path(reference).expanduser().resolve()
    for path in (*paths.values(), *(value for value in references.values() if value is not None)):
        if not path.is_file():
            raise FileNotFoundError(f"Input does not exist: {path}")
    if paths["human"].samefile(paths["mouse"]):
        raise ValueError("Supply separate human and mouse alignments of the same reads")
    if (options.recalculate_nm or options.bisulfite) and any(value is None for value in references.values()):
        raise ValueError("Supply both --human-reference and --mouse-reference for NM recalculation/bisulfite mode")
    for reference in references.values():
        if reference is not None and not Path(str(reference) + ".fai").is_file():
            raise ValueError(f"Supply an existing FASTA index {reference}.fai; inputs are not modified")
    output = Path(output_dir).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    inputs, headers = {}, {}
    for species, path in paths.items():
        pysam.quickcheck(str(path))
        with pysam.AlignmentFile(str(path), "rb") as source:
            headers[species] = source.header.to_dict()
        if options.index_format == "bai" and any(item["LN"] >= 2**29 for item in headers[species].get("SQ", [])):
            raise ValueError("Use --index-format csi for references with contigs >=2^29 bases")
        inputs[species] = {**_identity(path), "header_sha256": hashlib.sha256(str(headers[species]).encode()).hexdigest()}
    reference_inputs = {species: {**_identity(path), "index_sha256": sha256_file(str(path) + ".fai")}
                        for species, path in references.items() if path is not None}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()  # Exclusive reservation; existing results are never replaced.
    manifest_path = output / "run_manifest.json"
    counts = {species: dict.fromkeys(("alignment_records", "nonprimary_records", "primary_records",
                                    "mapped_primary_records", "retained_alignment_records"), 0) for species in paths}
    classifications = dict.fromkeys(("human", "mouse", "ambiguous", "quality_rejected", "unmapped"), 0)
    manifest = {"schema_version": 1, "workflow": "00_separate_species", "status": "running",
                "package_version": __version__, "pysam_version": pysam.__version__, "started_at": utc_now(),
                "inputs": inputs, "references": reference_inputs,
                "assemblies": {"human": human_assembly, "mouse": mouse_assembly},
                "parameters": asdict(options), "score": "NM + inserted bases + soft-clipped bases",
                "nm_source": "reference_recalculation" if options.recalculate_nm or options.bisulfite else "stored_NM_tag",
                "count_unit": "query-name groups for classifications; alignment records for BAM counts",
                "input_identity_policy": "file metadata and BAM header hash; not full input-content hashes"}
    write_manifest(manifest_path, manifest)
    try:
        with tempfile.TemporaryDirectory(prefix=".work.", dir=output) as temporary, ExitStack() as stack:
            work = Path(temporary)
            fasta = {}
            for species, path in references.items():
                fasta[species] = stack.enter_context(pysam.FastaFile(str(path))) if path else None
                if fasta[species] is not None:
                    for contig in headers[species].get("SQ", []):
                        if contig["SN"] not in fasta[species].references or fasta[species].get_reference_length(contig["SN"]) != contig["LN"]:
                            raise ValueError(f"{species} FASTA and BAM sequence dictionaries disagree: {contig['SN']}")
            streams, selected, writers = {}, {}, {}
            for species, path in paths.items():
                sorted_bam = work / f"{species}.names.bam"
                pysam.sort("-N", "-@", str(options.threads), "-m", options.sort_memory,
                           "-T", str(work / f"{species}.sort"), "-o", str(sorted_bam), str(path))
                streams[species] = _groups(sorted_bam, counts[species])
                stack.callback(streams[species].close)
                selected[species] = work / f"{species}.selected.bam"
                writers[species] = stack.enter_context(pysam.AlignmentFile(str(selected[species]), "wb", header=headers[species]))
            decision_writer = None
            if options.write_decisions:
                handle = stack.enter_context(gzip.open(output / "decisions.tsv.gz", "wt", newline=""))
                decision_writer = csv.DictWriter(handle, fieldnames=("query_name", "classification", "reason",
                                                                   "human_score", "mouse_score"), delimiter="\t")
                decision_writer.writeheader()
            human = next(streams["human"], None)
            mouse = next(streams["mouse"], None)
            shared = 0
            while human is not None or mouse is not None:
                take_human = human is not None and (mouse is None or human[0] <= mouse[0])
                take_mouse = mouse is not None and (human is None or mouse[0] <= human[0])
                shared += int(take_human and take_mouse)
                name = human[0] if take_human else mouse[0]
                group = {"human": human[1] if take_human else {}, "mouse": mouse[1] if take_mouse else {}}
                decision = classify_template(group["human"], group["mouse"], options, fasta["human"], fasta["mouse"])
                classification = decision["classification"]
                classifications[classification] += 1
                if classification in writers:
                    for read in group[classification].values():
                        if _eligible(read, options):
                            writers[classification].write(read)
                            counts[classification]["retained_alignment_records"] += 1
                if decision_writer:
                    decision_writer.writerow({"query_name": name, **decision})
                human = next(streams["human"], None) if take_human else human
                mouse = next(streams["mouse"], None) if take_mouse else mouse
            if options.require_shared_names and shared == 0:
                raise ValueError("No shared query names; verify the two BAMs contain alignments of the same reads, or explicitly allow disjoint names")
            for writer in writers.values():
                writer.close()
            outputs = {}
            for species in paths:
                destination = output / f"{species}.bam"
                pysam.sort("-@", str(options.threads), "-m", options.sort_memory,
                           "-T", str(work / f"{species}.output_sort"), "-o", str(destination), str(selected[species]))
                index_args = ["-c"] if options.index_format == "csi" else []
                pysam.index(*index_args, str(destination))
                pysam.quickcheck(str(destination))
                with pysam.AlignmentFile(str(destination), "rb") as handle:
                    if handle.mapped != counts[species]["retained_alignment_records"]:
                        raise ValueError(f"{species} BAM index count disagrees with selected records")
                outputs[species] = {"bam": str(destination), "index": str(destination) + (".csi" if index_args else ".bai"),
                                    "sha256": sha256_file(destination)}
            for species, path in paths.items():
                if any(inputs[species][key] != value for key, value in _identity(path).items()):
                    raise ValueError(f"Input changed during species separation: {path}")
            for species, identity in reference_inputs.items():
                current = {**_identity(references[species]),
                           "index_sha256": sha256_file(str(references[species]) + ".fai")}
                if current != identity:
                    raise ValueError(f"Reference changed during species separation: {species}")
            for species, statistics in counts.items():
                denominator = statistics["mapped_primary_records"]
                statistics["retained_fraction_of_mapped_primary_records"] = (
                    statistics["retained_alignment_records"] / denominator if denominator else None)
            manifest.update(status="complete", completed_at=utc_now(), counts=counts, classifications=classifications,
                            query_name_groups=sum(classifications.values()), shared_query_name_groups=shared, outputs=outputs)
        write_manifest(manifest_path, manifest)
        return manifest
    except BaseException as exc:
        manifest.update(status="failed", completed_at=utc_now(), error=f"{type(exc).__name__}: {exc}",
                        counts=counts, classifications=classifications)
        write_manifest(manifest_path, manifest)
        raise
