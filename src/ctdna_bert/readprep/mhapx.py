"""Stream methylation haplotypes into explicit reference-based model inputs."""

from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ctdna_bert.genomics.blacklist import GenomeBlacklistFilter
from ctdna_bert.methylation.tokens import methylation_string
from ctdna_bert.readprep.features import ReadFeatureConfig, ReadFeatureEncoder
from ctdna_bert.readprep.schema import MethylatedReadRecord
from ctdna_bert.readprep.validation import validate_integer

COORDINATES = ("one-based-inclusive", "zero-based-inclusive")
WINDOWS = ("column-offsets", "cpg-span")
UNCALLED_CPG_POLICIES = ("unmarked", "reject")
RECORD_STATUSES = frozenset({"PE_MERGED_OVERLAP", "PE_MERGED_NOGAP", "PE_SPLIT_GAP", "PE_SINGLETON", "SE"})
BOUNDARY_CLASSES = frozenset({"P", "I", "U"})
END_STATUS_CLASSES = frozenset({"E", "N", "NA"})


@dataclass(frozen=True)
class MhapxEntry:
    chrom: str
    first_cpg: int
    last_cpg: int
    haplotype: str
    count: int
    strand: str
    source_line: int
    start_offset: int | None = None
    end_offset: int | None = None
    layout: str = "mhap"
    record_status: str = ""
    boundary_provenance: str = ""
    end_status: str = ""


def _is_pair(value: str, classes: frozenset[str]) -> bool:
    parts = value.split("/")
    return len(parts) == 2 and all(part in classes for part in parts)


def _extension_columns(fields: list[str], location: Path, line_number: int) -> tuple[str, str, str, str]:
    """Return layout, record status, boundary provenance and RRBS end status.

    Column 10 distinguishes ten-column layouts: P/I/U pairs identify v2 boundary
    provenance; E/N/NA pairs identify v1 end status. Column 11 is v2 end status.
    """
    if len(fields) < 9:
        return ("offsets" if len(fields) == 8 else "mhap"), "", "", ""
    status = fields[8]
    if status not in RECORD_STATUSES:
        raise ValueError(f"{location}:{line_number}: unknown record_status {status!r}")
    provenance = end_status = ""
    if len(fields) == 9:
        layout = "v1"
    elif _is_pair(fields[9], BOUNDARY_CLASSES):
        layout, provenance = "v2", fields[9]
        if len(fields) == 11:
            end_status = fields[10]
    elif len(fields) == 10:
        layout, end_status = "v1", fields[9]
    else:
        raise ValueError(f"{location}:{line_number}: eleven-column mHapX v2 input needs P/I/U boundary provenance "
                         f"in column 10, got {fields[9]!r}")
    if end_status and not _is_pair(end_status, END_STATUS_CLASSES):
        raise ValueError(f"{location}:{line_number}: RRBS end_status must be a left/right E/N/NA pair, got {end_status!r}")
    return layout, status, provenance, end_status


def iter_mhapx_entries(path: str | Path) -> Iterator[MhapxEntry]:
    """Read CpG calls, counts, fragment offsets and mHapX v1/v2 annotation columns."""
    location = Path(path)
    opener = gzip.open if location.suffix.lower() == ".gz" else open
    with opener(location, "rt", encoding="utf-8-sig") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip() or raw.startswith("#"):
                continue
            fields = raw.rstrip("\r\n").split("\t")
            if len(fields) not in {6, 8, 9, 10, 11}:
                raise ValueError(f"{location}:{line_number}: expected 6, 8, 9, 10 or 11 tab-separated columns, "
                                 f"got {len(fields)}")
            chrom, first, last, haplotype, count, strand = fields[:6]
            try:
                first, last, count = int(first), int(last), int(count)
            except ValueError as exc:
                raise ValueError(f"{location}:{line_number}: CpG coordinates and count must be integers") from exc
            if not chrom or first < 0 or last < first or count < 1 or strand not in {"+", "-"}:
                raise ValueError(f"{location}:{line_number}: invalid chromosome, coordinates, count or strand")
            if not haplotype or set(haplotype) - {"0", "1"}:
                raise ValueError(f"{location}:{line_number}: haplotype must contain only called 0/1 states; missing calls are not imputed")
            start_offset = end_offset = None
            if len(fields) >= 8:
                try:
                    start_offset, end_offset = int(fields[6]), int(fields[7])
                except ValueError as exc:
                    raise ValueError(f"{location}:{line_number}: columns 7 and 8 must be integer offsets") from exc
                if start_offset < 0 or end_offset < 0:
                    raise ValueError(f"{location}:{line_number}: columns 7 and 8 must be nonnegative offsets")
            layout, status, provenance, end_status = _extension_columns(fields, location, line_number)
            yield MhapxEntry(chrom, first, last, haplotype, count, strand, line_number, start_offset, end_offset,
                             layout, status, provenance, end_status)


def _bounds_rows(path: Path):
    with path.open("rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"source_line", "chrom", "start", "end"}
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)) or not required <= set(reader.fieldnames):
            raise ValueError("MHAPX bounds TSV requires unique source_line,chrom,start,end columns")
        previous = 0
        for row in reader:
            try:
                line, start, end = int(row["source_line"]), int(row["start"]), int(row["end"])
            except (TypeError, ValueError) as exc:
                raise ValueError("MHAPX bounds coordinates and source_line must be integers") from exc
            if line <= previous or start < 0 or end <= start or not row["chrom"]:
                raise ValueError("Bounds must be valid half-open intervals with strictly increasing source_line values")
            previous = line
            yield line, row["chrom"], start, end


class MhapxDatasetSource:
    """Expand counts without keeping a whole input file or reference in memory.

    The default window uses inclusive bounds
    start - column 7 through end + column 8. Every CpG call lies inside it.
    """

    def __init__(self, path: str | Path, reference_fasta: str | Path, *, coordinates: str,
                 sample_id: str, group: str | None = None, bounds: str | Path | None = None,
                 window: str = "column-offsets", uncalled_cpgs: str | None = None,
                 min_cpgs: int = 1, limit: int | None = None, max_length: int = 64, max_bases: int = 200,
                 label_to_id=None, tokenizer_path: str | None = None, blacklist_bed: str | Path | None = None):
        if coordinates not in COORDINATES:
            raise ValueError(f"Explicit MHAPX coordinates required: {COORDINATES}")
        if window not in WINDOWS:
            raise ValueError(f"Unknown MHAPX window: {window}; choose from {WINDOWS}")
        if uncalled_cpgs is None:
            # Offset regions can include uncalled CpGs; explicit bounds use strict validation by default.
            uncalled_cpgs = "reject" if bounds is not None else "unmarked"
        if uncalled_cpgs not in UNCALLED_CPG_POLICIES:
            raise ValueError(f"Unknown uncalled-CpG policy: {uncalled_cpgs}; choose from {UNCALLED_CPG_POLICIES}")
        validate_integer(min_cpgs, name="min_cpgs", minimum=0)
        if limit is not None:
            validate_integer(limit, name="limit", minimum=1)
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError("sample_id must be nonempty")
        self.path = Path(path).expanduser().resolve()
        self.reference = Path(reference_fasta).expanduser().resolve()
        self.bounds = Path(bounds).expanduser().resolve() if bounds is not None else None
        self.coordinates, self.sample_id, self.group = coordinates, sample_id, group
        self.window, self.uncalled_cpgs = window, uncalled_cpgs
        self.terminal_context = self.bounds is not None or window == "column-offsets"
        self.min_cpgs, self.limit = min_cpgs, limit
        self.blacklist = GenomeBlacklistFilter.from_bed(blacklist_bed) if blacklist_bed else None
        self.encoder = ReadFeatureEncoder(ReadFeatureConfig(max_length=max_length, max_bases=max_bases,
                                          label_to_id=label_to_id or {}, tokenizer_path=tokenizer_path,
                                          include_terminal_context=self.terminal_context))
        self.metadata = {
            "input_format": "mhapx", "coordinates": coordinates,
            "representation": "fragment_bounds" if self.bounds else (
                "column_offset_window" if window == "column-offsets" else "cpg_span_without_terminal"),
            "terminal_context_available": self.terminal_context,
            "window_rule": "bounds_tsv" if self.bounds else (
                "inclusive start=column2-column7; inclusive end=column3+column8" if window == "column-offsets"
                else "first CpG C through last CpG G"),
            "count_policy": "expand_to_observations", "read_id_policy": "synthetic sample/source-line/copy identifiers",
            "annotation_columns": "record_status, boundary_provenance and end_status are kept as row metadata; "
                                  "they do not enter the model input",
            "methylation_policy": "validate all CpG calls, then retain cytosines inside the selected window",
            "uncalled_cpg_policy": uncalled_cpgs,
            "uncalled_cpg_encoding": ("reference C without a methylation mark; indistinguishable from an unmethylated "
                                      "call in the token string" if uncalled_cpgs == "unmarked"
                                      else "records containing uncalled CpGs are rejected"),
            "reference_fasta": str(self.reference), "bounds_tsv": str(self.bounds) if self.bounds else None,
            "source_records_read": 0, "source_count_read": 0, "observations_emitted": 0,
            "filtered_records": 0, "filtered_source_count": 0, "limit_reached": False,
            "records_with_uncalled_cpgs": 0, "layouts": {},
        }

    def __iter__(self):
        import pysam

        if self.metadata["source_records_read"]:
            raise ValueError("Use a new MhapxDatasetSource for each pass")
        if not Path(str(self.reference) + ".fai").is_file():
            raise ValueError("MHAPX reference FASTA needs an existing .fai index; source files are not modified")
        bounds_iterator = _bounds_rows(self.bounds) if self.bounds else iter(())
        entries = iter_mhapx_entries(self.path)
        try:
            boundary = next(bounds_iterator, None)
            with pysam.FastaFile(str(self.reference)) as fasta:
                for entry in entries:
                    self.metadata["source_records_read"] += 1
                    self.metadata["source_count_read"] += entry.count
                    layouts = self.metadata["layouts"]
                    layouts[entry.layout] = layouts.get(entry.layout, 0) + 1
                    offset = 1 if self.coordinates == "one-based-inclusive" else 0
                    first, last = entry.first_cpg - offset, entry.last_cpg - offset
                    cpg_start, cpg_end = first, last + 2  # Include the G of the final CpG.
                    start, end = cpg_start, cpg_end
                    if self.bounds:
                        if boundary is None or boundary[0] != entry.source_line:
                            raise ValueError(f"Missing or unmatched fragment bounds for MHAPX source line {entry.source_line}")
                        _, chrom, start, end = boundary
                        if chrom != entry.chrom or start > cpg_start or end < cpg_end:
                            raise ValueError(f"Bounds must enclose all CpG calls on the matching chromosome (line {entry.source_line})")
                        boundary = next(bounds_iterator, None)
                    elif self.window == "column-offsets":
                        if entry.start_offset is None or entry.end_offset is None:
                            raise ValueError(f"Column-offset windows require columns 7 and 8 (line {entry.source_line}); "
                                             "use --mhapx-window cpg-span for six-column input")
                        # Offsets extend outward. Convert the inclusive right endpoint
                        # to the zero-based half-open coordinates used by FASTA/Arrow.
                        start = first - entry.start_offset
                        end = last + entry.end_offset + 1
                    reference_length = (fasta.get_reference_length(entry.chrom)
                                        if entry.chrom in fasta.references else None)
                    fetch_start, fetch_end = min(start, cpg_start), max(end, cpg_end)
                    if reference_length is None or fetch_start < 0 or fetch_end > reference_length:
                        raise ValueError(f"MHAPX coordinates are outside the supplied reference (line {entry.source_line})")
                    # One extra base detects a CpG whose C is the final window base.
                    full_sequence = fasta.fetch(entry.chrom, fetch_start, min(fetch_end + 1, reference_length)).upper()
                    cpg_sites = [fetch_start + i for i in range(len(full_sequence) - 1)
                                 if full_sequence[i:i + 2] == "CG"]
                    sites_in_haplotype = [site for site in cpg_sites if first <= site <= last]
                    if (not sites_in_haplotype or sites_in_haplotype[0] != first
                            or sites_in_haplotype[-1] != last
                            or len(sites_in_haplotype) != len(entry.haplotype)):
                        raise ValueError(f"CpG positions/count disagree with reference at line {entry.source_line}; verify assembly and coordinate convention")
                    uncalled = [site for site in cpg_sites if start <= site < end and not first <= site <= last]
                    if uncalled and self.uncalled_cpgs == "reject":
                        raise ValueError(f"Window includes {len(uncalled)} uncalled CpG(s) at line {entry.source_line}; "
                                         "missing methylation is not imputed")
                    sequence = full_sequence[start - fetch_start:end - fetch_start]
                    retained_calls = [(site - start, state) for site, state in zip(sites_in_haplotype, entry.haplotype)
                                      if start <= site < end]
                    if (len(retained_calls) < self.min_cpgs or "N" in sequence or
                            self.blacklist is not None and self.blacklist.should_exclude(entry.chrom, start, end)):
                        self.metadata["filtered_records"] += 1
                        self.metadata["filtered_source_count"] += entry.count
                        continue
                    self.metadata["records_with_uncalled_cpgs"] += int(bool(uncalled))
                    methylation = ["0"] * len(sequence)
                    for site, state in retained_calls:
                        methylation[site] = state
                    modified = methylation_string(sequence, "".join(methylation))
                    terminal = modified[-6:] if entry.strand == "+" else modified[:6]
                    record = MethylatedReadRecord(self.sample_id, f"{self.sample_id}:mhapx:{entry.source_line}",
                                                 entry.chrom, start, end, entry.strand, sequence, "".join(methylation),
                                                 terminal_context=terminal if self.terminal_context else "", group=self.group)
                    encoded = self.encoder.encode(record)
                    # A called cytosine remains a CpG call even when its G lies just outside the window.
                    encoded["alpha_values"] = (sum(state == "1" for _, state in retained_calls) / len(retained_calls)
                                               if retained_calls else 0.0)
                    encoded.update(source_format="mhapx", source_line=entry.source_line, haplotype_count=entry.count,
                                   input_representation=self.metadata["representation"],
                                   terminal_context_available=self.terminal_context,
                                   mhapx_first_cpg=entry.first_cpg, mhapx_last_cpg=entry.last_cpg,
                                   mhapx_start_offset=entry.start_offset, mhapx_end_offset=entry.end_offset,
                                   source_cpg_count=len(entry.haplotype), retained_cpg_count=len(retained_calls),
                                   uncalled_cpg_count=len(uncalled), mhapx_layout=entry.layout,
                                   mhapx_record_status=entry.record_status,
                                   mhapx_boundary_provenance=entry.boundary_provenance,
                                   mhapx_end_status=entry.end_status)
                    for copy in range(1, entry.count + 1):
                        self.metadata["observations_emitted"] += 1
                        yield {**encoded, "read_id": f"{record.read_id}:{copy}"}
                        if self.limit is not None and self.metadata["observations_emitted"] >= self.limit:
                            self.metadata["limit_reached"] = True
                            return
            if boundary is not None:
                raise ValueError("Fragment bounds contain source lines absent from MHAPX input")
        finally:
            entries.close()
            close = getattr(bounds_iterator, "close", None)
            if close:
                close()
