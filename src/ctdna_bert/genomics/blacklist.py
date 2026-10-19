from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

from ctdna_bert.genomics.intervals import IntervalIndex, build_interval_index, read_overlaps_bed

RawIntervals = dict[str, list[tuple[int, int]]]


@dataclass(frozen=True)
class BlacklistDecision:
    chrom: str
    read_start: int
    read_end: int
    excluded: bool
    reference_name: str


@dataclass(frozen=True)
class GenomeBlacklistFilter:
    reference_name: str
    interval_index: IntervalIndex
    interval_count: int
    source_path: str | None = None

    @classmethod
    def from_bed(cls, path: str | Path, reference_name: str | None = None) -> "GenomeBlacklistFilter":
        intervals = load_bed_intervals(path)
        return cls.from_intervals(
            intervals,
            reference_name=reference_name or Path(path).name,
            source_path=str(path),
        )

    @classmethod
    def from_intervals(
        cls,
        intervals: Mapping[str, Sequence[tuple[int, int]]],
        reference_name: str,
        source_path: str | None = None,
    ) -> "GenomeBlacklistFilter":
        return cls(
            reference_name=reference_name,
            interval_index=build_interval_index(intervals),
            interval_count=sum(len(values) for values in intervals.values()),
            source_path=source_path,
        )

    def should_exclude(self, chrom: str, read_start: int, read_end: int) -> bool:
        return read_overlaps_bed(chrom, read_start, read_end, self.interval_index)

    def decide(self, chrom: str, read_start: int, read_end: int) -> BlacklistDecision:
        return BlacklistDecision(
            chrom=chrom,
            read_start=int(read_start),
            read_end=int(read_end),
            excluded=self.should_exclude(chrom, read_start, read_end),
            reference_name=self.reference_name,
        )

    def filter_records(
        self,
        records: Iterable[Mapping[str, object]],
        *,
        chrom_field: str = "seqnames",
        start_field: str = "start",
        end_field: str = "end",
    ) -> Iterator[Mapping[str, object]]:
        for record in records:
            chrom = str(record.get(chrom_field, record.get("chrom", "")))
            read_start = int(record[start_field])
            read_end = int(record[end_field])
            if not self.should_exclude(chrom, read_start, read_end):
                yield record


def load_bed_intervals(path: str | Path, allowed_chromosomes: set[str] | None = None) -> RawIntervals:
    intervals: RawIntervals = {}
    with _open_text(path) as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("track ") or line.startswith("browser "):
                continue
            fields = line.split()
            if len(fields) < 3:
                raise ValueError(f"BED line {line_number} in {path} has fewer than three columns")
            chrom = fields[0]
            if allowed_chromosomes is not None and chrom not in allowed_chromosomes:
                continue
            try:
                start = int(fields[1])
                end = int(fields[2])
            except ValueError as exc:
                raise ValueError(f"BED line {line_number} in {path} has non-integer coordinates") from exc
            if end <= start:
                continue
            intervals.setdefault(chrom, []).append((start, end))
    return intervals


def _open_text(path: str | Path):
    resolved = Path(path)
    if resolved.suffix == ".gz":
        return gzip.open(resolved, "rt")
    return resolved.open("rt", encoding="utf-8")

