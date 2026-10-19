from __future__ import annotations

import bisect
from typing import Mapping, Sequence

IntervalIndex = dict[str, dict[str, list[int]]]


def build_interval_index(raw: Mapping[str, Sequence[tuple[int, int]]]) -> IntervalIndex:
    index: IntervalIndex = {}
    for chrom, intervals in raw.items():
        clean = sorted((int(start), int(end)) for start, end in intervals if int(end) > int(start))
        if not clean:
            continue
        starts = [start for start, _ in clean]
        prefix_max_ends: list[int] = []
        current = -1
        for _, end in clean:
            current = max(current, end)
            prefix_max_ends.append(current)
        index[str(chrom)] = {"starts": starts, "prefix_max_ends": prefix_max_ends}
    return index


def read_overlaps_bed(chrom: str, read_start: int, read_end: int,
                      bed_index: Mapping[str, Mapping[str, Sequence[int]]], *, one_based: bool = False) -> bool:
    """Test half-open BAM/BED intervals; set one_based for inclusive SAM starts."""
    chrom_index = bed_index.get(chrom)
    if chrom_index is None:
        return False

    read_start0 = int(read_start) - int(one_based)
    read_end0 = int(read_end)
    if read_end0 <= read_start0:
        return False

    starts = chrom_index["starts"]
    prefix_max_ends = chrom_index["prefix_max_ends"]
    candidate_count = bisect.bisect_left(starts, read_end0)
    if candidate_count == 0:
        return False
    return prefix_max_ends[candidate_count - 1] > read_start0
