from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class SamplingPlan:
    target_total_reads: int
    desired_reads: dict[str, int]
    subsample_fractions: dict[str, float]
    warnings: list[str]


def compute_sampling_plan(
    target_total_reads: int,
    proportions: Mapping[str, float],
    read_counts: Mapping[str, int],
) -> SamplingPlan:
    if target_total_reads <= 0:
        raise ValueError("target_total_reads must be positive")
    missing = sorted(set(proportions) - set(read_counts))
    if missing:
        raise ValueError(f"Missing read counts for sources: {missing}")
    total = sum(float(value) for value in proportions.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Proportions must sum to 1.0; observed {total:.8f}")

    desired: dict[str, int] = {}
    fractions: dict[str, float] = {}
    warnings: list[str] = []
    for source, proportion in proportions.items():
        available = int(read_counts[source])
        if available <= 0:
            raise ValueError(f"{source} has non-positive read count: {available}")
        requested = int(round(float(proportion) * target_total_reads))
        desired[source] = requested
        fractions[source] = requested / available
        if requested > available:
            warnings.append(f"{source} requires {requested} reads but only {available} are available")
    return SamplingPlan(
        target_total_reads=target_total_reads,
        desired_reads=desired,
        subsample_fractions=fractions,
        warnings=warnings,
    )
