from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from numbers import Integral
from typing import Mapping

from ctdna_bert.mixture import validate_proportions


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
    """Allocate an expected read budget with a deterministic largest-remainder rule.

    Fractions above one remain visible in the plan for inspection. Execution
    must reject such plans: subsampling cannot create additional observations.
    A zero-weight source may have zero available alignments.
    """
    if isinstance(target_total_reads, bool) or not isinstance(target_total_reads, Integral) or target_total_reads <= 0:
        raise ValueError("target_total_reads must be a positive integer")
    validate_proportions(proportions)
    missing = sorted(set(proportions) - set(read_counts))
    if missing:
        raise ValueError(f"Missing read counts for sources: {missing}")
    weights = {source: Decimal(str(value)) for source, value in proportions.items()}
    total = sum(weights.values())
    quotas = {source: weight / total * int(target_total_reads) for source, weight in weights.items()}
    desired = {source: int(quota.to_integral_value(rounding=ROUND_FLOOR)) for source, quota in quotas.items()}
    remainder = int(target_total_reads) - sum(desired.values())
    # Python's stable sort preserves input order for tied fractional remainders.
    order = sorted(quotas, key=lambda source: quotas[source] - desired[source], reverse=True)
    for source in order[:remainder]:
        desired[source] += 1

    fractions: dict[str, float] = {}
    warnings: list[str] = []
    for source, requested in desired.items():
        available = read_counts[source]
        if isinstance(available, bool) or not isinstance(available, Integral) or available < 0:
            raise ValueError(f"{source} read count must be a non-negative integer: {available}")
        if available == 0 and requested:
            raise ValueError(f"{source} has no eligible reads but requires {requested}")
        fractions[source] = requested / available if available else 0.0
        if requested > available:
            warnings.append(f"{source} requires {requested} reads but only {available} are available")
    return SamplingPlan(
        target_total_reads=int(target_total_reads),
        desired_reads=desired,
        subsample_fractions=fractions,
        warnings=warnings,
    )
