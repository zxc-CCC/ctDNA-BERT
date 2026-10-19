from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from .common import (
    csv_rows,
    finite_float,
    require_identifier,
    sha256_file,
    staged_output_directory,
    write_csv,
    write_json,
)


def realized_fraction_from_manifest(path: str | Path, tumor_sources: list[str]) -> tuple[float, dict[str, object]]:
    """Use counted sampled alignments, never planned fractions or requested read totals."""

    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("status") != "complete":
        raise ValueError(f"Mixture manifest must have status=complete: {path}")
    sources = raw.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"Mixture manifest has no source counts: {path}")
    if not tumor_sources or len(tumor_sources) != len(set(tumor_sources)):
        raise ValueError("Explicit, unique tumor source names are required when using a mixture manifest")
    counts = {}
    for source in sources:
        if not isinstance(source, dict):
            raise TypeError("Each mixture source must be an object")
        name = require_identifier(source.get("name"), "source name")
        count = source.get("actual_reads")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"Source {name!r} must have a non-negative integer actual_reads")
        if name in counts:
            raise ValueError(f"Duplicate mixture source name: {name!r}")
        counts[name] = count
    missing = set(tumor_sources) - counts.keys()
    if missing:
        raise ValueError(f"Tumor source names not present in mixture manifest: {sorted(missing)}")
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("Mixture has zero counted actual reads")
    if "actual_total_reads" in raw and (
        isinstance(raw["actual_total_reads"], bool)
        or not isinstance(raw["actual_total_reads"], int)
        or raw["actual_total_reads"] != total
    ):
        raise ValueError("actual_total_reads does not match the sum of source actual_reads")
    return sum(counts[name] for name in tumor_sources) / total, {
        "manifest": str(path.resolve()),
        "manifest_sha256": sha256_file(path),
        "actual_reads_by_source": counts,
        "actual_total_reads": total,
        "tumor_sources": tumor_sources,
        "count_unit": raw.get("count_unit", "alignment records as counted in the supplied manifest"),
    }


def benchmark_mixtures(
    estimates_csv: str | Path,
    output_dir: str | Path,
    *,
    mixture_manifests: Mapping[str, str | Path] | None = None,
    tumor_sources: list[str] | None = None,
) -> dict[str, object]:
    import numpy as np

    estimates_csv, output_dir = Path(estimates_csv), Path(output_dir)
    mixture_manifests = dict(mixture_manifests or {})
    if mixture_manifests and not tumor_sources:
        raise ValueError("tumor_sources is required with mixture manifests")
    if tumor_sources and not mixture_manifests:
        raise ValueError("tumor_sources requires at least one mixture manifest")
    rows, seen, audits = [], set(), {}
    for row in csv_rows(estimates_csv, ["mixture_id", "estimated_fraction"]):
        mixture = require_identifier(row["mixture_id"], "mixture_id")
        if mixture in seen:
            raise ValueError(f"Duplicate mixture_id: {mixture!r}")
        seen.add(mixture)
        estimate = finite_float(row["estimated_fraction"], "estimated_fraction")
        reported = row.get("realized_fraction", "")
        reported = finite_float(reported, "realized_fraction", fraction=True) if reported != "" else None
        if mixture in mixture_manifests:
            realized, audit = realized_fraction_from_manifest(mixture_manifests[mixture], tumor_sources)
            audits[mixture] = audit
            source = "source actual_reads in completed mixture manifest"
        elif reported is not None:
            realized = reported
            source = "supplied realized_fraction; origin must be verified by the caller"
        else:
            raise ValueError(f"Mixture {mixture!r} needs realized_fraction or a completed count manifest")
        rows.append(
            {
                "mixture_id": mixture,
                "realized_fraction": realized,
                "estimated_fraction": estimate,
                "reported_realized_fraction": reported,
                "fraction_source": source,
                "estimate_minus_realized": estimate - realized,
            }
        )
    if not rows:
        raise ValueError("Mixture estimate table is empty")
    unused = mixture_manifests.keys() - seen
    if unused:
        raise ValueError(f"Mixture manifests have no matching estimate rows: {sorted(unused)}")
    realized = np.asarray([row["realized_fraction"] for row in rows], dtype=float)
    estimated = np.asarray([row["estimated_fraction"] for row in rows], dtype=float)
    squared_error = float(np.square(estimated - realized).sum())
    total_variation = float(np.square(realized - realized.mean()).sum())
    r2 = 1 - squared_error / total_variation if len(rows) > 1 and total_variation > 0 else None
    metrics = {
        "mixture_count": len(rows),
        "r2": r2,
        "r2_undefined_reason": None if r2 is not None else "fewer than two mixtures or constant realized fractions",
        "mse": float(np.square(estimated - realized).mean()),
        "mae": float(np.abs(estimated - realized).mean()),
        "statistical_unit": "mixture; repeated source donors do not constitute independent biological validation",
        "r2_definition": "1 - sum((estimated - realized)^2) / sum((realized - mean(realized))^2)",
        "estimates_clipped": False,
        "out_of_range_estimate_count": int(((estimated < 0) | (estimated > 1)).sum()),
        "fraction_priority": "actual_reads-derived realized fractions override table values when a manifest is supplied",
    }
    with staged_output_directory(output_dir) as staged:
        write_csv(staged / "mixture_comparison.csv", list(rows[0]), rows)
        write_json(staged / "metrics.json", metrics)
        manifest = {
            "workflow": "07_benchmark_mixtures",
            "status": "complete",
            "plan_only": False,
            "input": str(estimates_csv.resolve()),
            "input_sha256": sha256_file(estimates_csv),
            "mixture_count": len(rows),
            "count_manifests": audits,
            "original_design_table_modified": False,
            "scorer_training": False,
            "comparison_table": str((output_dir / "mixture_comparison.csv").resolve()),
        }
        write_json(staged / "manifest.json", manifest)
    return manifest
