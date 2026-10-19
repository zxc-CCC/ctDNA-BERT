from __future__ import annotations

import csv
import math
import sqlite3
from pathlib import Path

from .common import (
    csv_rows,
    finite_float,
    positive_integer,
    require_identifier,
    sha256_file,
    staged_output_directory,
    write_json,
)

SUMMARY_COLUMNS = [
    "sample_id",
    "eligible_read_count",
    "mean_probability",
    "positive_read_count",
    "positive_fraction",
    "selected_read_count",
    "selected_mean_probability",
]


def aggregate_samples(
    predictions: str | Path,
    output_dir: str | Path,
    *,
    threshold: float = 0.5,
    top_k: int | None = None,
    top_fraction: float | None = None,
) -> dict[str, object]:
    threshold = finite_float(threshold, "threshold", fraction=True)
    if top_k is not None and top_fraction is not None:
        raise ValueError("Specify top_k or top_fraction, not both")
    if top_k is not None:
        positive_integer(top_k, "top_k")
    else:
        top_fraction = finite_float(0.05 if top_fraction is None else top_fraction, "top_fraction", fraction=True)
        if top_fraction <= 0:
            raise ValueError("top_fraction must be greater than zero")

    predictions, output_dir = Path(predictions), Path(output_dir)
    sample_count = 0
    read_count = 0
    with staged_output_directory(output_dir) as staged:
        database = staged / "working.sqlite3"
        connection = sqlite3.connect(database)
        try:
            connection.execute(
                "CREATE TABLE reads (sample TEXT NOT NULL, read TEXT NOT NULL, probability REAL NOT NULL, "
                "row_order INTEGER NOT NULL, PRIMARY KEY (sample, read))"
            )
            for index, row in enumerate(csv_rows(predictions, ["sample_id", "read_id", "probability"])):
                sample = require_identifier(row["sample_id"], "sample_id")
                read = require_identifier(row["read_id"], "read_id")
                probability = finite_float(row["probability"], "probability", fraction=True)
                try:
                    connection.execute("INSERT INTO reads VALUES (?, ?, ?, ?)", (sample, read, probability, index))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"Duplicate (sample_id, read_id): {(sample, read)!r}") from exc
                read_count += 1
            if not read_count:
                raise ValueError("Read probability table is empty")
            connection.execute("CREATE INDEX score_rank ON reads (sample, probability DESC, row_order ASC)")
            connection.commit()
            with (staged / "sample_summary.csv").open("x", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
                writer.writeheader()
                summaries = connection.execute(
                    "SELECT sample, COUNT(*), AVG(probability), SUM(probability >= ?) "
                    "FROM reads GROUP BY sample ORDER BY MIN(row_order)",
                    (threshold,),
                )
                for sample, count, mean, positive_count in summaries:
                    selected_count = top_k if top_k is not None else max(1, math.ceil(count * top_fraction))
                    if selected_count > count:
                        raise ValueError(f"Sample {sample!r} has {count} eligible reads, below requested top_k={top_k}")
                    selected_mean = connection.execute(
                        "SELECT AVG(probability) FROM (SELECT probability FROM reads WHERE sample = ? "
                        "ORDER BY probability DESC, row_order ASC LIMIT ?)",
                        (sample, selected_count),
                    ).fetchone()[0]
                    writer.writerow(
                        {
                            "sample_id": sample,
                            "eligible_read_count": count,
                            "mean_probability": mean,
                            "positive_read_count": positive_count,
                            "positive_fraction": positive_count / count,
                            "selected_read_count": selected_count,
                            "selected_mean_probability": selected_mean,
                        }
                    )
                    sample_count += 1
        finally:
            connection.close()
        database.unlink()
        manifest = {
            "workflow": "05_aggregate_samples",
            "status": "complete",
            "plan_only": False,
            "input": str(predictions.resolve()),
            "input_sha256": sha256_file(predictions),
            "sample_count": sample_count,
            "read_count": read_count,
            "threshold": threshold,
            "threshold_comparison": "probability >= threshold",
            "selection": {"top_k": top_k, "top_fraction": top_fraction},
            "selection_count_rule": "top_k exactly; fail if insufficient reads"
            if top_k is not None
            else "ceil(n * top_fraction), at least one",
            "rank_ties": "stable original input order; exactly the selected count is retained",
            "denominator": "all distinct valid input reads in each sample; invalid rows abort the run",
            "selected_mean_denominator": "selected_read_count",
            "read_filtering": "none; no DMR or probability-based eligibility filtering",
            "label_policy": "input labels are neither inferred nor modified; output contains no labels",
            "interpretation": "probability summaries are not externally calibrated tumour fractions",
            "output": str((output_dir / "sample_summary.csv").resolve()),
        }
        write_json(staged / "manifest.json", manifest)
    return manifest
