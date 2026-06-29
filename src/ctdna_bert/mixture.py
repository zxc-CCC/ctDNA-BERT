from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class MixtureRow:
    mixture_id: str
    proportions: dict[str, float]


@dataclass(frozen=True)
class MixtureTable:
    path: Path
    id_column: str
    sources: list[str]
    rows: list[MixtureRow]


def load_mixture_table(path: str | Path) -> MixtureTable:
    table_path = Path(path)
    with table_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(reader.fieldnames) < 2:
            raise ValueError(f"Mixture table {table_path} must contain an ID column and at least one source")
        id_column = reader.fieldnames[0]
        sources = reader.fieldnames[1:]
        rows = [
            MixtureRow(
                mixture_id=str(row[id_column]),
                proportions={source: float(row[source]) for source in sources},
            )
            for row in reader
        ]
    return MixtureTable(path=table_path, id_column=id_column, sources=sources, rows=rows)


def validate_mixture_rows(rows: Iterable[MixtureRow], tolerance: float = 1e-6) -> None:
    for row in rows:
        bad = {source: value for source, value in row.proportions.items() if value < 0 or value > 1}
        if bad:
            raise ValueError(f"Mixture {row.mixture_id} has out-of-range proportions: {bad}")
        total = sum(row.proportions.values())
        if abs(total - 1.0) > tolerance:
            raise ValueError(f"Mixture {row.mixture_id} proportions sum to {total:.8f}, not 1.0")
