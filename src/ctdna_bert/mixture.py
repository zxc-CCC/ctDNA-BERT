from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping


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


def validate_proportions(proportions: Mapping[str, float], tolerance: float = 1e-6) -> None:
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    if not proportions:
        raise ValueError("At least one source proportion is required")
    for source, value in proportions.items():
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Source names must be non-empty strings")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid proportion for {source}: {value}") from exc
        if isinstance(value, bool) or not math.isfinite(numeric) or not 0 <= numeric <= 1:
            raise ValueError(f"Invalid proportion for {source}: {value}; expected a finite number in [0, 1]")
    total = math.fsum(float(value) for value in proportions.values())
    if abs(total - 1.0) > tolerance:
        raise ValueError(f"Proportions must sum to 1.0; observed {total:.8f}")


def load_mixture_table(path: str | Path) -> MixtureTable:
    """Load a normalized table, rejecting ambiguous headers, IDs and malformed rows."""
    table_path = Path(path)
    with table_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        headers = next(reader, [])
        if len(headers) < 2 or any(not header.strip() for header in headers):
            raise ValueError(f"Mixture table {table_path} must contain an ID column and at least one named source")
        if len(set(headers)) != len(headers) or any(header != header.strip() for header in headers):
            raise ValueError(f"Mixture table {table_path} has duplicate or whitespace-padded column names")
        rows = []
        seen_ids: set[str] = set()
        for line, values in enumerate(reader, start=2):
            if not values:
                continue
            if len(values) != len(headers):
                raise ValueError(f"Mixture table {table_path}, line {line}: expected {len(headers)} columns")
            mixture_id = values[0].strip()
            if not mixture_id or mixture_id in seen_ids:
                raise ValueError(f"Mixture table {table_path}, line {line}: missing or duplicate mixture ID")
            try:
                proportions = {source: float(value) for source, value in zip(headers[1:], values[1:])}
            except ValueError as exc:
                raise ValueError(f"Mixture table {table_path}, line {line}: proportions must be numeric") from exc
            rows.append(MixtureRow(mixture_id, proportions))
            seen_ids.add(mixture_id)
    if not rows:
        raise ValueError(f"Mixture table {table_path} has no data rows")
    validate_mixture_rows(rows)
    return MixtureTable(table_path, headers[0], headers[1:], rows)


def validate_mixture_rows(rows: Iterable[MixtureRow], tolerance: float = 1e-6) -> None:
    seen_ids: set[str] = set()
    for row in rows:
        if not row.mixture_id.strip() or row.mixture_id in seen_ids:
            raise ValueError(f"Missing or duplicate mixture ID: {row.mixture_id}")
        try:
            validate_proportions(row.proportions, tolerance)
        except ValueError as exc:
            raise ValueError(f"Mixture {row.mixture_id}: {exc}") from exc
        seen_ids.add(row.mixture_id)
