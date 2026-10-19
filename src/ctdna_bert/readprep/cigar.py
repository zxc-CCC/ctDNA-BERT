from __future__ import annotations

from typing import Iterable

QUERY_CONSUMING_OPS = {"M", "I", "S", "=", "X"}
REFERENCE_CONSUMING_OPS = {"M", "D", "N", "=", "X"}


def parse_cigar(cigar: str | None) -> list[tuple[str, int]]:
    if not cigar or cigar == "*":
        raise ValueError("A concrete CIGAR string is required")
    operations: list[tuple[str, int]] = []
    number = ""
    for char in cigar:
        if char.isdigit():
            number += char
            continue
        if not number:
            raise ValueError(f"Malformed CIGAR string: {cigar}")
        operations.append((char, int(number)))
        number = ""
    if number:
        raise ValueError(f"Malformed CIGAR string: {cigar}")
    _validate_cigar_ops(operations, cigar)
    return operations


def project_query_string_to_reference(
    query_string: str,
    cigar: str,
    *,
    deletion_symbol: str = "D",
) -> str:
    """Project query-length strings, including Bismark XM tags, to reference length."""

    projected: list[str] = []
    cursor = 0
    for op, length in parse_cigar(cigar):
        if op in {"M", "=", "X"}:
            projected.append(_slice_query(query_string, cursor, length, cigar))
            cursor += length
        elif op in {"I", "S"}:
            cursor += length
        elif op in {"D", "N"}:
            projected.append(deletion_symbol * length)
        elif op in {"H", "P"}:
            continue
        else:
            raise ValueError(f"Unsupported CIGAR operation {op!r} in {cigar}")
    if cursor != len(query_string):
        raise ValueError("CIGAR query span must equal the provided query string length")
    return "".join(projected)


def reference_span_from_cigar(cigar: str) -> int:
    return sum(length for op, length in parse_cigar(cigar) if op in REFERENCE_CONSUMING_OPS)


def query_span_from_cigar(cigar: str) -> int:
    return sum(length for op, length in parse_cigar(cigar) if op in QUERY_CONSUMING_OPS)


def _validate_cigar_ops(operations: Iterable[tuple[str, int]], cigar: str) -> None:
    valid = QUERY_CONSUMING_OPS | REFERENCE_CONSUMING_OPS | {"H", "P"}
    for op, length in operations:
        if op not in valid:
            raise ValueError(f"Unsupported CIGAR operation {op!r} in {cigar}")
        if length <= 0:
            raise ValueError(f"CIGAR operation length must be positive in {cigar}")


def _slice_query(query_string: str, cursor: int, length: int, cigar: str) -> str:
    end = cursor + length
    if end > len(query_string):
        raise ValueError(f"CIGAR {cigar} consumes past query string length")
    return query_string[cursor:end]
