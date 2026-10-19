from __future__ import annotations

import re
from collections.abc import Mapping


def validate_split(split: str) -> None:
    if not isinstance(split, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", split):
        raise ValueError("split must be a single name using letters, numbers, underscores, dots or hyphens")


def validate_integer(value: int, *, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def validate_label_map(label_to_id: Mapping[str, int]) -> None:
    if not isinstance(label_to_id, Mapping):
        raise ValueError("label map must be a JSON object mapping labels to integer ids")
    for label, label_id in label_to_id.items():
        if not isinstance(label, str) or not label:
            raise ValueError("label map keys must be non-empty strings")
        validate_integer(label_id, name=f"label id for {label!r}", minimum=0)
