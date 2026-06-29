from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class EnvironmentConfig:
    name: str
    role: str
    conda_env: str
    description: str
    entrypoints: Mapping[str, str]
    modules: tuple[str, ...] = ()
    thread_env: Mapping[str, str] | None = None


def load_environment_config(path: str | Path) -> EnvironmentConfig:
    config_path = Path(path)
    payload: dict[str, Any] = json.loads(config_path.read_text())
    required = {"name", "role", "conda_env", "description", "entrypoints"}
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"Environment config {config_path} is missing keys: {missing}")
    return EnvironmentConfig(
        name=str(payload["name"]),
        role=str(payload["role"]),
        conda_env=str(payload["conda_env"]),
        description=str(payload["description"]),
        entrypoints=dict(payload["entrypoints"]),
        modules=tuple(payload.get("modules", [])),
        thread_env=dict(payload.get("thread_env", {})),
    )
