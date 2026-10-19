"""Compatibility configuration planner; numbered workflow scripts call their executable CLIs directly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctdna_bert.pipelines.registry import PIPELINE_REGISTRY

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPOSITORY_ROOT / "configs" / "pipelines" / "publication_pipeline.json"


def build_parser(default_key: str) -> argparse.ArgumentParser:
    spec = PIPELINE_REGISTRY[default_key]
    parser = argparse.ArgumentParser(description=f"{spec.title}. This wrapper only emits a plan.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Pipeline JSON. The default is in this checkout; explicit relative paths are resolved under --workdir.",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path.cwd(),
        help="Existing working directory, relative to the calling directory (default: current directory).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate configuration and print a plan. Required.")
    parser.add_argument("--emit-manifest", type=Path, help="Write the plan as JSON, relative to --workdir.")
    return parser


def _resolve_path(path: str | Path, base: Path) -> Path:
    expanded = Path(path).expanduser()
    return (expanded if expanded.is_absolute() else base / expanded).resolve()


def _load_configuration(config: Path, key: str) -> dict[str, object]:
    try:
        payload = json.loads(config.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid pipeline JSON {config}: {exc.msg} (line {exc.lineno}, column {exc.colno}).") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Pipeline config {config} must contain a JSON object.")
    if not isinstance(payload.get("project"), str) or not payload["project"].strip():
        raise ValueError(f"Pipeline config {config} requires a nonempty 'project' string.")
    stages = payload.get("stages")
    if not isinstance(stages, list) or not stages or any(not isinstance(stage, str) for stage in stages):
        raise ValueError(f"Pipeline config {config} requires a nonempty 'stages' list of pipeline keys.")
    unknown = sorted(set(stages) - PIPELINE_REGISTRY.keys())
    if unknown:
        raise ValueError(f"Pipeline config {config} contains unknown stage keys: {unknown}.")
    canonical_stages = [PIPELINE_REGISTRY[stage].key for stage in stages]
    if len(canonical_stages) != len(set(canonical_stages)):
        raise ValueError(f"Pipeline config {config} contains duplicate stage keys, including compatibility aliases.")
    if PIPELINE_REGISTRY[key].key not in canonical_stages:
        raise ValueError(f"Pipeline {key!r} is not enabled in the 'stages' list of {config}.")
    return payload


def render_pipeline_manifest(key: str, config: str | Path, workdir: str | Path) -> dict[str, object]:
    spec = PIPELINE_REGISTRY[key]
    resolved_workdir = _resolve_path(workdir, Path.cwd())
    if not resolved_workdir.is_dir():
        raise ValueError(f"--workdir must be an existing directory: {resolved_workdir}")
    resolved_config = _resolve_path(config, resolved_workdir)
    configuration = _load_configuration(resolved_config, key)
    entrypoint = (REPOSITORY_ROOT / spec.entrypoint).resolve()
    return {
        "key": spec.key,
        "requested_key": key,
        "title": spec.title,
        "role": spec.role.value,
        "environment": spec.environment,
        "entrypoint": spec.entrypoint,
        "entrypoint_path": str(entrypoint),
        "entrypoint_exists": entrypoint.is_file(),
        "implementation_status": spec.implementation_status,
        "implementation_notes": spec.implementation_notes,
        "plan_only": True,
        "repository_root": str(REPOSITORY_ROOT),
        "config": str(resolved_config),
        "configuration": configuration,
        "workdir": str(resolved_workdir),
    }


def main_for_pipeline(default_key: str, argv: list[str] | None = None) -> None:
    parser = build_parser(default_key)
    args = parser.parse_args(argv)
    try:
        manifest = render_pipeline_manifest(default_key, args.config, args.workdir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not args.dry_run:
        parser.error("This wrapper is plan-only and cannot execute the workflow. Use --dry-run to inspect the plan.")
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.emit_manifest:
        manifest_path = _resolve_path(args.emit_manifest, Path(str(manifest["workdir"])))
        if manifest_path == Path(str(manifest["config"])):
            parser.error("--emit-manifest must not overwrite the pipeline configuration.")
        try:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(rendered, encoding="utf-8")
        except OSError as exc:
            parser.error(f"Cannot write pipeline manifest {manifest_path}: {exc}")
    print(rendered, end="")
