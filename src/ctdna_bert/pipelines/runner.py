from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctdna_bert.pipelines.registry import PIPELINE_REGISTRY


def build_parser(default_key: str) -> argparse.ArgumentParser:
    spec = PIPELINE_REGISTRY[default_key]
    parser = argparse.ArgumentParser(description=spec.title)
    parser.add_argument("--config", type=Path, default=Path("configs/pipelines/publication_pipeline.json"))
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved plan without running heavy computation.")
    parser.add_argument("--emit-manifest", type=Path, help="Write a JSON execution manifest.")
    return parser


def render_pipeline_manifest(key: str, config: Path, workdir: Path) -> dict[str, object]:
    spec = PIPELINE_REGISTRY[key]
    return {
        "key": spec.key,
        "title": spec.title,
        "role": spec.role.value,
        "environment": spec.environment,
        "entrypoint": spec.entrypoint,
        "config": str(config),
        "workdir": str(workdir),
        "legacy_sources": list(spec.legacy_sources),
    }


def main_for_pipeline(default_key: str) -> None:
    parser = build_parser(default_key)
    args = parser.parse_args()
    manifest = render_pipeline_manifest(default_key, args.config, args.workdir)
    if args.emit_manifest:
        args.emit_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.emit_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if args.dry_run:
        return
    raise SystemExit(
        "Heavy execution is intentionally guarded. Run the matching legacy source or extend this entrypoint "
        "with project-specific data paths after reviewing configs/pipelines/publication_pipeline.json."
    )
