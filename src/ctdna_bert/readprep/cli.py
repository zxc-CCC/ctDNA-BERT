from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctdna_bert.readprep.builders import (
    ReadDatasetBuildConfig,
    dry_run_build_manifest,
    encode_records,
    records_from_bismark_bam,
    records_from_csv,
    write_read_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build ctDNA-BERT read-level Arrow datasets from BAM or read tables.")
    parser.add_argument("--config", type=Path, default=Path("configs/pipelines/publication_pipeline.json"))
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--records-csv", type=Path, help="Prepared read table with sequence/methylation or modified_seq.")
    parser.add_argument("--bam", type=Path, help="Bismark BAM input. Requires pysam and reference FASTA for robust CpG calls.")
    parser.add_argument("--reference-fasta", type=Path, help="Reference FASTA used to fetch read reference sequence.")
    parser.add_argument("--sample-id", default="sample")
    parser.add_argument("--group", help="Optional class/group label applied to BAM-derived records.")
    parser.add_argument("--group-column", default="group")
    parser.add_argument("--label-map", type=Path, help="JSON mapping from class label to integer id.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/read_datasets"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--writer", choices=["arrow", "hf-dataset"], default="arrow")
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--min-cpgs", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Maximum BAM records to emit.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--emit-manifest", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    label_to_id = _load_label_map(args.label_map)
    config = ReadDatasetBuildConfig(
        output_dir=args.output_dir,
        split=args.split,
        source=_resolve_source(args),
        max_length=args.max_length,
        label_to_id=label_to_id,
        writer=args.writer,
    )

    if args.records_csv is None and args.bam is None:
        manifest = _empty_plan(args, config)
        _emit(manifest, args.emit_manifest)
        print(json.dumps(manifest, indent=2, sort_keys=True))
        if args.dry_run:
            return
        raise SystemExit("Provide --records-csv or --bam, or run with --dry-run to inspect the build plan.")

    records = _load_records(args)
    rows = encode_records(records, max_length=args.max_length, label_to_id=label_to_id)
    if args.dry_run:
        manifest = dry_run_build_manifest(rows, config)
        _emit(manifest, args.emit_manifest)
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return

    result = write_read_dataset(rows, config)
    manifest = {
        "format": result.format,
        "row_count": result.row_count,
        "dataset_path": str(result.arrow_path),
        "manifest_path": str(result.manifest_path),
    }
    _emit(manifest, args.emit_manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


def _load_records(args: argparse.Namespace):
    if args.records_csv is not None:
        return records_from_csv(args.records_csv, sample_id=args.sample_id, group_column=args.group_column)
    return records_from_bismark_bam(
        args.bam,
        sample_id=args.sample_id,
        group=args.group,
        reference_fasta=args.reference_fasta,
        limit=args.limit,
        min_cpgs=args.min_cpgs,
    )


def _resolve_source(args: argparse.Namespace) -> str:
    if args.records_csv is not None:
        return str(args.records_csv)
    if args.bam is not None:
        return str(args.bam)
    return "ctdna-bert-read-dataset-plan"


def _load_label_map(path: Path | None) -> dict[str, int]:
    if path is None:
        return {}
    with path.open("rt", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {str(key): int(value) for key, value in raw.items()}


def _empty_plan(args: argparse.Namespace, config: ReadDatasetBuildConfig) -> dict[str, object]:
    return {
        "key": "00_build_read_dataset",
        "config": str(args.config),
        "workdir": str(args.workdir),
        "output_dir": str(config.output_dir),
        "split": config.split,
        "writer": config.writer,
        "max_length": config.max_length,
        "accepted_inputs": ["--records-csv", "--bam --reference-fasta"],
        "large_artifact_policy": "BAM, BAI, CRAM and Arrow outputs are generated locally and are not committed.",
    }


def _emit(manifest: dict[str, object], path: Path | None) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
