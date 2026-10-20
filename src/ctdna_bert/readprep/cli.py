from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctdna_bert.readprep.arrow import ensure_output_absent, write_json_manifest
from ctdna_bert.readprep.builders import (
    ReadDatasetBuildConfig,
    dry_run_build_manifest,
    iter_encode_records,
    iter_records_from_bismark_bam,
    iter_records_from_csv,
    write_read_dataset,
)
from ctdna_bert.readprep.validation import validate_integer, validate_label_map


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read BAM, MHAPX or read tables and write encoded model datasets.")
    parser.add_argument(
        "--config", type=Path,
        help="Pipeline JSON supplying read_max_length and read_dataset_builder defaults; CLI options take precedence. "
             "Defaults to configs/pipelines/publication_pipeline.json under --workdir when present.",
    )
    parser.add_argument("--workdir", type=Path, default=Path.cwd(), help="Base directory for all relative file paths.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--records-csv", type=Path, help="Prepared read table with sequence/methylation or modified_seq."
    )
    inputs.add_argument("--bam", type=Path, help="Bismark BAM input. Requires pysam and --reference-fasta.")
    inputs.add_argument("--mhapx", type=Path,
                        help="Existing .mhapx[.gz] input file; encoded output is Arrow or a HuggingFace Dataset. "
                             "Requires indexed reference FASTA.")
    parser.add_argument("--mhapx-coordinates", choices=("one-based-inclusive", "zero-based-inclusive"),
                        help="Required for MHAPX: coordinate convention of the first/last CpG cytosines.")
    parser.add_argument("--mhapx-bounds", type=Path,
                        help="Optional source_line,chrom,start,end TSV of actual 0-based half-open fragment bounds.")
    parser.add_argument("--mhapx-window", choices=("column-offsets", "cpg-span"),
                        help="MHAPX window: column-offsets (default) uses "
                             "inclusive start-column7 to end+column8; "
                             "cpg-span uses first CpG C through last CpG G without terminal context.")
    parser.add_argument("--mhapx-uncalled-cpgs", choices=("unmarked", "reject"),
                        help="Reference CpGs inside the window without a call: unmarked keeps reference C "
                             "(default for column offsets), reject fails (default with --mhapx-bounds).")
    parser.add_argument("--reference-fasta", type=Path, help="Reference FASTA used to fetch read reference sequence.")
    parser.add_argument("--sample-id", default="sample")
    parser.add_argument("--group", help="Optional class/group label applied to BAM/MHAPX-derived records.")
    parser.add_argument("--group-column", default="group")
    parser.add_argument("--delimiter", choices=["auto", "comma", "tab"], default="auto",
                        help="Read-table delimiter; auto uses tab for .tsv/.tab, comma otherwise.")
    parser.add_argument("--label-map", type=Path, help="JSON object mapping class labels to non-negative integer ids.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/read_datasets"))
    parser.add_argument("--split", help="Output split name. Defaults to the config value or train.")
    parser.add_argument("--writer", choices=["arrow", "hf-dataset"], help="Defaults to the config value or arrow.")
    parser.add_argument("--max-length", type=int, help="Positive token length. Defaults to read_max_length or 64.")
    parser.add_argument("--min-cpgs", type=int, default=1, help="Minimum retained CpG calls for BAM/MHAPX input, at least 0.")
    parser.add_argument("--limit", type=int, help="Positive maximum number of BAM records or expanded MHAPX observations to emit.")
    parser.add_argument("--batch-size", type=int, default=1024, help="Maximum rows per Arrow write batch.")
    parser.add_argument("--tokenizer", type=Path, help="Local trained BPE tokenizer directory; defaults to packaged files.")
    parser.add_argument("--max-bases", type=int, default=200)
    parser.add_argument("--min-mapq", type=int, default=0, help="Explicit minimum BAM mapping quality.")
    parser.add_argument("--paired-policy", choices=["all", "read1"], default="all",
                        help="Emit both primary mates with distinct /1 and /2 IDs, or only read1.")
    parser.add_argument("--blacklist-bed", type=Path, help="Exclude BAM alignments overlapping this BED(.gz).")
    parser.add_argument("--max-non-cpg-methylation", type=float, help="Optional maximum methylated CHH/CHG-call fraction.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--emit-manifest", type=Path, help="Additional JSON report; an existing path is never replaced."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _resolve_arguments(args)
        label_to_id = _load_label_map(args.label_map)
        config = ReadDatasetBuildConfig(
            output_dir=args.output_dir,
            split=args.split,
            source=_resolve_source(args),
            max_length=args.max_length,
            label_to_id=label_to_id,
            writer=args.writer,
            batch_size=args.batch_size,
            tokenizer_path=str(args.tokenizer) if args.tokenizer else None, max_bases=args.max_bases,
        )
        _validate_inputs_and_outputs(args, config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.records_csv is None and args.bam is None and args.mhapx is None:
        manifest = _empty_plan(args, config)
        _emit(manifest, args.emit_manifest)
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return

    source = None
    rows = None
    try:
        if args.mhapx is not None:
            from dataclasses import replace

            from ctdna_bert.readprep.mhapx import MhapxDatasetSource

            source = MhapxDatasetSource(args.mhapx, args.reference_fasta, coordinates=args.mhapx_coordinates,
                                       sample_id=args.sample_id, group=args.group, bounds=args.mhapx_bounds,
                                       window=args.mhapx_window or "column-offsets",
                                       uncalled_cpgs=args.mhapx_uncalled_cpgs,
                                       min_cpgs=args.min_cpgs, limit=args.limit, max_length=args.max_length,
                                       max_bases=config.max_bases, label_to_id=label_to_id,
                                       tokenizer_path=config.tokenizer_path, blacklist_bed=args.blacklist_bed)
            config = replace(config, metadata=source.metadata)
            rows = iter(source)
        else:
            records = _load_records(args)
            rows = iter_encode_records(records, max_length=args.max_length, label_to_id=label_to_id,
                                       tokenizer_path=config.tokenizer_path, max_bases=config.max_bases)
        if args.dry_run:
            manifest = dry_run_build_manifest(rows, config)
        else:
            result = write_read_dataset(rows, config)
            manifest = {
                "format": result.format,
                "row_count": result.row_count,
                "dataset_path": str(result.arrow_path),
                "manifest_path": str(result.manifest_path),
            }
        manifest.update(_execution_context(args))
        if source is not None:
            manifest["input_metadata"] = dict(source.metadata)
        _emit(manifest, args.emit_manifest)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(status=1, message=f"{parser.prog}: error: {exc}\n")
    finally:
        if rows is not None:
            rows.close()
    print(json.dumps(manifest, indent=2, sort_keys=True))


def _resolve_arguments(args: argparse.Namespace) -> None:
    args.workdir = args.workdir.expanduser().resolve()
    if not args.workdir.is_dir():
        raise ValueError(f"workdir is not an existing directory: {args.workdir}")
    for name in ("config", "records_csv", "bam", "mhapx", "mhapx_bounds", "reference_fasta", "label_map", "output_dir", "emit_manifest",
                 "tokenizer", "blacklist_bed"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, _resolve_path(path, args.workdir))

    if args.config is None:
        default_config = args.workdir / "configs/pipelines/publication_pipeline.json"
        if default_config.is_file():
            args.config = default_config
    pipeline_config = _load_pipeline_config(args.config)
    builder_config = pipeline_config.get("read_dataset_builder", {})
    if not isinstance(builder_config, dict):
        raise ValueError("read_dataset_builder must be a JSON object")
    if args.max_length is None:
        args.max_length = pipeline_config.get("read_max_length", 64)
    if args.split is None:
        args.split = builder_config.get("default_split", "train")
    if args.writer is None:
        args.writer = builder_config.get("default_writer", "arrow")
    if not isinstance(args.writer, str) or args.writer not in {"arrow", "hf-dataset"}:
        raise ValueError("dataset writer must be arrow or hf-dataset")
    validate_integer(args.min_cpgs, name="min_cpgs", minimum=0)
    validate_integer(args.min_mapq, name="min_mapq", minimum=0)
    if args.tokenizer is not None and not (args.tokenizer / "tokenizer.json").is_file():
        raise ValueError("--tokenizer must be a local directory containing tokenizer.json")
    if args.max_non_cpg_methylation is not None and not 0 <= args.max_non_cpg_methylation <= 1:
        raise ValueError("--max-non-cpg-methylation must be in [0,1]")
    if args.limit is not None:
        validate_integer(args.limit, name="limit", minimum=1)
    if args.mhapx is not None:
        if args.reference_fasta is None or args.mhapx_coordinates is None:
            raise ValueError("--mhapx requires --reference-fasta and an explicit --mhapx-coordinates convention")
        if args.min_mapq or args.paired_policy != "all" or args.max_non_cpg_methylation is not None:
            raise ValueError("BAM MAPQ/mate/non-CpG filters cannot be inferred from MHAPX extension columns")
        if args.mhapx_bounds is not None and args.mhapx_window is not None:
            raise ValueError("Choose --mhapx-bounds or --mhapx-window, not both")
    elif (args.mhapx_bounds is not None or args.mhapx_coordinates is not None or args.mhapx_window is not None
          or args.mhapx_uncalled_cpgs is not None):
        raise ValueError("--mhapx-bounds, --mhapx-coordinates, --mhapx-window and --mhapx-uncalled-cpgs require --mhapx")


def _resolve_path(path: Path, workdir: Path) -> Path:
    path = path.expanduser()
    path = path if path.is_absolute() else workdir / path
    # Resolve parent directories, retaining a final symlink so output checks see it.
    return path.parent.resolve() / path.name


def _load_pipeline_config(path: Path | None) -> dict[str, object]:
    if path is None:
        return {}
    with path.open("rt", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("pipeline config must be a JSON object")
    return raw


def _validate_inputs_and_outputs(args: argparse.Namespace, config: ReadDatasetBuildConfig) -> None:
    has_input = args.records_csv is not None or args.bam is not None or args.mhapx is not None
    if not has_input and not args.dry_run:
        raise ValueError("Provide --records-csv, --bam or --mhapx, or use --dry-run to inspect the build plan")
    if args.bam is not None and args.reference_fasta is None:
        raise ValueError("--bam requires --reference-fasta")
    candidate_inputs = (args.config, args.records_csv, args.bam, args.mhapx, args.mhapx_bounds,
                        args.reference_fasta, args.label_map, args.blacklist_bed)
    input_paths = [path for path in candidate_inputs if path is not None]
    for path in input_paths:
        if not path.is_file():
            raise ValueError(f"Input file does not exist: {path}")

    outputs = []
    if has_input and not args.dry_run:
        dataset_path = config.output_dir / (f"{config.split}.arrow" if config.writer == "arrow" else config.split)
        outputs.extend([dataset_path, config.output_dir / f"{config.split}.manifest.json"])
    if args.emit_manifest is not None:
        outputs.append(args.emit_manifest)
    for index, output in enumerate(outputs):
        ensure_output_absent(output)
        for other in [*input_paths, *outputs[:index]]:
            left, right = output.resolve(), other.resolve()
            if left == right or left in right.parents or right in left.parents:
                raise ValueError(f"Output path conflicts with another input or output: {output} and {other}")


def _load_records(args: argparse.Namespace):
    if args.records_csv is not None:
        table_name = args.records_csv.name.lower().removesuffix(".gz")
        tab_separated = args.delimiter == "tab" or (
            args.delimiter == "auto" and table_name.endswith((".tsv", ".tab"))
        )
        return iter_records_from_csv(args.records_csv, sample_id=args.sample_id, group_column=args.group_column,
                                     delimiter="\t" if tab_separated else ",")
    return iter_records_from_bismark_bam(
        args.bam,
        sample_id=args.sample_id,
        group=args.group,
        reference_fasta=args.reference_fasta,
        limit=args.limit,
        min_cpgs=args.min_cpgs,
        min_mapping_quality=args.min_mapq, paired_policy=args.paired_policy, blacklist_bed=args.blacklist_bed,
        max_non_cpg_methylation=args.max_non_cpg_methylation,
    )


def _resolve_source(args: argparse.Namespace) -> str:
    if args.records_csv is not None:
        return str(args.records_csv)
    if args.bam is not None:
        return str(args.bam)
    if args.mhapx is not None:
        return str(args.mhapx)
    return "ctdna-bert-read-dataset-plan"


def _load_label_map(path: Path | None) -> dict[str, int]:
    if path is None:
        return {}
    with path.open("rt", encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=_unique_json_keys)
    validate_label_map(raw)
    return raw


def _unique_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate label-map key: {key!r}")
        result[key] = value
    return result


def _execution_context(args: argparse.Namespace) -> dict[str, object]:
    return {"config": str(args.config) if args.config is not None else None, "workdir": str(args.workdir)}


def _empty_plan(args: argparse.Namespace, config: ReadDatasetBuildConfig) -> dict[str, object]:
    return {
        "key": "00_build_read_dataset",
        **_execution_context(args),
        "output_dir": str(config.output_dir),
        "split": config.split,
        "writer": config.writer,
        "max_length": config.max_length,
        "batch_size": config.batch_size,
        "accepted_inputs": ["--records-csv", "--bam --reference-fasta", "--mhapx --reference-fasta --mhapx-coordinates"],
        "large_artifact_policy": "BAM, BAI, CRAM and Arrow outputs are generated locally and are not committed.",
    }


def _emit(manifest: dict[str, object], path: Path | None) -> None:
    if path is not None:
        write_json_manifest(path, manifest)
