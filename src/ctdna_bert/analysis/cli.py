from __future__ import annotations

import argparse
import json
from pathlib import Path

from .aggregation import aggregate_samples
from .attention import run_attention_analysis
from .common import emit_json_safely, finite_float, positive_integer
from .mixtures import benchmark_mixtures
from .stage_i import run_stage_i

DEFAULTS = {
    "05_aggregate_samples": {"predictions": None, "threshold": 0.5, "top_k": None, "top_fraction": None},
    "06_run_stage_i": {
        "features_csv": None,
        "feature_columns": None,
        "n_splits": 5,
        "seed": 42,
        "select_k": 2000,
        "positive_label": None,
        "classifier": "logistic",
        "regularization_c": None,
    },
    "07_benchmark_mixtures": {"estimates_csv": None, "mixture_manifest": None, "tumor_source": None},
    "08_interpret_attention": {
        "checkpoint": None,
        "dataset": None,
        "tokenizer": None,
        "batch_size": 8,
        "device": "cpu",
    },
}


def build_parser(stage: str) -> argparse.ArgumentParser:
    if stage not in DEFAULTS:
        raise ValueError(f"Unsupported analysis workflow: {stage}")
    parser = argparse.ArgumentParser(description=f"Execute {stage} on supplied local inputs.")
    parser.add_argument("--config", type=Path, help="Optional JSON with analysis_workflows[stage] CLI defaults.")
    parser.add_argument("--workdir", type=Path, default=Path.cwd(), help="Base directory for all relative paths.")
    parser.add_argument("--output-dir", type=Path, help="New result directory; existing results are never overwritten.")
    parser.add_argument("--dry-run", action="store_true", help="Print an execution plan without running the analysis.")
    parser.add_argument("--emit-manifest", type=Path, help="Additional new JSON plan or result report.")
    if stage == "05_aggregate_samples":
        parser.add_argument("--predictions", type=Path, help="CSV with sample_id, read_id and probability.")
        parser.add_argument("--threshold", type=float)
        selection = parser.add_mutually_exclusive_group()
        selection.add_argument("--top-k", type=int)
        selection.add_argument("--top-fraction", type=float)
    elif stage == "06_run_stage_i":
        parser.add_argument(
            "--features-csv", type=Path, help="Sample table with sample_id, patient_id, label and features."
        )
        parser.add_argument(
            "--feature-columns", nargs="+", help="Explicit numeric feature columns; IDs/labels cannot be features."
        )
        parser.add_argument("--n-splits", type=int, help="Stratified folds; default 5. Related samples stay together.")
        parser.add_argument("--seed", type=int)
        parser.add_argument("--select-k", type=int)
        parser.add_argument("--positive-label", help="Required for binary analysis; does not relabel any sample.")
        parser.add_argument("--classifier", choices=["svm-rbf", "logistic"],
                            help="Fixed classifier; default logistic regression.")
        parser.add_argument("--regularization-c", type=float,
                            help="Fixed C; default 0.3 for logistic regression, 20 for svm-rbf.")
    elif stage == "07_benchmark_mixtures":
        parser.add_argument(
            "--estimates-csv", type=Path, help="CSV with mixture_id, estimated_fraction and realized_fraction."
        )
        parser.add_argument(
            "--mixture-manifest", action="append", help="Repeat MIXTURE_ID=PATH for completed actual-read manifests."
        )
        parser.add_argument(
            "--tumor-source", action="append", help="Explicit tumor source name; repeat for multiple tumor sources."
        )
    else:
        parser.add_argument(
            "--checkpoint", type=Path, help="Local Transformers sequence-classification checkpoint directory."
        )
        parser.add_argument(
            "--dataset", type=Path, help="Local Arrow IPC file or single saved HuggingFace Dataset directory."
        )
        parser.add_argument("--tokenizer", type=Path, help="Local tokenizer directory; defaults to the checkpoint.")
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--device", help="Torch device, defaults to cpu.")
    return parser


def _path(value: str | Path, workdir: Path) -> Path:
    value = Path(value).expanduser()
    value = value if value.is_absolute() else workdir / value
    return value.parent.resolve() / value.name


def _resolve_arguments(args: argparse.Namespace, stage: str) -> None:
    args.workdir = args.workdir.expanduser().resolve()
    if not args.workdir.is_dir():
        raise ValueError(f"workdir is not an existing directory: {args.workdir}")
    configuration = {}
    if args.config is not None:
        args.config = _path(args.config, args.workdir)
        raw = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("analysis_workflows", {}), dict):
            raise ValueError("config must be a JSON object with an optional analysis_workflows object")
        configuration = raw.get("analysis_workflows", {}).get(stage, {})
        if not isinstance(configuration, dict):
            raise ValueError(f"analysis_workflows[{stage!r}] must be an object")
        unknown = configuration.keys() - {*DEFAULTS[stage], "output_dir"}
        if unknown:
            raise ValueError(f"Unsupported analysis configuration keys: {sorted(unknown)}")
    explicit_selection = stage == "05_aggregate_samples" and (args.top_k is not None or args.top_fraction is not None)
    for name, default in DEFAULTS[stage].items():
        if getattr(args, name) is None:
            value = (
                default
                if explicit_selection and name in {"top_k", "top_fraction"}
                else configuration.get(name, default)
            )
            setattr(args, name, value)
    if args.output_dir is None:
        args.output_dir = configuration.get("output_dir", f"outputs/{stage}")
    for name in (
        "output_dir",
        "emit_manifest",
        "predictions",
        "features_csv",
        "estimates_csv",
        "checkpoint",
        "dataset",
        "tokenizer",
    ):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, _path(value, args.workdir))
    if stage == "05_aggregate_samples":
        args.threshold = finite_float(args.threshold, "threshold", fraction=True)
        if args.top_k is not None:
            positive_integer(args.top_k, "top_k")
            if args.top_fraction is not None:
                raise ValueError("Specify top_k or top_fraction, not both")
        else:
            args.top_fraction = finite_float(
                0.05 if args.top_fraction is None else args.top_fraction, "top_fraction", fraction=True
            )
            if args.top_fraction <= 0:
                raise ValueError("top_fraction must be positive")
    elif stage == "06_run_stage_i":
        for name in ("n_splits", "select_k"):
            positive_integer(getattr(args, name), name)
        if args.n_splits < 2:
            raise ValueError("n_splits must be at least two")
        if isinstance(args.seed, bool) or not isinstance(args.seed, int) or not 0 <= args.seed < 2**32:
            raise ValueError("seed must be an integer within [0, 2**32)")
        if not isinstance(args.classifier, str) or args.classifier not in {"svm-rbf", "logistic"}:
            raise ValueError("classifier must be svm-rbf or logistic")
        if args.regularization_c is None:
            args.regularization_c = 20.0 if args.classifier == "svm-rbf" else 0.3
        args.regularization_c = finite_float(args.regularization_c, "regularization_c")
        if args.regularization_c <= 0:
            raise ValueError("regularization_c must be positive")
    elif stage == "08_interpret_attention":
        positive_integer(args.batch_size, "batch_size")

    required = {
        "05_aggregate_samples": ["predictions"],
        "06_run_stage_i": ["features_csv", "feature_columns"],
        "07_benchmark_mixtures": ["estimates_csv"],
        "08_interpret_attention": ["checkpoint", "dataset"],
    }[stage]
    if not args.dry_run:
        missing = [name for name in required if getattr(args, name) is None]
        if missing:
            raise ValueError(f"Missing required inputs: {missing}; use --dry-run to inspect the plan")
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise FileExistsError(f"Output already exists: {args.output_dir}")
    for name in ("predictions", "features_csv", "estimates_csv", "checkpoint", "dataset", "tokenizer"):
        value = getattr(args, name, None)
        if value is not None and not value.exists():
            raise ValueError(f"Input {name} does not exist: {value}")
    if args.emit_manifest is not None:
        if args.emit_manifest.exists() or args.emit_manifest.is_symlink():
            raise FileExistsError(f"Output already exists: {args.emit_manifest}")
        output, report = args.output_dir.resolve(), args.emit_manifest.resolve()
        if report == output or report in output.parents or output in report.parents:
            raise ValueError("emit_manifest and output_dir must be separate paths")


def _mixture_manifests(specifications: list[str] | None, workdir: Path) -> dict[str, Path]:
    result = {}
    for specification in specifications or []:
        if not isinstance(specification, str) or "=" not in specification:
            raise ValueError("mixture-manifest must be MIXTURE_ID=PATH")
        mixture, path = specification.split("=", 1)
        if not mixture.strip() or not path.strip() or mixture in result:
            raise ValueError("mixture-manifest requires unique, nonempty IDs and paths")
        result[mixture] = _path(path, workdir)
    return result


def main_for_analysis(stage: str, argv: list[str] | None = None) -> None:
    parser = build_parser(stage)
    args = parser.parse_args(argv)
    try:
        _resolve_arguments(args, stage)
        if args.dry_run:
            manifest = {
                "workflow": stage,
                "plan_only": True,
                "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                "execution": "supply local inputs and omit --dry-run to run this workflow",
            }
        elif stage == "05_aggregate_samples":
            manifest = aggregate_samples(
                args.predictions,
                args.output_dir,
                threshold=args.threshold,
                top_k=args.top_k,
                top_fraction=args.top_fraction,
            )
        elif stage == "06_run_stage_i":
            manifest = run_stage_i(
                args.features_csv,
                args.output_dir,
                args.feature_columns,
                n_splits=args.n_splits,
                seed=args.seed,
                select_k=args.select_k,
                positive_label=args.positive_label,
                classifier=args.classifier,
                regularization_c=args.regularization_c,
            )
        elif stage == "07_benchmark_mixtures":
            manifest = benchmark_mixtures(
                args.estimates_csv,
                args.output_dir,
                mixture_manifests=_mixture_manifests(args.mixture_manifest, args.workdir),
                tumor_sources=args.tumor_source,
            )
        else:
            manifest = run_attention_analysis(
                args.checkpoint,
                args.dataset,
                args.output_dir,
                batch_size=args.batch_size,
                device=args.device,
                tokenizer_path=args.tokenizer,
            )
        if args.emit_manifest is not None:
            emit_json_safely(args.emit_manifest, manifest)
        print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, TypeError, RuntimeError, ImportError, ArithmeticError) as exc:
        parser.error(str(exc))
