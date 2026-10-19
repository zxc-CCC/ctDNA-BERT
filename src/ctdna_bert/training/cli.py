"""Command-line interfaces for local pretraining and binary fine-tuning."""

from __future__ import annotations

import argparse
import json
import signal
from pathlib import Path


def build_parser(stage: str) -> argparse.ArgumentParser:
    title = {"mlm": "Masked language-model pretraining", "tissue": "Binary tissue fine-tuning",
             "xenograft": "Binary xenograft fine-tuning"}[stage]
    parser = argparse.ArgumentParser(description=title + " using standard local Hugging Face BERT checkpoints.")
    for name in ("train-dataset", "eval-dataset", "sample-manifest", "output-dir", "tokenizer"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--init-checkpoint", type=Path, help="Local save_pretrained checkpoint; never downloaded.")
    parser.add_argument("--model-config", type=Path, help="Local BertConfig JSON for MLM initialization.")
    parser.add_argument("--label-map", type=Path, help="JSON mapping the two supervised class names to 0 and 1.")
    parser.add_argument("--max-steps", type=int, help="Stop after this many optimizer updates; overrides --epochs.")
    parser.add_argument("--epochs", type=int, default=10 if stage == "mlm" else 1)
    parser.add_argument("--batch-size", type=int, default=256 if stage == "mlm" else 512)
    parser.add_argument("--eval-steps", type=int, default=10000 if stage == "xenograft" else 0,
                        help="Evaluate every N updates, plus the final update; 0 evaluates after each epoch.")
    parser.add_argument("--learning-rate", type=float, default=1e-5 if stage == "mlm" else 2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.01 if stage == "xenograft" else 0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient norm clipping threshold; 0 disables clipping.")
    parser.add_argument("--checkpoint-selection", choices=("lowest-eval-loss", "last"), default="lowest-eval-loss",
                        help="Select by independent evaluation loss (default), or keep the final training weights.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="Explicit PyTorch device (default: cpu).")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--cpu-threads", type=int, default=1)
    if stage == "mlm":
        parser.add_argument("--masking-policy", choices=("tokenizer", "controls-only"), default="tokenizer",
                            help="Exclude all tokenizer special IDs (default), or only the five control IDs.")
    parser.add_argument("--dry-run", action="store_true", help="Print parameters without training or validating input files.")
    return parser


def main(stage: str, argv: list[str] | None = None) -> None:
    parser = build_parser(stage)
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps({
            "stage": stage, "status": "not_executed", "inputs_checked": False,
            "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        }, indent=2))
        return
    required = ("train_dataset", "eval_dataset", "sample_manifest", "output_dir", "tokenizer")
    missing = ["--" + name.replace("_", "-") for name in required if getattr(args, name) is None]
    if missing:
        parser.error("Training requires " + ", ".join(missing))
    try:
        from ctdna_bert.training.engine import TrainOptions, train

        options = TrainOptions(stage=stage, **{key: value for key, value in vars(args).items() if key != "dry_run"})
        previous_handler = signal.getsignal(signal.SIGTERM)

        def terminated(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, terminated)
        try:
            manifest = train(options)
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
        print(json.dumps({"status": manifest["status"], "best_checkpoint": manifest["best_checkpoint"],
                          "best_eval_loss": manifest["best_eval_loss"],
                          "selected_checkpoint_eval_loss": manifest["selected_checkpoint_eval_loss"],
                          "checkpoint_selection": manifest["checkpoint_selection"],
                          "run_manifest": str(args.output_dir.expanduser().resolve() / "run_manifest.json")}, indent=2))
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"error: {exc}\n")
