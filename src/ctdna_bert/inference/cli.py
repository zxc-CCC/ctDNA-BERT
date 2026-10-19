from __future__ import annotations

import argparse
import json
import signal
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score reads with an explicitly selected class from a local BERT checkpoint.")
    parser.add_argument("--checkpoint", type=Path,
                        help="Required local model directory; no default. Use register-checkpoint for single weight files.")
    for name in ("dataset", "tokenizer", "output-csv", "sample-manifest"):
        parser.add_argument("--" + name, type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--score-class", help="Exact class name in the checkpoint's saved label2id mapping.")
    selection.add_argument("--tumor-label", dest="legacy_tumor_label", help="Compatibility alias for --score-class.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true", help="Print parameters without loading or scoring reads.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.score_class = args.score_class if args.score_class is not None else args.legacy_tumor_label
    del args.legacy_tumor_label
    if args.dry_run:
        print(json.dumps({"status": "not_executed", "inputs_checked": False,
                          "parameters": {key: str(value) if isinstance(value, Path) else value
                                         for key, value in vars(args).items()}}, indent=2))
        return
    missing = ["--" + name.replace("_", "-") for name in ("dataset", "checkpoint", "output_csv", "score_class")
               if getattr(args, name) is None]
    if missing:
        parser.error("Inference requires " + ", ".join(missing))
    try:
        from ctdna_bert.inference.scoring import score_dataset

        previous_handler = signal.getsignal(signal.SIGTERM)

        def terminated(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, terminated)
        try:
            manifest = score_dataset(
                args.dataset, args.checkpoint, args.tokenizer or args.checkpoint, args.score_class,
                args.output_csv, batch_size=args.batch_size, device=args.device, sample_manifest=args.sample_manifest,
            )
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
        print(json.dumps({"status": manifest["status"], "read_count": manifest["read_count"],
                          "output_csv": manifest["output_csv"]}, indent=2))
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"error: {exc}\n")
