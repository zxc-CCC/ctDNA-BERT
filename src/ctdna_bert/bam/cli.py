from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path

from ctdna_bert.bam.execution import BamSource, MixConfig, Samtools, build_mix_plan, execute_mix_plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Subsample and mix BAM files to an expected mapped-alignment budget (default 30 million).",
        epilog="Sampling preserves template-name selection. Actual counts and proportions fluctuate and are recorded.",
    )
    parser.add_argument("--source", nargs=3, action="append", default=[], metavar=("NAME", "PROPORTION", "BAM"))
    parser.add_argument("--prefix", default="mixture", help="Output basename; files are PREFIX_1.bam, PREFIX_2.bam, ...")
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mixtures"))
    parser.add_argument("--target-total-reads", type=int, default=30_000_000, help="Expected eligible alignments, not pairs.")
    parser.add_argument("--seed", type=int, default=7, help="Base seed; each source/replicate uses a distinct integer.")
    parser.add_argument("--threads", type=int, default=1, help="Total threads per samtools command, including its main thread.")
    parser.add_argument("--sort-memory", default="256M", help="samtools sort memory per thread (default 256M).")
    parser.add_argument("--exclude-flags", type=lambda value: int(value, 0), default=4,
                        help="SAM mask excluded from both counting and sampling; default 4, or 0x904 for primary mapped.")
    parser.add_argument("--samtools", default=os.environ.get("SAMTOOLS", "samtools"), help="samtools >=1.15 executable.")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and print a plan without creating BAM outputs.")
    parser.add_argument("--emit-manifest", type=Path, help="Write a dry-run plan to a new JSON file; never overwrites.")
    return parser


def _write_plan(path: Path, manifest: dict[str, object]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = MixConfig(
        args.prefix, args.output_dir.expanduser().resolve(), args.replicates, args.target_total_reads,
        args.seed, args.threads, args.sort_memory, args.exclude_flags,
    )
    if args.emit_manifest and not args.dry_run:
        parser.error("--emit-manifest is for --dry-run; successful runs write a manifest beside each BAM")
    try:
        config.validate(max(2, len(args.source)))
        if not args.source:
            if not args.dry_run:
                parser.error("Provide at least two --source NAME PROPORTION BAM arguments")
            plan = {
                "status": "input_required", "entrypoint": "00_mix_bams", "target_total_reads": config.target_total_reads,
                "exclude_flags": config.exclude_flags, "exact_total": False,
                "required_inputs": "At least two --source NAME PROPORTION BAM arguments; proportions must sum to 1",
                "output_dir": str(config.output_dir), "samtools_required_for_input_check": ">=1.15",
                "inputs_checked": False,
            }
        else:
            sources = [BamSource(name, float(proportion), Path(bam)) for name, proportion, bam in args.source]
            # Validate cheap arguments before checking for an external dependency or scanning large files.
            from ctdna_bert.mixture import validate_proportions
            if len(sources) < 2 or len({source.name for source in sources}) != len(sources):
                raise ValueError("Provide at least two sources with unique names")
            validate_proportions({source.name: source.proportion for source in sources})
            if args.emit_manifest and os.path.lexists(args.emit_manifest.expanduser().resolve()):
                raise FileExistsError(f"Refusing to overwrite existing manifest: {args.emit_manifest}")
            samtools = Samtools(args.samtools)
            plan = build_mix_plan(sources, config, samtools)
            if not args.dry_run:
                original_handler = signal.getsignal(signal.SIGTERM)
                def terminated(signum, frame):
                    raise SystemExit(128 + signum)
                signal.signal(signal.SIGTERM, terminated)
                try:
                    manifests = execute_mix_plan(plan, config, samtools)
                finally:
                    signal.signal(signal.SIGTERM, original_handler)
                print(json.dumps({"status": "complete", "manifests": list(map(str, manifests))}, indent=2))
                return
        if args.emit_manifest:
            _write_plan(args.emit_manifest, plan)
        print(json.dumps(plan, indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
