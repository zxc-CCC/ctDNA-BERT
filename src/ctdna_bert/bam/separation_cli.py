"""Separate human/mouse alignments of the same reads using local BAM inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctdna_bert.bam.separation import SeparationOptions, separate_species


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("human-bam", "mouse-bam", "output-dir", "human-reference", "mouse-reference"):
        parser.add_argument("--" + name, type=Path)
    for name in ("human-assembly", "mouse-assembly"):
        parser.add_argument("--" + name, help="Assembly identifier to record; no assembly is inferred.")
    parser.add_argument("--mm-threshold", type=int, default=4, help="Exclusive human alignment-score cutoff (default: 4).")
    parser.add_argument("--unmapped-penalty", type=int, default=8)
    parser.add_argument("--min-mapq", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--sort-memory", default="256M", help="Sorting memory per thread (default: 256M).")
    parser.add_argument("--recalculate-nm", action="store_true", help="Recalculate NM using both indexed reference FASTAs.")
    parser.add_argument("--bisulfite", action="store_true", help="Recalculate NM with XG-directed CT/GA conversions ignored; needs both FASTAs.")
    parser.add_argument("--write-decisions", action="store_true", help="Write streaming per-template decisions.tsv.gz.")
    parser.add_argument("--allow-disjoint-names", action="store_true", help="Explicitly allow BAMs without any shared query name.")
    parser.add_argument("--index-format", choices=("bai", "csi"), default="bai")
    parser.add_argument("--dry-run", action="store_true", help="Print parameters without reading inputs or separating reads.")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"workflow": "00_separate_species", "status": "not_executed", "inputs_checked": False,
                          "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}, indent=2))
        return
    if not all((args.human_bam, args.mouse_bam, args.output_dir)):
        parser.error("Supply --human-bam, --mouse-bam and --output-dir")
    try:
        options = SeparationOptions(**{name: getattr(args, name) for name in (
            "mm_threshold", "unmapped_penalty", "min_mapq", "threads", "sort_memory", "bisulfite",
            "recalculate_nm", "write_decisions", "index_format")}, require_shared_names=not args.allow_disjoint_names)
        manifest = separate_species(args.human_bam, args.mouse_bam, args.output_dir, options=options,
                                    human_reference=args.human_reference, mouse_reference=args.mouse_reference,
                                    human_assembly=args.human_assembly, mouse_assembly=args.mouse_assembly)
        print(json.dumps(manifest, indent=2, sort_keys=True))
    except Exception as exc:  # Includes pysam's SamtoolsError without importing pysam for --help.
        parser.exit(2, f"error: {exc}\n")
