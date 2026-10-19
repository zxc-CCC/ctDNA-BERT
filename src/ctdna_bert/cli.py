"""Installed command-line interface for the ctDNA-BERT workflows."""

from __future__ import annotations

import argparse
import importlib

from ctdna_bert import __version__

# Imports are deferred so help and planning also work in the core installation.
COMMANDS = {
    "build-dataset": ("ctdna_bert.readprep.cli", "main", None, "Build read datasets from BAM or prepared tables"),
    "build-mhapx": ("ctdna_bert.readprep.mhapx_cli", "main", None, "Build reference-based datasets from MHAPX haplotypes"),
    "mix-bams": ("ctdna_bert.bam.cli", "main", None, "Construct controlled BAM mixtures"),
    "separate-species": ("ctdna_bert.bam.separation_cli", "main", None, "Separate human/mouse BAM alignments of the same reads"),
    "filter-blacklist": ("ctdna_bert.genomics.cli", "main", None, "Filter BAM alignments using a BED blacklist"),
    "register-checkpoint": ("ctdna_bert.inference.registration", "main", None, "Register a selected model directory or file"),
    "pretrain": ("ctdna_bert.training.cli", "main", "mlm", "Run masked language-model pretraining"),
    "finetune-tissue": ("ctdna_bert.training.cli", "main", "tissue", "Fine-tune the tissue read classifier"),
    "finetune-xenograft": ("ctdna_bert.training.cli", "main", "xenograft", "Fine-tune the xenograft read classifier"),
    "score": ("ctdna_bert.inference.cli", "main", None, "Score reads with a frozen local checkpoint"),
    "aggregate": ("ctdna_bert.analysis.cli", "main_for_analysis", "05_aggregate_samples", "Summarize sample read scores"),
    "stage-i": ("ctdna_bert.analysis.cli", "main_for_analysis", "06_run_stage_i", "Run patient-grouped sample classification"),
    "benchmark": ("ctdna_bert.analysis.cli", "main_for_analysis", "07_benchmark_mixtures", "Evaluate mixture estimates"),
    "attention": ("ctdna_bert.analysis.cli", "main_for_analysis", "08_interpret_attention", "Export checkpoint attentions"),
    "resources": ("ctdna_bert.resources", "main", None, "Show or export the bundled tokenizer and configuration"),
    "demo": ("ctdna_bert.demo", "main", None, "Run the offline synthetic workflow"),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ctdna-bert", description="ctDNA-BERT read preparation, training and analysis.")
    parser.add_argument("--version", action="version", version=f"ctdna-bert {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    for command, (_, _, _, description) in COMMANDS.items():
        subparsers.add_parser(command, help=description, add_help=False)
    args, remaining = parser.parse_known_args(argv)
    if args.command is None:
        if remaining:
            parser.error("unrecognized arguments: " + " ".join(remaining))
        parser.print_help()
        return
    module_name, function_name, stage, _ = COMMANDS[args.command]
    try:
        function = getattr(importlib.import_module(module_name), function_name)
        if stage is None:
            function(remaining)
        else:
            function(stage, remaining)
    except ModuleNotFoundError as exc:
        parser.exit(2, f"Missing dependency {exc.name!r}. Install the all extra for this workflow: "
                       "python -m pip install 'ctdna-bert[all]' (use a local wheel path before release).\n")
