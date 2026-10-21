"""Source command-line interface for the ctDNA-BERT workflows."""

from __future__ import annotations

import argparse
import importlib
import sys

from ctdna_bert import __version__
from ctdna_bert.terminal import OVERVIEW, TAGLINE, logo_text

# Imports are deferred so help and planning work without workflow dependencies.
COMMANDS = {
    "build-dataset": ("ctdna_bert.readprep.cli", "main", None, "Encode BAM, MHAPX or read tables as Arrow/HF datasets"),
    "mix-bams": ("ctdna_bert.bam.cli", "main", None, "Subsample BAM sources and record realized mixture counts"),
    "separate-species": ("ctdna_bert.bam.separation_cli", "main", None, "Compare human/mouse alignments and write separated BAMs"),
    "filter-blacklist": ("ctdna_bert.genomics.cli", "main", None, "Remove BED-overlapping alignments and write a filtered BAM"),
    "register-checkpoint": ("ctdna_bert.inference.registration", "main", None, "Validate and copy a selected checkpoint with its tokenizer"),
    "pretrain": ("ctdna_bert.training.cli", "main", "mlm", "Train masked-language BERT on encoded read datasets"),
    "finetune-tissue": ("ctdna_bert.training.cli", "main", "tissue", "Fine-tune a binary tissue classifier from a local checkpoint"),
    "finetune-xenograft": ("ctdna_bert.training.cli", "main", "xenograft", "Fine-tune a binary xenograft classifier from a local checkpoint"),
    "score": ("ctdna_bert.inference.cli", "main", None, "Write read probabilities for an exact saved class name"),
    "aggregate": ("ctdna_bert.analysis.cli", "main_for_analysis", "05_aggregate_samples", "Write sample means, positive fractions and ranked summaries"),
    "stage-i": ("ctdna_bert.analysis.cli", "main_for_analysis", "06_run_stage_i", "Fit patient-grouped classifiers and export OOF predictions"),
    "benchmark": ("ctdna_bert.analysis.cli", "main_for_analysis", "07_benchmark_mixtures", "Compare estimates with realized fractions using R2/MSE/MAE"),
    "attention": ("ctdna_bert.analysis.cli", "main_for_analysis", "08_interpret_attention", "Export token/read/layer attention summaries from a checkpoint"),
    "resources": ("ctdna_bert.resources", "main", None, "Show or export the bundled tokenizer and configuration"),
    "demo": ("ctdna_bert.demo", "main", None, "Run the offline synthetic workflow"),
}


class _TerminalParser(argparse.ArgumentParser):
    def __init__(self, *args, show_logo: bool, ascii_only: bool, **kwargs):
        super().__init__(*args, **kwargs)
        self.show_logo = show_logo
        self.ascii_only = ascii_only

    def print_help(self, file=None):
        stream = file if file is not None else sys.stdout
        if self.show_logo:
            self._print_message(logo_text(ascii_only=self.ascii_only, stream=stream) + "\n\n", stream)
        super().print_help(stream)


def main(argv: list[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = _TerminalParser(
        prog="python ctdna-bert", show_logo="--no-logo" not in arguments, ascii_only="--ascii" in arguments,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=f"ctDNA-BERT {__version__}\n{TAGLINE}\n\n{OVERVIEW}",
        epilog="Examples:\n  python ctdna-bert demo --output-dir outputs/synthetic_smoke\n"
               "  python ctdna-bert build-dataset --help\n  python ctdna-bert score --help\n\n"
               "Run python ctdna-bert COMMAND --help for workflow arguments.",
    )
    parser.add_argument("--version", action="version", version=f"ctdna-bert {__version__}")
    branding = parser.add_mutually_exclusive_group()
    branding.add_argument("--logo", action="store_true", help="Show only the terminal logo and version, then exit.")
    branding.add_argument("--no-logo", action="store_true", help="Hide the logo in the top-level help page.")
    parser.add_argument("--ascii", action="store_true", help="Render the logo with ASCII characters.")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND", title="Workflows",
                                      parser_class=argparse.ArgumentParser)
    for command, (_, _, _, description) in COMMANDS.items():
        subparsers.add_parser(command, help=description, add_help=False)
    args, remaining = parser.parse_known_args(arguments)
    if args.logo:
        if args.command is not None or remaining:
            parser.error("--logo is a standalone display option; run workflows separately")
        print(logo_text(ascii_only=args.ascii))
        print(f"\nctDNA-BERT {__version__}\n{TAGLINE}")
        return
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
        parser.exit(2, f"Missing dependency {exc.name!r}. Use a Python environment with the workflow "
                       "dependencies listed in requirements.txt; see docs/ENVIRONMENT.md.\n")
