"""Plain-text branding for the installed command-line interface."""

from __future__ import annotations

import sys
from typing import TextIO

GLYPHS = {
    "C": (" ████", "█    ", "█    ", "█    ", " ████"),
    "T": ("█████", "  █  ", "  █  ", "  █  ", "  █  "),
    "D": ("████ ", "█   █", "█   █", "█   █", "████ "),
    "N": ("█   █", "██  █", "█ █ █", "█  ██", "█   █"),
    "A": (" ███ ", "█   █", "█████", "█   █", "█   █"),
    "-": ("     ", "     ", "█████", "     ", "     "),
    "B": ("████ ", "█   █", "████ ", "█   █", "████ "),
    "E": ("█████", "█    ", "████ ", "█    ", "█████"),
    "R": ("████ ", "█   █", "████ ", "█  █ ", "█   █"),
}
LOGO = "\n".join(" ".join(GLYPHS[letter][row] for letter in "CTDNA-BERT").rstrip() for row in range(5))
TAGLINE = "Read-level cfDNA modelling with methylation and fragment-end context."

OVERVIEW = """Prepare data: read Bismark BAM + FASTA, existing MHAPX files, or
              methylation tables into Arrow/HuggingFace datasets.
Train models: run masked-language pretraining and binary tissue or
              xenograft fine-tuning with explicit sample partitions.
Score reads:  select a local checkpoint and saved class, then export
              read probabilities and checkpoint/tokenizer fingerprints.
Analyze:      summarize sample scores, run patient-grouped classification,
              evaluate mixture estimates, and export attention summaries.

Bundled: 4,098-token BPE tokenizer, BERT configuration, synthetic demo.
Model weights: restricted access; supply a compatible local checkpoint."""


def logo_text(*, ascii_only: bool = False, stream: TextIO | None = None) -> str:
    """Use a seven-bit fallback when the output encoding cannot represent blocks."""
    encoding = getattr(stream if stream is not None else sys.stdout, "encoding", None) or "utf-8"
    if not ascii_only:
        try:
            LOGO.encode(encoding)
        except (UnicodeEncodeError, LookupError):
            ascii_only = True
    return LOGO.replace("█", "#") if ascii_only else LOGO
