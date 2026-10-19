"""Allow source-checkout entrypoints to run before an editable installation."""

import sys
from pathlib import Path


def add_source_root() -> None:
    if sys.version_info < (3, 9):
        raise SystemExit("ctDNA-BERT requires Python >=3.9; select a supported environment or set PYTHON in the shell wrapper")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
