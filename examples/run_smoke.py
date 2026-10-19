#!/usr/bin/env python3
"""Source-checkout shortcut for the installed ctDNA-BERT offline demo."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctdna_bert.demo import main  # noqa: E402

if __name__ == "__main__":
    main()
