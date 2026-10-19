#!/usr/bin/env python3
from _bootstrap import add_source_root

if __name__ == "__main__":
    add_source_root()
    from ctdna_bert.analysis.cli import main_for_analysis

    main_for_analysis("08_interpret_attention")
