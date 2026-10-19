#!/usr/bin/env python3
"""MHAPX workflow entrypoint; shares the validated read-dataset builder."""

from _bootstrap import add_source_root

if __name__ == "__main__":
    add_source_root()
    from ctdna_bert.readprep.mhapx_cli import main

    main()
