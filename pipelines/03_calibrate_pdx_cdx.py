#!/usr/bin/env python3
"""Compatibility alias for 03_finetune_xenograft.py; runs xenograft fine-tuning."""

from _bootstrap import add_source_root

if __name__ == "__main__":
    add_source_root()
    from ctdna_bert.training.cli import main

    main("xenograft")
