#!/usr/bin/env python3
"""Fine-tune a binary xenograft read classifier from explicit local inputs."""

from _bootstrap import add_source_root

if __name__ == "__main__":
    add_source_root()
    from ctdna_bert.training.cli import main

    main("xenograft")
