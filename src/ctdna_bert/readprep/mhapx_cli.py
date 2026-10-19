"""Dedicated MHAPX entrypoint sharing the general read-preparation interface."""

from __future__ import annotations

import sys

from ctdna_bert.readprep.cli import main as build_dataset


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not any(value in arguments for value in ("--help", "-h", "--dry-run")) and not any(
        value == "--mhapx" or value.startswith("--mhapx=") for value in arguments
    ):
        raise SystemExit("build-mhapx requires --mhapx PATH; use --help for input options")
    build_dataset(arguments)
