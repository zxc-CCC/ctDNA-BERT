"""Locate or export the tokenizer and configuration included in the installation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from ctdna_bert.methylation.subword import default_tokenizer_path


def default_model_config_path() -> Path:
    checkout = Path(__file__).resolve().parents[2] / "configs" / "models" / "bert_base.json"
    installed = Path(sys.prefix) / "share" / "ctdna-bert" / "models" / "bert_base.json"
    for candidate in (checkout, installed):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("The bundled model configuration was not found")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Export a copy to a new directory; otherwise print installed paths.")
    args = parser.parse_args(argv)
    try:
        tokenizer = default_tokenizer_path()
        model_config = default_model_config_path()
        if args.output_dir is not None:
            output = args.output_dir.expanduser().absolute()
            if os.path.lexists(output):
                raise FileExistsError(f"Refusing to overwrite {output}")
            output.mkdir(parents=True)
            try:
                (output / "tokenizer").mkdir()
                for item in tokenizer.glob("*.json"):
                    shutil.copyfile(item, output / "tokenizer" / item.name)
                (output / "models").mkdir()
                shutil.copyfile(model_config, output / "models" / model_config.name)
            except BaseException:
                shutil.rmtree(output)
                raise
            tokenizer, model_config = output / "tokenizer", output / "models" / model_config.name
        print(json.dumps({"tokenizer": str(tokenizer), "model_config": str(model_config),
                          "model_config_role": "architecture_template", "checkpoint": None,
                          "model_weights_included": False}, indent=2))
    except OSError as exc:
        parser.exit(2, f"error: {exc}\n")
