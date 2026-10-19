"""Content fingerprints and manifests for local model runs."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint_path(path: str | Path) -> dict[str, object]:
    location = Path(path).expanduser().resolve()
    if location.is_file():
        files = {location.name: sha256_file(location)}
    elif location.is_dir():
        files = {
            str(item.relative_to(location)): sha256_file(item)
            for item in sorted(location.rglob("*")) if item.is_file()
        }
        if not files:
            raise ValueError(f"Cannot fingerprint an empty directory: {location}")
    else:
        raise ValueError(f"Input does not exist: {location}")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
    return {"path": str(location), "sha256": digest, "files": files}


def checkpoint_fingerprint(path: str | Path) -> dict[str, object]:
    """Hash configuration and weights, excluding the manifest that stores the hash."""
    directory = Path(path).expanduser().resolve()
    if not directory.is_dir() or not (directory / "config.json").is_file():
        raise ValueError(f"Expected a local save_pretrained checkpoint directory: {directory}")
    candidates = {directory / "config.json"}
    for pattern in ("*.safetensors", "pytorch_model*.bin", "*.index.json"):
        candidates.update(directory.glob(pattern))
    if len(candidates) == 1:
        raise ValueError(f"No local model weights found in {directory}")
    files = {item.name: sha256_file(item) for item in sorted(candidates) if item.is_file()}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
    return {"path": str(directory), "sha256": digest, "files": files}


def write_manifest(path: str | Path, payload: dict[str, object]) -> None:
    """Update a manifest owned by the current run through a same-directory rename."""
    destination = Path(path)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)


def load_local_tokenizer(path: str | Path):
    from transformers import AutoTokenizer

    directory = Path(path).expanduser().resolve()
    if not (directory / "tokenizer.json").is_file() or not (directory / "tokenizer_config.json").is_file():
        raise ValueError(f"Tokenizer directory must contain tokenizer.json and tokenizer_config.json: {directory}")
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, use_fast=True)
    required = ("pad_token_id", "unk_token_id", "cls_token_id", "sep_token_id", "mask_token_id")
    if any(getattr(tokenizer, name, None) is None for name in required):
        raise ValueError("Tokenizer must define pad, unknown, CLS, SEP and mask token IDs")
    if len({getattr(tokenizer, name) for name in required}) != 5:
        raise ValueError("Tokenizer control token IDs must be distinct")
    return tokenizer


def tokenizer_fingerprint(path: str | Path) -> dict[str, object]:
    from ctdna_bert.methylation.subword import tokenizer_fingerprint as semantic_fingerprint

    directory = Path(path).expanduser().resolve()
    patterns = ("tokenizer*.json", "special_tokens_map.json", "added_tokens.json", "vocab.*", "merges.txt",
                "*.model", "*.vocab")
    selected = {item for pattern in patterns for item in directory.glob(pattern) if item.is_file()}
    if not selected:
        raise ValueError(f"No local tokenizer files found in {directory}")
    files = {item.name: sha256_file(item) for item in sorted(selected)}
    tokenizer = load_local_tokenizer(directory)
    control_ids = {name: getattr(tokenizer, f"{name}_token_id") for name in ("unk", "cls", "sep", "pad", "mask")}
    digest = semantic_fingerprint(tokenizer.backend_tokenizer.to_str(), control_ids)
    return {"path": str(directory), "sha256": digest, "files": files}


def validate_model_tokenizer(model, tokenizer, fingerprint: dict[str, object], *, require_fingerprint=False) -> None:
    if model.config.model_type != "bert":
        raise ValueError("Only a standard BERT checkpoint is supported by these entrypoints")
    if model.config.vocab_size != len(tokenizer):
        raise ValueError("Checkpoint vocabulary size does not match the supplied tokenizer")
    if model.config.pad_token_id != tokenizer.pad_token_id:
        raise ValueError("Checkpoint padding ID does not match the supplied tokenizer")
    expected = getattr(model.config, "ctdna_bert_tokenizer_sha256", None)
    if expected is not None and expected != fingerprint["sha256"]:
        raise ValueError("Tokenizer fingerprint does not match the checkpoint; use its original tokenizer")
    if require_fingerprint and expected is None:
        raise ValueError("Checkpoint has no tokenizer fingerprint; its token mapping cannot be verified")
