"""Standard BERT read scoring with explicitly named class probabilities."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from ctdna_bert.training.data import ReadDataset, load_sample_manifest, tensorize_batch, validate_inference_samples
from ctdna_bert.training.provenance import (
    checkpoint_fingerprint,
    fingerprint_path,
    load_local_tokenizer,
    tokenizer_fingerprint,
    utc_now,
    validate_model_tokenizer,
)


def class_index(config, name: str) -> int:
    mapping = config.label2id
    saved_inverse = config.id2label
    if not isinstance(mapping, dict) or not isinstance(saved_inverse, dict):
        raise TypeError("Checkpoint must save named label2id and id2label objects")
    inverse = {int(key): value for key, value in saved_inverse.items()}
    if (config.num_labels != 2 or len(mapping) != 2
            or any(not isinstance(label, str) or not label.strip() for label in mapping)
            or any(isinstance(value, bool) or not isinstance(value, int) for value in mapping.values())
            or set(mapping.values()) != {0, 1} or set(inverse) != {0, 1}
            or any(inverse[index] != label for label, index in mapping.items())):
        raise ValueError("Checkpoint must save a consistent named two-class label2id/id2label mapping")
    if name not in mapping:
        raise ValueError(f"Score class {name!r} is not present in the saved label mapping: {sorted(mapping)}")
    return mapping[name]


def _resolve_score_class(score_class: str | None, tumor_label: str | None) -> str:
    """Resolve accepted option names to an exact saved output class."""
    if score_class is not None and tumor_label is not None and score_class != tumor_label:
        raise ValueError("score_class and the compatibility tumor_label argument must agree")
    name = score_class if score_class is not None else tumor_label
    if not isinstance(name, str) or not name.strip():
        raise ValueError("An explicit score_class matching the checkpoint's saved label mapping is required")
    return name


def load_classifier(checkpoint: str | Path, device: str = "cpu", *, output_attentions: bool = False):
    from transformers import BertForSequenceClassification

    from ctdna_bert.inference.checkpoints import validate_weight_runtime

    location = Path(checkpoint).expanduser().resolve()
    checkpoint_fingerprint(location)
    validate_weight_runtime(location)
    raw_config = json.loads((location / "config.json").read_text(encoding="utf-8"))
    if raw_config.get("model_type") != "bert":
        raise ValueError("Frozen inference requires a standard BERT classification checkpoint")
    model, loading = BertForSequenceClassification.from_pretrained(
        str(location), local_files_only=True, output_loading_info=True,
        attn_implementation="eager", output_attentions=output_attentions,
    )
    missing = [key for key in loading.get("missing_keys", []) if not key.endswith(("position_ids", "token_type_ids"))]
    if missing or loading.get("mismatched_keys"):
        raise ValueError(f"Frozen inference cannot initialize missing classifier/encoder weights: {missing}")
    class_index(model.config, next(iter(model.config.label2id)))
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def score_rows(model, rows: Iterable[Mapping[str, object]], score_class: str | None = None,
               batch_size: int = 64, *, tumor_label: str | None = None) -> Iterator[dict[str, object]]:
    import torch

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    selected_label = _resolve_score_class(score_class, tumor_label)
    index = class_index(model.config, selected_label)
    model.eval()
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Scoring requires a frozen model; use load_classifier or freeze every parameter")
    device = next(model.parameters()).device

    def one_batch(records):
        inputs = {key: value.to(device) for key, value in tensorize_batch(records, model.config).items()}
        with torch.no_grad():
            logits = model(**inputs).logits
            probabilities = logits.softmax(dim=-1)[:, index].detach().cpu().tolist()
        for row, probability in zip(records, probabilities):
            if not 0 <= probability <= 1:
                raise RuntimeError("Classifier returned a non-finite probability")
            yield {"sample_id": row["sample_id"], "read_id": row["read_id"], "probability": probability}

    batch = []
    for row in rows:
        batch.append(row)
        if len(batch) == batch_size:
            yield from one_batch(batch)
            batch = []
    if batch:
        yield from one_batch(batch)


def score_dataset(dataset: str | Path, checkpoint: str | Path, tokenizer: str | Path,
                  score_class: str | None = None, output_csv: str | Path | None = None, *, batch_size: int = 64,
                  device: str = "cpu", sample_manifest: str | Path | None = None,
                  tumor_label: str | None = None) -> dict[str, object]:
    selected_label = _resolve_score_class(score_class, tumor_label)
    if output_csv is None:
        raise ValueError("output_csv is required")
    destination = Path(output_csv).expanduser().resolve()
    manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")
    for path in (destination, manifest_path):
        if os.path.lexists(path):
            raise FileExistsError(f"Refusing to overwrite an existing inference output: {path}")
    checkpoint_hash = checkpoint_fingerprint(checkpoint)
    token_hash = tokenizer_fingerprint(tokenizer)
    tokenizer_object = load_local_tokenizer(tokenizer)
    model = load_classifier(checkpoint, device=device)
    validate_model_tokenizer(model, tokenizer_object, token_hash, require_fingerprint=True)
    selected_class = class_index(model.config, selected_label)
    reads = ReadDataset(dataset)
    published = []
    try:
        if sample_manifest is not None:
            validate_inference_samples(reads, load_sample_manifest(sample_manifest))
        manifest = {
            "schema_version": 2, "status": "running", "started_at": utc_now(),
            "checkpoint": checkpoint_hash, "tokenizer": token_hash, "dataset": fingerprint_path(dataset),
            "score_class": selected_label, "probability_class_index": selected_class,
            "label2id": model.config.label2id, "frozen": True, "training_performed": False,
            "output_csv": str(destination), "device": str(next(model.parameters()).device), "batch_size": batch_size,
        }
        if sample_manifest is not None:
            manifest["sample_manifest"] = fingerprint_path(sample_manifest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".ctdna-inference-", dir=destination.parent) as temporary:
            stage = Path(temporary)
            staged_csv = stage / "scores.csv"
            with staged_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=("sample_id", "read_id", "probability"))
                writer.writeheader()
                count = 0
                for row in score_rows(model, (reads[index] for index in range(len(reads))), selected_label, batch_size):
                    writer.writerow(row)
                    count += 1
            if checkpoint_fingerprint(checkpoint)["sha256"] != checkpoint_hash["sha256"]:
                raise ValueError("Checkpoint files changed during inference; no predictions were published")
            manifest.update(status="complete", finished_at=utc_now(), read_count=count)
            staged_manifest = stage / "manifest.json"
            staged_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                       encoding="utf-8")
            for staged, final in ((staged_csv, destination), (staged_manifest, manifest_path)):
                os.link(staged, final)
                published.append(final)
        return manifest
    except BaseException:
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise
    finally:
        reads.close()
