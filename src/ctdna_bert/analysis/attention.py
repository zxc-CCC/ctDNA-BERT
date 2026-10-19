from __future__ import annotations

import csv
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from itertools import islice
from pathlib import Path

from .common import positive_integer, require_identifier, staged_output_directory, write_json

CONTROL_TOKENS = frozenset({"[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"})
CATEGORIES = ("methylation_methylation", "mixed", "sequence_only")
TOKEN_COLUMNS = [
    "sample_id",
    "read_id",
    "layer",
    "token_index",
    "token",
    "methylation_bearing",
    "eligible_token_count",
    "query_mean_attention",
    "key_mean_attention",
]
READ_COLUMNS = [
    "sample_id",
    "read_id",
    "layer",
    "category",
    "pair_count",
    "head_count",
    "mean_attention",
]
LAYER_COLUMNS = ["layer", "category", "read_count", "median_read_mean_attention"]


def summarize_attention_batch(
    attentions: Sequence,
    tokens: Sequence[Sequence[str]],
    attention_mask,
    records: Sequence[Mapping[str, object]],
) -> dict[str, list[dict[str, object]]]:
    """Average heads and ordered eligible pairs within read; retain one value per read/category/layer."""

    import numpy as np

    if not attentions:
        raise ValueError("Checkpoint did not return encoder attention tensors")
    mask = np.asarray(attention_mask)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("attention_mask must be a batch by token matrix containing only zero and one")
    batch_size, token_count = mask.shape
    if not batch_size or len(tokens) != batch_size or len(records) != batch_size:
        raise ValueError("Attention metadata batch sizes do not match")
    eligible_masks, methylation_masks = [], []
    for index, token_row in enumerate(tokens):
        if len(token_row) != token_count or any(not isinstance(token, str) for token in token_row):
            raise ValueError("Each token row must match the attention tensor width and contain token strings")
        require_identifier(records[index].get("sample_id"), "sample_id")
        require_identifier(records[index].get("read_id"), "read_id")
        eligible = mask[index].astype(bool) & np.asarray([token not in CONTROL_TOKENS for token in token_row])
        methylated = eligible & np.asarray(["M" in token for token in token_row])
        eligible_masks.append(eligible)
        methylation_masks.append(methylated)
    token_rows, read_rows = [], []
    for layer_index, layer_attention in enumerate(attentions, start=1):
        if hasattr(layer_attention, "detach"):
            layer_attention = layer_attention.detach().float().cpu().numpy()
        values = np.asarray(layer_attention)
        if values.ndim != 4 or values.shape[0] != batch_size or values.shape[2:] != (token_count, token_count):
            raise ValueError("Each layer attention tensor must have shape (batch, heads, tokens, tokens)")
        if not values.shape[1] or not np.isfinite(values).all() or (values < 0).any() or (values > 1 + 1e-6).any():
            raise ValueError("Attention weights must be finite and within [0, 1], with at least one head")
        head_means = values.mean(axis=1, dtype=np.float64)
        for index, record in enumerate(records):
            identity = {"sample_id": record["sample_id"], "read_id": record["read_id"], "layer": layer_index}
            eligible, methylated = eligible_masks[index], methylation_masks[index]
            sequence_only = eligible & ~methylated
            pair_masks = (
                methylated[:, None] & methylated[None, :],
                (methylated[:, None] & sequence_only[None, :]) | (sequence_only[:, None] & methylated[None, :]),
                sequence_only[:, None] & sequence_only[None, :],
            )
            for category, pairs in zip(CATEGORIES, pair_masks):
                pair_count = int(pairs.sum())
                read_rows.append(
                    {
                        **identity,
                        "category": category,
                        "pair_count": pair_count,
                        "head_count": values.shape[1],
                        "mean_attention": float(head_means[index][pairs].mean()) if pair_count else None,
                    }
                )
            valid_positions = np.flatnonzero(eligible)
            for position in valid_positions:
                token_rows.append(
                    {
                        **identity,
                        "token_index": int(position),
                        "token": tokens[index][position],
                        "methylation_bearing": bool(methylated[position]),
                        "eligible_token_count": len(valid_positions),
                        "query_mean_attention": float(head_means[index, position, eligible].mean()),
                        "key_mean_attention": float(head_means[index, eligible, position].mean()),
                    }
                )
    return {"token_rows": token_rows, "read_rows": read_rows}


def _write_attention_batches(batches: Iterable[dict[str, list[dict[str, object]]]], staged: Path) -> dict[str, object]:
    """Use disk-backed read means so exact medians do not retain all token matrices in RAM."""

    database = staged / "working.sqlite3"
    connection = sqlite3.connect(database)
    total_rows = 0
    token_rows = 0
    try:
        connection.execute("CREATE TABLE means (layer INTEGER, category TEXT, value REAL)")
        with (
            (staged / "token_attention.csv").open("x", encoding="utf-8", newline="") as token_handle,
            (staged / "read_attention.csv").open("x", encoding="utf-8", newline="") as read_handle,
        ):
            token_writer = csv.DictWriter(token_handle, fieldnames=TOKEN_COLUMNS)
            read_writer = csv.DictWriter(read_handle, fieldnames=READ_COLUMNS)
            token_writer.writeheader()
            read_writer.writeheader()
            for batch in batches:
                token_writer.writerows(batch["token_rows"])
                read_writer.writerows(batch["read_rows"])
                token_rows += len(batch["token_rows"])
                total_rows += len(batch["read_rows"])
                connection.executemany(
                    "INSERT INTO means VALUES (?, ?, ?)",
                    ((row["layer"], row["category"], row["mean_attention"]) for row in batch["read_rows"]),
                )
        if not total_rows:
            raise ValueError("No reads were supplied for attention analysis")
        connection.execute("CREATE INDEX attention_rank ON means (layer, category, value)")
        connection.commit()
        with (staged / "layer_summary.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=LAYER_COLUMNS)
            writer.writeheader()
            for layer, category, count in connection.execute(
                "SELECT layer, category, COUNT(value) FROM means GROUP BY layer, category ORDER BY layer, category"
            ):
                median = None
                if count:
                    central_values = connection.execute(
                        "SELECT value FROM means WHERE layer = ? AND category = ? AND value IS NOT NULL "
                        "ORDER BY value LIMIT ? OFFSET ?",
                        (layer, category, 2 if count % 2 == 0 else 1, (count - 1) // 2),
                    ).fetchall()
                    median = sum(row[0] for row in central_values) / len(central_values)
                writer.writerow(
                    {
                        "layer": layer,
                        "category": category,
                        "read_count": count,
                        "median_read_mean_attention": median,
                    }
                )
    finally:
        connection.close()
    database.unlink()
    return {"token_attention_rows": token_rows, "read_category_rows": total_rows}


def run_attention_analysis(
    checkpoint: str | Path,
    dataset: str | Path,
    output_dir: str | Path,
    *,
    batch_size: int = 8,
    device: str = "cpu",
    tokenizer_path: str | Path | None = None,
) -> dict[str, object]:
    """Export attentions from a local frozen Transformers classification checkpoint."""

    import torch

    from ctdna_bert.inference.scoring import load_classifier
    from ctdna_bert.training.data import iter_dataset_rows, tensorize_batch
    from ctdna_bert.training.provenance import (
        checkpoint_fingerprint,
        fingerprint_path,
        load_local_tokenizer,
        tokenizer_fingerprint,
        validate_model_tokenizer,
    )

    positive_integer(batch_size, "batch_size")
    checkpoint, dataset, output_dir = Path(checkpoint), Path(dataset), Path(output_dir)
    tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else checkpoint
    with staged_output_directory(output_dir) as staged:
        checkpoint_identity = checkpoint_fingerprint(checkpoint)
        dataset_identity = fingerprint_path(dataset)
        model = load_classifier(checkpoint, device=device, output_attentions=True)
        tokenizer = load_local_tokenizer(tokenizer_path)
        tokenizer_identity = tokenizer_fingerprint(tokenizer_path)
        validate_model_tokenizer(model, tokenizer, tokenizer_identity, require_fingerprint=True)
        keys_database = staged / "read_keys.sqlite3"
        keys = sqlite3.connect(keys_database)
        keys.execute("CREATE TABLE reads (sample TEXT, read TEXT, PRIMARY KEY (sample, read))")
        row_count = 0

        def batches():
            nonlocal row_count
            iterator = iter(iter_dataset_rows(dataset))
            try:
                while rows := list(islice(iterator, batch_size)):
                    for row in rows:
                        sample = require_identifier(row.get("sample_id"), "sample_id")
                        read = require_identifier(row.get("read_id"), "read_id")
                        try:
                            keys.execute("INSERT INTO reads VALUES (?, ?)", (sample, read))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(
                                f"Duplicate (sample_id, read_id) in attention dataset: {(sample, read)!r}"
                            ) from exc
                    inputs = tensorize_batch(rows, model.config)
                    token_strings = [tokenizer.convert_ids_to_tokens(ids) for ids in inputs["input_ids"].tolist()]
                    inputs = {name: value.to(device) for name, value in inputs.items()}
                    with torch.inference_mode():
                        outputs = model(**inputs, output_attentions=True, return_dict=True)
                    row_count += len(rows)
                    yield summarize_attention_batch(
                        outputs.attentions,
                        token_strings,
                        inputs["attention_mask"].cpu().numpy(),
                        rows,
                    )
            finally:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()

        try:
            counts = _write_attention_batches(batches(), staged)
        finally:
            keys.close()
        keys_database.unlink()
        if checkpoint_fingerprint(checkpoint)["sha256"] != checkpoint_identity["sha256"]:
            raise ValueError("Checkpoint changed during attention analysis; no results were published")
        if tokenizer_fingerprint(tokenizer_path)["sha256"] != tokenizer_identity["sha256"]:
            raise ValueError("Tokenizer changed during attention analysis; no results were published")
        manifest = {
            "workflow": "08_interpret_attention",
            "status": "complete",
            "plan_only": False,
            "checkpoint": str(checkpoint.resolve()),
            "dataset": str(dataset.resolve()),
            "tokenizer": str(tokenizer_path.resolve()),
            "checkpoint_fingerprint": checkpoint_identity,
            "dataset_fingerprint": dataset_identity,
            "tokenizer_fingerprint": tokenizer_identity,
            "tokenizer_fingerprint_verified_against_checkpoint": bool(
                getattr(model.config, "ctdna_bert_tokenizer_sha256", None)
            ),
            "read_count": row_count,
            "batch_size": batch_size,
            "device": device,
            **counts,
            "methylation_bearing_rule": "token contains M and is not a control token",
            "excluded_control_tokens": sorted(CONTROL_TOKENS),
            "padding_excluded": True,
            "pair_rule": "ordered eligible token pairs including diagonal; methylation/methylation, mixed, sequence-only",
            "aggregation": "mean across heads and eligible pairs within read, then median across eligible reads",
            "attention_renormalized_after_exclusion": False,
            "missing_category_rule": "reads with no eligible pairs in a category are excluded from that category median",
            "token_query_mean": "head-averaged attention from token to all eligible key tokens, divided by eligible key count",
            "token_key_mean": "head-averaged attention to token from all eligible query tokens, divided by eligible query count",
            "interpretation": "descriptive attention weights; not causal attribution, occupancy, motif or DMR evidence",
        }
        write_json(staged / "manifest.json", manifest)
    return manifest
