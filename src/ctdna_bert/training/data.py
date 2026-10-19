"""Arrow/Hugging Face read inputs and patient/library partition checks."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Iterator, Mapping
from numbers import Integral
from pathlib import Path

MODEL_FIELDS = ("input_ids", "attention_mask", "token_type_ids")
MANIFEST_FIELDS = ("sample_id", "patient_id", "source_library_id", "split")


class ReadDataset:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        self._mapping = None
        self._table = None
        self._dataset = None
        if self.path.is_dir():
            from datasets import Dataset, load_from_disk

            dataset = load_from_disk(str(self.path), keep_in_memory=False)
            if not isinstance(dataset, Dataset):
                raise ValueError("Pass a single saved Dataset or a split subdirectory, not a DatasetDict")
            self._dataset = dataset
            self.columns = set(dataset.column_names)
        elif self.path.is_file():
            import pyarrow as pa

            self._mapping = pa.memory_map(str(self.path), "r")
            try:
                self._table = pa.ipc.open_file(self._mapping).read_all()
            except pa.ArrowInvalid:
                self._mapping.seek(0)
                self._table = pa.ipc.open_stream(self._mapping).read_all()
            self.columns = set(self._table.column_names)
        else:
            raise ValueError(f"Read dataset does not exist: {self.path}")
        missing = set(MODEL_FIELDS) | {"sample_id", "read_id"}
        missing -= self.columns
        if missing:
            self.close()
            raise ValueError(f"Read dataset {self.path} is missing columns: {sorted(missing)}")
        if len(self) == 0:
            self.close()
            raise ValueError(f"Read dataset is empty: {self.path}")

    def __len__(self):
        return len(self._dataset) if self._dataset is not None else self._table.num_rows

    def __getitem__(self, index):
        if self._dataset is not None:
            return dict(self._dataset[int(index)])
        return self._table.slice(int(index), 1).to_pylist()[0]

    def sample_ids(self) -> set[str]:
        if self._dataset is not None:
            values = (value for batch in self._dataset.select_columns(["sample_id"]).iter(batch_size=4096)
                      for value in batch["sample_id"])
        else:
            values = (value.as_py() for chunk in self._table["sample_id"].chunks for value in chunk)
        return {_identifier(value, "sample_id") for value in values}

    def close(self):
        if self._mapping is not None:
            self._table = None
            self._mapping.close()
            self._mapping = None


def iter_dataset_rows(path: str | Path) -> Iterator[dict[str, object]]:
    dataset = ReadDataset(path)
    try:
        for index in range(len(dataset)):
            yield dataset[index]
    finally:
        dataset.close()


def _identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Every read/manifest row requires a nonempty {field}")
    return value.strip()


def load_sample_manifest(path: str | Path) -> list[dict[str, str]]:
    location = Path(path).expanduser().resolve()
    if location.suffix.lower() in (".csv", ".tsv"):
        with location.open(encoding="utf-8-sig", newline="") as handle:
            payload = list(csv.DictReader(handle, delimiter="\t" if location.suffix.lower() == ".tsv" else ","))
    else:
        payload = json.loads(location.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("samples")
    if not isinstance(payload, list) or not payload:
        raise ValueError("Sample manifest must contain a nonempty list of sample records")
    rows = []
    for record in payload:
        if not isinstance(record, dict):
            raise TypeError("Sample manifest rows must be objects")
        row = {name: _identifier(record.get(name), name) for name in MANIFEST_FIELDS}
        row["split"] = {"validation": "eval", "val": "eval", "training": "train"}.get(row["split"], row["split"])
        if row["split"] not in {"train", "eval", "test"}:
            raise ValueError("Manifest splits must be train, eval/validation, or test")
        rows.append(row)
    return rows


def validate_partitions(train: ReadDataset, evaluation: ReadDataset, records: list[dict[str, str]]) -> dict[str, object]:
    groups = {name: defaultdict(set) for name in ("sample_id", "patient_id", "source_library_id")}
    by_sample = defaultdict(list)
    for row in records:
        by_sample[row["sample_id"]].append(row)
        for field, assignments in groups.items():
            assignments[row[field]].add(row["split"])
    for field, assignments in groups.items():
        overlap = sorted(name for name, splits in assignments.items() if len(splits) > 1)
        if overlap:
            raise ValueError(f"Cross-split leakage in {field}: {overlap[:10]}")
    actual = {"train": train.sample_ids(), "eval": evaluation.sample_ids()}
    summary = {}
    for split, samples in actual.items():
        unknown = sorted(samples - by_sample.keys())
        if unknown:
            raise ValueError(f"Dataset samples are absent from the sample manifest: {unknown[:10]}")
        if any(by_sample[sample][0]["split"] != split for sample in samples):
            raise ValueError(f"The {split} dataset contains sample IDs assigned to another split")
        summary[split] = {
            "sample_ids": sorted(samples),
            "patient_ids": sorted({row["patient_id"] for sample in samples for row in by_sample[sample]}),
            "source_library_ids": sorted({row["source_library_id"] for sample in samples for row in by_sample[sample]}),
            "read_count": len(train) if split == "train" else len(evaluation),
        }
    if actual["train"] & actual["eval"]:
        raise ValueError("Train and evaluation datasets share sample IDs")
    return {"split_unit": "sample with patient and source-library separation", "groups": summary}


def validate_inference_samples(dataset: ReadDataset, records: list[dict[str, str]]) -> None:
    known = {row["sample_id"] for row in records}
    missing = dataset.sample_ids() - known
    if missing:
        raise ValueError(f"Inference samples are absent from the sample manifest: {sorted(missing)[:10]}")


def tensorize_batch(rows: list[Mapping[str, object]], config, *, require_labels: bool = False):
    import torch

    sequences = {name: [] for name in MODEL_FIELDS}
    labels = []
    for row in rows:
        _identifier(row.get("sample_id"), "sample_id")
        _identifier(row.get("read_id"), "read_id")
        expected_tokenizer = getattr(config, "ctdna_bert_tokenizer_sha256", None)
        if expected_tokenizer and row.get("tokenizer_sha256") != expected_tokenizer:
            raise ValueError("Every read must carry tokenizer_sha256 matching the checkpoint tokenizer; rebuild unverified inputs")
        for name in MODEL_FIELDS:
            values = row.get(name)
            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError(f"Every read requires a nonempty {name} list")
            if any(isinstance(value, bool) or not isinstance(value, Integral) for value in values):
                raise ValueError(f"{name} must contain integer IDs")
            sequences[name].append(list(map(int, values)))
        ids, attention, segments = (sequences[name][-1] for name in MODEL_FIELDS)
        if len({len(ids), len(attention), len(segments)}) != 1:
            raise ValueError("input_ids, attention_mask and token_type_ids must have equal lengths")
        if len(ids) > config.max_position_embeddings:
            raise ValueError("Read length exceeds checkpoint max_position_embeddings")
        if any(value < 0 or value >= config.vocab_size for value in ids):
            raise ValueError("input_ids contain an ID outside the checkpoint vocabulary")
        if any(value not in (0, 1) for value in attention) or not any(attention):
            raise ValueError("attention_mask must contain 0/1 and at least one visible token")
        if any(value < 0 or value >= config.type_vocab_size for value in segments):
            raise ValueError("token_type_ids are outside the checkpoint segment vocabulary")
        if require_labels:
            label = row.get("labels")
            if isinstance(label, bool) or not isinstance(label, Integral) or int(label) not in (0, 1):
                raise ValueError("Supervised datasets require integer labels 0 or 1 on every read")
            labels.append(int(label))
    length = max(map(len, sequences["input_ids"]))
    batch = {}
    for name, values in sequences.items():
        padding = config.pad_token_id if name == "input_ids" else 0
        batch[name] = torch.tensor([value + [padding] * (length - len(value)) for value in values], dtype=torch.long)
    if require_labels:
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
    return batch
