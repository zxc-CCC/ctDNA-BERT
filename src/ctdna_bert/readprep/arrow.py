from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator, Mapping

from ctdna_bert.readprep.validation import validate_integer, validate_split


@dataclass(frozen=True)
class ArrowWriteResult:
    arrow_path: Path
    manifest_path: Path
    row_count: int
    format: str


@dataclass
class _ManifestCounts:
    """Keep summary metadata rather than retaining individual read rows."""

    row_count: int = 0
    columns: list[str] | None = None
    groups: Counter[str] = field(default_factory=Counter)
    samples: set[str] = field(default_factory=set)
    chromosomes: set[str] = field(default_factory=set)

    def add(self, row: Mapping[str, object]) -> None:
        if self.columns is None:
            self.columns = list(row.keys())
        self.row_count += 1
        group = row.get("group", "")
        if group not in (None, ""):
            self.groups[str(group)] += 1
        sample = row.get("sample_id")
        if sample not in (None, ""):
            self.samples.add(str(sample))
        chrom = row.get("seqnames")
        if chrom not in (None, ""):
            self.chromosomes.add(str(chrom))

    def manifest(self, *, split: str, source: str, format_name: str) -> dict[str, object]:
        return {
            "format": format_name,
            "split": split,
            "source": source,
            "row_count": self.row_count,
            "sample_count": len(self.samples),
            "columns": self.columns or [],
            "chromosomes": sorted(self.chromosomes),
            "label_distribution": dict(sorted(self.groups.items())),
        }


def build_dataset_manifest(
    rows: Iterable[Mapping[str, object]],
    *,
    split: str,
    source: str,
    format_name: str = "arrow",
) -> dict[str, object]:
    """Summarize a single pass, retaining only distinct metadata and counts."""

    counts = _ManifestCounts()
    for row in rows:
        counts.add(row)
    return counts.manifest(split=split, source=source, format_name=format_name)


def ensure_output_absent(path: str | Path) -> None:
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists: {path}. Choose a new output directory or split.")


def write_json_manifest(path: str | Path, manifest: Mapping[str, object]) -> None:
    """Publish a complete JSON file without replacing any existing path."""

    path = Path(path)
    ensure_output_absent(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as temp_dir:
        staged_path = Path(temp_dir) / "manifest.json"
        _write_json(staged_path, manifest)
        _publish_file(staged_path, path)


class ArrowDatasetWriter:
    """Write Arrow IPC in bounded batches, with a fixed schema from the first batch."""

    def __init__(self, output_dir: str | Path, *, split: str = "train", batch_size: int = 1024):
        validate_split(split)
        validate_integer(batch_size, name="batch_size", minimum=1)
        self.output_dir = Path(output_dir)
        self.split = split
        self.batch_size = batch_size

    def write(self, rows: Iterable[Mapping[str, object]], *, source: str,
              metadata: Mapping[str, object] | None = None) -> ArrowWriteResult:
        try:
            import pyarrow as pa
        except ModuleNotFoundError as exc:
            raise RuntimeError("pyarrow is required to write .arrow files; install project dependencies first") from exc

        arrow_path = self.output_dir / f"{self.split}.arrow"
        manifest_path = self.output_dir / f"{self.split}.manifest.json"
        counts = _ManifestCounts()
        with _staging_directory(self.output_dir, self.split, arrow_path, manifest_path) as staging:
            staged_arrow = staging / "dataset.arrow"
            iterator = iter(rows)
            try:
                batch = _next_batch(iterator, self.batch_size, counts)
                table = pa.Table.from_pylist(batch)
                schema = table.schema
                with pa.OSFile(str(staged_arrow), "wb") as sink:
                    with pa.ipc.new_file(sink, schema) as writer:
                        writer.write_table(table, max_chunksize=self.batch_size)
                        while batch:
                            batch = _next_batch(iterator, self.batch_size, counts)
                            if batch:
                                table = pa.Table.from_pylist(batch).select(schema.names).cast(schema, safe=True)
                                writer.write_table(table, max_chunksize=self.batch_size)
            finally:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()

            staged_manifest = staging / "manifest.json"
            manifest = counts.manifest(split=self.split, source=source, format_name="arrow")
            if metadata is not None:
                manifest["input_metadata"] = dict(metadata)
            _write_json(staged_manifest, manifest)
            _publish_pair(staged_arrow, arrow_path, staged_manifest, manifest_path)
        return ArrowWriteResult(arrow_path, manifest_path, counts.row_count, "arrow")


class HuggingFaceDatasetWriter:
    """Write Dataset.save_to_disk output by materializing the supplied rows."""

    def __init__(self, output_dir: str | Path, *, split: str = "train"):
        validate_split(split)
        self.output_dir = Path(output_dir)
        self.split = split

    def write(self, rows: Iterable[Mapping[str, object]], *, source: str,
              metadata: Mapping[str, object] | None = None) -> ArrowWriteResult:
        try:
            from datasets import Dataset
        except ModuleNotFoundError as exc:
            raise RuntimeError("datasets is required for HuggingFace save_to_disk output") from exc

        split_dir = self.output_dir / self.split
        manifest_path = self.output_dir / f"{self.split}.manifest.json"
        with _staging_directory(self.output_dir, self.split, split_dir, manifest_path) as staging:
            materialized = list(rows)
            manifest = build_dataset_manifest(materialized, split=self.split, source=source, format_name="hf-dataset")
            if metadata is not None:
                manifest["input_metadata"] = dict(metadata)
            staged_dataset = staging / "dataset"
            Dataset.from_list(materialized).save_to_disk(str(staged_dataset))
            staged_manifest = staging / "manifest.json"
            _write_json(staged_manifest, manifest)
            # Reserve the final directory exclusively before moving staged files.
            # A competing process cannot turn an existing directory into an overwrite.
            split_dir.mkdir()
            try:
                for item in staged_dataset.iterdir():
                    item.rename(split_dir / item.name)
                _publish_file(staged_manifest, manifest_path)
            except BaseException:
                shutil.rmtree(split_dir)
                raise
        return ArrowWriteResult(split_dir, manifest_path, int(manifest["row_count"]), "hf-dataset")


def _next_batch(iterator, batch_size: int, counts: _ManifestCounts) -> list[dict[str, object]]:
    batch = [dict(row) for row in islice(iterator, batch_size)]
    for row in batch:
        if counts.columns is not None and set(row) != set(counts.columns):
            raise ValueError("All Arrow rows must have the same columns; no dataset was published")
        counts.add(row)
    return batch


@contextmanager
def _staging_directory(output_dir: Path, split: str, *outputs: Path) -> Iterator[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / f".{split}.write.lock"
    try:
        lock = lock_path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise FileExistsError(f"A dataset write is already in progress, or a stale lock exists: {lock_path}") from exc
    try:
        for path in outputs:
            ensure_output_absent(path)
        with tempfile.TemporaryDirectory(prefix=f".{split}.", dir=output_dir) as temp_dir:
            yield Path(temp_dir)
    finally:
        lock.close()
        lock_path.unlink()


def _write_json(path: Path, manifest: Mapping[str, object]) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _publish_file(staged: Path, output: Path) -> None:
    # Hard-linking on the same filesystem is atomic and refuses an existing target.
    os.link(staged, output)


def _publish_pair(staged_data: Path, output_data: Path, staged_manifest: Path, output_manifest: Path) -> None:
    _publish_file(staged_data, output_data)
    try:
        _publish_file(staged_manifest, output_manifest)
    except BaseException:
        output_data.unlink()
        raise
