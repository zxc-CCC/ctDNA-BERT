from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Mapping


@dataclass(frozen=True)
class ArrowWriteResult:
    arrow_path: Path
    manifest_path: Path
    row_count: int
    format: str


def build_dataset_manifest(
    rows: Iterable[Mapping[str, object]],
    *,
    split: str,
    source: str,
    format_name: str = "arrow",
) -> dict[str, object]:
    materialized = list(rows)
    columns = list(materialized[0].keys()) if materialized else []
    groups = Counter(str(row.get("group", "")) for row in materialized if row.get("group", "") not in (None, ""))
    samples = {str(row.get("sample_id")) for row in materialized if row.get("sample_id") not in (None, "")}
    chromosomes = sorted({str(row.get("seqnames")) for row in materialized if row.get("seqnames") not in (None, "")})
    return {
        "format": format_name,
        "split": split,
        "source": source,
        "row_count": len(materialized),
        "sample_count": len(samples),
        "columns": columns,
        "chromosomes": chromosomes,
        "label_distribution": dict(sorted(groups.items())),
    }


class ArrowDatasetWriter:
    """Write model-ready rows to a compact Arrow IPC file plus JSON manifest."""

    def __init__(self, output_dir: str | Path, *, split: str = "train"):
        self.output_dir = Path(output_dir)
        self.split = split

    def write(self, rows: Iterable[Mapping[str, object]], *, source: str) -> ArrowWriteResult:
        materialized = list(rows)
        try:
            import pyarrow as pa
        except ModuleNotFoundError as exc:
            raise RuntimeError("pyarrow is required to write .arrow files; install project dependencies first") from exc

        self.output_dir.mkdir(parents=True, exist_ok=True)
        arrow_path = self.output_dir / f"{self.split}.arrow"
        manifest_path = self.output_dir / f"{self.split}.manifest.json"
        table = pa.Table.from_pylist(materialized)
        with pa.OSFile(str(arrow_path), "wb") as sink:
            with pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)

        manifest = build_dataset_manifest(materialized, split=self.split, source=source, format_name="arrow")
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return ArrowWriteResult(
            arrow_path=arrow_path,
            manifest_path=manifest_path,
            row_count=len(materialized),
            format="arrow",
        )


class HuggingFaceDatasetWriter:
    """Write rows through datasets.Dataset.save_to_disk for legacy trainer compatibility."""

    def __init__(self, output_dir: str | Path, *, split: str = "train"):
        self.output_dir = Path(output_dir)
        self.split = split

    def write(self, rows: Iterable[Mapping[str, object]], *, source: str) -> ArrowWriteResult:
        materialized = list(rows)
        try:
            from datasets import Dataset
        except ModuleNotFoundError as exc:
            raise RuntimeError("datasets is required for HuggingFace save_to_disk output") from exc

        self.output_dir.mkdir(parents=True, exist_ok=True)
        split_dir = self.output_dir / self.split
        dataset = Dataset.from_list(materialized)
        dataset.save_to_disk(str(split_dir))
        manifest_path = self.output_dir / f"{self.split}.manifest.json"
        manifest = build_dataset_manifest(materialized, split=self.split, source=source, format_name="hf-dataset")
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return ArrowWriteResult(
            arrow_path=split_dir,
            manifest_path=manifest_path,
            row_count=len(materialized),
            format="hf-dataset",
        )
