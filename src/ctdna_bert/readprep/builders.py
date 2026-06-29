from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from ctdna_bert.readprep.arrow import ArrowDatasetWriter, ArrowWriteResult, HuggingFaceDatasetWriter, build_dataset_manifest
from ctdna_bert.readprep.bismark import BismarkReadExtractor, iter_bismark_read_records
from ctdna_bert.readprep.features import ReadFeatureConfig, ReadFeatureEncoder
from ctdna_bert.readprep.schema import MethylatedReadRecord, record_from_mapping


@dataclass(frozen=True)
class ReadDatasetBuildConfig:
    output_dir: Path
    split: str = "train"
    source: str = "ctdna-bert-readprep"
    max_length: int = 64
    label_to_id: Mapping[str, int] = field(default_factory=dict)
    writer: str = "arrow"


def encode_records(
    records: Iterable[MethylatedReadRecord],
    *,
    max_length: int = 64,
    label_to_id: Mapping[str, int] | None = None,
) -> list[dict[str, object]]:
    encoder = ReadFeatureEncoder(ReadFeatureConfig(max_length=max_length, label_to_id=label_to_id or {}))
    return [encoder.encode(record) for record in records]


def records_from_csv(
    path: str | Path,
    *,
    sample_id: str,
    group_column: str = "group",
    delimiter: str = ",",
) -> list[MethylatedReadRecord]:
    with Path(path).open("rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        return [record_from_mapping(row, sample_id=sample_id, group_column=group_column) for row in reader]


def records_from_bismark_bam(
    bam_path: str | Path,
    *,
    sample_id: str,
    group: str | None = None,
    reference_fasta: str | Path | None = None,
    limit: int | None = None,
    min_cpgs: int = 1,
) -> list[MethylatedReadRecord]:
    extractor = BismarkReadExtractor(min_cpgs=min_cpgs)
    return list(
        iter_bismark_read_records(
            bam_path,
            sample_id=sample_id,
            group=group,
            reference_fasta=reference_fasta,
            limit=limit,
            extractor=extractor,
        )
    )


def write_read_dataset(rows: Iterable[Mapping[str, object]], config: ReadDatasetBuildConfig) -> ArrowWriteResult:
    if config.writer == "arrow":
        writer = ArrowDatasetWriter(config.output_dir, split=config.split)
    elif config.writer in {"hf", "huggingface", "hf-dataset"}:
        writer = HuggingFaceDatasetWriter(config.output_dir, split=config.split)
    else:
        raise ValueError(f"Unsupported dataset writer: {config.writer}")
    return writer.write(rows, source=config.source)


def dry_run_build_manifest(rows: Iterable[Mapping[str, object]], config: ReadDatasetBuildConfig) -> dict[str, object]:
    return {
        "output_dir": str(config.output_dir),
        "writer": config.writer,
        "max_length": config.max_length,
        **build_dataset_manifest(rows, split=config.split, source=config.source, format_name=config.writer),
    }
