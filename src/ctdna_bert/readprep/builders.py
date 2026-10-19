from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Mapping

from ctdna_bert.genomics.blacklist import GenomeBlacklistFilter
from ctdna_bert.readprep.arrow import (
    ArrowDatasetWriter,
    ArrowWriteResult,
    HuggingFaceDatasetWriter,
    build_dataset_manifest,
)
from ctdna_bert.readprep.bismark import BismarkReadExtractor, iter_bismark_read_records
from ctdna_bert.readprep.features import ReadFeatureConfig, ReadFeatureEncoder
from ctdna_bert.readprep.schema import MethylatedReadRecord, record_from_mapping
from ctdna_bert.readprep.validation import validate_integer, validate_label_map, validate_split


@dataclass(frozen=True)
class ReadDatasetBuildConfig:
    output_dir: Path
    split: str = "train"
    source: str = "ctdna-bert-readprep"
    max_length: int = 64
    label_to_id: Mapping[str, int] = field(default_factory=dict)
    writer: str = "arrow"
    batch_size: int = 1024
    tokenizer_path: str | None = None
    max_bases: int = 200
    metadata: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        validate_split(self.split)
        validate_integer(self.max_length, name="max_length", minimum=3)
        validate_integer(self.max_bases, name="max_bases", minimum=1)
        validate_integer(self.batch_size, name="batch_size", minimum=1)
        validate_label_map(self.label_to_id)


def encode_records(
    records: Iterable[MethylatedReadRecord],
    *,
    max_length: int = 64,
    label_to_id: Mapping[str, int] | None = None,
    tokenizer_path: str | None = None,
    max_bases: int = 200,
) -> list[dict[str, object]]:
    """Encode a small collection; use iter_encode_records for large datasets."""

    return list(iter_encode_records(records, max_length=max_length, label_to_id=label_to_id,
                                   tokenizer_path=tokenizer_path, max_bases=max_bases))


def iter_encode_records(
    records: Iterable[MethylatedReadRecord],
    *,
    max_length: int = 64,
    label_to_id: Mapping[str, int] | None = None,
    tokenizer_path: str | None = None,
    max_bases: int = 200,
) -> Iterator[dict[str, object]]:
    encoder = ReadFeatureEncoder(
        ReadFeatureConfig(max_length=max_length, label_to_id=label_to_id if label_to_id is not None else {},
                          tokenizer_path=tokenizer_path, max_bases=max_bases)
    )
    iterator = iter(records)
    try:
        for record in iterator:
            yield encoder.encode(record)
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


def records_from_csv(
    path: str | Path,
    *,
    sample_id: str,
    group_column: str = "group",
    delimiter: str = ",",
) -> list[MethylatedReadRecord]:
    """Read a small table; use iter_records_from_csv for large inputs."""

    return list(iter_records_from_csv(path, sample_id=sample_id, group_column=group_column, delimiter=delimiter))


def iter_records_from_csv(
    path: str | Path,
    *,
    sample_id: str,
    group_column: str = "group",
    delimiter: str = ",",
) -> Iterator[MethylatedReadRecord]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            yield record_from_mapping(row, sample_id=sample_id, group_column=group_column)


def records_from_bismark_bam(
    bam_path: str | Path,
    *,
    sample_id: str,
    group: str | None = None,
    reference_fasta: str | Path | None = None,
    limit: int | None = None,
    min_cpgs: int = 1,
    min_mapping_quality: int = 0,
    paired_policy: str = "all",
    blacklist_bed: str | Path | None = None,
    max_non_cpg_methylation: float | None = None,
) -> list[MethylatedReadRecord]:
    """Read a small BAM; use iter_records_from_bismark_bam for large inputs."""

    return list(
        iter_records_from_bismark_bam(
            bam_path,
            sample_id=sample_id,
            group=group,
            reference_fasta=reference_fasta,
            limit=limit,
            min_cpgs=min_cpgs,
            min_mapping_quality=min_mapping_quality, paired_policy=paired_policy, blacklist_bed=blacklist_bed,
            max_non_cpg_methylation=max_non_cpg_methylation,
        )
    )


def iter_records_from_bismark_bam(
    bam_path: str | Path,
    *,
    sample_id: str,
    group: str | None = None,
    reference_fasta: str | Path | None = None,
    limit: int | None = None,
    min_cpgs: int = 1,
    min_mapping_quality: int = 0,
    paired_policy: str = "all",
    blacklist_bed: str | Path | None = None,
    max_non_cpg_methylation: float | None = None,
) -> Iterator[MethylatedReadRecord]:
    extractor = BismarkReadExtractor(min_cpgs=min_cpgs, min_mapping_quality=min_mapping_quality,
                                     paired_policy=paired_policy,
                                     blacklist=GenomeBlacklistFilter.from_bed(blacklist_bed) if blacklist_bed else None,
                                     max_non_cpg_methylation=max_non_cpg_methylation)
    yield from iter_bismark_read_records(
        bam_path,
        sample_id=sample_id,
        group=group,
        reference_fasta=reference_fasta,
        limit=limit,
        extractor=extractor,
    )


def write_read_dataset(rows: Iterable[Mapping[str, object]], config: ReadDatasetBuildConfig) -> ArrowWriteResult:
    if config.writer == "arrow":
        writer = ArrowDatasetWriter(config.output_dir, split=config.split, batch_size=config.batch_size)
    elif config.writer in {"hf", "huggingface", "hf-dataset"}:
        writer = HuggingFaceDatasetWriter(config.output_dir, split=config.split)
    else:
        raise ValueError(f"Unsupported dataset writer: {config.writer}")
    return writer.write(rows, source=config.source, metadata=config.metadata)


def dry_run_build_manifest(rows: Iterable[Mapping[str, object]], config: ReadDatasetBuildConfig) -> dict[str, object]:
    return {
        "output_dir": str(config.output_dir),
        "writer": config.writer,
        "max_length": config.max_length,
        "batch_size": config.batch_size,
        **build_dataset_manifest(rows, split=config.split, source=config.source, format_name=config.writer),
    }
