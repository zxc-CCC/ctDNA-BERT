"""Read-level dataset construction from BAM/CSV inputs to Arrow-ready rows."""

from ctdna_bert.readprep.arrow import ArrowDatasetWriter, HuggingFaceDatasetWriter, build_dataset_manifest
from ctdna_bert.readprep.bismark import BismarkReadExtractor, iter_bismark_read_records
from ctdna_bert.readprep.builders import iter_encode_records, iter_records_from_bismark_bam, iter_records_from_csv
from ctdna_bert.readprep.features import ReadFeatureConfig, ReadFeatureEncoder
from ctdna_bert.readprep.schema import MethylatedReadRecord

__all__ = [
    "ArrowDatasetWriter",
    "BismarkReadExtractor",
    "HuggingFaceDatasetWriter",
    "MethylatedReadRecord",
    "ReadFeatureConfig",
    "ReadFeatureEncoder",
    "build_dataset_manifest",
    "iter_bismark_read_records",
    "iter_encode_records",
    "iter_records_from_bismark_bam",
    "iter_records_from_csv",
]
