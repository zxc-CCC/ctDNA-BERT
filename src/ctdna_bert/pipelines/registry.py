from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class PipelineRole(StrEnum):
    PREPROCESSING = "preprocessing"
    TRAINING = "training"
    ANALYSIS = "analysis"
    UTILITY = "utility"


@dataclass(frozen=True)
class PipelineSpec:
    key: str
    title: str
    role: PipelineRole
    environment: str
    entrypoint: str
    legacy_sources: tuple[str, ...]


PIPELINE_REGISTRY: dict[str, PipelineSpec] = {
    "00_filter_genome_blacklist": PipelineSpec(
        key="00_filter_genome_blacklist",
        title="Genome blacklist and low-mappability interval filtering",
        role=PipelineRole.PREPROCESSING,
        environment="ctdna_training",
        entrypoint="pipelines/00_filter_genome_blacklist.py",
        legacy_sources=(
            "resources/reference/hg19-blacklist.v2.bed.gz",
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/black_list.sh",
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/black_list_test_cls_all.sh",
        ),
    ),
    "00_build_read_dataset": PipelineSpec(
        key="00_build_read_dataset",
        title="Build BAM/CSV-derived methylation-aware Arrow read datasets",
        role=PipelineRole.TRAINING,
        environment="ctdna_training",
        entrypoint="pipelines/00_build_read_dataset.py",
        legacy_sources=(
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/methylbert-main/src/methylbert/data/bam.py",
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/methylbert-main/src/methylbert/data/dataset.py",
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/RRBS_ALL.py",
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/create_test_dataset.py",
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/train/new_dataset.py",
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/create_RRBS_dataset.py",
        ),
    ),
    "01_pretrain_mlm": PipelineSpec(
        key="01_pretrain_mlm",
        title="Stage 1 masked language-model pretraining",
        role=PipelineRole.TRAINING,
        environment="ctdna_training",
        entrypoint="pipelines/01_pretrain_mlm.py",
        legacy_sources=(
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/train/train_MLM.py",
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/train/train_MLM_CL.py",
        ),
    ),
    "02_finetune_tissue": PipelineSpec(
        key="02_finetune_tissue",
        title="Stage 2 tissue-aware fine-tuning",
        role=PipelineRole.TRAINING,
        environment="ctdna_training",
        entrypoint="pipelines/02_finetune_tissue.py",
        legacy_sources=(
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/train/train_CLS_RRBS_all.py",
        ),
    ),
    "03_calibrate_pdx_cdx": PipelineSpec(
        key="03_calibrate_pdx_cdx",
        title="Stage 3 PDX/CDX tumour-background calibration",
        role=PipelineRole.TRAINING,
        environment="ctdna_training",
        entrypoint="pipelines/03_calibrate_pdx_cdx.py",
        legacy_sources=(
            "archive/remote_raw/data_center_02/project/SR/project_user/CDX_PDX_train_250916/train_CDX_PDX_ALL.py",
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/train/train_CLS_RRBS_pdx_coad_20250721.py",
        ),
    ),
    "04_infer_reads": PipelineSpec(
        key="04_infer_reads",
        title="Frozen checkpoint read-level inference",
        role=PipelineRole.TRAINING,
        environment="ctdna_training",
        entrypoint="pipelines/04_infer_reads.py",
        legacy_sources=(
            "archive/remote_raw/data_center_03/project/SR/project_user/SY_all/T-MethBERT/code/test/interface_cdx.py",
            "archive/remote_raw/data01/project/SR/project_user/binary_260114/predict_binary.py",
        ),
    ),
    "05_aggregate_samples": PipelineSpec(
        key="05_aggregate_samples",
        title="Read-level probability aggregation",
        role=PipelineRole.ANALYSIS,
        environment="ctdna_analysis",
        entrypoint="pipelines/05_aggregate_samples.py",
        legacy_sources=(
            "archive/remote_raw/data01/project/SR/project_user/dmr_ctdna_bert/scripts/summarize_dismir25_filtered_ctdna.py",
        ),
    ),
    "06_run_stage_i": PipelineSpec(
        key="06_run_stage_i",
        title="Stage I binary and cancer-origin classification",
        role=PipelineRole.ANALYSIS,
        environment="ctdna_analysis",
        entrypoint="pipelines/06_run_stage_i.py",
        legacy_sources=(
            "archive/remote_raw/data01/project/SR/project_user/stage_analysis/step3.py",
            "archive/remote_raw/data01/project/SR/project_user/binary_260114/train_binary.py",
        ),
    ),
    "07_benchmark_mixtures": PipelineSpec(
        key="07_benchmark_mixtures",
        title="Controlled WGBS/RRBS and PDX mixture benchmarks",
        role=PipelineRole.ANALYSIS,
        environment="ctdna_analysis",
        entrypoint="pipelines/07_benchmark_mixtures.py",
        legacy_sources=(
            "archive/downSampleBamMix_target_total_3KMreads.legacy.sh",
            "archive/remote_raw/data_center_02/project/SR/project_user/benchmark_train_RRBS_251119/train_benchmark_rrbs.py",
            "archive/remote_raw/data01/project/SR/project_user/wgbs_benchmark/train_WGBS.py",
        ),
    ),
    "08_interpret_attention": PipelineSpec(
        key="08_interpret_attention",
        title="Attention, DMR, ATAC and regulatory interpretation",
        role=PipelineRole.ANALYSIS,
        environment="ctdna_analysis",
        entrypoint="pipelines/08_interpret_attention.py",
        legacy_sources=(
            "archive/remote_raw/data01/project/SR/project_user/attention/code/inter_step1.py",
            "archive/remote_raw/data_center_02/project/SR/project_user/Analysis_CpG_250519/analysis/get_methylkit.py",
        ),
    ),
}
