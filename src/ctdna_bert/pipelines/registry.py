"""Workflow registry containing command names, roles and entrypoints."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class PipelineRole(str, Enum):
    PREPROCESSING = 'preprocessing'
    TRAINING = 'training'
    ANALYSIS = 'analysis'
    UTILITY = 'utility'

    def __str__(self):
        return self.value


@dataclass(frozen=True)
class PipelineSpec:
    key: str
    title: str
    role: PipelineRole
    environment: str
    entrypoint: str
    implementation_status: str = 'executable'
    implementation_notes: str = 'Runs with the explicit input paths required by its command-line interface.'


def _spec(key, title, role):
    return PipelineSpec(key, title, role, 'ctDNA-BERT', f'pipelines/{key}.py')


PIPELINE_REGISTRY = {
    spec.key: spec for spec in (
        _spec('00_filter_genome_blacklist', 'Exclude BAM alignments overlapping a BED blacklist', PipelineRole.PREPROCESSING),
        _spec('00_separate_species', 'Separate human and mouse alignment evidence', PipelineRole.PREPROCESSING),
        _spec('00_register_checkpoint', 'Register a checkpoint and its tokenizer', PipelineRole.UTILITY),
        _spec('00_build_read_dataset', 'Build paired BPE read datasets', PipelineRole.PREPROCESSING),
        _spec('00_build_mhapx_dataset', 'Build datasets from MHAPX haplotypes', PipelineRole.PREPROCESSING),
        _spec('00_mix_bams', 'Construct controlled BAM mixtures', PipelineRole.PREPROCESSING),
        _spec('01_pretrain_mlm', 'Masked language-model pretraining', PipelineRole.TRAINING),
        _spec('02_finetune_tissue', 'Tissue versus haematopoietic fine-tuning', PipelineRole.TRAINING),
        _spec('03_finetune_xenograft', 'Xenograft versus WBC fine-tuning', PipelineRole.TRAINING),
        _spec('04_infer_reads', 'Frozen checkpoint read-level inference', PipelineRole.ANALYSIS),
        _spec('05_aggregate_samples', 'Summarize read scores within samples', PipelineRole.ANALYSIS),
        _spec('06_run_stage_i', 'Patient-grouped sample classification', PipelineRole.ANALYSIS),
        _spec('07_benchmark_mixtures', 'Evaluate estimates against realized mixture fractions', PipelineRole.ANALYSIS),
        _spec('08_interpret_attention', 'Export and summarize checkpoint attentions', PipelineRole.ANALYSIS),
    )
}

# Alternate keys resolve to the same workflow specification.
PIPELINE_ALIASES = {'03_calibrate_pdx_cdx': '03_finetune_xenograft'}
PIPELINE_REGISTRY.update({alias: PIPELINE_REGISTRY[key] for alias, key in PIPELINE_ALIASES.items()})
