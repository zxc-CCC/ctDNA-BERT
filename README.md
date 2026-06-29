# ctDNA-BERT Code Package

This folder is organized as a GitHub-ready reproducibility package for the ctDNA-BERT manuscript.

## What Is Included

- `src/ctdna_bert/`: refactored Python package for shared configuration, BAM/CSV-to-Arrow read preparation, methylation-aware tokenization, BAM-mixture planning, genome blacklist filtering, native ctDNA-BERT modelling and pipeline registry.
- `src/ctdna_bert/readprep/`: formal BAM-to-input-to-Arrow layer covering Bismark XM/CIGAR parsing, normalized methylated-read records, model feature encoding, Arrow IPC writing and HuggingFace `save_to_disk` compatibility.
- `src/ctdna_bert/models/native/`: multi-module local BERT-style implementation with methylation/fragment/channel embeddings, relative-position attention, encoder layers, MLM head, read classifier, loss composition and a public component blueprint. It is not a thin call into HuggingFace.
- `pipelines/`: stable command entrypoints for blacklist preprocessing, dataset construction, MLM pretraining, tissue fine-tuning, PDX/CDX calibration, read inference, aggregation, Stage I modelling, mixture benchmarks and interpretation.
- `configs/`: environment and pipeline configuration. Training runs use the remote `ctdna_training` conda environment; analysis runs use `ctdna_analysis`.
- `resources/mixtures/`: local controlled-mixture proportion tables copied from the original local `code/` folder.
- `docs/`: publication-facing documentation for code organization, model structure, data/weight policy and reproducibility.
- `tests/`: lightweight standard-library tests for core engineering logic.

## Remote Safety

The remote server was treated as read-only. No remote files, environments or Slurm jobs were modified or submitted during this cleanup. The GitHub main repository intentionally contains only formal engineering code; local raw archives, manifests, weights, BAMs, Arrow datasets and read-level tables are kept out of the main repository. BAM-to-Arrow generation code is included, while generated `.arrow` datasets remain local artifacts.

## BAM to Arrow Input Construction

The formal preprocessing entrypoint is:

```bash
python pipelines/00_build_read_dataset.py --dry-run
python pipelines/00_build_read_dataset.py \
  --bam sample.bam \
  --reference-fasta hg19.fa \
  --sample-id sample_A \
  --group Tumor \
  --output-dir outputs/read_datasets/sample_A
```

Prepared legacy-style read tables can also be converted:

```bash
python pipelines/00_build_read_dataset.py \
  --records-csv reads.csv \
  --sample-id sample_A \
  --output-dir outputs/read_datasets/sample_A
```

The builder emits model-ready columns such as `input_ids`, `attention_mask`, `token_type_ids`, `methylation_state_ids`, `alpha_values`, `seqnames`, `strand`, `end_positions` and `labels`. Use `--writer hf-dataset` when compatibility with existing HuggingFace `Dataset.save_to_disk` training scripts is required.

## Quick Checks

```bash
PYTHONPATH=src python -m unittest discover -s tests -q
python pipelines/00_filter_genome_blacklist.py --dry-run
python pipelines/00_build_read_dataset.py --dry-run
python pipelines/01_pretrain_mlm.py --dry-run
python pipelines/06_run_stage_i.py --dry-run
```

## Environment Convention

- Training and inference checkpoint workflows: `conda run -n ctdna_training ...`
- Analysis, plotting, Stage I and benchmark workflows: `conda run -n ctdna_analysis ...`
