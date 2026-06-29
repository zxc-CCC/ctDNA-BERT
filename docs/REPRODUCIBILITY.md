# Reproducibility Notes

## Environment Policy

Training-side workflows should run in `ctdna_training`:

```bash
conda run -n ctdna_training python pipelines/00_filter_genome_blacklist.py --dry-run
conda run -n ctdna_training python pipelines/01_pretrain_mlm.py --dry-run
```

Analysis-side workflows should run in `ctdna_analysis`:

```bash
conda run -n ctdna_analysis python pipelines/06_run_stage_i.py --dry-run
```

On login3, keep thread counts explicit:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

## Large Artifact Policy

Weights, checkpoints, BAM/BAI/CRAM, Arrow datasets and large read-level tables are excluded from local Git-ready source. The formal BAM/CSV-to-Arrow builder lives in `src/ctdna_bert/readprep/` and `pipelines/00_build_read_dataset.py`, so generated datasets can be recreated without committing the data artifacts themselves.

## Reference Blacklist

The preprocessing stage expects the hg19 blacklist used by the original remote scripts:

```text
resources/reference/hg19-blacklist.v2.bed.gz
```

The original remote source path is recorded in `configs/pipelines/publication_pipeline.json` and `resources/reference/README.md`. The filtering code is implemented in `src/ctdna_bert/genomics/blacklist.py`.

## Native Model Implementation

The publication package provides a native ctDNA-BERT implementation under `src/ctdna_bert/models/native/`. It is import-safe without PyTorch, while actual model instantiation requires `torch>=2.0` in the `ctdna_training` training environment.

## Local Archive Notes

Raw remote snapshots and legacy source maps are local release-preparation materials. They are intentionally not part of the GitHub main repository, which contains only the formal engineering package.

## Mixture Inputs

Local mixture-ratio files are preserved in:

- `resources/mixtures/crd_normalized.csv`
- `resources/mixtures/dirichlet_normalized.csv`

The legacy BAM mixing shell script is preserved at:

- `archive/downSampleBamMix_target_total_3KMreads.legacy.sh`
