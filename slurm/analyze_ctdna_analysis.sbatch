#!/bin/bash
#SBATCH --job-name=ctdna_bert_analysis
#SBATCH --partition=cpu52c,fat
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/ctdna_bert_analysis.%j.out
#SBATCH --error=logs/ctdna_bert_analysis.%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

conda run -n ctdna_analysis python pipelines/06_run_stage_i.py --config configs/pipelines/publication_pipeline.json --dry-run
