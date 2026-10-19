#!/usr/bin/env bash
#SBATCH --job-name=ctdna_analysis
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=ctdna_analysis.%j.out
#SBATCH --error=ctdna_analysis.%j.err
set -euo pipefail
repository_root="${CTDNA_BERT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd -- "$repository_root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
conda run -n "${CTDNA_BERT_ENV:-ctDNA-BERT}" python pipelines/06_run_stage_i.py "$@"
