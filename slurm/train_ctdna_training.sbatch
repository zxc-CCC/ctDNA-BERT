#!/usr/bin/env bash
#SBATCH --job-name=ctdna_train
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=ctdna_train.%j.out
#SBATCH --error=ctdna_train.%j.err
# Supply site-specific partition/GPU options to sbatch and pass training CLI arguments after this filename.
set -euo pipefail
repository_root="${CTDNA_BERT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd -- "$repository_root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
conda run -n "${CTDNA_BERT_ENV:-ctDNA-BERT}" python pipelines/01_pretrain_mlm.py "$@"
