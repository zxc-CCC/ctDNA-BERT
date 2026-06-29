#!/bin/bash
#SBATCH --job-name=ctdna_bert_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/ctdna_bert_train.%j.out
#SBATCH --error=logs/ctdna_bert_train.%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

conda run -n ctdna_training python pipelines/01_pretrain_mlm.py --config configs/pipelines/publication_pipeline.json --dry-run
