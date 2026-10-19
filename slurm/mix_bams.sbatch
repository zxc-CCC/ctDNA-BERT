#!/usr/bin/env bash
# Submit from a compute-enabled cluster: sbatch slurm/mix_bams.sbatch PREFIX REPS OUT RATIO BAM RATIO BAM ...
#SBATCH --job-name=ctdna_mixbam
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=ctdna_mixbam.%j.out
#SBATCH --error=ctdna_mixbam.%j.err

set -euo pipefail
repository_root="${CTDNA_BERT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd -- "$repository_root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/downSampleBamMix_target_total_3KMreads.sh "$@" --threads "${SLURM_CPUS_PER_TASK:-1}"
