#!/usr/bin/env bash
# Compatibility entrypoint for the original positional interface.
# Usage: script PREFIX REPLICATES OUTPUT_DIR RATIO1 BAM1 RATIO2 BAM2 ... [--options]
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '%s\n' \
        'Usage: downSampleBamMix_target_total_3KMreads.sh PREFIX REPLICATES OUTPUT_DIR RATIO1 BAM1 RATIO2 BAM2 ... [--options]' \
        'Defaults: expected 30,000,000 mapped alignments, base seed 7, one total thread.' \
        'Extra options: --target-total-reads N --threads N --seed N --dry-run --samtools PATH' \
        'Python >=3.9 is required. Set PYTHON to a supported interpreter when needed.'
    exit 0
fi
if (( $# < 7 )); then
    printf '%s\n' 'Error: provide PREFIX REPLICATES OUTPUT_DIR and at least two RATIO BAM pairs. Use --help.' >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(cd -- "$script_dir/.." && pwd)"
arguments=(--prefix "$1" --replicates "$2" --output-dir "$3")
shift 3
source_index=1
while (( $# > 0 )) && [[ "$1" != --* ]]; do
    if (( $# < 2 )); then
        printf '%s\n' 'Error: each proportion requires a BAM path.' >&2
        exit 2
    fi
    arguments+=(--source "source_$source_index" "$1" "$2")
    source_index=$((source_index + 1))
    shift 2
done
exec "${PYTHON:-python3}" "$repository_root/pipelines/00_mix_bams.py" "${arguments[@]}" "$@"
