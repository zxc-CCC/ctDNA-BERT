"""Filter a coordinate-sorted BAM against a supplied zero-based BED blacklist."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from ctdna_bert.genomics.blacklist import GenomeBlacklistFilter


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bam', type=Path)
    parser.add_argument('--blacklist-bed', type=Path)
    parser.add_argument('--output-bam', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps({'key': '00_filter_genome_blacklist', 'inputs_checked': False,
                          'required_inputs': ['--bam', '--blacklist-bed', '--output-bam']}))
        return
    if not all((args.bam, args.blacklist_bed, args.output_bam)):
        parser.error('Supply --bam, --blacklist-bed and --output-bam')
    try:
        import pysam
        output = args.output_bam.expanduser().resolve()
        manifest = output.with_suffix('.manifest.json')
        for destination in (output, manifest):
            if os.path.lexists(destination):
                raise FileExistsError(f'Refusing to overwrite {destination}')
        blacklist = GenomeBlacklistFilter.from_bed(args.blacklist_bed)
        output.parent.mkdir(parents=True, exist_ok=True)
        total, retained = 0, 0
        with tempfile.TemporaryDirectory(prefix='.blacklist.', dir=output.parent) as directory:
            candidate = Path(directory) / 'filtered.bam'
            with pysam.AlignmentFile(str(args.bam), 'rb') as source:
                with pysam.AlignmentFile(str(candidate), 'wb', header=source.header) as target:
                    for read in source.fetch(until_eof=True):
                        total += 1
                        if read.is_unmapped or blacklist.should_exclude(read.reference_name, read.reference_start,
                                                                         read.reference_end):
                            continue
                        target.write(read)
                        retained += 1
            payload = {'input_bam': str(args.bam.resolve()), 'blacklist_bed': str(args.blacklist_bed.resolve()),
                       'output_bam': str(output), 'input_alignment_records': total,
                       'retained_alignment_records': retained, 'coordinates': 'zero-based, half-open'}
            staged_manifest = Path(directory) / 'manifest.json'
            staged_manifest.write_text(json.dumps(payload, indent=2) + '\n')
            os.link(candidate, output)
            try:
                os.link(staged_manifest, manifest)
            except BaseException:
                output.unlink(missing_ok=True)
                raise
        print(json.dumps(payload, indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f'error: {exc}\n')
