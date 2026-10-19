import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import pysam

from ctdna_bert.genomics.blacklist import GenomeBlacklistFilter
from ctdna_bert.genomics.cli import main as blacklist_main
from ctdna_bert.readprep.bismark import BismarkReadExtractor
from ctdna_bert.readprep.features import ReadFeatureConfig, ReadFeatureEncoder


def write_reads(path, reference, records):
    header = {'HD': {'VN': '1.6', 'SO': 'coordinate'}, 'SQ': [{'SN': reference, 'LN': 1000}]}
    with pysam.AlignmentFile(str(path), 'wb', header=header) as writer:
        for name, start, flag, mapq in records:
            read = pysam.AlignedSegment()
            read.query_name = name
            read.query_sequence = 'ACGTCGAA'
            read.flag = flag
            read.mapping_quality = mapq
            if not flag & 4:
                read.reference_id = 0
                read.reference_start = start
                read.cigarstring = '8M'
            read.set_tag('XM', '.Z..z...')
            writer.write(read)


class PreparationBoundaryTests(unittest.TestCase):
    def test_blacklist_cli_half_open_boundaries_and_encoded_column_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output, bed = root/'in.bam', root/'out.bam', root/'blacklist.bed'
            write_reads(source, 'chr1', [('left', 92, 0, 42), ('overlap', 99, 0, 42), ('right', 110, 0, 42)])
            bed.write_text('chr1\t100\t110\n')
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                blacklist_main(['--bam', str(source), '--blacklist-bed', str(bed), '--output-bam', str(output)])
            self.assertEqual(json.loads(stream.getvalue())['retained_alignment_records'], 2)
            with pysam.AlignmentFile(str(output), 'rb') as reads:
                self.assertEqual([read.query_name for read in reads], ['left', 'right'])
            blacklist = GenomeBlacklistFilter.from_bed(bed)
            rows = [{'seqnames': 'chr1', 'start': 110, 'end': 118},
                    {'seqnames': 'chr1', 'start': 99, 'end': 107}]
            self.assertEqual(list(blacklist.filter_records(rows)), rows[:1])

    def test_bismark_rejects_unmapped_secondary_low_quality_and_connects_blacklist(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'in.bam'
            write_reads(source, 'chr1', [('good', 10, 0, 42), ('secondary', 20, 256, 42),
                                        ('low_quality', 30, 0, 0), ('unmapped', 0, 4, 0)])
            extractor = BismarkReadExtractor(min_mapping_quality=20)
            with pysam.AlignmentFile(str(source), 'rb') as reads:
                records = [extractor.record_from_alignment(read, reference_sequence='ACGTCGAA', sample_id='s')
                           for read in reads]
            self.assertIsNotNone(records[0])
            self.assertEqual(records[1:], [None, None, None])
            blacklist = GenomeBlacklistFilter.from_intervals({'chr1': [(10, 18)]}, reference_name='test')
            with pysam.AlignmentFile(str(source), 'rb') as reads:
                self.assertIsNone(BismarkReadExtractor(blacklist=blacklist).record_from_alignment(
                    next(reads), reference_sequence='ACGTCGAA', sample_id='s'))

    def test_both_strands_keep_methylation_and_complete_terminal_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'in.bam'
            write_reads(source, 'chr1', [('plus', 10, 0, 42), ('minus', 20, 16, 42)])
            with pysam.AlignmentFile(str(source), 'rb') as reads:
                plus, minus = list(reads)
            minus.set_tag('XM', '..Z..z..')
            extractor = BismarkReadExtractor()
            for read in (plus, minus):
                with self.subTest(strand=read.is_reverse):
                    record = extractor.record_from_alignment(read, reference_sequence='ACGTCGAA', sample_id='s')
                    self.assertEqual(record.methylated_cpg_count, 1)
                    features = ReadFeatureEncoder(ReadFeatureConfig()).encode(record)
                    body = [token for token, segment in zip(features['tokens'], features['token_type_ids']) if not segment]
                    self.assertTrue(any('M' in token and token != '[MASK]' for token in body))
                    self.assertGreater(features['terminal_token_count'], 0)
                    self.assertEqual(sum(features['token_type_ids']), features['terminal_token_count'] + 1)
