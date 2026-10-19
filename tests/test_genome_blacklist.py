import gzip
import tempfile
import unittest
from pathlib import Path

from ctdna_bert.genomics.blacklist import GenomeBlacklistFilter, load_bed_intervals
from ctdna_bert.pipelines.registry import PIPELINE_REGISTRY


class GenomeBlacklistTests(unittest.TestCase):
    def test_gzipped_hg19_blacklist_bed_is_loaded_and_filters_zero_based_reads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bed_path = Path(tmpdir) / "hg19-blacklist.v2.bed.gz"
            with gzip.open(bed_path, "wt") as handle:
                handle.write("# chrom\tstart\tend\n")
                handle.write("chr1\t100\t200\tENCODE_blacklist\n")
                handle.write("chr2\t50\t75\tlow_mappability\n")

            intervals = load_bed_intervals(bed_path)
            blacklist = GenomeBlacklistFilter.from_intervals(intervals, reference_name="hg19-blacklist.v2")

            self.assertEqual(blacklist.reference_name, "hg19-blacklist.v2")
            self.assertTrue(blacklist.should_exclude("chr1", 101, 150))
            self.assertFalse(blacklist.should_exclude("chr1", 200, 220))
            self.assertTrue(blacklist.should_exclude("chr1", 199, 220))
            self.assertFalse(blacklist.should_exclude("chr1", 201, 220))
            self.assertFalse(blacklist.should_exclude("chr3", 101, 150))

    def test_pipeline_registry_exposes_blacklist_as_first_preprocessing_stage(self):
        keys = list(PIPELINE_REGISTRY)

        self.assertEqual(keys[0], "00_filter_genome_blacklist")
        self.assertEqual(PIPELINE_REGISTRY[keys[0]].implementation_status, "executable")
        self.assertEqual(PIPELINE_REGISTRY[keys[0]].entrypoint, "pipelines/00_filter_genome_blacklist.py")

