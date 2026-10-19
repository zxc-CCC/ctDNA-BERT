import unittest

from ctdna_bert.genomics.intervals import build_interval_index, read_overlaps_bed


class GenomicIntervalTests(unittest.TestCase):
    def test_interval_index_uses_zero_based_half_open_read_coordinates(self):
        bed_index = build_interval_index({"chr1": [(100, 200)], "chr2": [(10, 20)]})

        self.assertTrue(read_overlaps_bed("chr1", 101, 150, bed_index))
        self.assertFalse(read_overlaps_bed("chr1", 200, 250, bed_index))
        self.assertTrue(read_overlaps_bed("chr1", 200, 250, bed_index, one_based=True))
        self.assertFalse(read_overlaps_bed("chr1", 201, 250, bed_index))
        self.assertFalse(read_overlaps_bed("chr3", 101, 150, bed_index))


    def test_interval_index_handles_unsorted_and_nested_intervals(self):
        bed_index = build_interval_index({"chr7": [(300, 350), (10, 20), (100, 500)]})

        self.assertTrue(read_overlaps_bed("chr7", 320, 321, bed_index))
        self.assertFalse(read_overlaps_bed("chr7", 21, 99, bed_index))
        self.assertTrue(read_overlaps_bed("chr7", 101, 499, bed_index))
