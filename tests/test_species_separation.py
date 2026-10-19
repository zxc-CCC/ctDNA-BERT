import csv
import gzip
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from ctdna_bert.bam.separation import SeparationOptions, _groups, alignment_score, classify_template, separate_species

PYSAM_AVAILABLE = importlib.util.find_spec("pysam") is not None


@unittest.skipUnless(PYSAM_AVAILABLE, "pysam is required for species separation")
class SpeciesSeparationTests(unittest.TestCase):
    def setUp(self):
        import pysam

        self.pysam = pysam
        self.human_header = pysam.AlignmentHeader.from_dict({"HD": {"VN": "1.6", "SO": "unsorted"},
                                                           "SQ": [{"SN": "chrH", "LN": 100}]})
        self.mouse_header = pysam.AlignmentHeader.from_dict({"HD": {"VN": "1.6", "SO": "unsorted"},
                                                           "SQ": [{"SN": "chrM", "LN": 100}]})

    def read(self, name, nm, mate=1, header=None, sequence="ACGTCG", context="CT"):
        read = self.pysam.AlignedSegment(header or self.human_header)
        read.query_name = name
        read.query_sequence = sequence
        read.query_qualities = self.pysam.qualitystring_to_array("I" * len(sequence))
        read.flag = (1 | (64 if mate == 1 else 128)) if mate else 0
        if mate == 2:
            read.flag |= 16
        if nm is None:
            read.flag |= 4
            read.reference_id = -1
            read.reference_start = -1
        else:
            read.reference_id = 0
            read.reference_start = 10 + mate * 10
            read.mapping_quality = 60
            read.cigartuples = [(0, len(sequence))]
            read.set_tag("NM", nm)
            read.set_tag("XM", "Zz..Zz")
            read.set_tag("XG", context)
        return read

    def write_bams(self, root, rows, *, secondary=False, sequence="ACGTCG"):
        paths = []
        for species, header in (("human", self.human_header), ("mouse", self.mouse_header)):
            path = root / f"{species} input.bam"
            with self.pysam.AlignmentFile(str(path), "wb", header=header) as output:
                for name, human, mouse in rows:
                    for mate, nm in enumerate(human if species == "human" else mouse, 1):
                        output.write(self.read(name, nm, mate, header, sequence))
                if secondary:
                    extra = self.read(rows[0][0], 0, 1, header)
                    extra.flag |= 2048
                    output.write(extra)
            paths.append(path)
        return paths

    def test_pair_decisions_cover_ties_cutoff_missing_mates_and_unmapped(self):
        options = SeparationOptions()

        def pair(scores):
            return {index: self.read("q", score, index) for index, score in enumerate(scores, 1)}
        cases = [([0, 0], [2, 2], "human"), ([2, 2], [0, 0], "mouse"),
                 ([1, 1], [1, 1], "ambiguous"), ([4, 0], [8, 8], "quality_rejected"),
                 ([0, 6], [None, None], "human"), ([None, None], [0, 0], "mouse"),
                 ([None, None], [None, None], "unmapped"), ([0, None], [3, 3], "quality_rejected")]
        for human, mouse, expected in cases:
            with self.subTest(human=human, mouse=mouse):
                self.assertEqual(classify_template(pair(human), pair(mouse), options)["classification"], expected)
        single = {0: self.read("single", 0, 0)}
        self.assertEqual(classify_template(single, {}, options)["classification"], "human")
        with self.assertRaisesRegex(ValueError, "paired and unpaired"):
            classify_template(single, pair([0, 0]), options)

    def test_actual_bam_separation_counts_indexes_tags_and_input_protection(self):
        rows = [("q2", [0, 0], [2, 2]), ("q10", [2, 2], [0, 0]), ("q01", [1, 1], [1, 1]),
                ("cutoff", [4, 0], [8, 8]), ("human_only", [0, 6], [None, None]),
                ("mouse_only", [None, None], [2, 2]), ("none", [None, None], [None, None])]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            human, mouse = self.write_bams(root, rows, secondary=True)
            before = {path: path.read_bytes() for path in (human, mouse)}
            output = root / "results with spaces"
            manifest = separate_species(human, mouse, output, options=SeparationOptions(write_decisions=True))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["classifications"], {"human": 2, "mouse": 2, "ambiguous": 1,
                                                          "quality_rejected": 1, "unmapped": 1})
            self.assertEqual(manifest["query_name_groups"], 7)
            self.assertEqual(manifest["shared_query_name_groups"], 7)
            for species, expected in (("human", {"q2", "human_only"}), ("mouse", {"q10", "mouse_only"})):
                statistics = manifest["counts"][species]
                self.assertEqual(statistics["alignment_records"], 15)
                self.assertEqual(statistics["mapped_primary_records"], 10)
                self.assertEqual(statistics["nonprimary_records"], 1)
                self.assertEqual(statistics["retained_alignment_records"], 4)
                self.assertEqual(statistics["retained_fraction_of_mapped_primary_records"], 0.4)
                destination = output / f"{species}.bam"
                self.assertTrue(Path(str(destination) + ".bai").is_file())
                with self.pysam.AlignmentFile(str(destination), "rb") as handle:
                    self.assertEqual(handle.header.to_dict()["HD"]["SO"], "coordinate")
                    reads = list(handle.fetch())
                self.assertEqual(len(reads), 4)
                self.assertEqual({read.query_name for read in reads}, expected)
                self.assertTrue(all(read.get_tag("XM") == "Zz..Zz" for read in reads))
                self.assertEqual(manifest["outputs"][species]["sha256"], hashlib.sha256(destination.read_bytes()).hexdigest())
            with gzip.open(output / "decisions.tsv.gz", "rt") as handle:
                decisions = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(len(decisions), 7)
            self.assertEqual([row["query_name"] for row in decisions], sorted(row[0] for row in rows))
            self.assertEqual(json.loads((output / "run_manifest.json").read_text()), manifest)
            for path, data in before.items():
                self.assertEqual(path.read_bytes(), data)
                self.assertFalse(Path(str(path) + ".bai").exists())
            with self.assertRaises(FileExistsError):
                separate_species(human, mouse, output)

    def test_reference_recalculation_handles_indels_clips_and_both_conversion_contexts(self):
        with tempfile.TemporaryDirectory() as temporary:
            reference = Path(temporary) / "reference.fa"
            reference.write_text(">chrH\nCGAT" + "C" * 96 + "\n>chrM\n" + "G" * 100 + "\n")
            self.pysam.faidx(str(reference))
            with self.pysam.FastaFile(str(reference)) as fasta:
                read = self.read("cigar", 999, 0, sequence="AACGTT")
                read.reference_start = 0
                read.cigartuples = [(4, 2), (0, 2), (1, 1), (2, 1), (0, 1)]
                self.assertEqual(alignment_score(read, SeparationOptions(recalculate_nm=True), fasta), 5)
                ct = self.read("ct", 999, 1, sequence="TTTTTT")
                self.assertEqual(alignment_score(ct, SeparationOptions(bisulfite=True), fasta), 0)
                self.assertEqual(alignment_score(ct, SeparationOptions(recalculate_nm=True), fasta), 6)
                ga = self.read("ga", 999, 2, self.mouse_header, "AAAAAA", "GA")
                self.assertTrue(ga.is_reverse)
                self.assertEqual(alignment_score(ga, SeparationOptions(bisulfite=True), fasta), 0)
                ga.set_tag("XG", None)
                with self.assertRaisesRegex(ValueError, "XG"):
                    alignment_score(ga, SeparationOptions(bisulfite=True), fasta)

    def test_bisulfite_bam_mode_recalculates_instead_of_trusting_stored_nm(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            human, mouse = self.write_bams(root, [("converted", [99, 99], [99, 99])], sequence="TTTTTT")
            references = []
            for species, base, chrom in (("human", "C", "chrH"), ("mouse", "G", "chrM")):
                path = root / f"{species}.fa"
                path.write_text(f">{chrom}\n" + base * 100 + "\n")
                self.pysam.faidx(str(path))
                references.append(path)
            manifest = separate_species(human, mouse, root / "out", options=SeparationOptions(bisulfite=True, index_format="csi"),
                                        human_reference=references[0], mouse_reference=references[1])
            self.assertEqual(manifest["classifications"]["human"], 1)
            self.assertEqual(manifest["nm_source"], "reference_recalculation")
            self.assertTrue((root / "out/human.bam.csi").is_file())
            with self.pysam.AlignmentFile(str(root / "out/human.bam"), "rb") as handle:
                self.assertTrue(all(read.get_tag("NM") == 99 for read in handle.fetch()))

    def test_invalid_evidence_is_rejected_and_failed_run_is_recorded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            human, mouse = self.write_bams(root, [("q", [0, 0], [1, 1])])
            with self.assertRaisesRegex(ValueError, "both --human-reference"):
                separate_species(human, mouse, root / "missing_references", options=SeparationOptions(bisulfite=True))
            self.assertFalse((root / "missing_references").exists())
            duplicate = root / "duplicate.bam"
            with self.pysam.AlignmentFile(str(duplicate), "wb", header=self.human_header) as output:
                output.write(self.read("q", 0))
                output.write(self.read("q", 0))
            with self.assertRaisesRegex(ValueError, "Multiple primary"):
                separate_species(duplicate, mouse, root / "failed")
            self.assertEqual(json.loads((root / "failed/run_manifest.json").read_text())["status"], "failed")
            read = self.read("no_nm", 0)
            read.set_tag("NM", None)
            with self.assertRaisesRegex(ValueError, "NM tag"):
                alignment_score(read, SeparationOptions())

    def test_disjoint_names_need_an_explicit_override(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            human, mouse = self.write_bams(root, [("h", [0, 0], [1, 1])])
            with self.pysam.AlignmentFile(str(mouse), "wb", header=self.mouse_header) as output:
                output.write(self.read("different", 0, 1, self.mouse_header))
            with self.assertRaisesRegex(ValueError, "No shared query names"):
                separate_species(human, mouse, root / "disjoint")
            manifest = separate_species(human, mouse, root / "allowed", options=SeparationOptions(require_shared_names=False))
            self.assertEqual(manifest["shared_query_name_groups"], 0)
            self.assertEqual(manifest["query_name_groups"], 2)

    def test_streaming_merge_rejects_a_nonlexical_name_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "wrong-order.bam"
            with self.pysam.AlignmentFile(str(path), "wb", header=self.human_header) as output:
                output.write(self.read("q2", 0))
                output.write(self.read("q10", 0))
            counts = dict.fromkeys(("alignment_records", "nonprimary_records", "primary_records", "mapped_primary_records"), 0)
            with self.assertRaisesRegex(ValueError, "lexically ordered"):
                list(_groups(path, counts))
