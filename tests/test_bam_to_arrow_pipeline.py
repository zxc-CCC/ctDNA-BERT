import tempfile
import unittest
from pathlib import Path

from ctdna_bert.readprep.arrow import ArrowDatasetWriter, build_dataset_manifest
from ctdna_bert.readprep.bismark import BismarkReadExtractor
from ctdna_bert.readprep.builders import (
    ReadDatasetBuildConfig,
    iter_encode_records,
    iter_records_from_bismark_bam,
    write_read_dataset,
)
from ctdna_bert.readprep.cigar import parse_cigar, project_query_string_to_reference
from ctdna_bert.readprep.features import ReadFeatureConfig, ReadFeatureEncoder
from ctdna_bert.readprep.schema import MethylatedReadRecord


class FakeBismarkRead:
    def __init__(self):
        self.query_name = "read-1"
        self.reference_name = "chr1"
        self.reference_start = 100
        self.reference_end = 108
        self.cigarstring = "8M"
        self.is_reverse = False
        self.is_read1 = True
        self.is_duplicate = False
        self.mapping_quality = 60
        self.flag = 99

    def get_tag(self, tag):
        if tag != "XM":
            raise KeyError(tag)
        return ".Z..z..."


class BamToArrowPipelineTests(unittest.TestCase):
    def test_synthetic_bam_streams_through_reference_features_and_arrow(self):
        try:
            import pyarrow as pa
            import pysam
        except ModuleNotFoundError:
            self.skipTest("pyarrow and pysam are needed for the synthetic BAM integration test")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            reference = root / "reference.fa"
            reference.write_text(">chr1\n" + "A" * 100 + "ACGTCGAA" * 3 + "\n", encoding="utf-8")
            pysam.faidx(str(reference))
            bam_path = root / "reads.bam"
            header = {"HD": {"VN": "1.0"}, "SQ": [{"SN": "chr1", "LN": 124}]}
            with pysam.AlignmentFile(str(bam_path), "wb", header=header) as bam:
                for index in range(3):
                    read = pysam.AlignedSegment()
                    read.query_name = f"read-{index}"
                    read.query_sequence = "ACGTCGAA"
                    read.flag = 99
                    read.reference_id = 0
                    read.reference_start = 100 + index * 8
                    read.mapping_quality = 60
                    read.cigarstring = "8M"
                    read.query_qualities = pysam.qualitystring_to_array("IIIIIIII")
                    read.set_tag("XM", ".Z..z...")
                    bam.write(read)

            records = iter_records_from_bismark_bam(
                bam_path, sample_id="sample-A", group="Tumor", reference_fasta=reference, limit=2,
            )
            rows = iter_encode_records(records, max_length=12, label_to_id={"Tumor": 1})
            result = write_read_dataset(rows, ReadDatasetBuildConfig(root / "dataset", batch_size=1))
            with pa.ipc.open_file(str(result.arrow_path)) as reader:
                written = reader.read_all().to_pylist()
            self.assertEqual(result.row_count, 2)
            self.assertEqual([row["read_id"] for row in written], ["read-0/1", "read-1/1"])
            self.assertEqual([row["labels"] for row in written], [1, 1])
            self.assertEqual([row["alpha_values"] for row in written], [0.5, 0.5])

    def test_cigar_projection_removes_insertions_and_expands_deletions(self):
        self.assertEqual(parse_cigar("2M1I2M1D1M"), [("M", 2), ("I", 1), ("M", 2), ("D", 1), ("M", 1)])
        self.assertEqual(project_query_string_to_reference("abCdef", "2M1I2M1D1M"), "abdeDf")

    def test_bismark_extractor_converts_xm_tags_to_formal_read_record(self):
        extractor = BismarkReadExtractor(min_cpgs=1)

        record = extractor.record_from_alignment(
            FakeBismarkRead(),
            reference_sequence="ACGTCGAA",
            sample_id="sample-A",
            group="Tumor",
        )

        self.assertIsNotNone(record)
        self.assertEqual(record.sample_id, "sample-A")
        self.assertEqual(record.chrom, "chr1")
        self.assertEqual(record.start, 100)
        self.assertEqual(record.end, 108)
        self.assertEqual(record.strand, "+")
        self.assertEqual(record.sequence, "ACGTCGAA")
        self.assertEqual(record.methylation, "01000000")
        self.assertEqual(record.cpg_count, 2)
        self.assertEqual(record.methylated_cpg_count, 1)
        self.assertAlmostEqual(record.alpha_value, 0.5)
        self.assertEqual(record.terminal_context, "GTCGAA")

    def test_feature_encoder_creates_hf_style_columns(self):
        record = MethylatedReadRecord(
            sample_id="sample-A",
            read_id="read-1",
            chrom="chr1",
            start=100,
            end=108,
            strand="+",
            sequence="ACGTCGAA",
            methylation="01000000",
            terminal_context="GTCGAA",
            group="Tumor",
            mapping_quality=60,
        )
        encoder = ReadFeatureEncoder(ReadFeatureConfig(max_length=12, label_to_id={"Normal": 0, "Tumor": 1}))

        features = encoder.encode(record)

        self.assertEqual(features["seqnames"], "chr1")
        self.assertEqual(features["strand"], 0)
        self.assertEqual(features["end_positions"], 108)
        self.assertEqual(features["alpha_values"], 0.5)
        self.assertEqual(features["labels"], 1)
        self.assertEqual(features["tokens"][:3], ["[CLS]", "A", "MG"])
        self.assertEqual(features["input_ids"], [1, 5, 4096, 480, 2, 41, 25, 2, 3, 3, 3, 3])
        self.assertEqual(len(features["input_ids"]), 12)
        self.assertEqual(len(features["attention_mask"]), 12)
        self.assertEqual(features["attention_mask"].count(1), 8)

    def test_arrow_manifest_and_optional_writer_describe_dataset(self):
        record = MethylatedReadRecord(
            sample_id="sample-A",
            read_id="read-1",
            chrom="chr1",
            start=100,
            end=108,
            strand="+",
            sequence="ACGTCGAA",
            methylation="01000000",
            terminal_context="GTCGAA",
            group="Tumor",
        )
        encoder = ReadFeatureEncoder(ReadFeatureConfig(max_length=12, label_to_id={"Tumor": 1}))
        rows = [encoder.encode(record)]

        manifest = build_dataset_manifest(rows, split="train", source="unit-test")
        self.assertEqual(manifest["row_count"], 1)
        self.assertEqual(manifest["split"], "train")
        self.assertEqual(manifest["source"], "unit-test")
        self.assertIn("input_ids", manifest["columns"])

        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ArrowDatasetWriter(Path(tmpdir), split="train")
            try:
                result = writer.write(rows, source="unit-test")
            except RuntimeError as exc:
                self.assertIn("pyarrow", str(exc))
            else:
                self.assertTrue(result.arrow_path.exists())
                self.assertTrue(result.manifest_path.exists())


if __name__ == "__main__":
    unittest.main()
