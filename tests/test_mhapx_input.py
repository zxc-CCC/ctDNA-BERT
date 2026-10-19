import gzip
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ctdna_bert.readprep.cli import main
from ctdna_bert.readprep.mhapx import MhapxDatasetSource, iter_mhapx_entries

BIO_DATA = all(importlib.util.find_spec(package) is not None for package in ("pysam", "pyarrow"))


class MhapxParsingTests(unittest.TestCase):
    def test_plain_and_gzip_preserve_counts_offsets_and_annotation_columns(self):
        text = "# fixture\nchr1\t5\t13\t101\t3\t-\t7\t9\tPE_MERGED_OVERLAP\tE/N\n"
        with tempfile.TemporaryDirectory() as temporary:
            for compressed in (False, True):
                path = Path(temporary) / ("input.mhapx.gz" if compressed else "input.mhapx")
                opener = gzip.open if compressed else open
                with opener(path, "wt") as output:
                    output.write(text)
                entry = list(iter_mhapx_entries(path))[0]
                self.assertEqual((entry.first_cpg, entry.last_cpg, entry.haplotype, entry.count, entry.strand),
                                 (5, 13, "101", 3, "-"))
                self.assertEqual(entry.source_line, 2)
                self.assertEqual((entry.start_offset, entry.end_offset), (7, 9))
                self.assertEqual((entry.layout, entry.record_status, entry.boundary_provenance, entry.end_status),
                                 ("v1", "PE_MERGED_OVERLAP", "", "E/N"))

    def test_v1_and_v2_layouts_are_distinguished_by_column_ten(self):
        rows = {
            "chr1\t5\t13\t101\t1\t+\t0\t2\tSE": ("v1", "SE", "", ""),
            "chr1\t5\t13\t101\t1\t+\t0\t2\tSE\tE/N": ("v1", "SE", "", "E/N"),
            "chr1\t5\t13\t101\t1\t+\t0\t2\tPE_MERGED_OVERLAP\tP/P": ("v2", "PE_MERGED_OVERLAP", "P/P", ""),
            "chr1\t5\t13\t101\t1\t-\t0\t2\tSE\tI/P\tN/E": ("v2", "SE", "I/P", "N/E"),
            "chr1\t5\t13\t101\t1\t+\t0\t2": ("offsets", "", "", ""),
            "chr1\t5\t13\t101\t1\t+": ("mhap", "", "", ""),
        }
        with tempfile.TemporaryDirectory() as temporary:
            for compressed in (False, True):
                path = Path(temporary) / ("layouts.mhapx.gz" if compressed else "layouts.mhapx")
                opener = gzip.open if compressed else open
                with opener(path, "wt") as output:
                    output.write("\n".join(rows) + "\n")
                entries = list(iter_mhapx_entries(path))
                with self.subTest(compressed=compressed):
                    self.assertEqual([(entry.layout, entry.record_status, entry.boundary_provenance, entry.end_status)
                                      for entry in entries], list(rows.values()))

    def test_invalid_states_counts_and_columns_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.mhapx"
            for row in ("chr1\t5\t13\t10.\t1\t+", "chr1\t5\t13\t101\t0\t+",
                        "chr1\t13\t5\t101\t1\t+", "chr1\t5\t13\t101\t1\t+\textra",
                        "chr1\t5\t13\t101\t1\t+\t-1\t2", "chr1\t5\t13\t101\t1\t+\t1\tbad",
                        "chr1\t5\t13\t101\t1\t+\t0\t2\tSPLIT\tE/N",
                        "chr1\t5\t13\t101\t1\t+\t0\t2\tSE\tE/X",
                        "chr1\t5\t13\t101\t1\t+\t0\t2\tSE\tE/N\tE/N",
                        "chr1\t5\t13\t101\t1\t+\t0\t2\tSE\tP/I\tE/N\textra"):
                path.write_text(row + "\n")
                with self.subTest(row=row), self.assertRaises(ValueError):
                    list(iter_mhapx_entries(path))


@unittest.skipUnless(BIO_DATA, "pysam and pyarrow are required")
class MhapxDatasetTests(unittest.TestCase):
    def test_bundled_example_produces_five_observations_on_both_strands(self):
        examples = Path(__file__).resolve().parents[1] / "examples/mhapx"
        for filename in ("records.mhapx", "records_v2.mhapx"):
            with self.subTest(filename=filename):
                source = MhapxDatasetSource(examples / filename, examples / "reference.fa",
                                            coordinates="one-based-inclusive", sample_id="example")
                rows = list(source)
                self.assertEqual(len(rows), 5)
                self.assertEqual({row["strand"] for row in rows}, {0, 1})
                self.assertTrue(all(row["retained_cpg_count"] == row["source_cpg_count"] for row in rows))

    def fixture(self, root):
        import pysam

        fasta = root / "reference.fa"
        fasta.write_text(">chr1\nAAAACGTTACGACGTTAAAA\n")
        pysam.faidx(str(fasta))
        path = root / "sample.mhapx.gz"
        with gzip.open(path, "wt") as output:
            output.write("# fixture\nchr1\t5\t13\t101\t3\t+\t0\t2\tSE\tE/N\n"
                         "chr1\t5\t13\t110\t2\t-\t1\t2\tPE_MERGED_OVERLAP\tE/E\n")
        return path, fasta

    def source(self, path, fasta, **options):
        options.setdefault("window", "cpg-span")
        return MhapxDatasetSource(path, fasta, coordinates="one-based-inclusive", sample_id="synthetic",
                                 group="class_A", label_to_id={"class_A": 0, "class_B": 1}, **options)

    def test_count_expansion_keeps_methylation_on_both_strands_without_inventing_terminal(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, fasta = self.fixture(Path(temporary))
            source = self.source(path, fasta)
            rows = list(source)
            self.assertEqual(len(rows), 5)
            self.assertEqual(len({row["read_id"] for row in rows}), 5)
            self.assertEqual(rows[0]["modified_seq"], "MGTTACGAMG")
            self.assertIn("GM", rows[-1]["modified_seq"])
            self.assertTrue(all(row["labels"] == 0 and row["alpha_values"] == 2 / 3 for row in rows))
            self.assertTrue(all(row["end_f"] == "" and row["terminal_token_count"] == 0 for row in rows))
            self.assertTrue(all(set(row["token_type_ids"]) == {0} for row in rows))
            self.assertEqual(rows[0]["mhapx_start_offset"], 0)
            self.assertEqual((rows[0]["mhapx_record_status"], rows[0]["mhapx_end_status"]), ("SE", "E/N"))
            self.assertEqual((rows[-1]["mhapx_layout"], rows[-1]["mhapx_boundary_provenance"]), ("v1", ""))
            self.assertEqual(source.metadata["source_records_read"], 2)
            self.assertEqual(source.metadata["source_count_read"], 5)
            self.assertEqual(source.metadata["observations_emitted"], 5)

    def test_real_fragment_bounds_restore_the_paired_terminal_and_expand_same_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, fasta = self.fixture(root)
            bounds = root / "bounds.tsv"
            bounds.write_text("source_line\tchrom\tstart\tend\n2\tchr1\t2\t18\n3\tchr1\t2\t18\n")
            source = self.source(path, fasta, bounds=bounds)
            rows = list(source)
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(row["terminal_context_available"] for row in rows))
            self.assertTrue(all(row["end_f"] and row["terminal_token_count"] > 0 for row in rows))
            self.assertTrue(all(1 in row["token_type_ids"] for row in rows))
            self.assertEqual((rows[0]["start"], rows[0]["end"]), (2, 18))
            self.assertEqual(rows[0]["end_f"], "MGTTAA")

    def test_default_column_offsets_extend_window_bounds(self):
        # mhapx: fragment_start = start - column 7 and fragment_end = end + column 8 (1-based inclusive).
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, fasta = self.fixture(root)
            source = MhapxDatasetSource(path, fasta, coordinates="one-based-inclusive", sample_id="s")
            rows = list(source)
            self.assertEqual(len(rows), 5)
            self.assertEqual((rows[0]["start"], rows[0]["end"]), (4, 15))
            self.assertEqual(rows[0]["modified_seq"], "MGTTACGAMGT")
            self.assertEqual(rows[0]["end_f"], "CGAMGT")
            self.assertEqual((rows[0]["source_cpg_count"], rows[0]["retained_cpg_count"]), (3, 3))
            self.assertEqual(rows[0]["alpha_values"], 2 / 3)
            self.assertEqual((rows[-1]["start"], rows[-1]["end"]), (3, 15))
            self.assertEqual(rows[-1]["modified_seq"], "TGCAGMATTGMA")
            self.assertEqual(rows[-1]["end_f"], "ATTGMA")
            self.assertEqual(rows[-1]["alpha_values"], 2 / 3)
            self.assertTrue(all(row["uncalled_cpg_count"] == 0 for row in rows))
            self.assertTrue(all(row["terminal_context_available"] and row["terminal_token_count"] > 0 for row in rows))
            self.assertEqual(source.metadata["representation"], "column_offset_window")
            self.assertEqual(source.metadata["layouts"], {"v1": 2})

    def test_example_offsets_extend_outward_and_retain_all_seven_calls(self):
        import pysam

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Synthetic reference at the example coordinates, independent of a genome download.
            bases = ["A"] * 10600
            for position in (10497, 10510, 10525, 10542, 10550, 10563, 10579):
                bases[position - 1:position + 1] = "CG"
            fasta = root / "reference.fa"
            fasta.write_text(">chr1\n" + "".join(bases) + "\n")
            pysam.faidx(str(fasta))
            path = root / "example.mhapx"
            path.write_text("chr1\t10497\t10579\t1111111\t1\t-\t1\t9\tPE_SINGLETON\tE/E\n")
            row = list(self.source(path, fasta, window="column-offsets", min_cpgs=7))[0]
            self.assertEqual((row["start"], row["end"]), (10495, 10588))
            self.assertEqual((row["source_cpg_count"], row["retained_cpg_count"]), (7, 7))
            self.assertEqual(row["modified_seq"].count("GM"), 7)
            self.assertEqual(row["alpha_values"], 1.0)

    def test_uncalled_cpgs_in_offset_window_are_unmarked_or_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fasta = self.fixture(root)
            path = root / "uncalled.mhapx"
            path.write_text("chr1\t10\t13\t01\t1\t+\t5\t2\tSE\tE/N\n")
            source = self.source(path, fasta, window="column-offsets")
            row = list(source)[0]
            self.assertEqual((row["start"], row["end"]), (4, 15))
            self.assertEqual(row["modified_seq"], "CGTTACGAMGT")
            self.assertEqual((row["retained_cpg_count"], row["uncalled_cpg_count"]), (2, 1))
            self.assertEqual(row["alpha_values"], 0.5)
            self.assertEqual(source.metadata["records_with_uncalled_cpgs"], 1)
            self.assertEqual(source.metadata["uncalled_cpg_policy"], "unmarked")
            with self.assertRaisesRegex(ValueError, "uncalled CpG"):
                list(self.source(path, fasta, window="column-offsets", uncalled_cpgs="reject"))

    def test_last_cytosine_call_is_retained_when_its_g_is_outside_window(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, fasta = self.fixture(root)
            path = root / "edge.mhapx"
            path.write_text("chr1\t5\t13\t101\t1\t+\t0\t0\n")
            row = list(self.source(path, fasta, window="column-offsets"))[0]
            self.assertEqual((row["start"], row["end"]), (4, 13))
            self.assertEqual(row["modified_seq"], "MGTTACGAM")
            self.assertTrue(row["end_f"].endswith("M"))
            self.assertEqual(row["retained_cpg_count"], 3)
            self.assertEqual(row["alpha_values"], 2 / 3)

    def test_invalid_offsets_and_missing_columns_fail_without_fabricating_bounds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fasta = self.fixture(root)
            path = root / "bad-window.mhapx"
            path.write_text("chr1\t5\t13\t101\t1\t+\t5\t4\n")
            with self.assertRaisesRegex(ValueError, "outside the supplied reference"):
                list(self.source(path, fasta, window="column-offsets"))
            path.write_text("chr1\t5\t13\t101\t1\t+\n")
            with self.assertRaisesRegex(ValueError, "require columns 7 and 8"):
                list(self.source(path, fasta, window="column-offsets"))
            self.assertEqual(len(list(self.source(path, fasta))), 1)

    def test_cpg_filter_uses_retained_calls_and_zero_based_coordinates_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, fasta = self.fixture(root)
            source = self.source(path, fasta, window="column-offsets", min_cpgs=3)
            rows = list(source)
            self.assertEqual(len(rows), 5)
            self.assertEqual(source.metadata["filtered_source_count"], 0)
            path = root / "zero.mhapx"
            path.write_text("chr1\t4\t12\t101\t3\t+\t0\t2\n")
            zero = list(MhapxDatasetSource(path, fasta, coordinates="zero-based-inclusive", sample_id="synthetic",
                                          group="class_A", label_to_id={"class_A": 0, "class_B": 1}))
            for key in ("start", "end", "modified_seq", "end_f", "input_ids", "alpha_values"):
                self.assertEqual(rows[0][key], zero[0][key])

    def test_expanded_limit_and_cpg_filter_have_explicit_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, fasta = self.fixture(Path(temporary))
            source = self.source(path, fasta, limit=2)
            self.assertEqual(len(list(source)), 2)
            self.assertEqual(source.metadata["source_count_read"], 3)
            self.assertTrue(source.metadata["limit_reached"])
            filtered = self.source(path, fasta, min_cpgs=4)
            self.assertEqual(list(filtered), [])
            self.assertEqual(filtered.metadata["filtered_source_count"], 5)

    def test_reference_or_boundary_mismatch_fails_instead_of_shifting_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, fasta = self.fixture(root)
            source = MhapxDatasetSource(path, fasta, coordinates="zero-based-inclusive", sample_id="s")
            with self.assertRaisesRegex(ValueError, "coordinate convention"):
                list(source)
            bounds = root / "bounds.tsv"
            bounds.write_text("source_line\tchrom\tstart\tend\n2\tchr1\t2\t10\n3\tchr1\t2\t18\n")
            with self.assertRaisesRegex(ValueError, "enclose all CpG"):
                list(self.source(path, fasta, bounds=bounds))

    def test_cli_builds_arrow_with_persisted_input_representation_and_count_metadata(self):
        import pyarrow.ipc

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, fasta = self.fixture(root)
            arguments = ["--mhapx", str(path), "--reference-fasta", str(fasta),
                         "--mhapx-coordinates", "one-based-inclusive", "--sample-id", "s",
                         "--output-dir", str(root / "dataset"), "--batch-size", "2"]
            with redirect_stdout(io.StringIO()) as stream:
                main(arguments)
            result = json.loads(stream.getvalue())
            self.assertEqual(result["row_count"], 5)
            manifest = json.loads((root / "dataset/train.manifest.json").read_text())
            self.assertEqual(manifest["input_metadata"]["observations_emitted"], 5)
            self.assertTrue(manifest["input_metadata"]["terminal_context_available"])
            self.assertEqual(manifest["input_metadata"]["representation"], "column_offset_window")
            with pyarrow.ipc.open_file(root / "dataset/train.arrow") as reader:
                self.assertEqual(reader.read_all().num_rows, 5)
            original = (root / "dataset/train.arrow").read_bytes()
            with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
                main(arguments)
            self.assertEqual((root / "dataset/train.arrow").read_bytes(), original)

    def test_cli_preserves_v1_v2_annotations_without_changing_model_inputs(self):
        import pyarrow.ipc

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fasta = self.fixture(root)
            path = root / "versions.mhapx.gz"
            with gzip.open(path, "wt") as output:
                output.write("chr1\t5\t13\t101\t2\t+\t0\t2\tSE\tE/N\n"
                             "chr1\t5\t13\t101\t2\t+\t0\t2\tPE_SINGLETON\tP/I\n"
                             "chr1\t5\t13\t101\t2\t+\t0\t2\tPE_MERGED_OVERLAP\tU/P\tN/E\n")
            arguments = ["--mhapx", str(path), "--reference-fasta", str(fasta),
                         "--mhapx-coordinates", "one-based-inclusive", "--sample-id", "versions",
                         "--output-dir", str(root / "dataset"), "--batch-size", "1"]
            with redirect_stdout(io.StringIO()):
                main(arguments)
            with pyarrow.ipc.open_file(root / "dataset/train.arrow") as reader:
                rows = reader.read_all().to_pylist()
            self.assertEqual(len(rows), 6)
            annotations = [(row["mhapx_layout"], row["mhapx_record_status"],
                            row["mhapx_boundary_provenance"], row["mhapx_end_status"]) for row in rows]
            self.assertEqual(annotations, [("v1", "SE", "", "E/N")] * 2
                             + [("v2", "PE_SINGLETON", "P/I", "")] * 2
                             + [("v2", "PE_MERGED_OVERLAP", "U/P", "N/E")] * 2)
            for row in rows[1:]:
                for column in ("input_ids", "attention_mask", "token_type_ids", "methylation_state_ids",
                               "modified_seq", "end_f", "alpha_values", "start", "end"):
                    self.assertEqual(rows[0][column], row[column])
            manifest = json.loads((root / "dataset/train.manifest.json").read_text())
            self.assertEqual(manifest["input_metadata"]["layouts"], {"v1": 1, "v2": 2})
            self.assertEqual(manifest["input_metadata"]["observations_emitted"], 6)
