import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from ctdna_bert.readprep.cli import main

READS_CSV = (
    "read_id,chrom,start,end,sequence,methylation,group\n"
    "r1,chr1,10,14,ACGA,0100,Tumor\n"
    "r2,chr1,20,24,CGAC,1000,Tumor\n"
)


class ReadprepCliTests(unittest.TestCase):
    def run_cli(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            main(arguments)
        return json.loads(stdout.getvalue())

    def assert_cli_error(self, arguments, text):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit) as error:
                main(arguments)
        self.assertNotEqual(error.exception.code, 0)
        self.assertIn(text, stderr.getvalue())

    def test_workdir_resolves_input_config_labels_and_outputs_for_real_arrow_build(self):
        try:
            import pyarrow as pa
        except ModuleNotFoundError:
            self.skipTest("pyarrow is unavailable")
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "reads.csv").write_text(READS_CSV, encoding="utf-8")
            (root / "labels.json").write_text('{"Tumor": 3}', encoding="utf-8")
            (root / "settings.json").write_text(json.dumps({
                "read_max_length": 7,
                "read_dataset_builder": {"default_split": "validation", "default_writer": "arrow"},
            }), encoding="utf-8")
            result = self.run_cli([
                "--workdir", str(root), "--config", "settings.json", "--records-csv", "reads.csv",
                "--label-map", "labels.json", "--output-dir", "built", "--batch-size", "1",
                "--emit-manifest", "reports/result.json",
            ])
            self.assertEqual(result["config"], str(root / "settings.json"))
            self.assertEqual(result["row_count"], 2)
            self.assertEqual(result["dataset_path"], str(root / "built/validation.arrow"))
            self.assertEqual(json.loads((root / "reports/result.json").read_text()), result)
            with pa.ipc.open_file(result["dataset_path"]) as reader:
                rows = reader.read_all().to_pylist()
            self.assertEqual([row["labels"] for row in rows], [3, 3])
            self.assertEqual([len(row["input_ids"]) for row in rows], [7, 7])

    def test_default_config_is_loaded_and_cli_options_take_precedence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            config_path = root / "configs/pipelines/publication_pipeline.json"
            config_path.parent.mkdir(parents=True)
            config_path.write_text(json.dumps({
                "read_max_length": 9,
                "read_dataset_builder": {"default_split": "validation", "default_writer": "hf-dataset"},
            }), encoding="utf-8")
            plan = self.run_cli(["--workdir", str(root), "--dry-run"])
            self.assertEqual(plan["config"], str(config_path))
            self.assertEqual((plan["max_length"], plan["split"], plan["writer"]), (9, "validation", "hf-dataset"))
            plan = self.run_cli([
                "--workdir", str(root), "--dry-run", "--max-length", "4", "--split", "test", "--writer", "arrow",
            ])
            self.assertEqual((plan["max_length"], plan["split"], plan["writer"]), (4, "test", "arrow"))

    def test_no_config_reports_none_instead_of_claiming_a_missing_file_was_loaded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = self.run_cli(["--workdir", tmpdir, "--dry-run"])
            self.assertIsNone(plan["config"])
            self.assertEqual(plan["max_length"], 64)
            self.assertEqual(plan["output_dir"], str(Path(tmpdir).resolve() / "outputs/read_datasets"))
            self.assert_cli_error(["--workdir", tmpdir, "--config", "missing.json", "--dry-run"], "missing.json")

    def test_tsv_and_explicit_delimiters_accept_utf8_bom(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            table = root / "reads.tsv"
            table.write_text(READS_CSV.replace(",", "\t"), encoding="utf-8-sig")
            result = self.run_cli(["--workdir", tmpdir, "--records-csv", table.name, "--dry-run"])
            self.assertEqual(result["row_count"], 2)
            self.assertEqual(result["columns"][0], "sample_id")
            table.rename(root / "reads.txt")
            result = self.run_cli(["--workdir", tmpdir, "--records-csv", "reads.txt",
                                   "--delimiter", "tab", "--dry-run"])
            self.assertEqual(result["row_count"], 2)
            with gzip.open(root / "reads.tsv.gz", "wt", encoding="utf-8-sig") as handle:
                handle.write(READS_CSV.replace(",", "\t"))
            result = self.run_cli(["--workdir", tmpdir, "--records-csv", "reads.tsv.gz", "--dry-run"])
            self.assertEqual(result["row_count"], 2)

    def test_conflicting_bam_csv_and_bam_without_reference_fail_early(self):
        self.assert_cli_error(["--bam", "reads.bam", "--records-csv", "reads.csv", "--dry-run"], "not allowed")
        self.assert_cli_error(["--bam", "reads.bam", "--dry-run"], "requires --reference-fasta")

    def test_invalid_lengths_thresholds_limit_batch_size_and_split_are_rejected(self):
        cases = [
            (["--max-length", "0"], "max_length"),
            (["--min-cpgs", "-1"], "min_cpgs"),
            (["--limit", "0"], "limit"),
            (["--batch-size", "0"], "batch_size"),
            (["--split", "../outside"], "split"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for options, message in cases:
                with self.subTest(options=options):
                    self.assert_cli_error(["--workdir", tmpdir, "--dry-run", *options], message)

    def test_malformed_label_map_never_silently_coerces_ids(self):
        invalid_maps = [
            "[]", '{"Tumor": "1"}', '{"Tumor": 1.5}', '{"Tumor": true}', '{"Tumor": -1}',
            '{"": 1}', '{"Tumor": 1, "Tumor": 2}',
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "labels.json"
            for text in invalid_maps:
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    self.assert_cli_error(["--workdir", tmpdir, "--label-map", "labels.json", "--dry-run"], "label")

    def test_existing_report_or_dataset_is_protected_before_any_build(self):
        for output_name in ("report.json", "built/train.arrow", "built/train.manifest.json"):
            with self.subTest(output=output_name), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir).resolve()
                (root / "reads.csv").write_text(READS_CSV, encoding="utf-8")
                sentinel = root / output_name
                sentinel.parent.mkdir(parents=True, exist_ok=True)
                sentinel.write_text("keep", encoding="utf-8")
                self.assert_cli_error([
                    "--workdir", tmpdir, "--records-csv", "reads.csv", "--output-dir", "built",
                    "--emit-manifest", "report.json",
                ], "Output already exists")
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
                existing_build_outputs = list((root / "built").iterdir()) if (root / "built").exists() else []
                self.assertEqual(existing_build_outputs, [] if output_name == "report.json" else [sentinel])

    def test_report_cannot_collide_with_dataset_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "reads.csv").write_text(READS_CSV, encoding="utf-8")
            self.assert_cli_error([
                "--workdir", tmpdir, "--records-csv", "reads.csv", "--output-dir", "built",
                "--emit-manifest", "built/train.arrow",
            ], "conflicts")
            self.assertFalse((root / "built").exists())

    def test_dry_run_summarizes_input_without_creating_dataset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "reads.csv").write_text(READS_CSV, encoding="utf-8")
            manifest = self.run_cli([
                "--workdir", tmpdir, "--records-csv", "reads.csv", "--output-dir", "built", "--dry-run",
                "--emit-manifest", "report.json",
            ])
            self.assertEqual(manifest["row_count"], 2)
            self.assertEqual(manifest["sample_count"], 1)
            self.assertEqual(manifest["label_distribution"], {"Tumor": 2})
            self.assertFalse((root / "built").exists())
            self.assertTrue((root / "report.json").is_file())

    def test_bad_input_during_build_leaves_no_partial_dataset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "reads.csv").write_text(READS_CSV + "bad,chr1,30,34,ACGA,0,Tumor\n", encoding="utf-8")
            self.assert_cli_error([
                "--workdir", tmpdir, "--records-csv", "reads.csv", "--output-dir", "built", "--batch-size", "1",
            ], "equal length")
            self.assertEqual(list((root / "built").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
