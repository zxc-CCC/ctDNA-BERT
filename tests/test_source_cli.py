import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ctdna_bert import __version__
from ctdna_bert.resources import main as resources_main

ROOT = Path(__file__).resolve().parents[1]


class SourceCliTests(unittest.TestCase):
    def run_cli(self, *arguments):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        return subprocess.run([sys.executable, "-B", str(ROOT / "ctdna-bert"), *arguments],
                              cwd=tempfile.gettempdir(), env=environment, capture_output=True, text=True)

    def test_extracted_checkout_runs_from_another_directory_without_site_packages(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkout = directory / "source checkout with spaces"
            checkout.mkdir()
            shutil.copy2(ROOT / "ctdna-bert", checkout / "ctdna-bert")
            for name in ("src", "resources", "configs"):
                shutil.copytree(ROOT / name, checkout / name, ignore=shutil.ignore_patterns("__pycache__"))
            environment = dict(os.environ)
            environment.pop("PYTHONPATH", None)
            command = [sys.executable, "-S", "-B", str(checkout / "ctdna-bert")]
            help_page = subprocess.run([*command, "--help"], cwd=directory, env=environment,
                                       capture_output=True, text=True)
            self.assertEqual(help_page.returncode, 0, help_page.stderr)
            self.assertIn(f"ctDNA-BERT {__version__}", help_page.stdout)
            self.assertIn("python ctdna-bert score --help", help_page.stdout)
            resources = subprocess.run([*command, "resources"], cwd=directory, env=environment,
                                       capture_output=True, text=True)
            self.assertEqual(resources.returncode, 0, resources.stderr)
            paths = json.loads(resources.stdout)
            self.assertEqual(Path(paths["tokenizer"]).resolve(), (checkout / "resources/tokenizer").resolve())
            self.assertEqual(Path(paths["model_config"]).resolve(), (checkout / "configs/models/bert_base.json").resolve())
            shutil.rmtree(checkout / "resources/tokenizer")
            missing = subprocess.run([*command, "resources"], cwd=directory, env=environment,
                                     capture_output=True, text=True)
            self.assertEqual(missing.returncode, 2)
            self.assertEqual(missing.stdout, "")
            self.assertIn("repository tokenizer was not found", missing.stderr)

    def test_version_help_and_unknown_command(self):
        result = self.run_cli("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), f"ctdna-bert {__version__}")
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("finetune-xenograft", result.stdout)
        self.assertIn("resources", result.stdout)
        self.assertEqual(self.run_cli("unknown-workflow").returncode, 2)

    def test_training_stage_dispatch_preserves_stage_and_user_options(self):
        for command, stage in [("pretrain", "mlm"), ("finetune-tissue", "tissue"),
                               ("finetune-xenograft", "xenograft")]:
            with self.subTest(command=command):
                result = self.run_cli(command, "--dry-run", "--seed", "123", "--batch-size", "7")
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual(report["stage"], stage)
                self.assertEqual(report["parameters"]["seed"], 123)
                self.assertEqual(report["parameters"]["batch_size"], 7)
                self.assertFalse(report["inputs_checked"])

    def test_subcommand_help_and_nontraining_dispatch(self):
        commands = ["build-dataset", "mix-bams", "separate-species", "filter-blacklist", "register-checkpoint",
                    "score", "aggregate", "stage-i", "benchmark", "attention"]
        for command in commands:
            with self.subTest(command=command):
                result = self.run_cli(command, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--dry-run", result.stdout)
                result = self.run_cli(command, "--dry-run")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIsInstance(json.loads(result.stdout), dict)
        for option in ("--score-class", "--tumor-label"):
            result = self.run_cli("score", "--dry-run", option, "class_A")
            self.assertEqual(json.loads(result.stdout)["parameters"]["score_class"], "class_A")
        result = self.run_cli("score", "--dry-run", "--score-class", "class_A", "--tumor-label", "class_B")
        self.assertEqual(result.returncode, 2)

    def test_model_selection_has_no_default_and_preserves_user_paths(self):
        result = self.run_cli("register-checkpoint", "--dry-run")
        report = json.loads(result.stdout)
        self.assertIsNone(report["parameters"]["checkpoint"])
        self.assertIsNone(report["parameters"]["config"])
        result = self.run_cli("register-checkpoint", "--checkpoint", "my models/custom.safetensors",
                              "--config", "my configs/classifier.json", "--dry-run")
        report = json.loads(result.stdout)
        self.assertEqual(report["parameters"]["checkpoint"], "my models/custom.safetensors")
        self.assertEqual(report["parameters"]["config"], "my configs/classifier.json")
        self.assertIsNone(json.loads(self.run_cli("score", "--dry-run").stdout)["parameters"]["checkpoint"])
        self.assertEqual(self.run_cli("register-checkpoint", "--output-dir", "unused").returncode, 2)

    def test_existing_mhapx_input_builds_encoded_dataset_without_rewriting_inputs(self):
        try:
            import pyarrow.ipc
            import pysam  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("pyarrow and pysam are required for input-format integration")

        examples = ROOT / "examples/mhapx"
        inputs = [examples / name for name in ("records_v2.mhapx", "reference.fa", "reference.fa.fai")]
        original = {path: path.read_bytes() for path in inputs}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "dataset"
            result = self.run_cli("build-dataset", "--mhapx", str(inputs[0]),
                                  "--reference-fasta", str(inputs[1]),
                                  "--mhapx-coordinates", "one-based-inclusive",
                                  "--sample-id", "example", "--output-dir", str(output))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["row_count"], 5)
            with pyarrow.ipc.open_file(output / "train.arrow") as reader:
                self.assertEqual(reader.read_all().num_rows, 5)
            self.assertEqual({path.name for path in output.iterdir()}, {"train.arrow", "train.manifest.json"})
            self.assertEqual({path: path.read_bytes() for path in inputs}, original)

    def test_resource_export_copies_originals_and_protects_existing_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "exported resources"
            with redirect_stdout(io.StringIO()) as stream:
                resources_main(["--output-dir", str(output)])
            result = json.loads(stream.getvalue())
            tokenizer = Path(result["tokenizer"])
            config = Path(result["model_config"])
            self.assertEqual((tokenizer / "tokenizer.json").read_bytes(),
                             (ROOT / "resources/tokenizer/tokenizer.json").read_bytes())
            self.assertEqual(config.name, "bert_base.json")
            self.assertEqual(json.loads(config.read_text())["model_type"], "bert")
            self.assertNotIn("label2id", json.loads(config.read_text()))
            self.assertNotIn("id2label", json.loads(config.read_text()))
            self.assertEqual(result["model_config_role"], "architecture_template")
            self.assertIsNone(result["checkpoint"])
            self.assertFalse(result["model_weights_included"])
            result = self.run_cli("resources", "--output-dir", str(output))
            self.assertEqual(result.returncode, 2)
            self.assertIn("overwrite", result.stderr)
            self.assertTrue(config.is_file())


if __name__ == "__main__":
    unittest.main()
