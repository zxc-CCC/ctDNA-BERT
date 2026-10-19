import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ctdna_bert.pipelines.runner import main_for_pipeline, render_pipeline_manifest

ROOT = Path(__file__).resolve().parents[1]
KEY = "01_pretrain_mlm"


class PipelineRunnerTests(unittest.TestCase):
    def write_config(self, directory, payload=None):
        config = directory / "pipeline.json"
        if payload is None:
            payload = {"project": "ctDNA-BERT", "stages": [KEY], "read_max_length": 32}
        config.write_text(json.dumps(payload), encoding="utf-8")
        return config

    def run_cli(self, arguments, cwd):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(ROOT / "src")
        return subprocess.run(
            [sys.executable, "-c", f"from ctdna_bert.pipelines.runner import main_for_pipeline; main_for_pipeline({KEY!r})", *map(str, arguments)],
            cwd=cwd,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_manifest_resolves_config_under_workdir_and_includes_parsed_configuration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir)
            config = self.write_config(workdir)

            # This compatibility planner describes source-checkout scripts.
            # Point it at the fixture checkout even when the library is installed.
            with patch("ctdna_bert.pipelines.runner.REPOSITORY_ROOT", ROOT):
                manifest = render_pipeline_manifest(KEY, config.name, workdir)

            self.assertEqual(manifest["config"], str(config.resolve()))
            self.assertEqual(manifest["workdir"], str(workdir.resolve()))
            self.assertEqual(manifest["configuration"]["read_max_length"], 32)
            self.assertEqual(manifest["implementation_status"], "executable")
            self.assertTrue(manifest["plan_only"])
            self.assertTrue(manifest["entrypoint_exists"])
            self.assertEqual(manifest["entrypoint_path"], str(ROOT / "pipelines" / f"{KEY}.py"))

    def test_manifest_reports_entrypoint_path_for_a_checkout(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            checkout = Path(tmpdir)
            config = self.write_config(checkout)
            with patch("ctdna_bert.pipelines.runner.REPOSITORY_ROOT", checkout):
                manifest = render_pipeline_manifest(KEY, config, checkout)

            self.assertFalse(manifest["entrypoint_exists"])
            self.assertEqual(manifest["entrypoint"], f"pipelines/{KEY}.py")
            self.assertEqual(manifest["entrypoint_path"], str((checkout / "pipelines" / f"{KEY}.py").resolve()))
            self.assertEqual(manifest["role"], "training")

    def test_invalid_configuration_is_rejected_before_a_plan_is_emitted(self):
        invalid_payloads = [
            ([], "JSON object"),
            ({"stages": [KEY]}, "project"),
            ({"project": "ctDNA-BERT"}, "stages"),
            ({"project": "ctDNA-BERT", "stages": [KEY, KEY]}, "duplicate"),
            ({"project": "ctDNA-BERT", "stages": [KEY, 1]}, "stages"),
            ({"project": "ctDNA-BERT", "stages": [KEY, "unregistered_stage"]}, "unknown stage"),
            ({"project": "ctDNA-BERT", "stages": ["06_run_stage_i"]}, "not enabled"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir)
            for payload, message in invalid_payloads:
                with self.subTest(payload=payload):
                    config = self.write_config(workdir, payload)
                    with self.assertRaisesRegex(ValueError, message):
                        render_pipeline_manifest(KEY, config, workdir)

    def test_malformed_json_reports_its_location(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir)
            config = workdir / "pipeline.json"
            config.write_text('{"project":\n invalid}', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, r"line 2, column"):
                render_pipeline_manifest(KEY, config, workdir)

    def test_workdir_must_exist_and_be_a_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir)
            config = self.write_config(workdir)
            for invalid_workdir in [workdir / "missing", config]:
                with self.subTest(workdir=invalid_workdir):
                    with self.assertRaisesRegex(ValueError, "existing directory"):
                        render_pipeline_manifest(KEY, config, invalid_workdir)

    def test_default_config_is_independent_of_the_calling_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = self.run_cli(["--dry-run"], tmpdir)

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(result.stdout)
            # run_cli intentionally imports the source checkout in its child process.
            self.assertEqual(manifest["config"], str(ROOT / "configs/pipelines/publication_pipeline.json"))
            self.assertEqual(manifest["workdir"], str(Path(tmpdir).resolve()))

    def test_cli_resolves_explicit_config_and_manifest_under_workdir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            parent = Path(tmpdir)
            workdir = parent / "work"
            workdir.mkdir()
            config = self.write_config(workdir)

            result = self.run_cli(
                ["--workdir", "work", "--config", config.name, "--emit-manifest", "plans/stage.json", "--dry-run"],
                parent,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(result.stdout)
            saved_manifest = json.loads((workdir / "plans" / "stage.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_manifest, manifest)
            self.assertEqual(manifest["config"], str(config.resolve()))
            self.assertFalse((parent / "plans").exists())

    def test_missing_config_exits_with_a_clear_argument_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = self.run_cli(["--config", "missing.json", "--dry-run"], tmpdir)

            self.assertEqual(result.returncode, 2)
            self.assertIn("missing.json", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_execution_without_dry_run_fails_without_writing_a_manifest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir)
            result = self.run_cli(["--emit-manifest", "plan.json"], workdir)

            self.assertEqual(result.returncode, 2)
            self.assertIn("plan-only", result.stderr)
            self.assertIn("--dry-run", result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertFalse((workdir / "plan.json").exists())

    def test_manifest_cannot_overwrite_configuration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir)
            config = self.write_config(workdir)
            original = config.read_text(encoding="utf-8")
            with patch("sys.stderr"):
                with self.assertRaises(SystemExit) as failure:
                    main_for_pipeline(
                        KEY,
                        ["--config", str(config), "--workdir", str(workdir),
                         "--emit-manifest", config.name, "--dry-run"],
                    )

            self.assertEqual(failure.exception.code, 2)
            self.assertEqual(config.read_text(encoding="utf-8"), original)

    def test_slurm_templates_run_plans_from_checkout_without_an_installation(self):
        templates = [
            ("train_ctdna_training.sbatch", "ctDNA-BERT", KEY),
            ("analyze_ctdna_analysis.sbatch", "ctDNA-BERT", "06_run_stage_i"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            conda = directory / "conda"
            conda.write_text(
                '#!/bin/sh\n'
                '[ "$1" = run ] && [ "$2" = -n ] && [ "$3" = "$CTDNA_TEST_ENV" ] && [ "$4" = python ] || exit 90\n'
                'shift 4\n'
                'exec "$CTDNA_TEST_PYTHON" "$@"\n',
                encoding="utf-8",
            )
            conda.chmod(0o755)
            environment = os.environ.copy()
            environment["CTDNA_BERT_ROOT"] = str(ROOT)
            environment.pop("SLURM_SUBMIT_DIR", None)
            environment.pop("PYTHONPATH", None)
            environment["PATH"] = str(directory) + os.pathsep + environment["PATH"]
            environment["CTDNA_TEST_ROOT"] = str(ROOT)
            environment["CTDNA_TEST_PYTHON"] = sys.executable
            for filename, conda_env, key in templates:
                with self.subTest(template=filename):
                    environment["CTDNA_TEST_ENV"] = conda_env
                    result = subprocess.run(
                        ["bash", str(ROOT / "slurm" / filename), "--dry-run"],
                        cwd=directory,
                        env=environment,
                        capture_output=True,
                        text=True,
                        check=False,
                    )

                    self.assertEqual(result.returncode, 0, result.stderr)
                    manifest = json.loads(result.stdout)
                    self.assertTrue(manifest.get("plan_only", False) or manifest.get("inputs_checked") is False)
