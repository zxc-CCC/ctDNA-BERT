import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ctdna_bert.config import load_environment_config
from ctdna_bert.models.architecture import ModelStage
from ctdna_bert.pipelines.registry import PIPELINE_REGISTRY
from ctdna_bert.pipelines.runner import render_pipeline_manifest

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = "03_finetune_xenograft"
LEGACY = "03_calibrate_pdx_cdx"


class NamingCompatibilityTests(unittest.TestCase):
    def test_xenograft_stage_retains_serialized_value_and_python_alias(self):
        self.assertIs(ModelStage.PDX_CDX, ModelStage.XENOGRAFT)
        self.assertEqual(ModelStage.XENOGRAFT.value, "xenograft_tumour_background_finetuning")
        self.assertEqual(ModelStage("xenograft_tumour_background_finetuning"), ModelStage.XENOGRAFT)
        self.assertIs(PIPELINE_REGISTRY[LEGACY], PIPELINE_REGISTRY[CANONICAL])
        environment = load_environment_config(ROOT / "configs/environments/ctdna_training.json")
        self.assertEqual(environment.entrypoints["finetune_xenograft"], f"pipelines/{CANONICAL}.py")
        self.assertEqual(environment.entrypoints["calibrate_pdx_cdx"], environment.entrypoints["finetune_xenograft"])

    def test_numbered_training_alias_preserves_options_and_stage(self):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        reports = []
        for key in (CANONICAL, LEGACY):
            result = subprocess.run(
                [sys.executable, str(ROOT / f"pipelines/{key}.py"), "--dry-run", "--seed", "123",
                 "--batch-size", "7", "--init-checkpoint", "selected model", "--label-map", "labels.json"],
                cwd=tempfile.gettempdir(), env=environment, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            reports.append(json.loads(result.stdout))
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[0]["stage"], "xenograft")
        self.assertEqual(reports[0]["parameters"]["init_checkpoint"], "selected model")
        self.assertEqual(reports[0]["parameters"]["label_map"], "labels.json")

    def test_planner_accepts_old_and_new_configurations_but_rejects_duplicate_aliases(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config = directory / "pipeline.json"
            with patch("ctdna_bert.pipelines.runner.REPOSITORY_ROOT", ROOT):
                for configured in (CANONICAL, LEGACY):
                    config.write_text(json.dumps({"project": "ctDNA-BERT", "stages": [configured]}))
                    for requested in (CANONICAL, LEGACY):
                        manifest = render_pipeline_manifest(requested, config, directory)
                        self.assertEqual(manifest["key"], CANONICAL)
                        self.assertEqual(manifest["requested_key"], requested)
                        self.assertEqual(manifest["configuration"]["stages"], [configured])
                        self.assertEqual(manifest["entrypoint"], f"pipelines/{CANONICAL}.py")
                        self.assertTrue(manifest["entrypoint_exists"])
                config.write_text(json.dumps({"project": "ctDNA-BERT", "stages": [CANONICAL, LEGACY]}))
                with self.assertRaisesRegex(ValueError, "duplicate stage"):
                    render_pipeline_manifest(CANONICAL, config, directory)
