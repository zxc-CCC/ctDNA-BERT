import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from ctdna_bert.models.architecture import (
    ModelStage,
    MultimodalReadBertConfig,
    build_stage_plan,
)
from ctdna_bert.pipelines.registry import PIPELINE_REGISTRY, PipelineRole

ROOT = Path(__file__).resolve().parents[1]


class ModelAndPipelineTests(unittest.TestCase):
    def test_string_enums_preserve_string_and_json_values(self):
        self.assertEqual(str(ModelStage.MLM), "masked_language_modeling")
        self.assertEqual(str(PipelineRole.TRAINING), "training")
        self.assertEqual(json.loads(json.dumps([ModelStage.MLM, PipelineRole.TRAINING])),
                         ["masked_language_modeling", "training"])

    def test_model_and_pipeline_imports_do_not_require_python_311_strenum(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(ROOT / "src")
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import enum; "
                "enum.__dict__.pop('StrEnum', None); "
                "from ctdna_bert.models.architecture import ModelStage; "
                "from ctdna_bert.pipelines.registry import PipelineRole; "
                "assert str(ModelStage.MLM) == 'masked_language_modeling'; "
                "assert str(PipelineRole.TRAINING) == 'training'",
            ],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_multimodal_model_config_captures_methylation_and_terminal_channels(self):
        config = MultimodalReadBertConfig()

        self.assertEqual(config.vocab_size, 4098)
        self.assertEqual(config.max_position_embeddings, 64)
        self.assertIn("methylated_cpg", config.special_token_roles)
        self.assertTrue(config.use_terminal_context)

    def test_multimodal_model_config_projects_to_native_backbone_config(self):
        config = MultimodalReadBertConfig(hidden_size=48, num_attention_heads=6)

        native = config.to_native_config()

        self.assertEqual(native.hidden_size, 48)
        self.assertEqual(native.num_attention_heads, 6)
        self.assertEqual(native.head_size, 8)

    def test_stage_plan_orders_mlm_tissue_and_xenograft_finetuning(self):
        stages = build_stage_plan()

        self.assertEqual([stage.stage for stage in stages], [ModelStage.MLM, ModelStage.TISSUE, ModelStage.XENOGRAFT])
        self.assertEqual(stages[0].environment, "ctdna_training")
        self.assertEqual(stages[-1].primary_metric, "eval_loss")
        self.assertEqual(stages[-1].entrypoint, "pipelines/03_finetune_xenograft.py")
        self.assertIn("fine-tuning", stages[-1].objective)

    def test_pipeline_registry_separates_training_and_analysis_roles(self):
        self.assertEqual(PIPELINE_REGISTRY["01_pretrain_mlm"].role, PipelineRole.TRAINING)
        self.assertEqual(PIPELINE_REGISTRY["06_run_stage_i"].role, PipelineRole.ANALYSIS)
        self.assertEqual(PIPELINE_REGISTRY["06_run_stage_i"].environment, "ctDNA-BERT")

    def test_pipeline_registry_distinguishes_executable_and_plan_only_entrypoints(self):
        executable_keys = set(PIPELINE_REGISTRY)

        for key, spec in PIPELINE_REGISTRY.items():
            with self.subTest(key=key):
                expected_status = "executable" if key in executable_keys else "plan_only"
                self.assertEqual(spec.implementation_status, expected_status)
                self.assertTrue(spec.implementation_notes)
