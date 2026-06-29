import unittest

from ctdna_bert.models.architecture import (
    ModelStage,
    MultimodalReadBertConfig,
    build_stage_plan,
)
from ctdna_bert.pipelines.registry import PIPELINE_REGISTRY, PipelineRole


class ModelAndPipelineTests(unittest.TestCase):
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

    def test_stage_plan_orders_mlm_tissue_and_xenograft_calibration(self):
        stages = build_stage_plan()

        self.assertEqual([stage.stage for stage in stages], [ModelStage.MLM, ModelStage.TISSUE, ModelStage.PDX_CDX])
        self.assertEqual(stages[0].environment, "ctdna_training")
        self.assertEqual(stages[-1].primary_metric, "tumour_background_auc")

    def test_pipeline_registry_separates_training_and_analysis_roles(self):
        self.assertEqual(PIPELINE_REGISTRY["01_pretrain_mlm"].role, PipelineRole.TRAINING)
        self.assertEqual(PIPELINE_REGISTRY["06_run_stage_i"].role, PipelineRole.ANALYSIS)
        self.assertEqual(PIPELINE_REGISTRY["06_run_stage_i"].environment, "ctdna_analysis")
