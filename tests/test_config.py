from pathlib import Path
import unittest

from ctdna_bert.config import load_environment_config


ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_training_environment_config_uses_public_conda_env_name(self):
        config = load_environment_config(ROOT / "configs" / "environments" / "ctdna_training.json")

        self.assertEqual(config.name, "ctdna_training")
        self.assertEqual(config.conda_env, "ctdna_training")
        self.assertEqual(config.role, "training")
        self.assertIn("train_mlm", config.entrypoints)

    def test_analysis_environment_config_uses_public_conda_env_name(self):
        config = load_environment_config(ROOT / "configs" / "environments" / "ctdna_analysis.json")

        self.assertEqual(config.name, "ctdna_analysis")
        self.assertEqual(config.conda_env, "ctdna_analysis")
        self.assertEqual(config.role, "analysis")
        self.assertIn("stage_i", config.entrypoints)
