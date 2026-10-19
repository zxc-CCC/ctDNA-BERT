import importlib.util
import unittest
from pathlib import Path

import numpy as np

from ctdna_bert.models.native import (
    NATIVE_MODEL_COMPONENTS,
    CtdnaBertBackboneConfig,
    MethylationMaskingCollator,
    NativeBertTopology,
)


class NativeBertTests(unittest.TestCase):
    def test_native_topology_validates_attention_geometry_and_estimates_parameters(self):
        config = CtdnaBertBackboneConfig(
            vocab_size=128,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=16,
        )

        topology = NativeBertTopology.from_config(config)

        self.assertEqual(topology.head_size, 8)
        self.assertEqual(topology.embedding_shape, (128, 32))
        self.assertGreater(topology.estimated_trainable_parameters, 20000)

    def test_native_topology_rejects_invalid_attention_head_layout(self):
        with self.assertRaisesRegex(ValueError, "hidden_size must be divisible"):
            CtdnaBertBackboneConfig(hidden_size=30, num_attention_heads=8)

    def test_native_config_rejects_invalid_dimensions_probabilities_and_token_ids(self):
        cases = [
            {"num_attention_heads": 0}, {"hidden_size": -1}, {"intermediate_size": 0},
            {"hidden_dropout_prob": float("nan")}, {"attention_probs_dropout_prob": 1.1},
            {"classifier_dropout": -0.1}, {"layer_norm_eps": 0}, {"initializer_range": float("inf")},
            {"mask_token_id": 4098}, {"pad_token_id": True},
        ]
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                CtdnaBertBackboneConfig(**options)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed in the local runtime")
    def test_all_ignored_labels_yield_differentiable_zero_instead_of_nan(self):
        import torch

        from ctdna_bert.models.native.losses import masked_lm_loss, read_classification_loss

        config = CtdnaBertBackboneConfig(vocab_size=8)
        logits = torch.randn(1, 4, 8, requires_grad=True)
        loss = masked_lm_loss(logits, torch.full((1, 4), -100), config)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(logits.grad.eq(0).all())
        read_logits = torch.randn(2, 3, requires_grad=True)
        read_loss = read_classification_loss(read_logits, torch.full((2,), -100))
        self.assertEqual(read_loss.item(), 0.0)
        read_loss.backward()
        self.assertTrue(read_logits.grad.eq(0).all())

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed in the local runtime")
    def test_model_combined_loss_backpropagates_on_synthetic_labels(self):
        import torch

        from ctdna_bert.models.native import CtdnaBertForPreTraining

        config = CtdnaBertBackboneConfig(vocab_size=16, hidden_size=8, num_hidden_layers=1,
                                       num_attention_heads=2, intermediate_size=16, max_position_embeddings=4)
        model = CtdnaBertForPreTraining(config, num_read_labels=2)
        output = model(input_ids=torch.tensor([[1, 5, 6, 2]]),
                       mlm_labels=torch.tensor([[-100, 5, -100, -100]]), read_labels=torch.tensor([1]))
        self.assertTrue(torch.isfinite(output["loss"]))
        output["loss"].backward()
        self.assertTrue(torch.isfinite(model.bert.embeddings.word_embeddings.weight.grad).all())

    def test_methylation_masking_collator_masks_only_eligible_tokens(self):
        collator = MethylationMaskingCollator(
            mask_token_id=4,
            pad_token_id=0,
            special_token_ids={0, 1, 2, 3},
            mlm_probability=1.0,
            seed=7,
        )

        batch = np.array([[1, 10, 11, 0], [2, 12, 3, 13]], dtype=np.int64)
        result = collator.mask(batch)

        self.assertEqual(result.input_ids.tolist(), [[1, 4, 4, 0], [2, 4, 3, 4]])
        self.assertEqual(result.labels.tolist(), [[-100, 10, 11, -100], [-100, 12, -100, 13]])
        self.assertEqual(result.loss_mask.tolist(), [[False, True, True, False], [False, True, False, True]])

    def test_native_model_is_split_into_component_modules_with_public_blueprint(self):
        expected_modules = {
            "configuration.py",
            "components.py",
            "embeddings.py",
            "attention.py",
            "encoder.py",
            "heads.py",
            "initialization.py",
            "losses.py",
            "modeling.py",
            "torch_utils.py",
        }
        native_dir = Path(__file__).parents[1] / "src" / "ctdna_bert" / "models" / "native"
        present_modules = {path.name for path in native_dir.glob("*.py")}

        self.assertTrue(expected_modules.issubset(present_modules))
        self.assertEqual([component.key for component in NATIVE_MODEL_COMPONENTS[:3]], ["embeddings", "attention", "encoder"])
        self.assertTrue(all(component.module_path.startswith("ctdna_bert.models.native.") for component in NATIVE_MODEL_COMPONENTS))

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed in the local runtime")
    def test_torch_native_model_runs_mlm_and_classifier_heads_when_torch_is_available(self):
        import torch

        from ctdna_bert.models.native import CtdnaBertForPreTraining

        config = CtdnaBertBackboneConfig(
            vocab_size=64,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=32,
            max_position_embeddings=8,
            num_fragment_bins=4,
            num_methylation_states=3,
        )
        model = CtdnaBertForPreTraining(config, num_read_labels=3)
        output = model(
            input_ids=torch.tensor([[1, 5, 6, 2]]),
            methylation_state_ids=torch.tensor([[0, 1, 2, 0]]),
            fragment_bin_ids=torch.tensor([[0, 1, 2, 3]]),
            attention_mask=torch.tensor([[1, 1, 1, 1]]),
        )

        self.assertEqual(tuple(output["mlm_logits"].shape), (1, 4, 64))
        self.assertEqual(tuple(output["read_logits"].shape), (1, 3))
