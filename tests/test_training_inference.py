import csv
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from ctdna_bert.training.data import ReadDataset, iter_dataset_rows, load_sample_manifest, validate_partitions

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = ("torch", "transformers", "tokenizers", "pyarrow", "datasets", "safetensors")
HAS_TRAINING = all(importlib.util.find_spec(name) is not None for name in DEPENDENCIES)


@unittest.skipUnless(HAS_TRAINING, "Install the training extra to run local BERT integration tests")
class TrainingInferenceTests(unittest.TestCase):
    def setUp(self):
        import pyarrow as pa
        from transformers import BertConfig

        from ctdna_bert.training.provenance import load_local_tokenizer, tokenizer_fingerprint

        self.temporary = tempfile.TemporaryDirectory(prefix="ctdna bert training ")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.tokenizer_path = ROOT / "resources" / "tokenizer"
        self.tokenizer = load_local_tokenizer(self.tokenizer_path)
        self.token_hash = tokenizer_fingerprint(self.tokenizer_path)["sha256"]
        self.train_rows = []
        self.eval_rows = []
        records = []
        for split, destination in (("train", self.train_rows), ("eval", self.eval_rows)):
            for label in (0, 1):
                sample = f"{split}_{label}"
                records.append({"sample_id": sample, "patient_id": f"patient_{sample}",
                                "source_library_id": f"library_{sample}", "split": split})
                for number in range(6):
                    tokens = self.tokenizer(
                        "ACGMGTCGMGACGT" * 4, text_pair="ACGTAC", max_length=64,
                        padding="max_length", truncation="only_first",
                    )
                    destination.append({**dict(tokens), "sample_id": sample, "read_id": f"{sample}_read_{number}",
                                        "labels": label, "tokenizer_sha256": self.token_hash,
                                        "methylation_state_ids": [999] * 64, "fragment_length": -999})
        self.train_path = self.directory / "train.arrow"
        self.eval_path = self.directory / "eval.arrow"
        for path, rows in ((self.train_path, self.train_rows), (self.eval_path, self.eval_rows)):
            table = pa.Table.from_pylist(rows)
            with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
        self.manifest = self.directory / "samples.csv"
        with self.manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("sample_id", "patient_id", "source_library_id", "split"))
            writer.writeheader()
            writer.writerows(records)
        self.model_config = self.directory / "bert_config.json"
        BertConfig(
            vocab_size=len(self.tokenizer), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, max_position_embeddings=64, type_vocab_size=2,
            pad_token_id=self.tokenizer.pad_token_id,
        ).to_json_file(self.model_config)
        self.tissue_labels = self.directory / "tissue_labels.json"
        self.tissue_labels.write_text(json.dumps({"tissue": 0, "HEP": 1}), encoding="utf-8")
        self.xenograft_labels = self.directory / "xenograft_labels.json"
        self.xenograft_labels.write_text(json.dumps({"Cancer": 0, "HEP": 1}), encoding="utf-8")

    def options(self, **changes):
        from ctdna_bert.training.engine import TrainOptions

        values = {"stage": "mlm", "train_dataset": self.train_path, "eval_dataset": self.eval_path,
                  "sample_manifest": self.manifest, "output_dir": self.directory / "mlm",
                  "tokenizer": self.tokenizer_path, "model_config": self.model_config,
                  "max_steps": 2, "batch_size": 4, "eval_steps": 1, "learning_rate": 1e-3}
        values.update(changes)
        return TrainOptions(**values)

    def make_fixed_classifier(self):
        import torch
        from transformers import BertConfig, BertForSequenceClassification

        config = BertConfig.from_json_file(str(self.model_config))
        config.label2id = {"Cancer": 0, "HEP": 1}
        config.id2label = {0: "Cancer", 1: "HEP"}
        config.ctdna_bert_tokenizer_sha256 = self.token_hash
        model = BertForSequenceClassification(config)
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.copy_(torch.tensor([2.0, -2.0]))
        checkpoint = self.directory / "fixed_classifier"
        model.save_pretrained(checkpoint, safe_serialization=True)
        self.tokenizer.save_pretrained(checkpoint)
        return checkpoint

    def test_local_three_stage_training_and_frozen_named_probability_scoring(self):
        from ctdna_bert.inference.scoring import score_dataset
        from ctdna_bert.training.engine import train
        from ctdna_bert.training.provenance import checkpoint_fingerprint

        mlm = train(self.options())
        self.assertEqual(mlm["model_class"], "BertForMaskedLM")
        self.assertEqual(mlm["objective"], "masked_language_modeling")
        self.assertEqual(mlm["optimizer_steps"], 2)
        self.assertEqual(mlm["masking_policy"], "tokenizer")
        tissue = train(self.options(
            stage="tissue", output_dir=self.directory / "tissue", model_config=None,
            init_checkpoint=Path(mlm["best_checkpoint"]), label_map=self.tissue_labels,
        ))
        xenograft = train(self.options(
            stage="xenograft", output_dir=self.directory / "xenograft", model_config=None,
            init_checkpoint=Path(tissue["best_checkpoint"]), label_map=self.xenograft_labels,
        ))
        for result in (mlm, tissue, xenograft):
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["best_eval_loss"], min(item["eval_loss"] for item in result["history"]))
            self.assertEqual(checkpoint_fingerprint(result["best_checkpoint"])["sha256"], result["checkpoint"]["sha256"])
            self.assertTrue((Path(result["best_checkpoint"]) / "model.safetensors").is_file())
            self.assertFalse(result["auxiliary_features"])
        self.assertEqual(xenograft["objective"], "two_class_cross_entropy")
        before = checkpoint_fingerprint(xenograft["best_checkpoint"])["sha256"]
        scored = score_dataset(self.eval_path, xenograft["best_checkpoint"], xenograft["best_checkpoint"],
                               "Cancer", self.directory / "scores.csv", batch_size=5, sample_manifest=self.manifest)
        self.assertEqual(scored["read_count"], len(self.eval_rows))
        self.assertEqual(scored["probability_class_index"], 0)
        self.assertFalse(scored["training_performed"])
        self.assertEqual(checkpoint_fingerprint(xenograft["best_checkpoint"])["sha256"], before)

    def test_mlm_default_respects_special_ids_and_controls_only_is_explicit(self):
        import torch

        from ctdna_bert.training.engine import MlmMasker

        mg = self.tokenizer.convert_tokens_to_ids("MG")
        gm = self.tokenizer.convert_tokens_to_ids("GM")
        self.assertIn(mg, self.tokenizer.all_special_ids)
        self.assertIn(gm, self.tokenizer.all_special_ids)
        controls = [getattr(self.tokenizer, f"{name}_token_id") for name in ("pad", "unk", "cls", "sep", "mask")]
        original = torch.tensor([[*controls, mg, gm]] * 4000)
        batch = {"input_ids": original, "attention_mask": torch.ones_like(original)}
        default_masked, default_count = MlmMasker(self.tokenizer, 42)(batch)
        self.assertEqual(default_count, 0)
        self.assertTrue(torch.all(default_masked["labels"] == -100))
        self.assertTrue(torch.equal(default_masked["input_ids"], original))
        masked, count = MlmMasker(self.tokenizer, 42, "controls-only")(batch)
        self.assertTrue(torch.all(masked["labels"][:, :5] == -100))
        self.assertGreater(int((masked["labels"][:, 5] != -100).sum()), 0)
        self.assertGreater(int((masked["labels"][:, 6] != -100).sum()), 0)
        self.assertTrue(0.13 < count / 8000 < 0.17)
        selected = masked["labels"] != -100
        replacement_ratio = float((masked["input_ids"][selected] == self.tokenizer.mask_token_id).float().mean())
        self.assertTrue(0.76 < replacement_ratio < 0.84)

    def test_fixed_seed_repeats_small_training_weights_and_evaluation_masks(self):
        from ctdna_bert.training.engine import train

        first = train(self.options(output_dir=self.directory / "repeat_first"))
        second = train(self.options(output_dir=self.directory / "repeat_second"))
        self.assertEqual(first["history"], second["history"])
        self.assertEqual(first["checkpoint"]["sha256"], second["checkpoint"]["sha256"])

    def test_checkpoint_selection_clipping_and_warmup_rounding(self):
        import torch
        from transformers import get_linear_schedule_with_warmup

        from ctdna_bert.training.engine import train

        cases = (("lowest-eval-loss", 1.0, 1, 0.1), ("last", 0.25, 2, 0.9), ("last", 0.0, 2, 0.9))
        for index, (selection, max_norm, selected_step, selected_loss) in enumerate(cases):
            with self.subTest(selection=selection, max_norm=max_norm):
                options = self.options(output_dir=self.directory / f"selection_{index}", warmup_ratio=0.01,
                                       checkpoint_selection=selection, max_grad_norm=max_norm)
                with patch("ctdna_bert.training.engine._evaluate", side_effect=[(0.1, 1), (0.9, 1)]), \
                        patch("torch.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip, \
                        patch("transformers.get_linear_schedule_with_warmup",
                              wraps=get_linear_schedule_with_warmup) as schedule:
                    result = train(options)
                self.assertEqual(clip.call_count, 2 if max_norm > 0 else 0)
                if max_norm > 0:
                    self.assertTrue(all(call.args[1] == max_norm for call in clip.call_args_list))
                self.assertEqual(Path(result["best_checkpoint"]).name, f"step-{selected_step:08d}")
                self.assertEqual(result["best_eval_loss"], 0.1)
                self.assertEqual(result["selected_checkpoint_eval_loss"], selected_loss)
                self.assertEqual(result["warmup_steps"], 1)
                self.assertEqual(schedule.call_args.kwargs["num_warmup_steps"], 1)
                self.assertEqual(result["warmup_rounding"], "ceil")
                self.assertEqual(result["checkpoint_selection"], selection)
                self.assertEqual(result["checkpoint_selection_uses_eval_loss"], selection == "lowest-eval-loss")
                config = json.loads((Path(result["best_checkpoint"]) / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(config["ctdna_bert_max_grad_norm"], max_norm)
                self.assertEqual(config["ctdna_bert_checkpoint_selection"], selection)
                self.assertEqual(config["ctdna_bert_warmup_steps"], 1)
                saved_manifest = json.loads(
                    (Path(result["best_checkpoint"]) / "checkpoint_manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(saved_manifest["checkpoint_selection"], selection)
                self.assertEqual(saved_manifest["eval_loss"], selected_loss)

    def test_frozen_loader_rejects_an_mlm_checkpoint_with_untrained_classifier(self):
        from ctdna_bert.inference.scoring import load_classifier
        from ctdna_bert.training.engine import train

        pretrained = train(self.options(max_steps=1))
        with self.assertRaisesRegex(ValueError, "missing classifier/encoder"):
            load_classifier(pretrained["best_checkpoint"])

    def test_patient_and_library_cross_split_leakage_is_rejected(self):
        train_data = ReadDataset(self.train_path)
        eval_data = ReadDataset(self.eval_path)
        self.addCleanup(train_data.close)
        self.addCleanup(eval_data.close)
        records = load_sample_manifest(self.manifest)
        for group in ("patient_id", "source_library_id"):
            contaminated = [dict(row) for row in records]
            contaminated[-1][group] = contaminated[0][group]
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, group):
                validate_partitions(train_data, eval_data, contaminated)
        with self.assertRaisesRegex(ValueError, "another split"):
            validate_partitions(train_data, train_data, records)

    def test_leakage_and_existing_outputs_fail_before_training(self):
        from ctdna_bert.training.engine import train

        records = load_sample_manifest(self.manifest)
        records[-1]["patient_id"] = records[0]["patient_id"]
        leaking = self.directory / "leaking.json"
        leaking.write_text(json.dumps(records), encoding="utf-8")
        options = self.options(sample_manifest=leaking)
        with self.assertRaisesRegex(ValueError, "Cross-split leakage"):
            train(options)
        self.assertFalse(options.output_dir.exists())
        options.output_dir.mkdir()
        marker = options.output_dir / "preserve.txt"
        marker.write_text("existing result", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            train(self.options())
        self.assertEqual(marker.read_text(encoding="utf-8"), "existing result")

    def test_frozen_scoring_uses_saved_label_zero_and_is_repeatable(self):
        from ctdna_bert.inference.scoring import load_classifier, score_rows
        from ctdna_bert.training.provenance import checkpoint_fingerprint

        checkpoint = self.make_fixed_classifier()
        before = checkpoint_fingerprint(checkpoint)
        model = load_classifier(checkpoint, output_attentions=True)
        self.assertFalse(model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        first = list(score_rows(model, self.eval_rows, "Cancer", batch_size=3))
        second = list(score_rows(model, self.eval_rows, "Cancer", batch_size=5))
        self.assertEqual(first, second)
        legacy = list(score_rows(model, self.eval_rows, tumor_label="Cancer", batch_size=3))
        self.assertEqual(first, legacy)
        with self.assertRaisesRegex(ValueError, "must agree"):
            list(score_rows(model, self.eval_rows, "Cancer", tumor_label="HEP"))
        self.assertAlmostEqual(first[0]["probability"], 1 / (1 + math.exp(-4)), places=6)
        self.assertEqual(before, checkpoint_fingerprint(checkpoint))
        with self.assertRaisesRegex(ValueError, "not present"):
            list(score_rows(model, self.eval_rows, "missing_label"))

    def test_mismatched_or_missing_tokenizer_fingerprint_is_rejected(self):
        from ctdna_bert.inference.scoring import load_classifier, score_rows

        model = load_classifier(self.make_fixed_classifier())
        for value in (None, "wrong-tokenizer"):
            row = {**self.eval_rows[0], "tokenizer_sha256": value}
            with self.subTest(fingerprint=value), self.assertRaisesRegex(ValueError, "tokenizer_sha256"):
                list(score_rows(model, [row], "Cancer"))

    def test_huggingface_saved_dataset_and_arrow_rows_share_loader(self):
        from datasets import Dataset

        destination = self.directory / "saved_dataset"
        Dataset.from_list(self.eval_rows).save_to_disk(str(destination))
        arrow_rows = list(iter_dataset_rows(self.eval_path))
        hf_rows = list(iter_dataset_rows(destination))
        self.assertEqual(arrow_rows, hf_rows)

    def test_source_checkout_cli_executes_small_training_and_inference_offline(self):
        environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        output = self.directory / "cli_mlm"
        command = [
            sys.executable, str(ROOT / "pipelines/01_pretrain_mlm.py"),
            "--train-dataset", str(self.train_path), "--eval-dataset", str(self.eval_path),
            "--sample-manifest", str(self.manifest), "--output-dir", str(output),
            "--tokenizer", str(self.tokenizer_path), "--model-config", str(self.model_config),
            "--max-steps", "1", "--batch-size", "4",
        ]
        result = subprocess.run(command, cwd=self.directory, env=environment, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "complete")
        checkpoint = self.make_fixed_classifier()
        destination = self.directory / "cli_scores.csv"
        scored = subprocess.run([
            sys.executable, str(ROOT / "pipelines/04_infer_reads.py"), "--dataset", str(self.eval_path),
            "--checkpoint", str(checkpoint), "--score-class", "Cancer", "--output-csv", str(destination),
        ], cwd=self.directory, env=environment, capture_output=True, text=True, check=False)
        self.assertEqual(scored.returncode, 0, scored.stderr)
        with destination.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), len(self.eval_rows))
        self.assertEqual(set(rows[0]), {"sample_id", "read_id", "probability"})
        original = destination.read_bytes()
        repeated = subprocess.run([
            sys.executable, str(ROOT / "pipelines/04_infer_reads.py"), "--dataset", str(self.eval_path),
            "--checkpoint", str(checkpoint), "--tumor-label", "Cancer", "--output-csv", str(destination),
        ], cwd=self.directory, env=environment, capture_output=True, text=True, check=False)
        self.assertEqual(repeated.returncode, 2)
        self.assertEqual(destination.read_bytes(), original)

    def test_neutral_score_class_and_legacy_keyword_keep_probability_direction(self):
        from ctdna_bert.inference.scoring import score_dataset
        from ctdna_bert.training.provenance import checkpoint_fingerprint

        checkpoint = self.make_fixed_classifier()
        before = checkpoint_fingerprint(checkpoint)
        first = self.directory / "score_class.csv"
        legacy = self.directory / "legacy_label.csv"
        reports = [
            score_dataset(self.eval_path, checkpoint, self.tokenizer_path,
                          score_class="Cancer", output_csv=first),
            score_dataset(self.eval_path, checkpoint, self.tokenizer_path,
                          tumor_label="Cancer", output_csv=legacy),
        ]
        self.assertEqual(first.read_bytes(), legacy.read_bytes())
        for report in reports:
            self.assertEqual(report["schema_version"], 2)
            self.assertEqual(report["score_class"], "Cancer")
            self.assertEqual(report["probability_class_index"], 0)
            self.assertEqual(report["label2id"], {"Cancer": 0, "HEP": 1})
            self.assertNotIn("tumor_label", report)
        self.assertEqual(checkpoint_fingerprint(checkpoint), before)

    def test_new_entrypoints_label_dry_runs_as_not_executed(self):
        for name in ("01_pretrain_mlm", "02_finetune_tissue", "03_finetune_xenograft", "04_infer_reads"):
            result = subprocess.run([sys.executable, str(ROOT / "pipelines" / f"{name}.py"), "--dry-run"],
                                    cwd=self.directory, capture_output=True, text=True, check=False)
            with self.subTest(entrypoint=name):
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["status"], "not_executed")
                self.assertFalse(json.loads(result.stdout)["inputs_checked"])
                if name == "01_pretrain_mlm":
                    self.assertEqual(json.loads(result.stdout)["parameters"]["masking_policy"], "tokenizer")
                    self.assertEqual(json.loads(result.stdout)["parameters"]["max_grad_norm"], 1.0)
                    self.assertEqual(json.loads(result.stdout)["parameters"]["checkpoint_selection"], "lowest-eval-loss")

    def test_training_options_require_explicit_supervised_transfer_and_labels(self):
        options = self.options(stage="tissue", model_config=None)
        with self.assertRaisesRegex(ValueError, "init-checkpoint"):
            options.validate()
        for field, value in (("seed", -1), ("max_steps", 0), ("batch_size", 0), ("warmup_ratio", 1),
                             ("masking_policy", "invalid"), ("max_grad_norm", -1), ("checkpoint_selection", "invalid")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(self.options(), **{field: value}).validate()
