import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ctdna_bert.analysis.aggregation import aggregate_samples
from ctdna_bert.analysis.attention import _write_attention_batches, run_attention_analysis, summarize_attention_batch
from ctdna_bert.analysis.cli import main_for_analysis
from ctdna_bert.analysis.mixtures import benchmark_mixtures, realized_fraction_from_manifest
from ctdna_bert.analysis.stage_i import cross_validate_samples


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, columns, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def sample_features():
    rows = []
    for patient in range(12):
        case = patient % 2
        for visit in range(2):
            rows.append(
                {
                    "sample_id": f"sample-{patient}-{visit}",
                    "patient_id": f"patient-{patient}",
                    "label": "case" if case else "control",
                    "signal": case * 3 + patient / 100 + visit / 1000,
                    "missing": "" if patient % 4 == 0 else patient + visit / 10,
                    "noise": (patient * 7) % 13 + visit / 10,
                }
            )
    return rows


class AggregationTests(unittest.TestCase):
    def test_all_input_reads_define_denominator_and_top_fraction_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "reads.csv"
            source.write_text(
                "sample_id,read_id,probability,label,in_dmr\n"
                "a,a1,0.1,Normal,0\na,a2,0.9,Normal,0\na,a3,0.9,Normal,1\n"
                "b,b1,0.0,Tumor,0\nb,b2,1.0,Tumor,0\n",
                encoding="utf-8",
            )
            before = source.read_bytes()
            manifest = aggregate_samples(source, root / "result", threshold=0.9, top_fraction=0.5)
            rows = read_csv(root / "result/sample_summary.csv")
            self.assertEqual(manifest["read_count"], 5)
            self.assertEqual(rows[0]["eligible_read_count"], "3")
            self.assertAlmostEqual(float(rows[0]["mean_probability"]), 1.9 / 3)
            self.assertAlmostEqual(float(rows[0]["positive_fraction"]), 2 / 3)
            self.assertEqual(rows[0]["selected_read_count"], "2")
            self.assertAlmostEqual(float(rows[0]["selected_mean_probability"]), 0.9)
            self.assertEqual(rows[1]["selected_read_count"], "1")
            self.assertNotIn("label", rows[0])
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(
                {path.name for path in (root / "result").iterdir()}, {"sample_summary.csv", "manifest.json"}
            )
            with self.assertRaises(FileExistsError):
                aggregate_samples(source, root / "result")

    def test_invalid_scores_duplicate_read_keys_and_insufficient_top_k_leave_no_outputs(self):
        invalid = [
            "a,r1,nan\n",
            "a,r1,inf\n",
            "a,r1,1.1\n",
            "a,r1,-0.1\n",
            "a,r1,0.2\na,r1,0.3\n",
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "reads.csv"
            for index, text in enumerate(invalid):
                with self.subTest(text=text):
                    source.write_text("sample_id,read_id,probability\n" + text, encoding="utf-8")
                    output = root / f"bad-{index}"
                    with self.assertRaises(ValueError):
                        aggregate_samples(source, output)
                    self.assertFalse(output.exists())
            source.write_text("sample_id,read_id,probability\na,r1,0.2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "below requested"):
                aggregate_samples(source, root / "insufficient", top_k=2)
            self.assertFalse((root / "insufficient").exists())


class StageIFixedClassifierTests(unittest.TestCase):
    def test_stratified_oof_defaults_to_lr_and_fits_imputation_only_on_training_samples(self):
        rows = sample_features()
        results = cross_validate_samples(
            iter(rows),
            ["signal", "missing", "noise"],
            n_splits=3,
            select_k=2,
            positive_label="case",
            seed=42,
        )
        self.assertEqual(results["configuration"]["classifier"], "logistic")
        self.assertEqual(results["configuration"]["C"], 0.3)
        self.assertIsNone(results["configuration"]["gamma"])
        self.assertEqual(len(results["predictions"]), len(rows))
        self.assertGreater(results["metrics"]["roc_auc_decision_score"], 0.95)
        self.assertEqual(sum(item["sample_count"] for item in results["metrics"]["calibration_bins"]), len(rows))
        lookup = {row["sample_id"]: row for row in rows}
        seen_samples, patient_folds = set(), {}
        global_median = float(np.median([row["missing"] for row in rows if row["missing"] != ""]))
        observed_training_medians = []
        for fold in results["folds"]:
            self.assertFalse(set(fold["training_patients"]) & set(fold["test_patients"]))
            self.assertFalse(set(fold["training_samples"]) & set(fold["test_samples"]))
            self.assertFalse(seen_samples & set(fold["test_samples"]))
            seen_samples.update(fold["test_samples"])
            train_values = [
                lookup[sample]["missing"] for sample in fold["training_samples"] if lookup[sample]["missing"] != ""
            ]
            expected = float(np.median(train_values))
            self.assertAlmostEqual(fold["imputer_training_medians"]["missing"], expected)
            observed_training_medians.append(expected)
            for patient in fold["test_patients"]:
                self.assertNotIn(patient, patient_folds)
                patient_folds[patient] = fold["fold"]
        self.assertEqual(seen_samples, set(lookup))
        self.assertTrue(any(value != global_median for value in observed_training_medians))
        for prediction in results["predictions"]:
            self.assertEqual(prediction["fold"], patient_folds[prediction["patient_id"]])
            self.assertAlmostEqual(prediction["probability_0"] + prediction["probability_1"], 1.0)
            self.assertEqual(prediction["positive_probability"], prediction["probability_0"])

    def test_default_five_stratified_folds_fit_fixed_lr_once_per_fold(self):
        from sklearn.linear_model import LogisticRegression

        fitted_values = []
        original_fit = LogisticRegression.fit

        def record_fit(estimator, features, labels, **kwargs):
            fitted_values.append(estimator.C)
            return original_fit(estimator, features, labels, **kwargs)

        rows = sample_features()
        with patch.object(LogisticRegression, "fit", record_fit):
            results = cross_validate_samples(rows, ["signal", "missing", "noise"], positive_label="case")
        self.assertEqual(fitted_values, [0.3] * 5)
        configuration = results["configuration"]
        self.assertEqual(configuration["n_splits"], 5)
        self.assertEqual(configuration["splitter"], "StratifiedKFold")
        self.assertEqual(configuration["split_unit"], "patient")
        self.assertTrue(configuration["shuffle"])
        self.assertFalse(configuration["hyperparameter_search"])
        self.assertFalse(configuration["nested_cross_validation"])
        lookup = {row["sample_id"]: row for row in rows}
        patient_folds = {}
        counts = {label: [] for label in ("case", "control")}
        for fold in results["folds"]:
            self.assertFalse(set(fold["training_patients"]) & set(fold["test_patients"]))
            for label in counts:
                counts[label].append(len({lookup[sample]["patient_id"] for sample in fold["test_samples"]
                                          if lookup[sample]["label"] == label}))
            for patient in fold["test_patients"]:
                self.assertNotIn(patient, patient_folds)
                patient_folds[patient] = fold["fold"]
        self.assertEqual(len(patient_folds), 12)
        self.assertTrue(all(max(values) - min(values) <= 1 for values in counts.values()))
        self.assertTrue(all(prediction["fold"] == patient_folds[prediction["patient_id"]]
                            for prediction in results["predictions"]))

    def test_explicit_svm_keeps_its_fixed_configuration(self):
        result = cross_validate_samples(sample_features(), ["signal", "noise"], n_splits=3,
                                        positive_label="case", classifier="svm-rbf", select_k=2)
        self.assertEqual(result["configuration"]["classifier"], "svm-rbf")
        self.assertEqual(result["configuration"]["C"], 20.0)
        self.assertEqual(result["configuration"]["gamma"], 0.5)

    def test_logistic_reference_is_deterministic_and_multiclass_is_supported(self):
        options = {"n_splits": 3, "select_k": 2, "positive_label": "case", "classifier": "logistic"}
        first = cross_validate_samples(sample_features(), ["signal", "noise"], **options)
        second = cross_validate_samples(sample_features(), ["signal", "noise"], **options)
        self.assertEqual(first["predictions"], second["predictions"])
        multi = []
        for index in range(15):
            multi.append(
                {
                    "sample_id": f"s{index}",
                    "patient_id": f"p{index}",
                    "label": f"class-{index % 3}",
                    "x": index % 3 + index / 100,
                    "y": (index * 7) % 13,
                }
            )
        result = cross_validate_samples(multi, ["x", "y"], classifier="logistic", n_splits=3, select_k=2)
        self.assertEqual(result["metrics"]["classes"], ["class-0", "class-1", "class-2"])
        self.assertTrue(np.isfinite(result["metrics"]["macro_ovr_roc_auc"]))

    def test_labels_ids_patient_conflicts_and_nonfinite_features_are_rejected(self):
        base = sample_features()
        bad_cases = [
            ([*base, base[0]], ["signal"], "Duplicate sample_id"),
            ([*base[:-1], {**base[-1], "label": "other"}], ["signal"], "conflicting labels"),
            ([{**row, "signal": "inf"} for row in base], ["signal"], "finite"),
            (base, ["label"], "cannot be features"),
        ]
        for rows, features, expected in bad_cases:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                cross_validate_samples(rows, features, n_splits=3, positive_label="case")
        with self.assertRaisesRegex(ValueError, "explicit positive_label"):
            cross_validate_samples(base, ["signal"], n_splits=3)


class MixtureEvaluationTests(unittest.TestCase):
    def test_realized_fraction_metrics_and_undefined_r2_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "estimates.csv"
            source.write_text(
                "mixture_id,realized_fraction,estimated_fraction\na,0,0.1\nb,0.5,0.4\nc,1,0.8\n",
                encoding="utf-8",
            )
            benchmark_mixtures(source, root / "result")
            metrics = json.loads((root / "result/metrics.json").read_text())
            self.assertAlmostEqual(metrics["mse"], 0.02)
            self.assertAlmostEqual(metrics["mae"], 0.4 / 3)
            self.assertAlmostEqual(metrics["r2"], 0.88)
            source.write_text("mixture_id,realized_fraction,estimated_fraction\na,0.5,0.4\n", encoding="utf-8")
            benchmark_mixtures(source, root / "single")
            self.assertIsNone(json.loads((root / "single/metrics.json").read_text())["r2"])

    def test_actual_source_counts_override_reported_fraction_without_modifying_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "estimates.csv"
            source.write_text("mixture_id,realized_fraction,estimated_fraction\na,0.1,0.2\n", encoding="utf-8")
            before = source.read_bytes()
            manifest = root / "mixture.json"
            manifest.write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "actual_total_reads": 100,
                        "sources": [{"name": "Tumor", "actual_reads": 20}, {"name": "Normal", "actual_reads": 80}],
                    }
                ),
                encoding="utf-8",
            )
            benchmark_mixtures(source, root / "result", mixture_manifests={"a": manifest}, tumor_sources=["Tumor"])
            compared = read_csv(root / "result/mixture_comparison.csv")[0]
            self.assertEqual(float(compared["realized_fraction"]), 0.2)
            self.assertEqual(float(compared["reported_realized_fraction"]), 0.1)
            self.assertEqual(source.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "not present"):
                realized_fraction_from_manifest(manifest, ["not-Tumor"])
            manifest.write_text(json.dumps({"status": "planned", "sources": [{"name": "Tumor", "actual_reads": 20}]}))
            with self.assertRaisesRegex(ValueError, "status=complete"):
                realized_fraction_from_manifest(manifest, ["Tumor"])


class AttentionAnalysisTests(unittest.TestCase):
    def test_heads_are_averaged_before_category_pairs_without_renormalizing(self):
        values = np.asarray(
            [
                [
                    [[0.4, 0.3, 0.3], [0.7, 0.05, 0.25], [0.6, 0.15, 0.25]],
                    [[0.4, 0.3, 0.3], [0.3, 0.25, 0.45], [0.2, 0.35, 0.45]],
                ]
            ]
        )
        batch = summarize_attention_batch(
            [values],
            [["[CLS]", "MG", "A"]],
            [[1, 1, 1]],
            [{"sample_id": "s", "read_id": "r"}],
        )
        means = {row["category"]: row["mean_attention"] for row in batch["read_rows"]}
        self.assertAlmostEqual(means["methylation_methylation"], 0.15)
        self.assertAlmostEqual(means["mixed"], 0.3)
        self.assertAlmostEqual(means["sequence_only"], 0.35)
        methylation = next(row for row in batch["token_rows"] if row["token"] == "MG")
        self.assertAlmostEqual(methylation["query_mean_attention"], 0.25)
        self.assertAlmostEqual(methylation["key_mean_attention"], 0.2)

    def test_pair_categories_exclude_control_and_padding_but_keep_methylation_pieces(self):
        tokens = [["[CLS]", "MG", "A", "[SEP]", "[PAD]"], ["[CLS]", "MG", "GM", "A", "[SEP]"]]
        values = np.full((2, 2, 5, 5), 0.2)
        for query in (1, 2, 3):
            values[1, :, query, :] = [0.05, 0.3, 0.3, 0.3, 0.05]
        batch = summarize_attention_batch(
            [values],
            tokens,
            [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]],
            [{"sample_id": "s", "read_id": "r1"}, {"sample_id": "s", "read_id": "r2"}],
        )
        self.assertEqual({row["token"] for row in batch["token_rows"]}, {"MG", "GM", "A"})
        gm = next(row for row in batch["token_rows"] if row["token"] == "GM")
        self.assertTrue(gm["methylation_bearing"])
        counts = {(row["read_id"], row["category"]): row["pair_count"] for row in batch["read_rows"]}
        self.assertEqual(counts[("r1", "methylation_methylation")], 1)
        self.assertEqual(counts[("r2", "methylation_methylation")], 4)
        self.assertEqual(counts[("r2", "mixed")], 4)
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_attention_batches([batch], Path(tmpdir))
            layer = read_csv(Path(tmpdir) / "layer_summary.csv")
            self.assertEqual(len(layer), 3)
            for row in layer:
                self.assertAlmostEqual(float(row["median_read_mean_attention"]), 0.25)
                self.assertEqual(row["read_count"], "2")

    def test_empty_categories_are_excluded_and_invalid_tensors_are_rejected(self):
        records = [{"sample_id": "s", "read_id": "r"}]
        values = np.full((1, 1, 2, 2), 0.5)
        batch = summarize_attention_batch([values], [["[MASK]", "A"]], [[1, 1]], records)
        methylation = next(row for row in batch["read_rows"] if row["category"] == "methylation_methylation")
        self.assertIsNone(methylation["mean_attention"])
        self.assertEqual(methylation["pair_count"], 0)
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_attention_batches([batch], Path(tmpdir))
            layer = read_csv(Path(tmpdir) / "layer_summary.csv")
            missing = next(row for row in layer if row["category"] == "methylation_methylation")
            self.assertEqual(missing["read_count"], "0")
            self.assertEqual(missing["median_read_mean_attention"], "")
        with self.assertRaisesRegex(ValueError, "finite"):
            summarize_attention_batch([values * np.nan], [["MG", "A"]], [[1, 1]], records)

    def test_local_tiny_transformers_checkpoint_exports_real_attention(self):
        import pyarrow as pa
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

        from ctdna_bert.training.provenance import tokenizer_fingerprint

        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            checkpoint = root / "checkpoint"
            vocabulary = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4, "A": 5, "MG": 6, "GM": 7, "C": 8}
            backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=backend,
                pad_token="[PAD]",
                unk_token="[UNK]",
                cls_token="[CLS]",
                sep_token="[SEP]",
                mask_token="[MASK]",
                additional_special_tokens=["MG", "GM"],
            )
            tokenizer.save_pretrained(checkpoint)
            fingerprint = tokenizer_fingerprint(checkpoint)["sha256"]
            config = BertConfig(
                vocab_size=len(vocabulary),
                hidden_size=12,
                num_hidden_layers=2,
                num_attention_heads=3,
                intermediate_size=24,
                max_position_embeddings=16,
                pad_token_id=0,
                id2label={0: "Normal", 1: "Tumor"},
                label2id={"Normal": 0, "Tumor": 1},
            )
            config.ctdna_bert_tokenizer_sha256 = fingerprint
            BertForSequenceClassification(config).save_pretrained(checkpoint)
            rows = [
                {
                    "sample_id": "s",
                    "read_id": "r1",
                    "input_ids": [2, 6, 7, 5, 3, 0],
                    "attention_mask": [1, 1, 1, 1, 1, 0],
                    "token_type_ids": [0] * 6,
                    "tokenizer_sha256": fingerprint,
                },
                {
                    "sample_id": "s",
                    "read_id": "r2",
                    "input_ids": [2, 5, 8, 3],
                    "attention_mask": [1, 1, 1, 1],
                    "token_type_ids": [0] * 4,
                    "tokenizer_sha256": fingerprint,
                },
            ]
            dataset = root / "reads.arrow"
            table = pa.Table.from_pylist(rows)
            with pa.OSFile(str(dataset), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
            manifest = run_attention_analysis(checkpoint, dataset, root / "attention", batch_size=1)
            self.assertEqual(manifest["read_count"], 2)
            self.assertTrue(manifest["tokenizer_fingerprint_verified_against_checkpoint"])
            tokens = read_csv(root / "attention/token_attention.csv")
            self.assertTrue(any(row["token"] == "GM" and row["methylation_bearing"] == "True" for row in tokens))
            self.assertFalse(any(row["token"] in {"[CLS]", "[SEP]", "[PAD]"} for row in tokens))
            self.assertEqual(len(read_csv(root / "attention/read_attention.csv")), 12)
            layers = read_csv(root / "attention/layer_summary.csv")
            self.assertTrue(all(row["read_count"] == "1" for row in layers if row["category"] == "mixed"))
            duplicate = root / "duplicate.arrow"
            table = pa.Table.from_pylist([rows[0], rows[0]])
            with pa.OSFile(str(duplicate), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                run_attention_analysis(checkpoint, duplicate, root / "duplicate-output", batch_size=1)
            self.assertFalse((root / "duplicate-output").exists())
            mismatch = root / "mismatch.arrow"
            table = pa.Table.from_pylist([{**rows[0], "tokenizer_sha256": "wrong"}])
            with pa.OSFile(str(mismatch), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
            with self.assertRaisesRegex(ValueError, "tokenizer_sha256"):
                run_attention_analysis(checkpoint, mismatch, root / "mismatch-output")
            self.assertFalse((root / "mismatch-output").exists())
            self.assertEqual(
                {path.name for path in (root / "attention").iterdir()},
                {
                    "token_attention.csv",
                    "read_attention.csv",
                    "layer_summary.csv",
                    "manifest.json",
                },
            )


class AnalysisCliTests(unittest.TestCase):
    def test_stage_i_dry_run_defaults_to_five_folds_and_lr_c_point_three(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()) as output:
            main_for_analysis("06_run_stage_i", ["--workdir", temporary, "--dry-run"])
        options = json.loads(output.getvalue())["options"]
        self.assertEqual(options["classifier"], "logistic")
        self.assertEqual(options["regularization_c"], 0.3)
        self.assertEqual(options["n_splits"], 5)

    def test_scripts_bootstrap_from_another_working_directory(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            for stage in ("05_aggregate_samples", "06_run_stage_i", "07_benchmark_mixtures", "08_interpret_attention"):
                with self.subTest(stage=stage):
                    result = subprocess.run(
                        [sys.executable, str(root / "pipelines" / f"{stage}.py"), "--dry-run"],
                        cwd=tmpdir,
                        text=True,
                        capture_output=True,
                        check=False,
                        timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(json.loads(result.stdout)["plan_only"])

    def test_all_four_entrypoints_have_dry_run_plans_and_require_inputs_for_execution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for stage in ("05_aggregate_samples", "06_run_stage_i", "07_benchmark_mixtures", "08_interpret_attention"):
                with self.subTest(stage=stage), redirect_stdout(io.StringIO()) as stdout:
                    main_for_analysis(stage, ["--workdir", tmpdir, "--dry-run"])
                    self.assertTrue(json.loads(stdout.getvalue())["plan_only"])
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main_for_analysis(stage, ["--workdir", tmpdir])

    def test_cli_runs_aggregation_and_grouped_stage_i_and_reads_config_defaults(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "reads.csv").write_text("sample_id,read_id,probability\ns,r,0.8\n", encoding="utf-8")
            config = {
                "analysis_workflows": {
                    "05_aggregate_samples": {
                        "threshold": 0.7,
                        "top_fraction": 0.5,
                        "predictions": "reads.csv",
                        "output_dir": "aggregate",
                    }
                }
            }
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                main_for_analysis(
                    "05_aggregate_samples", ["--workdir", tmpdir, "--config", "config.json", "--top-k", "1"]
                )
            self.assertEqual(read_csv(root / "aggregate/sample_summary.csv")[0]["positive_read_count"], "1")
            write_csv(root / "features.csv", list(sample_features()[0]), sample_features())
            with redirect_stdout(io.StringIO()):
                main_for_analysis(
                    "06_run_stage_i",
                    [
                        "--workdir",
                        tmpdir,
                        "--features-csv",
                        "features.csv",
                        "--feature-columns",
                        "signal",
                        "noise",
                        "--positive-label",
                        "case",
                        "--n-splits",
                        "3",
                        "--select-k",
                        "2",
                        "--output-dir",
                        "stage-i",
                    ],
                )
            predictions = read_csv(root / "stage-i/oof_predictions.csv")
            self.assertEqual(len(predictions), 24)
            self.assertTrue((root / "stage-i/folds.json").is_file())


if __name__ == "__main__":
    unittest.main()
