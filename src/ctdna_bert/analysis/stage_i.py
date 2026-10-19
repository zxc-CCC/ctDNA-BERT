from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from .common import (
    csv_rows,
    finite_float,
    positive_integer,
    require_identifier,
    sha256_file,
    staged_output_directory,
    write_csv,
    write_json,
)


def cross_validate_samples(
    rows: Iterable[Mapping[str, object]],
    feature_columns: list[str],
    *,
    n_splits: int = 5,
    seed: int = 42,
    select_k: int = 2000,
    positive_label: str | None = None,
    classifier: str = "logistic",
    regularization_c: float | None = None,
) -> dict[str, object]:
    """Five-fold stratified LR by default, with patient-isolated fold preprocessing."""

    import numpy as np
    from sklearn import __version__ as sklearn_version
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        log_loss,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    positive_integer(n_splits, "n_splits")
    positive_integer(select_k, "select_k")
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer within [0, 2**32)")
    if classifier not in {"svm-rbf", "logistic"}:
        raise ValueError("classifier must be svm-rbf or logistic")
    if regularization_c is None:
        regularization_c = 20.0 if classifier == "svm-rbf" else 0.3
    regularization_c = finite_float(regularization_c, "regularization_c")
    if regularization_c <= 0:
        raise ValueError("regularization_c must be positive")
    if not feature_columns or len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Explicit, unique feature_columns are required")
    forbidden = set(feature_columns) & {"sample_id", "patient_id", "label"}
    if forbidden:
        raise ValueError(f"Identity and label columns cannot be features: {sorted(forbidden)}")

    samples, patients, raw_labels, vectors = [], [], [], []
    seen_samples = set()
    patient_labels = {}
    for row in rows:
        sample = require_identifier(row.get("sample_id"), "sample_id")
        patient = require_identifier(row.get("patient_id"), "patient_id")
        label = require_identifier(row.get("label"), "label")
        if sample in seen_samples:
            raise ValueError(f"Duplicate sample_id: {sample!r}")
        if patient in patient_labels and patient_labels[patient] != label:
            raise ValueError(f"Patient {patient!r} has conflicting labels")
        vector = []
        for column in feature_columns:
            if column not in row:
                raise ValueError(f"Missing feature column: {column}")
            value = row[column]
            if value is None or str(value).strip().lower() in {"", "na", "nan", "null"}:
                vector.append(float("nan"))
            else:
                vector.append(finite_float(value, f"feature {column!r} for sample {sample!r}"))
        vectors.append(np.asarray(vector, dtype=np.float64))
        samples.append(sample)
        patients.append(patient)
        raw_labels.append(label)
        seen_samples.add(sample)
        patient_labels[patient] = label

    classes = sorted(set(raw_labels))
    if len(classes) < 2:
        raise ValueError("At least two label classes are required")
    if len(classes) == 2 and positive_label not in classes:
        raise ValueError("Binary analysis requires an explicit positive_label present in the input labels")
    if len(classes) > 2 and positive_label is not None:
        raise ValueError("positive_label applies only to binary analyses")
    patient_class_counts = Counter(patient_labels.values())
    if any(patient_class_counts[label] < n_splits for label in classes):
        raise ValueError("Each class needs at least n_splits distinct patients")
    matrix = np.vstack(vectors)
    del vectors
    class_to_id = {label: index for index, label in enumerate(classes)}
    labels = np.asarray([class_to_id[label] for label in raw_labels])
    groups = np.asarray(patients)
    probabilities = np.full((len(samples), len(classes)), np.nan)
    decision_scores = np.full(len(samples), np.nan)
    predicted_labels = np.full(len(samples), -1, dtype=int)
    folds = np.full(len(samples), -1, dtype=int)
    fold_records = []
    selector_k = min(select_k, len(feature_columns))
    # Stratify distinct patients, keeping all repeated samples in the same fold.
    unique_patients, first, patient_indices = np.unique(groups, return_index=True, return_inverse=True)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (training_groups, test_groups) in enumerate(
        splitter.split(unique_patients, labels[first]), start=1
    ):
        train = np.flatnonzero(np.isin(patient_indices, training_groups))
        test = np.flatnonzero(np.isin(patient_indices, test_groups))
        training_patients = sorted(set(groups[train]))
        testing_patients = sorted(set(groups[test]))
        if set(training_patients) & set(testing_patients):
            raise RuntimeError("Patient overlap detected between training and test fold")
        if set(labels[train]) != set(range(len(classes))):
            raise ValueError(f"Fold {fold} training set lacks a class; use fewer folds or more patients")
        estimator = (
            SVC(
                C=regularization_c,
                kernel="rbf",
                gamma=1 / selector_k,
                class_weight="balanced",
                probability=True,
                random_state=seed,
            )
            if classifier == "svm-rbf"
            else LogisticRegression(
                C=regularization_c,
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            )
        )
        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("selector", SelectKBest(f_classif, k=selector_k)),
                ("scaler", StandardScaler()),
                ("classifier", estimator),
            ]
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConvergenceWarning)
            try:
                pipeline.fit(matrix[train], labels[train])
            except ConvergenceWarning as exc:
                raise RuntimeError(f"Classifier did not converge in training fold {fold}") from exc
        predicted = pipeline.predict_proba(matrix[test])
        model_classes = pipeline.named_steps["classifier"].classes_.astype(int)
        probabilities[np.ix_(test, model_classes)] = predicted
        predicted_labels[test] = pipeline.predict(matrix[test])
        if len(classes) == 2:
            direction = 1 if class_to_id[positive_label] == 1 else -1
            decision_scores[test] = direction * pipeline.decision_function(matrix[test])
        folds[test] = fold
        selected = pipeline.named_steps["selector"].get_support(indices=True)
        imputer_stats = pipeline.named_steps["imputer"].statistics_
        fold_records.append(
            {
                "fold": fold,
                "training_samples": [samples[index] for index in train],
                "test_samples": [samples[index] for index in test],
                "training_patients": training_patients,
                "test_patients": testing_patients,
                "training_class_counts": dict(Counter(raw_labels[index] for index in train)),
                "test_class_counts": dict(Counter(raw_labels[index] for index in test)),
                "selected_features": [feature_columns[index] for index in selected],
                "imputer_training_medians": {
                    feature: float(value) if np.isfinite(value) else None
                    for feature, value in zip(feature_columns, imputer_stats)
                },
                "scaler_training_means": pipeline.named_steps["scaler"].mean_.tolist(),
                "scaler_training_scales": pipeline.named_steps["scaler"].scale_.tolist(),
            }
        )
    if not np.isfinite(probabilities).all() or (folds < 1).any():
        raise RuntimeError("Every sample must have exactly one finite held-out probability vector")
    metrics = {
        "sample_count": len(samples),
        "patient_count": len(patient_labels),
        "classes": classes,
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted_labels)),
        "macro_f1": float(f1_score(labels, predicted_labels, average="macro", zero_division=0)),
        "log_loss": float(log_loss(labels, probabilities, labels=list(range(len(classes))))),
        "confusion_matrix": confusion_matrix(labels, predicted_labels, labels=list(range(len(classes)))).tolist(),
        "statistical_unit": "sample; patient identity is used to keep all related samples in one fold",
        "evaluation": "pooled stratified out-of-fold predictions with patient isolation",
        "probability_column_classes": {f"probability_{index}": label for index, label in enumerate(classes)},
    }
    if len(classes) == 2:
        positive_index = class_to_id[positive_label]
        binary_labels = (labels == positive_index).astype(int)
        positive_probabilities = probabilities[:, positive_index]
        calibration_bins = []
        bin_ids = np.minimum((positive_probabilities * 10).astype(int), 9)
        for bin_index in range(10):
            lower, upper = bin_index / 10, (bin_index + 1) / 10
            include = bin_ids == bin_index
            count = int(include.sum())
            calibration_bins.append(
                {
                    "lower": float(lower),
                    "upper": float(upper),
                    "sample_count": count,
                    "mean_probability": float(positive_probabilities[include].mean()) if count else None,
                    "observed_positive_fraction": float(binary_labels[include].mean()) if count else None,
                }
            )
        metrics.update(
            {
                "positive_label": positive_label,
                "roc_auc": float(roc_auc_score(binary_labels, positive_probabilities)),
                "roc_auc_decision_score": float(roc_auc_score(binary_labels, decision_scores)),
                "average_precision": float(average_precision_score(binary_labels, positive_probabilities)),
                "brier_score": float(brier_score_loss(binary_labels, positive_probabilities)),
                "calibration_bins": calibration_bins,
            }
        )
    else:
        metrics["macro_ovr_roc_auc"] = float(
            roc_auc_score(
                labels,
                probabilities,
                average="macro",
                multi_class="ovr",
                labels=list(range(len(classes))),
            )
        )
    prediction_rows = []
    for index, sample in enumerate(samples):
        prediction_rows.append(
            {
                "sample_id": sample,
                "patient_id": patients[index],
                "label": raw_labels[index],
                "fold": int(folds[index]),
                "predicted_label": classes[predicted_labels[index]],
                **{
                    f"probability_{label_id}": float(probability)
                    for label_id, probability in enumerate(probabilities[index])
                },
                **(
                    {
                        "positive_probability": float(probabilities[index, class_to_id[positive_label]]),
                        "positive_decision_score": float(decision_scores[index]),
                    }
                    if len(classes) == 2
                    else {}
                ),
            }
        )
    return {
        "predictions": prediction_rows,
        "metrics": metrics,
        "folds": fold_records,
        "configuration": {
            "classifier": classifier,
            "implementation_scope": "fixed-model stratified cross-validation of numeric sample features",
            "C": regularization_c,
            "class_weight": "balanced",
            "max_iter": -1 if classifier == "svm-rbf" else 2000,
            "gamma": 1 / selector_k if classifier == "svm-rbf" else None,
            "probability_method": "SVC internal Platt fit within outer training data"
            if classifier == "svm-rbf"
            else "logistic link",
            "prediction_rule": "classifier.predict; SVM class decisions use its decision function",
            "selection": "fold-internal ANOVA SelectKBest",
            "select_k": selector_k,
            "feature_columns": feature_columns,
            "n_splits": n_splits,
            "splitter": "StratifiedKFold",
            "split_unit": "patient",
            "shuffle": True,
            "seed": seed,
            "preprocessing_order": [
                "training-fold median imputation",
                "ANOVA selection",
                "StandardScaler",
                "classifier",
            ],
            "scorer_retraining": False,
            "hyperparameter_search": False,
            "nested_cross_validation": False,
            "sklearn_version": sklearn_version,
        },
    }


def run_stage_i(
    features_csv: str | Path,
    output_dir: str | Path,
    feature_columns: list[str],
    **options,
) -> dict[str, object]:
    features_csv, output_dir = Path(features_csv), Path(output_dir)
    with staged_output_directory(output_dir) as staged:
        results = cross_validate_samples(
            csv_rows(features_csv, ["sample_id", "patient_id", "label", *feature_columns]),
            feature_columns,
            **options,
        )
        predictions = results.pop("predictions")
        write_csv(staged / "oof_predictions.csv", list(predictions[0]), predictions)
        write_json(staged / "metrics.json", results["metrics"])
        write_json(staged / "folds.json", results["folds"])
        manifest = {
            "workflow": "06_run_stage_i",
            "status": "complete",
            "plan_only": False,
            "input": str(features_csv.resolve()),
            "input_sha256": sha256_file(features_csv),
            "configuration": results["configuration"],
            "sample_count": results["metrics"]["sample_count"],
            "patient_count": results["metrics"]["patient_count"],
            "oof_predictions": str((output_dir / "oof_predictions.csv").resolve()),
        }
        write_json(staged / "manifest.json", manifest)
    return manifest
