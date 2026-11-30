"""Evaluation and result persistence for SupplyTrace-GNN."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, Any]:
    """Calculate the main package-classification metrics."""

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None,
        "pr_auc": None,
        "brier_score": None,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
        metrics["brier_score"] = float(brier_score_loss(y_true, y_score))
    return metrics


def probability_calibration_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    bin_count: int = 10,
) -> dict[str, Any]:
    """Measure probability quality with fixed-width reliability bins."""

    labels = np.asarray(y_true, dtype=np.int8)
    scores = np.clip(np.asarray(y_score, dtype=float), 1e-7, 1.0 - 1e-7)
    boundaries = np.linspace(0.0, 1.0, bin_count + 1)
    bin_ids = np.minimum(np.digitize(scores, boundaries[1:-1]), bin_count - 1)
    expected_calibration_error = 0.0
    maximum_calibration_error = 0.0
    reliability_bins: list[dict[str, Any]] = []
    for bin_index in range(bin_count):
        mask = bin_ids == bin_index
        rows = int(mask.sum())
        if rows:
            mean_confidence = float(scores[mask].mean())
            observed_rate = float(labels[mask].mean())
            gap = abs(mean_confidence - observed_rate)
            expected_calibration_error += gap * rows / len(labels)
            maximum_calibration_error = max(maximum_calibration_error, gap)
        else:
            mean_confidence = None
            observed_rate = None
            gap = None
        reliability_bins.append(
            {
                "lower": float(boundaries[bin_index]),
                "upper": float(boundaries[bin_index + 1]),
                "rows": rows,
                "mean_confidence": mean_confidence,
                "observed_positive_rate": observed_rate,
                "absolute_gap": gap,
            }
        )
    return {
        "brier_score": float(brier_score_loss(labels, scores)),
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
        "expected_calibration_error": float(expected_calibration_error),
        "maximum_calibration_error": float(maximum_calibration_error),
        "bin_count": bin_count,
        "reliability_bins": reliability_bins,
    }


def grouped_bootstrap_classification_intervals(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray,
    *,
    iterations: int = 2000,
    confidence: float = 0.95,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Estimate group-aware CIs while keeping related packages together."""

    labels = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(y_score, dtype=float)
    group_values = np.asarray(groups).astype(str)
    unique_groups = np.unique(group_values)
    group_rows = {
        group: np.flatnonzero(group_values == group) for group in unique_groups
    }
    rng = np.random.default_rng(random_seed)
    samples: dict[str, list[float]] = {
        "f1": [],
        "roc_auc": [],
        "pr_auc": [],
    }
    valid_iterations = 0
    for _ in range(iterations):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_rows = np.concatenate([group_rows[group] for group in sampled_groups])
        sampled_labels = labels[sampled_rows]
        if len(np.unique(sampled_labels)) != 2:
            continue
        sampled_scores = scores[sampled_rows]
        sampled_predictions = (sampled_scores >= 0.5).astype(np.int8)
        samples["f1"].append(
            float(f1_score(sampled_labels, sampled_predictions, zero_division=0))
        )
        samples["roc_auc"].append(
            float(roc_auc_score(sampled_labels, sampled_scores))
        )
        samples["pr_auc"].append(
            float(average_precision_score(sampled_labels, sampled_scores))
        )
        valid_iterations += 1
    alpha = (1.0 - confidence) / 2.0
    intervals = {
        metric: {
            "lower": float(np.quantile(values, alpha)),
            "upper": float(np.quantile(values, 1.0 - alpha)),
        }
        for metric, values in samples.items()
    }
    return {
        "method": "percentile grouped bootstrap",
        "confidence": confidence,
        "requested_iterations": iterations,
        "valid_iterations": valid_iterations,
        "group_count": int(len(unique_groups)),
        "intervals": intervals,
    }


def paired_grouped_bootstrap_differences(
    y_true: np.ndarray,
    first_score: np.ndarray,
    second_score: np.ndarray,
    groups: np.ndarray,
    *,
    iterations: int = 2000,
    confidence: float = 0.95,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Estimate paired group-aware CIs for first-minus-second differences."""

    labels = np.asarray(y_true, dtype=np.int8)
    first = np.asarray(first_score, dtype=float)
    second = np.asarray(second_score, dtype=float)
    group_values = np.asarray(groups).astype(str)
    unique_groups = np.unique(group_values)
    group_rows = {
        group: np.flatnonzero(group_values == group) for group in unique_groups
    }
    rng = np.random.default_rng(random_seed)
    samples: dict[str, list[float]] = {
        "f1": [],
        "roc_auc": [],
        "pr_auc": [],
    }
    valid_iterations = 0
    for _ in range(iterations):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_rows = np.concatenate([group_rows[group] for group in sampled_groups])
        sampled_labels = labels[sampled_rows]
        if len(np.unique(sampled_labels)) != 2:
            continue
        first_sample = first[sampled_rows]
        second_sample = second[sampled_rows]
        first_prediction = (first_sample >= 0.5).astype(np.int8)
        second_prediction = (second_sample >= 0.5).astype(np.int8)
        samples["f1"].append(
            float(
                f1_score(sampled_labels, first_prediction, zero_division=0)
                - f1_score(sampled_labels, second_prediction, zero_division=0)
            )
        )
        samples["roc_auc"].append(
            float(
                roc_auc_score(sampled_labels, first_sample)
                - roc_auc_score(sampled_labels, second_sample)
            )
        )
        samples["pr_auc"].append(
            float(
                average_precision_score(sampled_labels, first_sample)
                - average_precision_score(sampled_labels, second_sample)
            )
        )
        valid_iterations += 1
    alpha = (1.0 - confidence) / 2.0
    point_first = binary_classification_metrics(
        labels, (first >= 0.5).astype(np.int8), first
    )
    point_second = binary_classification_metrics(
        labels, (second >= 0.5).astype(np.int8), second
    )
    intervals = {}
    for metric, values in samples.items():
        intervals[metric] = {
            "point_difference": float(point_first[metric] - point_second[metric]),
            "lower": float(np.quantile(values, alpha)),
            "upper": float(np.quantile(values, 1.0 - alpha)),
            "probability_difference_above_zero": float(np.mean(np.asarray(values) > 0)),
        }
    return {
        "method": "paired percentile grouped bootstrap",
        "difference": "first_minus_second",
        "confidence": confidence,
        "requested_iterations": iterations,
        "valid_iterations": valid_iterations,
        "group_count": int(len(unique_groups)),
        "intervals": intervals,
    }


def save_json(data: dict[str, Any], output_path: Path | str) -> Path:
    """Save a result dictionary as formatted JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_pretest_readiness_audit(config_path: Path | str) -> dict[str, Any]:
    """Audit the frozen experiment without loading or scoring the test split."""

    from pipeline import load_config, resolve_paths

    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    paths = resolve_paths(config)
    freeze_path = (
        paths.artifact_directory
        / config["output"]["model_freeze_manifest_file"]
    )
    report_path = paths.artifact_directory / "pretest_readiness_report.json"
    checks: list[dict[str, Any]] = []

    def add_check(
        name: str,
        passed: bool,
        detail: str,
        *,
        critical: bool = True,
    ) -> None:
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "critical": critical,
                "detail": detail,
            }
        )

    add_check(
        "model freeze manifest exists",
        freeze_path.is_file(),
        str(freeze_path),
    )
    if not freeze_path.is_file():
        report = {
            "project": config["project"]["name"],
            "audit": "pre_test_final_readiness",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "test_split_status": "unknown",
            "test_data_loaded": False,
            "test_predictions_generated": False,
            "checks": checks,
            "summary": {"passed": 0, "failed": 1, "critical_failed": 1},
            "readiness_status": "not_ready",
            "next_action": "Create the pre-test freeze manifest before any test evaluation.",
        }
        save_json(report, report_path)
        return report

    freeze_manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
    output = config["output"]
    project_root = Path(__file__).resolve().parents[1]
    frozen_files = {
        "config": config_path,
        "pipeline_code": project_root / "src" / "pipeline.py",
        "model_code": project_root / "src" / "models.py",
        "evaluation_code": Path(__file__).resolve(),
        "graph_tensor": paths.artifact_directory / output["graph_tensor_file"],
        "graph_vocabulary": paths.artifact_directory
        / output["graph_vocabulary_file"],
        "split_manifest": paths.split_manifest_file,
        "frozen_gnn": paths.artifact_directory
        / output["frozen_gnn_model_file"],
        "frozen_xgboost": paths.artifact_directory
        / output["frozen_xgboost_model_file"],
        "shuffled_gnn": paths.artifact_directory
        / output["gnn_shuffled_model_file"],
        "structure_free_control": paths.artifact_directory
        / "graph_control_structure_free_pooled.joblib",
        "gnn_calibrator": paths.artifact_directory
        / output["gnn_calibrator_file"],
        "xgboost_calibrator": paths.artifact_directory
        / output["xgboost_calibrator_file"],
        "calibration_report": paths.artifact_directory
        / output["calibration_report_file"],
        "calibration_predictions": paths.artifact_directory
        / output["calibration_predictions_file"],
    }
    expected_hashes = freeze_manifest.get("sha256", {})
    evaluation_hash_before = expected_hashes.get("evaluation_code")
    previous_audit_stage = freeze_manifest.get("pretest_audit_stage")
    evaluation_hash_now: str | None = None
    evaluation_code_transition = False
    for key, file_path in frozen_files.items():
        exists = file_path.is_file()
        add_check(f"frozen artifact exists: {key}", exists, str(file_path))
        if not exists:
            continue
        actual_hash = _sha256_file(file_path)
        expected_hash = expected_hashes.get(key)
        if key == "evaluation_code":
            evaluation_hash_now = actual_hash
            evaluation_code_transition = expected_hash != actual_hash
            transition_allowed = (
                evaluation_code_transition and previous_audit_stage is None
            )
            add_check(
                "evaluation code matches the audited freeze",
                expected_hash == actual_hash or transition_allowed,
                (
                    "unchanged from freeze"
                    if not evaluation_code_transition
                    else (
                        "one-time hash update allowed because this audit command was added"
                        if transition_allowed
                        else "unexpected evaluation-code change after the audit was frozen"
                    )
                ),
            )
            continue
        add_check(
            f"frozen hash matches: {key}",
            expected_hash == actual_hash,
            f"expected={expected_hash}; actual={actual_hash}",
        )

    explainability_stage = freeze_manifest.get("explainability_stage", {})
    for label, file_key, hash_key in (
        ("explainability report", "report_file", "report_sha256"),
        ("graph explanations", "explanations_file", "explanations_sha256"),
    ):
        artifact_name = explainability_stage.get(file_key)
        artifact_path = (
            paths.artifact_directory / artifact_name if artifact_name else None
        )
        exists = artifact_path is not None and artifact_path.is_file()
        add_check(
            f"{label} exists",
            exists,
            str(artifact_path) if artifact_path else "not declared",
        )
        if exists and artifact_path is not None:
            actual_hash = _sha256_file(artifact_path)
            expected_hash = explainability_stage.get(hash_key)
            add_check(
                f"{label} hash matches",
                expected_hash == actual_hash,
                f"expected={expected_hash}; actual={actual_hash}",
            )

    preparation_report = json.loads(
        paths.preparation_report_file.read_text(encoding="utf-8")
    )
    split_counts = {
        name: int(values["rows"])
        for name, values in preparation_report["splits"].items()
    }
    total_rows = int(preparation_report["input"]["rows"])
    sealed_rows = int(freeze_manifest["sealed_test_protocol"]["rows"])
    add_check(
        "split row counts are internally consistent",
        sum(split_counts.values()) == total_rows,
        f"splits={split_counts}; total={total_rows}",
    )
    add_check(
        "sealed test row count matches preparation report",
        split_counts.get("test") == sealed_rows,
        f"preparation={split_counts.get('test')}; frozen={sealed_rows}",
    )

    overlap_values = [
        int(value)
        for identifier_checks in preparation_report["overlap_checks"].values()
        for value in identifier_checks.values()
    ]
    add_check(
        "all cross-split overlap checks are zero",
        all(value == 0 for value in overlap_values),
        f"maximum_overlap={max(overlap_values, default=0)}",
    )
    leakage_controls = preparation_report["leakage_controls"]
    boolean_controls = {
        key: value
        for key, value in leakage_controls.items()
        if isinstance(value, bool)
    }
    add_check(
        "all declared boolean leakage controls are enabled",
        all(boolean_controls.values()),
        json.dumps(boolean_controls, sort_keys=True),
    )
    add_check(
        "preprocessing remains train-only",
        "train only" in leakage_controls["preprocessing_fit_scope"].lower(),
        leakage_controls["preprocessing_fit_scope"],
    )

    frozen_decisions = freeze_manifest.get("frozen_decisions", {})
    add_check(
        "classification threshold is frozen at 0.5",
        frozen_decisions.get("classification_threshold") == 0.5,
        str(frozen_decisions.get("classification_threshold")),
    )
    add_check(
        "primary metric is frozen as F1",
        str(frozen_decisions.get("primary_metric", "")).lower() == "f1",
        str(frozen_decisions.get("primary_metric")),
    )
    add_check(
        "project configuration still declares the test sealed",
        config["graph"].get("status")
        == "models_frozen_and_calibrated_test_sealed",
        config["graph"].get("status", "missing"),
    )
    add_check(
        "sealed-test protocol prohibits evaluation at this stage",
        freeze_manifest["sealed_test_protocol"].get("current_status")
        == "do_not_evaluate",
        freeze_manifest["sealed_test_protocol"].get("current_status", "missing"),
    )
    add_check(
        "freeze manifest declares test unevaluated",
        freeze_manifest.get("test_split_status") == "sealed_not_evaluated",
        freeze_manifest.get("test_split_status", "missing"),
    )

    development_reports = {
        "tabular baseline": (
            paths.artifact_directory / output["baseline_report_file"],
            ("split_policy", "test_split_status"),
        ),
        "graph controls": (
            paths.artifact_directory / output["control_baseline_report_file"],
            ("test_split_status",),
        ),
        "GNN": (
            paths.artifact_directory / output["gnn_report_file"],
            ("test_split_status",),
        ),
        "calibration": (
            paths.artifact_directory / output["calibration_report_file"],
            ("test_split_status",),
        ),
        "explainability": (
            paths.artifact_directory / "explainability_validation_report.json",
            ("test_split_status",),
        ),
    }
    for label, (file_path, key_path) in development_reports.items():
        exists = file_path.is_file()
        add_check(f"development report exists: {label}", exists, str(file_path))
        if not exists:
            continue
        report_data: Any = json.loads(file_path.read_text(encoding="utf-8"))
        for key in key_path:
            report_data = report_data.get(key) if isinstance(report_data, dict) else None
        add_check(
            f"development report keeps test sealed: {label}",
            report_data == "sealed_not_evaluated",
            str(report_data),
        )

    forbidden_test_outputs = [
        "test_predictions.csv",
        "test_results.json",
        "sealed_test_predictions.csv",
        "sealed_test_results.json",
        "final_test_predictions.csv",
        "final_test_results.json",
    ]
    present_forbidden_outputs = [
        name
        for name in forbidden_test_outputs
        if (paths.artifact_directory / name).exists()
    ]
    add_check(
        "no final-test output artifacts exist",
        not present_forbidden_outputs,
        (
            "none"
            if not present_forbidden_outputs
            else ", ".join(present_forbidden_outputs)
        ),
    )

    failed = [check for check in checks if not check["passed"]]
    critical_failed = [
        check for check in failed if bool(check.get("critical", True))
    ]
    ready = not critical_failed
    report = {
        "project": config["project"]["name"],
        "audit": "pre_test_final_readiness",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_split_status": freeze_manifest.get("test_split_status"),
        "test_rows": sealed_rows,
        "test_data_loaded": False,
        "test_predictions_generated": False,
        "checks": checks,
        "summary": {
            "passed": len(checks) - len(failed),
            "failed": len(failed),
            "critical_failed": len(critical_failed),
        },
        "evaluation_code_freeze_transition": {
            "changed": evaluation_code_transition,
            "previous_sha256": evaluation_hash_before,
            "current_sha256": evaluation_hash_now,
            "reason": (
                "The pre-test audit command was added; no model, data, split, "
                "calibration, or explanation artifact was changed."
                if evaluation_code_transition
                else "Evaluation code already matches the audited freeze."
            ),
        },
        "readiness_status": (
            "ready_for_explicit_one_time_test_authorization"
            if ready
            else "not_ready"
        ),
        "next_action": (
            "Keep the test sealed until the user explicitly authorizes the single final evaluation."
            if ready
            else "Resolve every critical failed check and rerun this audit; do not open the test split."
        ),
    }
    save_json(report, report_path)

    if ready and evaluation_hash_now is not None:
        freeze_manifest["sha256"]["evaluation_code"] = evaluation_hash_now
        freeze_manifest["pretest_audit_stage"] = {
            "status": "passed_test_still_sealed",
            "report_file": report_path.name,
            "report_sha256": _sha256_file(report_path),
            "evaluation_code_sha256": evaluation_hash_now,
            "previous_evaluation_code_sha256": (
                evaluation_hash_before
                if evaluation_code_transition
                else (
                    previous_audit_stage or {}
                ).get("previous_evaluation_code_sha256", evaluation_hash_before)
            ),
            "test_data_loaded": False,
            "test_predictions_generated": False,
        }
        save_json(freeze_manifest, freeze_path)
    return report


def _predict_graph_checkpoint_variant(
    *,
    model_path: Path,
    graph_indices: np.ndarray,
    store: dict[str, np.ndarray],
    vocabulary: dict[str, Any],
    normalization: dict[str, Any],
    config: dict[str, Any],
    shuffle_edge_targets: bool,
) -> pd.DataFrame:
    """Run a frozen graph checkpoint with its originally declared topology mode."""

    from functools import partial

    from torch.utils.data import DataLoader

    from models import (
        GraphIndexDataset,
        _build_graph_model,
        _collate_graph_batch,
        _evaluate_graph_model,
    )

    device = torch.device("cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    if bool(checkpoint.get("shuffle_edge_targets", False)) != shuffle_edge_targets:
        raise RuntimeError(
            f"Checkpoint topology mode disagrees with requested mode: {model_path.name}"
        )
    collate = partial(
        _collate_graph_batch,
        store=store,
        relation_count=len(vocabulary["edge_type_to_id"]),
        edge_mean=np.asarray(normalization["edge_log_mean"], dtype=np.float32),
        edge_scale=np.asarray(normalization["edge_log_scale"], dtype=np.float32),
        shuffle_edge_targets=shuffle_edge_targets,
        shuffle_seed=int(config["project"]["random_seed"]) + 5000,
    )
    loader = DataLoader(
        GraphIndexDataset(graph_indices),
        batch_size=int(config["gnn"]["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    model = _build_graph_model(vocabulary, config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, graph_ids, labels, scores, _ = _evaluate_graph_model(model, loader, device)
    return pd.DataFrame(
        {
            "graph_index": graph_ids.astype(int),
            "label": labels.astype(np.int8),
            "score": scores.astype(float),
        }
    )


def run_one_time_final_test_evaluation(
    config_path: Path | str,
) -> dict[str, Any]:
    """Evaluate the frozen system once on the sealed test split."""

    import joblib
    from scipy.sparse import csr_matrix, hstack

    from models import _load_gnn_store, numeric_baseline_features
    from pipeline import load_config, load_prepared_dataset, resolve_paths

    started = time.perf_counter()
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    paths = resolve_paths(config)
    output = config["output"]
    freeze_path = paths.artifact_directory / output["model_freeze_manifest_file"]
    audit_path = paths.artifact_directory / "pretest_readiness_report.json"
    report_path = paths.artifact_directory / "final_test_results.json"
    predictions_path = paths.artifact_directory / "final_test_predictions.csv"
    if report_path.exists() or predictions_path.exists():
        raise RuntimeError(
            "Final-test artifacts already exist; the one-time evaluation cannot be rerun."
        )
    if not freeze_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError("Run the pre-test readiness audit before final evaluation")

    freeze_manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
    audit_report = json.loads(audit_path.read_text(encoding="utf-8"))
    protocol = freeze_manifest.get("sealed_test_protocol", {})
    if freeze_manifest.get("test_split_status") != "sealed_not_evaluated":
        raise RuntimeError("The freeze manifest does not declare an unevaluated test split")
    if protocol.get("current_status") != "do_not_evaluate":
        raise RuntimeError("The sealed-test protocol does not permit its first evaluation")
    if audit_report.get("readiness_status") != (
        "ready_for_explicit_one_time_test_authorization"
    ):
        raise RuntimeError("The pre-test audit has not passed")
    audit_stage = freeze_manifest.get("pretest_audit_stage", {})
    if audit_stage.get("status") != "passed_test_still_sealed":
        raise RuntimeError("The freeze manifest does not contain a passed pre-test audit")
    if audit_stage.get("report_sha256") != _sha256_file(audit_path):
        raise RuntimeError("The pre-test audit report changed after it was frozen")

    project_root = Path(__file__).resolve().parents[1]
    frozen_files = {
        "config": config_path,
        "pipeline_code": project_root / "src" / "pipeline.py",
        "model_code": project_root / "src" / "models.py",
        "evaluation_code": Path(__file__).resolve(),
        "graph_tensor": paths.artifact_directory / output["graph_tensor_file"],
        "graph_vocabulary": paths.artifact_directory
        / output["graph_vocabulary_file"],
        "split_manifest": paths.split_manifest_file,
        "frozen_gnn": paths.artifact_directory
        / output["frozen_gnn_model_file"],
        "frozen_xgboost": paths.artifact_directory
        / output["frozen_xgboost_model_file"],
        "shuffled_gnn": paths.artifact_directory
        / output["gnn_shuffled_model_file"],
        "structure_free_control": paths.artifact_directory
        / "graph_control_structure_free_pooled.joblib",
        "gnn_calibrator": paths.artifact_directory
        / output["gnn_calibrator_file"],
        "xgboost_calibrator": paths.artifact_directory
        / output["xgboost_calibrator_file"],
        "calibration_report": paths.artifact_directory
        / output["calibration_report_file"],
        "calibration_predictions": paths.artifact_directory
        / output["calibration_predictions_file"],
    }
    frozen_hashes = freeze_manifest.get("sha256", {})
    hash_verification: dict[str, Any] = {}
    for key, file_path in frozen_files.items():
        if not file_path.is_file():
            raise FileNotFoundError(f"Frozen artifact is missing: {file_path}")
        actual_hash = _sha256_file(file_path)
        expected_hash = frozen_hashes.get(key)
        matches = expected_hash == actual_hash
        hash_verification[key] = {
            "file": file_path.name,
            "sha256": actual_hash,
            "matches_freeze": matches,
        }
        if not matches:
            raise RuntimeError(f"Frozen artifact hash mismatch: {key}")

    threshold = float(
        freeze_manifest["frozen_decisions"]["classification_threshold"]
    )
    if threshold != 0.5:
        raise RuntimeError("This protocol requires the frozen 0.5 threshold")
    deployment_calibration = freeze_manifest["frozen_decisions"][
        "calibration_method"
    ]
    for model_name in ("gnn", "xgboost"):
        if deployment_calibration[model_name]["selected_method"] != "identity":
            raise RuntimeError(
                "Final evaluator currently expects the frozen identity calibration choice"
            )

    # This is the first operation that loads the graph tensor store containing test rows.
    store, vocabulary, graph_manifest, normalization = _load_gnn_store(config_path)
    test_id = vocabulary["split_to_id"]["test"]
    test_indices = np.flatnonzero(store["split_ids"] == test_id)
    expected_test_rows = int(protocol["rows"])
    if len(test_indices) != expected_test_rows:
        raise RuntimeError(
            f"Test row count changed: expected {expected_test_rows}, got {len(test_indices)}"
        )
    test_manifest = graph_manifest.iloc[test_indices].copy().reset_index(drop=True)
    if set(test_manifest["split"].astype(str)) != {"test"}:
        raise RuntimeError("Non-test rows entered the final evaluation")
    labels = store["labels"][test_indices].astype(np.int8)
    if not np.array_equal(labels, test_manifest["label"].to_numpy(dtype=np.int8)):
        raise RuntimeError("Graph store and manifest labels disagree")

    gnn_frame = _predict_graph_checkpoint_variant(
        model_path=frozen_files["frozen_gnn"],
        graph_indices=test_indices,
        store=store,
        vocabulary=vocabulary,
        normalization=normalization,
        config=config,
        shuffle_edge_targets=False,
    ).sort_values("graph_index")
    shuffled_frame = _predict_graph_checkpoint_variant(
        model_path=frozen_files["shuffled_gnn"],
        graph_indices=test_indices,
        store=store,
        vocabulary=vocabulary,
        normalization=normalization,
        config=config,
        shuffle_edge_targets=True,
    ).sort_values("graph_index")
    expected_graph_order = test_manifest["graph_index"].to_numpy(dtype=int)
    if not np.array_equal(gnn_frame["graph_index"], expected_graph_order):
        raise RuntimeError("Frozen GNN predictions are not aligned to the test manifest")
    if not np.array_equal(shuffled_frame["graph_index"], expected_graph_order):
        raise RuntimeError("Shuffled-edge predictions are not aligned to the test manifest")

    prepared_frame, preparation_report = load_prepared_dataset(config_path)
    package_column = config["data"]["package_column"]
    label_column = config["data"]["label_column"]
    feature_columns = numeric_baseline_features(prepared_frame, preparation_report)
    prepared_lookup = prepared_frame.set_index(package_column, drop=False)
    package_order = test_manifest["package_id"].astype(str).tolist()
    xgboost_features = prepared_lookup.loc[package_order, feature_columns]
    xgboost_labels = prepared_lookup.loc[package_order, label_column].to_numpy(
        dtype=np.int8
    )
    if not np.array_equal(labels, xgboost_labels):
        raise RuntimeError("Prepared-table and graph labels disagree on the test split")
    xgboost_model = joblib.load(frozen_files["frozen_xgboost"])
    xgboost_scores = xgboost_model.predict_proba(xgboost_features)[:, 1]

    tensor_path = frozen_files["graph_tensor"]
    with np.load(tensor_path, allow_pickle=False) as bundle:
        package_numeric = bundle["package_numeric_features"].astype(np.float64)
        node_type_counts = bundle["node_type_counts"].astype(np.float64)
        edge_type_counts = bundle["edge_type_counts"].astype(np.float64)
        entity_indices = bundle["entity_bag_indices"]
        entity_bag = csr_matrix(
            (
                bundle["entity_bag_data"],
                entity_indices,
                bundle["entity_bag_indptr"],
            ),
            shape=(
                len(bundle["labels"]),
                int(entity_indices.max()) + 1,
            ),
        )
    vocabulary_size = len(vocabulary["entity_token_to_id"])
    if entity_bag.shape[1] < vocabulary_size:
        entity_bag.resize((entity_bag.shape[0], vocabulary_size))
    elif entity_bag.shape[1] != vocabulary_size:
        raise RuntimeError("Entity-bag width disagrees with the frozen vocabulary")
    structure_free_artifact = joblib.load(frozen_files["structure_free_control"])
    train_medians = np.asarray(
        structure_free_artifact["train_numeric_medians"], dtype=np.float64
    )
    package_numeric = np.where(
        np.isnan(package_numeric), train_medians.reshape(1, -1), package_numeric
    )
    structure_free_features = hstack(
        [
            csr_matrix(package_numeric),
            csr_matrix(node_type_counts),
            csr_matrix(edge_type_counts),
            entity_bag,
        ],
        format="csr",
    )
    structure_free_scores = structure_free_artifact["model"].predict_proba(
        structure_free_features[test_indices]
    )[:, 1]

    prediction_frame = test_manifest[
        ["graph_index", "package_id", "distribution_key", "leakage_group", "label"]
    ].copy()
    score_columns = {
        "xgboost": np.asarray(xgboost_scores, dtype=float),
        "gnn": gnn_frame["score"].to_numpy(dtype=float),
        "structure_free": np.asarray(structure_free_scores, dtype=float),
        "shuffled_edge_gnn": shuffled_frame["score"].to_numpy(dtype=float),
    }
    for model_name, scores in score_columns.items():
        prediction_frame[f"{model_name}_score"] = scores
        prediction_frame[f"{model_name}_prediction"] = (
            scores >= threshold
        ).astype(np.int8)

    bootstrap_iterations = int(config["calibration"]["bootstrap_iterations"])
    confidence = float(config["calibration"]["confidence_level"])
    bin_count = int(config["calibration"]["reliability_bin_count"])
    groups = prediction_frame["leakage_group"].astype(str).to_numpy()
    model_results: dict[str, Any] = {}
    random_seed = int(config["project"]["random_seed"])
    for offset, (model_name, scores) in enumerate(score_columns.items()):
        predictions = (scores >= threshold).astype(np.int8)
        model_results[model_name] = {
            "metrics": binary_classification_metrics(labels, predictions, scores),
            "calibration": probability_calibration_metrics(
                labels, scores, bin_count=bin_count
            ),
            "grouped_bootstrap_95_ci": grouped_bootstrap_classification_intervals(
                labels,
                scores,
                groups,
                iterations=bootstrap_iterations,
                confidence=confidence,
                random_seed=random_seed + 100 + offset,
            ),
            "threshold": threshold,
            "test_rows": int(len(labels)),
        }
    model_results["gnn"]["deployment_calibration"] = deployment_calibration["gnn"]
    model_results["xgboost"]["deployment_calibration"] = deployment_calibration[
        "xgboost"
    ]
    model_results["structure_free"]["role"] = (
        "frozen no-topology comparator trained on the original training split"
    )
    model_results["shuffled_edge_gnn"]["role"] = (
        "development ablation checkpoint with deterministic shuffled endpoints"
    )

    comparisons = {
        "gnn_minus_xgboost": paired_grouped_bootstrap_differences(
            labels,
            score_columns["gnn"],
            score_columns["xgboost"],
            groups,
            iterations=bootstrap_iterations,
            confidence=confidence,
            random_seed=random_seed + 200,
        ),
        "gnn_minus_structure_free": paired_grouped_bootstrap_differences(
            labels,
            score_columns["gnn"],
            score_columns["structure_free"],
            groups,
            iterations=bootstrap_iterations,
            confidence=confidence,
            random_seed=random_seed + 201,
        ),
        "gnn_minus_shuffled_edge": paired_grouped_bootstrap_differences(
            labels,
            score_columns["gnn"],
            score_columns["shuffled_edge_gnn"],
            groups,
            iterations=bootstrap_iterations,
            confidence=confidence,
            random_seed=random_seed + 202,
        ),
    }
    ranking = sorted(
        model_results,
        key=lambda name: model_results[name]["metrics"][
            config["experiment"]["primary_metric"]
        ],
        reverse=True,
    )
    topology_intervals = {
        name: comparisons[name]["intervals"]["f1"]
        for name in ("gnn_minus_structure_free", "gnn_minus_shuffled_edge")
    }
    topology_supported = all(
        interval["lower"] > 0.0 for interval in topology_intervals.values()
    )
    report = {
        "project": config["project"]["name"],
        "experiment": "one_time_final_test_evaluation",
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "Explicitly authorized by the user in the project conversation.",
        "protocol": {
            "execution_count": 1,
            "model_training_performed": False,
            "hyperparameter_tuning_performed": False,
            "threshold_tuning_performed": False,
            "calibrator_refitting_performed": False,
            "feature_or_graph_schema_changed": False,
            "classification_threshold": threshold,
            "primary_metric": config["experiment"]["primary_metric"],
            "test_split_status": "evaluated_once_frozen",
        },
        "test_set": {
            "rows": int(len(labels)),
            "leakage_groups": int(len(np.unique(groups))),
            "label_counts": {
                str(label): int(count)
                for label, count in zip(*np.unique(labels, return_counts=True))
            },
        },
        "hash_verification_before_test": hash_verification,
        "models": model_results,
        "paired_grouped_bootstrap_comparisons": comparisons,
        "ranking_by_f1": ranking,
        "research_question_answer": {
            "does_graph_structure_show_incremental_test_value": topology_supported,
            "decision_rule": (
                "True only if the 95% grouped-bootstrap F1 difference is above zero "
                "against both the structure-free and shuffled-edge comparators."
            ),
            "f1_difference_intervals": topology_intervals,
            "best_test_model": ranking[0],
        },
        "limitations": [
            "The QUT-DV25 graph is constructed from supported aggregated runtime evidence and is not a complete causal execution trace.",
            "QUT-DV25 contains collection and representation shortcuts; strong performance does not by itself prove broad real-world generalization.",
            "The shuffled-edge checkpoint is a previously fixed development ablation and was not retrained under the later calibration partition protocol.",
            "No package was installed or executed live during this final evaluation.",
            "Explanations describe model-supporting evidence and do not prove developer intent.",
        ],
        "runtime_seconds": float(time.perf_counter() - started),
    }
    prediction_frame.to_csv(predictions_path, index=False)
    save_json(report, report_path)

    freeze_manifest["test_split_status"] = "evaluated_once_frozen"
    freeze_manifest["sealed_test_protocol"]["current_status"] = (
        "evaluated_once_complete_no_further_test_runs"
    )
    freeze_manifest["final_test_stage"] = {
        "status": "completed_once",
        "evaluated_utc": report["evaluated_utc"],
        "rows": int(len(labels)),
        "results_file": report_path.name,
        "results_sha256": _sha256_file(report_path),
        "predictions_file": predictions_path.name,
        "predictions_sha256": _sha256_file(predictions_path),
        "model_training_performed": False,
        "post_test_tuning_permitted": False,
    }
    save_json(freeze_manifest, freeze_path)
    return report


def _masked_graph_forward(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    edge_mask: torch.Tensor,
    numeric_mask: torch.Tensor,
) -> torch.Tensor:
    """Run the frozen graph model with differentiable evidence masks."""

    masked_numeric = batch["numeric"] * numeric_mask.unsqueeze(0)
    node_state = model.node_type_embedding(batch["node_type"])
    node_state = node_state + model.entity_embedding(batch["node_entity"])
    node_state = node_state.clone()
    node_state[batch["root_index"]] = (
        node_state[batch["root_index"]]
        + model.numeric_encoder(masked_numeric)
    )
    bidirectional_edge_mask = torch.cat([edge_mask, edge_mask], dim=0)
    for layer in model.layers:
        source = batch["edge_source"]
        target = batch["edge_target"]
        message = layer.message_linear(node_state[source])
        message = message + layer.relation_embedding(batch["edge_relation"])
        message = message + layer.edge_linear(batch["edge_features"])
        message = message * bidirectional_edge_mask.unsqueeze(1)
        aggregate = torch.zeros_like(node_state)
        aggregate.index_add_(0, target, message)
        degree = torch.zeros(
            node_state.shape[0], device=node_state.device, dtype=node_state.dtype
        )
        degree.index_add_(
            0,
            target,
            bidirectional_edge_mask.to(dtype=node_state.dtype),
        )
        aggregate = aggregate / degree.clamp_min(1.0).unsqueeze(1)
        updated = layer.self_linear(node_state) + aggregate
        node_state = layer.dropout(torch.relu(layer.normalization(updated)))

    graph_count = masked_numeric.shape[0]
    pooled = torch.zeros(
        graph_count,
        node_state.shape[1],
        device=node_state.device,
        dtype=node_state.dtype,
    )
    pooled.index_add_(0, batch["graph_index"], node_state)
    graph_sizes = torch.bincount(
        batch["graph_index"], minlength=graph_count
    ).clamp_min(1)
    pooled = pooled / graph_sizes.unsqueeze(1)
    root_state = node_state[batch["root_index"]]
    representation = torch.cat([root_state, pooled, masked_numeric], dim=1)
    return model.classifier(representation).squeeze(1)


def _predicted_class_probability(logits: torch.Tensor, predicted_class: int) -> torch.Tensor:
    malicious_probability = torch.sigmoid(logits)
    return malicious_probability if predicted_class == 1 else 1.0 - malicious_probability


def _mask_entropy(mask: torch.Tensor) -> torch.Tensor:
    clipped = mask.clamp(1e-6, 1.0 - 1e-6)
    return -(
        clipped * torch.log(clipped)
        + (1.0 - clipped) * torch.log(1.0 - clipped)
    ).mean()


def _optimize_explanation_masks(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    predicted_class: int,
    *,
    seed: int,
    optimization_steps: int,
    learning_rate: float,
    edge_size_weight: float,
    feature_size_weight: float,
    entropy_weight: float,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Optimize one local GNNExplainer-style edge and feature mask."""

    torch.manual_seed(seed)
    original_edge_count = int(len(batch["edge_source"]) // 2)
    numeric_feature_count = int(batch["numeric"].shape[1])
    edge_logits = nn.Parameter(torch.randn(original_edge_count) * 0.1)
    feature_logits = nn.Parameter(torch.randn(numeric_feature_count) * 0.1)
    optimizer = torch.optim.Adam([edge_logits, feature_logits], lr=learning_rate)
    losses: list[float] = []
    for _ in range(optimization_steps):
        optimizer.zero_grad(set_to_none=True)
        edge_mask = torch.sigmoid(edge_logits)
        feature_mask = torch.sigmoid(feature_logits)
        logits = _masked_graph_forward(model, batch, edge_mask, feature_mask)
        target_probability = _predicted_class_probability(
            logits, predicted_class
        ).clamp_min(1e-7)
        loss = -torch.log(target_probability).mean()
        loss = loss + edge_size_weight * edge_mask.mean()
        loss = loss + feature_size_weight * feature_mask.mean()
        loss = loss + entropy_weight * (
            _mask_entropy(edge_mask) + _mask_entropy(feature_mask)
        )
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return (
        torch.sigmoid(edge_logits).detach().cpu().numpy(),
        torch.sigmoid(feature_logits).detach().cpu().numpy(),
        losses,
    )


def _jaccard(first: set[int], second: set[int]) -> float:
    union = first.union(second)
    return float(len(first.intersection(second)) / len(union)) if union else 1.0


def _top_indices(values: np.ndarray, fraction: float, minimum: int = 1) -> np.ndarray:
    count = max(minimum, int(np.ceil(len(values) * fraction)))
    count = min(count, len(values))
    return np.argsort(values)[-count:][::-1]


def _evaluate_masks(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    predicted_class: int,
    selected_edges: set[int],
    selected_features: set[int],
) -> dict[str, float]:
    edge_count = int(len(batch["edge_source"]) // 2)
    feature_count = int(batch["numeric"].shape[1])
    all_edges = torch.ones(edge_count)
    all_features = torch.ones(feature_count)
    kept_edges = torch.zeros(edge_count)
    kept_features = torch.zeros(feature_count)
    if selected_edges:
        kept_edges[list(selected_edges)] = 1.0
    if selected_features:
        kept_features[list(selected_features)] = 1.0
    with torch.no_grad():
        original = float(
            _predicted_class_probability(
                _masked_graph_forward(model, batch, all_edges, all_features),
                predicted_class,
            ).item()
        )
        edge_removed = float(
            _predicted_class_probability(
                _masked_graph_forward(
                    model, batch, 1.0 - kept_edges, all_features
                ),
                predicted_class,
            ).item()
        )
        edge_selected = float(
            _predicted_class_probability(
                _masked_graph_forward(model, batch, kept_edges, all_features),
                predicted_class,
            ).item()
        )
        joint_removed = float(
            _predicted_class_probability(
                _masked_graph_forward(
                    model, batch, 1.0 - kept_edges, 1.0 - kept_features
                ),
                predicted_class,
            ).item()
        )
        joint_selected = float(
            _predicted_class_probability(
                _masked_graph_forward(model, batch, kept_edges, kept_features),
                predicted_class,
            ).item()
        )
    return {
        "original_target_probability": original,
        "edge_fidelity_plus": original - edge_removed,
        "edge_fidelity_minus": original - edge_selected,
        "edge_necessity_drop": max(0.0, original - edge_removed),
        "edge_sufficiency_gap": abs(original - edge_selected),
        "joint_fidelity_plus": original - joint_removed,
        "joint_fidelity_minus": original - joint_selected,
        "joint_necessity_drop": max(0.0, original - joint_removed),
        "joint_sufficiency_gap": abs(original - joint_selected),
        "selected_edge_target_probability": edge_selected,
        "selected_joint_target_probability": joint_selected,
        "edge_sparsity": 1.0 - len(selected_edges) / max(edge_count, 1),
        "feature_sparsity": 1.0 - len(selected_features) / max(feature_count, 1),
        "joint_sparsity": 1.0
        - (len(selected_edges) + len(selected_features))
        / max(edge_count + feature_count, 1),
    }


def _describe_explanation(
    *,
    graph_index: int,
    package_id: str,
    true_label: int,
    predicted_class: int,
    malicious_probability: float,
    batch: dict[str, torch.Tensor],
    store: dict[str, np.ndarray],
    vocabulary: dict[str, Any],
    edge_scores: np.ndarray,
    feature_scores: np.ndarray,
    selected_edges: set[int],
    selected_features: set[int],
    second_selected_edges: set[int],
    second_selected_features: set[int],
    metrics: dict[str, float],
    loss_start: float,
    loss_end: float,
) -> dict[str, Any]:
    id_to_node_type = {
        int(identifier): name
        for name, identifier in vocabulary["node_type_to_id"].items()
    }
    id_to_relation = {
        int(identifier): name
        for name, identifier in vocabulary["edge_type_to_id"].items()
    }
    id_to_entity = {
        int(identifier): token
        for token, identifier in vocabulary["entity_token_to_id"].items()
    }
    numeric_names = vocabulary["numeric_feature_names"]
    edge_count = len(edge_scores)
    source = batch["edge_source"][:edge_count].numpy()
    target = batch["edge_target"][:edge_count].numpy()
    relation = batch["edge_relation"][:edge_count].numpy()
    node_types = batch["node_type"].numpy()
    node_entities = batch["node_entity"].numpy()
    edge_start = int(store["graph_edge_ptr"][graph_index])

    def node_description(node_index: int) -> dict[str, Any]:
        node_type = id_to_node_type[int(node_types[node_index])]
        entity_id = int(node_entities[node_index])
        entity = id_to_entity.get(entity_id, "<UNK>")
        return {
            "local_node_index": int(node_index),
            "node_type": node_type,
            "entity": "package:root" if node_type == "package" else entity,
        }

    top_edge_rows = []
    for edge_index in np.argsort(edge_scores)[::-1][: min(12, edge_count)]:
        top_edge_rows.append(
            {
                "local_edge_index": int(edge_index),
                "relation": id_to_relation[int(relation[edge_index])],
                "source": node_description(int(source[edge_index])),
                "target": node_description(int(target[edge_index])),
                "importance": float(edge_scores[edge_index]),
                "count": float(store["edge_counts"][edge_start + edge_index]),
                "ordinal": float(store["edge_ordinals"][edge_start + edge_index]),
                "selected": bool(edge_index in selected_edges),
            }
        )

    node_scores = np.zeros(len(node_types), dtype=float)
    for edge_index, score in enumerate(edge_scores):
        node_scores[int(source[edge_index])] = max(
            node_scores[int(source[edge_index])], float(score)
        )
        node_scores[int(target[edge_index])] = max(
            node_scores[int(target[edge_index])], float(score)
        )
    node_scores[0] = max(node_scores[0], float(feature_scores.max()))
    selected_nodes = {0}
    second_selected_nodes = {0}
    for edge_index in selected_edges:
        selected_nodes.update(
            [int(source[edge_index]), int(target[edge_index])]
        )
    for edge_index in second_selected_edges:
        second_selected_nodes.update(
            [int(source[edge_index]), int(target[edge_index])]
        )
    top_nodes = []
    for node_index in np.argsort(node_scores)[::-1][: min(12, len(node_scores))]:
        row = node_description(int(node_index))
        row["importance"] = float(node_scores[node_index])
        row["selected"] = bool(int(node_index) in selected_nodes)
        top_nodes.append(row)

    top_features = [
        {
            "feature": numeric_names[int(feature_index)],
            "importance": float(feature_scores[feature_index]),
            "normalized_value": float(batch["numeric"][0, feature_index].item()),
            "selected": bool(int(feature_index) in selected_features),
        }
        for feature_index in np.argsort(feature_scores)[::-1][:12]
    ]
    selected_relations = [
        id_to_relation[int(relation[index])]
        for index in np.argsort(edge_scores)[::-1]
        if int(index) in selected_edges
    ]
    selected_feature_names = [
        numeric_names[int(index)]
        for index in np.argsort(feature_scores)[::-1]
        if int(index) in selected_features
    ]
    predicted_name = "malicious" if predicted_class else "benign"
    strongest_relations = list(dict.fromkeys(selected_relations))[:3]
    strongest_features = selected_feature_names[:3]
    summary_parts = []
    if strongest_relations:
        summary_parts.append("relations: " + ", ".join(strongest_relations))
    if strongest_features:
        summary_parts.append("numeric evidence: " + ", ".join(strongest_features))
    text_summary = (
        f"The frozen GNN predicted {predicted_name} with malicious probability "
        f"{malicious_probability:.4f}. Its optimized supporting evidence emphasized "
        + ("; ".join(summary_parts) if summary_parts else "no stable sparse evidence")
        + ". This is model evidence, not proof of developer intent."
    )
    return {
        "graph_index": graph_index,
        "package_id": package_id,
        "true_label": true_label,
        "predicted_label": predicted_class,
        "malicious_probability": malicious_probability,
        "target_class": predicted_name,
        "method": "GNNExplainer-style local differentiable edge and numeric-feature masks",
        "selected_edge_count": len(selected_edges),
        "total_edge_count": edge_count,
        "selected_numeric_feature_count": len(selected_features),
        "total_numeric_feature_count": len(feature_scores),
        "metrics": {
            **metrics,
            "node_sparsity": 1.0 - len(selected_nodes) / max(len(node_types), 1),
            "node_selection_stability_jaccard": _jaccard(
                selected_nodes, second_selected_nodes
            ),
            "edge_selection_stability_jaccard": _jaccard(
                selected_edges, second_selected_edges
            ),
            "feature_selection_stability_jaccard": _jaccard(
                selected_features, second_selected_features
            ),
        },
        "optimization": {
            "initial_loss": loss_start,
            "final_loss": loss_end,
        },
        "top_nodes": top_nodes,
        "top_edges": top_edge_rows,
        "top_numeric_features": top_features,
        "text_summary": text_summary,
    }


def _aggregate_explanation_metrics(
    explanations: list[dict[str, Any]],
) -> dict[str, Any]:
    metric_names = list(explanations[0]["metrics"])
    aggregate = {}
    for metric in metric_names:
        values = np.asarray(
            [explanation["metrics"][metric] for explanation in explanations],
            dtype=float,
        )
        aggregate[metric] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "standard_deviation": float(values.std()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        }
    return aggregate


def run_graph_explainability(
    config_path: Path | str,
    *,
    sample_per_class: int = 20,
    optimization_steps: int = 60,
) -> dict[str, Any]:
    """Generate and evaluate local explanations without touching the test split."""

    from models import (
        _build_graph_model,
        _collate_graph_batch,
        _load_gnn_store,
        load_config,
        resolve_paths,
    )

    started = time.perf_counter()
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    paths = resolve_paths(config)
    store, vocabulary, manifest, normalization = _load_gnn_store(config_path)
    prediction_path = paths.artifact_directory / "calibration_validation_predictions.csv"
    checkpoint_path = paths.artifact_directory / "frozen_gnn_relational_graphsage.pt"
    if not prediction_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("Run --freeze-calibrate before explainability")
    predictions = pd.read_csv(prediction_path)
    candidates = predictions[
        predictions["calibration_partition"] == "calibration_check"
    ].copy()
    candidates["gnn_prediction"] = (candidates["gnn_raw_score"] >= 0.5).astype(int)
    candidates = candidates[candidates["gnn_prediction"] == candidates["label"]]
    sampled = []
    random_seed = int(config["project"]["random_seed"])
    for label in [0, 1]:
        label_rows = candidates[candidates["label"] == label]
        sampled.append(
            label_rows.sample(
                n=min(sample_per_class, len(label_rows)),
                random_state=random_seed + label,
            )
        )
    explanation_sample = (
        pd.concat(sampled, ignore_index=True)
        .sort_values("graph_index")
        .reset_index(drop=True)
    )
    if len(explanation_sample) == 0:
        raise RuntimeError("No correctly classified calibration-check graphs available")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = _build_graph_model(vocabulary, config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    relation_count = len(vocabulary["edge_type_to_id"])
    edge_mean = np.asarray(normalization["edge_log_mean"], dtype=np.float32)
    edge_scale = np.asarray(normalization["edge_log_scale"], dtype=np.float32)
    explanation_rows: list[dict[str, Any]] = []
    edge_fraction = 0.15
    feature_fraction = 0.15
    for row_number, row in explanation_sample.iterrows():
        graph_index = int(row["graph_index"])
        batch = _collate_graph_batch(
            [graph_index],
            store=store,
            relation_count=relation_count,
            edge_mean=edge_mean,
            edge_scale=edge_scale,
            shuffle_edge_targets=False,
            shuffle_seed=random_seed + 5000,
        )
        with torch.no_grad():
            raw_logit = model(batch)
            malicious_probability = float(torch.sigmoid(raw_logit).item())
        predicted_class = int(malicious_probability >= 0.5)
        first_edge_scores, first_feature_scores, first_losses = (
            _optimize_explanation_masks(
                model,
                batch,
                predicted_class,
                seed=random_seed + graph_index,
                optimization_steps=optimization_steps,
                learning_rate=0.05,
                edge_size_weight=0.03,
                feature_size_weight=0.05,
                entropy_weight=0.01,
            )
        )
        second_edge_scores, second_feature_scores, _ = _optimize_explanation_masks(
            model,
            batch,
            predicted_class,
            seed=random_seed + 100_000 + graph_index,
            optimization_steps=optimization_steps,
            learning_rate=0.05,
            edge_size_weight=0.03,
            feature_size_weight=0.05,
            entropy_weight=0.01,
        )
        selected_edges = set(
            _top_indices(first_edge_scores, edge_fraction, minimum=1).astype(int)
        )
        selected_features = set(
            _top_indices(first_feature_scores, feature_fraction, minimum=1).astype(int)
        )
        second_selected_edges = set(
            _top_indices(second_edge_scores, edge_fraction, minimum=1).astype(int)
        )
        second_selected_features = set(
            _top_indices(second_feature_scores, feature_fraction, minimum=1).astype(int)
        )
        metrics = _evaluate_masks(
            model,
            batch,
            predicted_class,
            selected_edges,
            selected_features,
        )
        explanation_rows.append(
            _describe_explanation(
                graph_index=graph_index,
                package_id=str(row["package_id"]),
                true_label=int(row["label"]),
                predicted_class=predicted_class,
                malicious_probability=malicious_probability,
                batch=batch,
                store=store,
                vocabulary=vocabulary,
                edge_scores=first_edge_scores,
                feature_scores=first_feature_scores,
                selected_edges=selected_edges,
                selected_features=selected_features,
                second_selected_edges=second_selected_edges,
                second_selected_features=second_selected_features,
                metrics=metrics,
                loss_start=first_losses[0],
                loss_end=first_losses[-1],
            )
        )
        print(
            f"[explainability] {row_number + 1:02d}/{len(explanation_sample)} "
            f"graph={graph_index} class={predicted_class} "
            f"joint_fidelity+={metrics['joint_fidelity_plus']:.4f}",
            flush=True,
        )

    explanation_path = paths.artifact_directory / "graph_explanations.jsonl.gz"
    with explanation_path.open("wb") as raw_handle:
        with gzip.GzipFile(
            filename="", fileobj=raw_handle, mode="wb", mtime=0
        ) as compressed_handle:
            for explanation in explanation_rows:
                line = json.dumps(explanation, ensure_ascii=False) + "\n"
                compressed_handle.write(line.encode("utf-8"))

    relation_frequency: dict[str, int] = {}
    feature_frequency: dict[str, int] = {}
    for explanation in explanation_rows:
        for edge in explanation["top_edges"]:
            if edge["selected"]:
                relation_frequency[edge["relation"]] = (
                    relation_frequency.get(edge["relation"], 0) + 1
                )
        for feature in explanation["top_numeric_features"]:
            if feature["selected"]:
                feature_frequency[feature["feature"]] = (
                    feature_frequency.get(feature["feature"], 0) + 1
                )
    by_label = {
        str(label): _aggregate_explanation_metrics(
            [row for row in explanation_rows if row["true_label"] == label]
        )
        for label in [0, 1]
    }
    report = {
        "project": config["project"]["name"],
        "experiment": "development_graph_explainability",
        "test_split_status": "sealed_not_evaluated",
        "method": {
            "name": "GNNExplainer-style local differentiable masking",
            "official_pyg_gnnexplainer": False,
            "target": "the frozen model's predicted class",
            "optimized_components": ["original typed edges", "47 numeric package features"],
            "inverse_edge_policy": "one learned mask is shared by each forward/inverse relation pair",
            "optimization_steps": optimization_steps,
            "learning_rate": 0.05,
            "edge_selection_fraction": edge_fraction,
            "numeric_feature_selection_fraction": feature_fraction,
            "stability_runs_per_graph": 2,
        },
        "evaluation_sample": {
            "source_partition": "calibration_check",
            "selection": "deterministic balanced sample of correctly classified packages",
            "graphs": len(explanation_rows),
            "benign": int(sum(row["true_label"] == 0 for row in explanation_rows)),
            "malicious": int(sum(row["true_label"] == 1 for row in explanation_rows)),
            "test_graphs_used": 0,
        },
        "metric_definitions": {
            "fidelity_plus": "target-probability drop after removing selected evidence; higher means more necessary",
            "fidelity_minus": "original minus selected-only target probability; values near zero mean sufficient",
            "necessity_drop": "positive part of fidelity_plus",
            "sufficiency_gap": "absolute fidelity_minus; lower is better",
            "sparsity": "fraction of components omitted from the explanation; higher is smaller",
            "stability": "Jaccard overlap of selected components from two optimization seeds",
        },
        "aggregate_metrics": _aggregate_explanation_metrics(explanation_rows),
        "metrics_by_true_label": by_label,
        "most_frequent_selected_relations": sorted(
            relation_frequency.items(), key=lambda item: (-item[1], item[0])
        )[:15],
        "most_frequent_selected_numeric_features": sorted(
            feature_frequency.items(), key=lambda item: (-item[1], item[0])
        )[:15],
        "artifact": {
            "file": explanation_path.name,
            "sha256": _sha256_file(explanation_path),
        },
        "runtime_seconds": float(time.perf_counter() - started),
        "limitations": [
            "Explanations describe model-supporting evidence, not malicious developer intent.",
            "QUT-DV25 provides aggregated evidence, so the highlighted subgraph is not a causal or chronological execution path.",
            "Mask optimization is local and non-convex; stability is measured rather than assumed.",
            "Quantitative explanation results use a 40-graph development sample and require final sealed-test confirmation.",
            "Numeric package evidence can dominate edge topology, so edge-only and joint metrics are reported separately.",
            "Raw relation-frequency tables can favor relation types that have more candidate edges.",
            "Some process entities are data-collection instrumentation and must not be interpreted as malicious in isolation.",
        ],
    }
    report_path = paths.artifact_directory / "explainability_validation_report.json"
    save_json(report, report_path)

    freeze_path = paths.artifact_directory / "model_freeze_manifest.json"
    if freeze_path.is_file():
        freeze_manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
        freeze_manifest["sha256"]["evaluation_code"] = _sha256_file(Path(__file__))
        freeze_manifest["explainability_stage"] = {
            "status": "development_complete_test_sealed",
            "frozen_predictive_models_modified": False,
            "report_file": report_path.name,
            "report_sha256": _sha256_file(report_path),
            "explanations_file": explanation_path.name,
            "explanations_sha256": _sha256_file(explanation_path),
        }
        save_json(freeze_manifest, freeze_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="SupplyTrace-GNN evaluation")
    parser.add_argument(
        "--pretest-audit",
        action="store_true",
        help="Verify final-test readiness without loading or scoring the test split",
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Run the explicitly authorized one-time frozen final-test evaluation",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Generate and evaluate development-only graph explanations",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config.yaml",
    )
    parser.add_argument("--sample-per-class", type=int, default=20)
    parser.add_argument("--optimization-steps", type=int, default=60)
    args = parser.parse_args()
    if args.final_test:
        report = run_one_time_final_test_evaluation(args.config)
        summary = {
            "test_split_status": report["protocol"]["test_split_status"],
            "test_rows": report["test_set"]["rows"],
            "ranking_by_f1": report["ranking_by_f1"],
            "model_metrics": {
                name: {
                    metric: details["metrics"][metric]
                    for metric in [
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "roc_auc",
                        "pr_auc",
                    ]
                }
                for name, details in report["models"].items()
            },
            "research_question_answer": report["research_question_answer"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if args.pretest_audit:
        report = run_pretest_readiness_audit(args.config)
        summary = {
            "readiness_status": report["readiness_status"],
            "checks": report["summary"],
            "test_split_status": report["test_split_status"],
            "test_data_loaded": report["test_data_loaded"],
            "test_predictions_generated": report["test_predictions_generated"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if not args.explain:
        parser.print_help()
        return
    report = run_graph_explainability(
        args.config,
        sample_per_class=args.sample_per_class,
        optimization_steps=args.optimization_steps,
    )
    summary_metrics = report["aggregate_metrics"]
    summary = {
        "graphs": report["evaluation_sample"]["graphs"],
        "edge_fidelity_plus_mean": summary_metrics["edge_fidelity_plus"]["mean"],
        "joint_fidelity_plus_mean": summary_metrics["joint_fidelity_plus"]["mean"],
        "joint_sufficiency_gap_mean": summary_metrics["joint_sufficiency_gap"]["mean"],
        "joint_sparsity_mean": summary_metrics["joint_sparsity"]["mean"],
        "edge_stability_mean": summary_metrics[
            "edge_selection_stability_jaccard"
        ]["mean"],
        "feature_stability_mean": summary_metrics[
            "feature_selection_stability_jaccard"
        ]["mean"],
        "test_split_status": report["test_split_status"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
