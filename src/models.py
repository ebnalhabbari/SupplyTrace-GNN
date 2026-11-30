"""Model definitions and training commands for SupplyTrace-GNN.

This file keeps the project's tabular baselines, graph controls, and future
GNN family in one place. The held-out test split remains sealed until model
choices are frozen.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from functools import partial
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from scipy.sparse import csr_matrix, hstack
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from xgboost import XGBClassifier

from evaluation import (
    binary_classification_metrics,
    grouped_bootstrap_classification_intervals,
    paired_grouped_bootstrap_differences,
    probability_calibration_metrics,
)
from pipeline import DEFAULT_CONFIG, load_config, load_prepared_dataset, resolve_paths


def numeric_baseline_features(
    frame: pd.DataFrame,
    preparation_report: dict[str, Any],
) -> list[str]:
    """Select allowed numeric behavior columns without identifiers or metadata."""

    allowed = preparation_report["model_feature_policy"]["allowed_columns"]
    columns = [column for column in allowed if is_numeric_dtype(frame[column])]
    if not columns:
        raise ValueError("No numeric behavior features are available for baselines")
    forbidden = {
        "Package_Name",
        "Level",
        "__distribution_key",
        "__feature_fingerprint",
        "__leakage_group",
        "__split",
    }
    leaked = sorted(forbidden.intersection(columns))
    if leaked:
        raise ValueError(f"Forbidden columns entered the baseline: {leaked}")
    return columns


def build_random_forest_baseline(random_seed: int = 42) -> Pipeline:
    """Build the Random Forest baseline with train-only median imputation."""

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=500,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_xgboost_baseline(random_seed: int = 42) -> Pipeline:
    """Build the XGBoost baseline with conservative fixed hyperparameters."""

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                XGBClassifier(
                    n_estimators=400,
                    max_depth=6,
                    learning_rate=0.05,
                    min_child_weight=1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_mlp_baseline(random_seed: int = 42) -> Pipeline:
    """Build a small MLP baseline with train-only scaling and early stopping."""

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    batch_size=128,
                    learning_rate_init=1e-3,
                    max_iter=300,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=20,
                    random_state=random_seed,
                ),
            ),
        ]
    )


def baseline_registry(random_seed: int = 42) -> dict[str, Pipeline]:
    """Return the three preregistered tabular baseline pipelines."""

    return {
        "random_forest": build_random_forest_baseline(random_seed),
        "xgboost": build_xgboost_baseline(random_seed),
        "mlp": build_mlp_baseline(random_seed),
    }


def train_tabular_baselines(
    config_path: Path | str = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train on train only and evaluate on validation while keeping test sealed."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    frame, preparation_report = load_prepared_dataset(config_path)
    package_column = config["data"]["package_column"]
    label_column = config["data"]["label_column"]
    random_seed = int(config["project"]["random_seed"])
    primary_metric = config["experiment"]["primary_metric"]
    feature_columns = numeric_baseline_features(frame, preparation_report)

    train_frame = frame[frame["__split"] == "train"].copy()
    validation_frame = frame[frame["__split"] == "validation"].copy()
    x_train = train_frame[feature_columns]
    y_train = train_frame[label_column].astype(int).to_numpy()
    x_validation = validation_frame[feature_columns]
    y_validation = validation_frame[label_column].astype(int).to_numpy()

    predictions = validation_frame[[package_column, label_column]].copy()
    results: dict[str, Any] = {}
    fitted_models: dict[str, Pipeline] = {}
    for model_name, model in baseline_registry(random_seed).items():
        started = time.perf_counter()
        model.fit(x_train, y_train)
        training_seconds = time.perf_counter() - started

        score = model.predict_proba(x_validation)[:, 1]
        prediction = (score >= 0.5).astype(np.int8)
        metrics = binary_classification_metrics(y_validation, prediction, score)
        model_path = paths.artifact_directory / f"baseline_{model_name}.joblib"
        joblib.dump(model, model_path)
        fitted_models[model_name] = model

        predictions[f"{model_name}__score"] = score
        predictions[f"{model_name}__prediction"] = prediction
        fitted_estimator = model.named_steps["model"]
        results[model_name] = {
            "metrics": metrics,
            "threshold": 0.5,
            "training_seconds": float(training_seconds),
            "model_file": model_path.name,
            "fit_rows": int(len(train_frame)),
            "validation_rows": int(len(validation_frame)),
            "fit_scope": "train only",
            "iterations": int(getattr(fitted_estimator, "n_iter_", 0)),
        }

    best_model = max(
        results,
        key=lambda model_name: results[model_name]["metrics"][primary_metric],
    )
    non_numeric_allowed = [
        column
        for column in preparation_report["model_feature_policy"]["allowed_columns"]
        if column not in feature_columns
    ]
    univariate_auc: list[dict[str, Any]] = []
    for column in feature_columns:
        values = validation_frame[column].astype(float)
        values = values.fillna(train_frame[column].astype(float).median()).to_numpy()
        raw_auc = float(roc_auc_score(y_validation, values))
        univariate_auc.append(
            {
                "feature": column,
                "oriented_roc_auc": max(raw_auc, 1.0 - raw_auc),
                "raw_roc_auc": raw_auc,
            }
        )
    univariate_auc.sort(key=lambda item: item["oriented_roc_auc"], reverse=True)

    xgboost_importances = sorted(
        (
            {
                "feature": column,
                "importance": float(importance),
            }
            for column, importance in zip(
                feature_columns,
                fitted_models["xgboost"].named_steps["model"].feature_importances_,
                strict=True,
            )
        ),
        key=lambda item: item["importance"],
        reverse=True,
    )

    shuffled_labels = np.random.default_rng(random_seed + 1000).permutation(y_train)
    permutation_model = build_xgboost_baseline(random_seed + 1000)
    permutation_model.fit(x_train, shuffled_labels)
    permutation_score = permutation_model.predict_proba(x_validation)[:, 1]
    permutation_prediction = (permutation_score >= 0.5).astype(np.int8)
    permutation_metrics = binary_classification_metrics(
        y_validation,
        permutation_prediction,
        permutation_score,
    )
    report: dict[str, Any] = {
        "project": config["project"]["name"],
        "experiment": "tabular_baseline_validation",
        "random_seed": random_seed,
        "feature_view": "aggregated numeric runtime behavior",
        "numeric_feature_count": len(feature_columns),
        "numeric_features": feature_columns,
        "non_numeric_evidence_reserved_for_graph_stage": non_numeric_allowed,
        "split_policy": {
            "training_split": "train",
            "selection_split": "validation",
            "test_split_status": "sealed_not_evaluated",
            "preprocessing": "fit on train only inside each sklearn Pipeline",
        },
        "primary_metric": primary_metric,
        "best_validation_model": best_model,
        "models": results,
        "feature_diagnostics": {
            "top_univariate_validation_auc": univariate_auc[:15],
            "top_xgboost_train_fitted_importance": xgboost_importances[:15],
            "interpretation": (
                "High multivariate performance must be treated as provisional. "
                "No package identifier or split metadata is present in this feature view."
            ),
        },
        "permuted_label_sanity_check": {
            "model": "xgboost",
            "training_labels": "randomly permuted",
            "expected_result": "near-chance validation performance",
            "metrics": permutation_metrics,
        },
    }

    report_path = paths.artifact_directory / config["output"]["baseline_report_file"]
    predictions_path = (
        paths.artifact_directory / config["output"]["baseline_predictions_file"]
    )
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    predictions.to_csv(predictions_path, index=False)
    return report, predictions


def _control_classifier(random_seed: int, sparse_input: bool) -> Pipeline:
    """Build a simple linear control whose preprocessing is fitted on train only."""

    scaler = MaxAbsScaler() if sparse_input else StandardScaler()
    return Pipeline(
        steps=[
            ("scaler", scaler),
            (
                "model",
                LogisticRegression(
                    solver="saga" if sparse_input else "lbfgs",
                    C=1.0,
                    class_weight="balanced",
                    max_iter=2000,
                    tol=1e-3,
                    random_state=random_seed,
                ),
            ),
        ]
    )


def train_graph_control_baselines(
    config_path: Path | str = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Measure shortcut and structure-free performance without using graph topology."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    random_seed = int(config["project"]["random_seed"])
    primary_metric = config["experiment"]["primary_metric"]
    tensor_path = paths.artifact_directory / config["output"]["graph_tensor_file"]
    vocabulary_path = (
        paths.artifact_directory / config["output"]["graph_vocabulary_file"]
    )
    manifest_path = (
        paths.artifact_directory / config["output"]["graph_tensor_manifest_file"]
    )
    if not tensor_path.is_file() or not vocabulary_path.is_file():
        raise FileNotFoundError("Graph tensor artifacts are missing. Run --tensorize-graphs first.")

    with np.load(tensor_path, allow_pickle=False) as bundle:
        graph_node_ptr = bundle["graph_node_ptr"]
        graph_edge_ptr = bundle["graph_edge_ptr"]
        package_numeric = bundle["package_numeric_features"].astype(np.float64)
        node_type_counts = bundle["node_type_counts"].astype(np.float64)
        edge_type_counts = bundle["edge_type_counts"].astype(np.float64)
        entity_bag = csr_matrix(
            (
                bundle["entity_bag_data"],
                bundle["entity_bag_indices"],
                bundle["entity_bag_indptr"],
            ),
            shape=(
                len(bundle["labels"]),
                int(bundle["entity_bag_indices"].max()) + 1,
            ),
        )
        labels = bundle["labels"].astype(np.int8)
        split_ids = bundle["split_ids"].astype(np.int8)

    with vocabulary_path.open("r", encoding="utf-8") as handle:
        vocabulary = json.load(handle)
    expected_vocabulary_size = len(vocabulary["entity_token_to_id"])
    if entity_bag.shape[1] < expected_vocabulary_size:
        entity_bag.resize((entity_bag.shape[0], expected_vocabulary_size))
    elif entity_bag.shape[1] != expected_vocabulary_size:
        raise ValueError("Entity-bag width does not match the saved train vocabulary")

    train_indices = np.flatnonzero(split_ids == vocabulary["split_to_id"]["train"])
    validation_indices = np.flatnonzero(
        split_ids == vocabulary["split_to_id"]["validation"]
    )
    train_medians = np.nanmedian(package_numeric[train_indices], axis=0)
    train_medians = np.where(np.isnan(train_medians), 0.0, train_medians)
    package_numeric = np.where(
        np.isnan(package_numeric),
        train_medians.reshape(1, -1),
        package_numeric,
    )

    graph_size = np.column_stack(
        [np.diff(graph_node_ptr), np.diff(graph_edge_ptr)]
    ).astype(np.float64)
    node_type_presence = (node_type_counts > 0).astype(np.float64)
    typed_histogram = np.hstack([node_type_counts, edge_type_counts])
    structure_free_pooled = hstack(
        [
            csr_matrix(package_numeric),
            csr_matrix(node_type_counts),
            csr_matrix(edge_type_counts),
            entity_bag,
        ],
        format="csr",
    )

    feature_views: dict[str, tuple[Any, bool, str]] = {
        "graph_size_only": (
            graph_size,
            False,
            "total node count and total edge count only",
        ),
        "node_type_presence_only": (
            node_type_presence,
            False,
            "binary presence of each node type only",
        ),
        "typed_histogram": (
            typed_histogram,
            False,
            "node-type and edge-type counts with no adjacency",
        ),
        "structure_free_pooled": (
            structure_free_pooled,
            True,
            "numeric package evidence plus pooled typed entities and type histograms; no adjacency",
        ),
    }

    manifest = pd.read_csv(manifest_path)
    validation_manifest = manifest.iloc[validation_indices]
    predictions = validation_manifest[["package_id", "label"]].copy()
    results: dict[str, Any] = {}
    y_train = labels[train_indices]
    y_validation = labels[validation_indices]

    for offset, (name, (features, sparse_input, description)) in enumerate(
        feature_views.items()
    ):
        model = _control_classifier(random_seed + offset, sparse_input)
        started = time.perf_counter()
        model.fit(features[train_indices], y_train)
        training_seconds = time.perf_counter() - started
        score = model.predict_proba(features[validation_indices])[:, 1]
        prediction = (score >= 0.5).astype(np.int8)
        metrics = binary_classification_metrics(y_validation, prediction, score)
        model_path = paths.artifact_directory / f"graph_control_{name}.joblib"
        artifact = {
            "model": model,
            "feature_view": name,
            "description": description,
            "train_numeric_medians": (
                train_medians if name == "structure_free_pooled" else None
            ),
        }
        joblib.dump(artifact, model_path)
        reloaded_artifact = joblib.load(model_path)
        reloaded_score = reloaded_artifact["model"].predict_proba(
            features[validation_indices]
        )[:, 1]
        reload_max_abs_score_difference = float(
            np.max(np.abs(score - reloaded_score))
        )
        predictions[f"{name}__score"] = score
        predictions[f"{name}__prediction"] = prediction
        results[name] = {
            "description": description,
            "feature_dimension": int(features.shape[1]),
            "metrics": metrics,
            "threshold": 0.5,
            "training_seconds": float(training_seconds),
            "fit_scope": "train only",
            "validation_rows": int(len(validation_indices)),
            "model_file": model_path.name,
            "iterations": int(np.max(model.named_steps["model"].n_iter_)),
            "reload_max_abs_score_difference": reload_max_abs_score_difference,
        }

    best_model = max(
        results,
        key=lambda name: results[name]["metrics"][primary_metric],
    )
    shuffled_labels = np.random.default_rng(random_seed + 1000).permutation(y_train)
    permutation_model = _control_classifier(random_seed + 1000, sparse_input=True)
    permutation_model.fit(structure_free_pooled[train_indices], shuffled_labels)
    permutation_score = permutation_model.predict_proba(
        structure_free_pooled[validation_indices]
    )[:, 1]
    permutation_prediction = (permutation_score >= 0.5).astype(np.int8)
    permutation_metrics = binary_classification_metrics(
        y_validation,
        permutation_prediction,
        permutation_score,
    )
    report: dict[str, Any] = {
        "project": config["project"]["name"],
        "experiment": "graph_shortcut_and_structure_free_validation",
        "random_seed": random_seed,
        "vocabulary_fit_split": "train",
        "training_rows": int(len(train_indices)),
        "validation_rows": int(len(validation_indices)),
        "test_split_status": "sealed_not_evaluated",
        "primary_metric": primary_metric,
        "best_validation_control": best_model,
        "controls": results,
        "permuted_label_sanity_check": {
            "feature_view": "structure_free_pooled",
            "training_labels": "randomly permuted",
            "expected_result": "near-chance validation performance",
            "metrics": permutation_metrics,
        },
        "interpretation_policy": {
            "graph_size_only": "quantifies pure graph-size shortcut strength",
            "node_type_presence_only": "quantifies missing-modality shortcut strength",
            "typed_histogram": "tests typed evidence counts without topology",
            "structure_free_pooled": "strong no-topology comparator for the future GNN",
            "future_gnn_requirement": (
                "A GNN must beat relevant controls and survive shuffled-edge ablation "
                "before claiming structural value."
            ),
        },
        "leakage_controls": {
            "package_identifier_used_as_feature": False,
            "validation_entities_used_for_vocabulary": False,
            "test_entities_used_for_vocabulary": False,
            "test_labels_used_for_training_or_selection": False,
            "numeric_imputation_fit_scope": "train only",
        },
    }
    report_path = (
        paths.artifact_directory / config["output"]["control_baseline_report_file"]
    )
    predictions_path = (
        paths.artifact_directory
        / config["output"]["control_baseline_predictions_file"]
    )
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    predictions.to_csv(predictions_path, index=False)
    return report, predictions


class GraphIndexDataset(Dataset[int]):
    """A lightweight dataset that exposes only approved graph indices."""

    def __init__(self, graph_indices: np.ndarray) -> None:
        self.graph_indices = np.asarray(graph_indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.graph_indices))

    def __getitem__(self, item: int) -> int:
        return int(self.graph_indices[item])


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible CPU training."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _load_gnn_store(
    config_path: Path | str,
) -> tuple[dict[str, np.ndarray], dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Load graph tensors and fit numeric normalization on train only."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    tensor_path = paths.artifact_directory / config["output"]["graph_tensor_file"]
    vocabulary_path = (
        paths.artifact_directory / config["output"]["graph_vocabulary_file"]
    )
    manifest_path = (
        paths.artifact_directory / config["output"]["graph_tensor_manifest_file"]
    )
    if not tensor_path.is_file() or not vocabulary_path.is_file():
        raise FileNotFoundError("Graph tensors are missing. Run --tensorize-graphs first.")

    required_arrays = [
        "node_type_ids",
        "node_entity_ids",
        "edge_sources",
        "edge_targets",
        "edge_type_ids",
        "edge_counts",
        "edge_ordinals",
        "graph_node_ptr",
        "graph_edge_ptr",
        "package_numeric_features",
        "labels",
        "split_ids",
    ]
    with np.load(tensor_path, allow_pickle=False) as bundle:
        store = {name: bundle[name] for name in required_arrays}
    with vocabulary_path.open("r", encoding="utf-8") as handle:
        vocabulary = json.load(handle)
    manifest = pd.read_csv(manifest_path)

    train_id = vocabulary["split_to_id"]["train"]
    train_indices = np.flatnonzero(store["split_ids"] == train_id)
    numeric = store["package_numeric_features"].astype(np.float32)
    numeric_mean = np.nanmean(numeric[train_indices], axis=0)
    numeric_mean = np.where(np.isnan(numeric_mean), 0.0, numeric_mean)
    numeric_filled = np.where(np.isnan(numeric), numeric_mean.reshape(1, -1), numeric)
    numeric_scale = np.std(numeric_filled[train_indices], axis=0)
    numeric_scale = np.where(numeric_scale < 1e-6, 1.0, numeric_scale)
    numeric_normalized = (numeric_filled - numeric_mean.reshape(1, -1)) / numeric_scale.reshape(1, -1)
    store["package_numeric_features"] = np.clip(
        numeric_normalized, -10.0, 10.0
    ).astype(np.float32)

    edge_sum = np.zeros(2, dtype=np.float64)
    edge_square_sum = np.zeros(2, dtype=np.float64)
    train_edge_count = 0
    edge_ptr = store["graph_edge_ptr"]
    for graph_index in train_indices:
        start = int(edge_ptr[graph_index])
        end = int(edge_ptr[graph_index + 1])
        if end <= start:
            continue
        edge_values = np.column_stack(
            [
                np.log1p(np.maximum(store["edge_counts"][start:end], 0.0)),
                np.log1p(np.maximum(store["edge_ordinals"][start:end], 0.0)),
            ]
        ).astype(np.float64)
        edge_sum += edge_values.sum(axis=0)
        edge_square_sum += np.square(edge_values).sum(axis=0)
        train_edge_count += len(edge_values)
    edge_mean = edge_sum / max(train_edge_count, 1)
    edge_variance = edge_square_sum / max(train_edge_count, 1) - np.square(edge_mean)
    edge_scale = np.sqrt(np.maximum(edge_variance, 1e-6))

    normalization = {
        "fit_split": "train",
        "numeric_mean": numeric_mean.astype(float).tolist(),
        "numeric_scale": numeric_scale.astype(float).tolist(),
        "edge_log_mean": edge_mean.astype(float).tolist(),
        "edge_log_scale": edge_scale.astype(float).tolist(),
        "numeric_clip": [-10.0, 10.0],
    }
    return store, vocabulary, manifest, normalization


def _collate_graph_batch(
    graph_indices: list[int],
    *,
    store: dict[str, np.ndarray],
    relation_count: int,
    edge_mean: np.ndarray,
    edge_scale: np.ndarray,
    shuffle_edge_targets: bool,
    shuffle_seed: int,
) -> dict[str, torch.Tensor]:
    """Combine variable-size graphs and add inverse typed relations."""

    node_types: list[np.ndarray] = []
    node_entities: list[np.ndarray] = []
    graph_membership: list[np.ndarray] = []
    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    relations: list[np.ndarray] = []
    edge_features: list[np.ndarray] = []
    root_indices: list[int] = []
    numeric_rows: list[np.ndarray] = []
    labels: list[int] = []
    graph_offset = 0

    node_ptr = store["graph_node_ptr"]
    edge_ptr = store["graph_edge_ptr"]
    for batch_graph_index, graph_index in enumerate(graph_indices):
        node_start = int(node_ptr[graph_index])
        node_end = int(node_ptr[graph_index + 1])
        edge_start = int(edge_ptr[graph_index])
        edge_end = int(edge_ptr[graph_index + 1])
        node_count = node_end - node_start
        root_indices.append(graph_offset)
        node_types.append(store["node_type_ids"][node_start:node_end].astype(np.int64))
        node_entities.append(
            store["node_entity_ids"][node_start:node_end].astype(np.int64)
        )
        graph_membership.append(
            np.full(node_count, batch_graph_index, dtype=np.int64)
        )

        source = (
            store["edge_sources"][edge_start:edge_end].astype(np.int64)
            - node_start
            + graph_offset
        )
        target = (
            store["edge_targets"][edge_start:edge_end].astype(np.int64)
            - node_start
            + graph_offset
        )
        relation = store["edge_type_ids"][edge_start:edge_end].astype(np.int64)
        edge_value = np.column_stack(
            [
                np.log1p(
                    np.maximum(store["edge_counts"][edge_start:edge_end], 0.0)
                ),
                np.log1p(
                    np.maximum(store["edge_ordinals"][edge_start:edge_end], 0.0)
                ),
            ]
        ).astype(np.float32)
        edge_value = ((edge_value - edge_mean) / edge_scale).astype(np.float32)

        if shuffle_edge_targets and len(target) > 1:
            rng = np.random.default_rng(shuffle_seed + int(graph_index))
            target = target[rng.permutation(len(target))]

        sources.extend([source, target])
        targets.extend([target, source])
        relations.extend([relation, relation + relation_count])
        edge_features.extend([edge_value, edge_value])
        numeric_rows.append(store["package_numeric_features"][graph_index])
        labels.append(int(store["labels"][graph_index]))
        graph_offset += node_count

    return {
        "node_type": torch.from_numpy(np.concatenate(node_types)).long(),
        "node_entity": torch.from_numpy(np.concatenate(node_entities)).long(),
        "graph_index": torch.from_numpy(np.concatenate(graph_membership)).long(),
        "edge_source": torch.from_numpy(np.concatenate(sources)).long(),
        "edge_target": torch.from_numpy(np.concatenate(targets)).long(),
        "edge_relation": torch.from_numpy(np.concatenate(relations)).long(),
        "edge_features": torch.from_numpy(np.concatenate(edge_features)).float(),
        "root_index": torch.tensor(root_indices, dtype=torch.long),
        "numeric": torch.from_numpy(np.asarray(numeric_rows, dtype=np.float32)),
        "label": torch.tensor(labels, dtype=torch.float32),
        "graph_id": torch.tensor(graph_indices, dtype=torch.long),
    }


class TypedGraphSAGELayer(nn.Module):
    """A relation-aware mean-aggregation message-passing layer."""

    def __init__(self, hidden_dimension: int, relation_count: int, dropout: float) -> None:
        super().__init__()
        self.self_linear = nn.Linear(hidden_dimension, hidden_dimension)
        self.message_linear = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.relation_embedding = nn.Embedding(relation_count, hidden_dimension)
        self.edge_linear = nn.Linear(2, hidden_dimension, bias=False)
        self.normalization = nn.LayerNorm(hidden_dimension)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_state: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
        relation: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        message = self.message_linear(node_state[source])
        message = message + self.relation_embedding(relation)
        message = message + self.edge_linear(edge_features)
        aggregate = torch.zeros_like(node_state)
        aggregate.index_add_(0, target, message)
        degree = torch.zeros(
            node_state.shape[0], device=node_state.device, dtype=node_state.dtype
        )
        degree.index_add_(0, target, torch.ones_like(target, dtype=node_state.dtype))
        aggregate = aggregate / degree.clamp_min(1.0).unsqueeze(1)
        updated = self.self_linear(node_state) + aggregate
        return self.dropout(torch.relu(self.normalization(updated)))


class TypedGraphSAGE(nn.Module):
    """Graph-level classifier using typed entities, relations, and package evidence."""

    def __init__(
        self,
        node_type_count: int,
        entity_count: int,
        relation_count: int,
        numeric_feature_count: int,
        hidden_dimension: int,
        layer_count: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.node_type_embedding = nn.Embedding(node_type_count, hidden_dimension)
        self.entity_embedding = nn.Embedding(
            entity_count, hidden_dimension, padding_idx=0
        )
        self.numeric_encoder = nn.Linear(numeric_feature_count, hidden_dimension)
        self.layers = nn.ModuleList(
            [
                TypedGraphSAGELayer(hidden_dimension, relation_count, dropout)
                for _ in range(layer_count)
            ]
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dimension * 2 + numeric_feature_count, hidden_dimension),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        node_state = self.node_type_embedding(batch["node_type"])
        node_state = node_state + self.entity_embedding(batch["node_entity"])
        node_state = node_state.clone()
        node_state[batch["root_index"]] = (
            node_state[batch["root_index"]]
            + self.numeric_encoder(batch["numeric"])
        )
        for layer in self.layers:
            node_state = layer(
                node_state,
                batch["edge_source"],
                batch["edge_target"],
                batch["edge_relation"],
                batch["edge_features"],
            )

        graph_count = batch["numeric"].shape[0]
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
        representation = torch.cat([root_state, pooled, batch["numeric"]], dim=1)
        return self.classifier(representation).squeeze(1)


def _move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in batch.items()}


def _evaluate_graph_model(
    model: TypedGraphSAGE,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]:
    model.eval()
    graph_ids: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    total_loss = 0.0
    total_rows = 0
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    with torch.no_grad():
        for raw_batch in loader:
            batch = _move_batch(raw_batch, device)
            logits = model(batch)
            total_loss += float(criterion(logits, batch["label"]).item())
            total_rows += int(len(batch["label"]))
            graph_ids.append(batch["graph_id"].cpu().numpy())
            labels.append(batch["label"].cpu().numpy().astype(np.int8))
            scores.append(torch.sigmoid(logits).cpu().numpy())
    graph_id_array = np.concatenate(graph_ids)
    label_array = np.concatenate(labels)
    score_array = np.concatenate(scores)
    prediction_array = (score_array >= 0.5).astype(np.int8)
    metrics = binary_classification_metrics(
        label_array, prediction_array, score_array
    )
    return (
        metrics,
        graph_id_array,
        label_array,
        score_array,
        total_loss / max(total_rows, 1),
    )


def _build_graph_model(
    vocabulary: dict[str, Any], config: dict[str, Any]
) -> TypedGraphSAGE:
    gnn_config = config["gnn"]
    base_relation_count = len(vocabulary["edge_type_to_id"])
    return TypedGraphSAGE(
        node_type_count=len(vocabulary["node_type_to_id"]),
        entity_count=len(vocabulary["entity_token_to_id"]),
        relation_count=base_relation_count * 2,
        numeric_feature_count=len(vocabulary["numeric_feature_names"]),
        hidden_dimension=int(gnn_config["hidden_dimension"]),
        layer_count=int(gnn_config["message_passing_layers"]),
        dropout=float(gnn_config["dropout"]),
    )


def _train_one_graph_variant(
    *,
    variant_name: str,
    shuffle_edge_targets: bool,
    store: dict[str, np.ndarray],
    vocabulary: dict[str, Any],
    normalization: dict[str, Any],
    config: dict[str, Any],
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    model_path: Path,
    device: torch.device,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    """Train one graph variant and retain its best validation checkpoint."""

    random_seed = int(config["project"]["random_seed"])
    gnn_config = config["gnn"]
    _seed_everything(random_seed)
    base_relation_count = len(vocabulary["edge_type_to_id"])
    edge_mean = np.asarray(normalization["edge_log_mean"], dtype=np.float32)
    edge_scale = np.asarray(normalization["edge_log_scale"], dtype=np.float32)
    collate = partial(
        _collate_graph_batch,
        store=store,
        relation_count=base_relation_count,
        edge_mean=edge_mean,
        edge_scale=edge_scale,
        shuffle_edge_targets=shuffle_edge_targets,
        shuffle_seed=random_seed + 5000,
    )
    generator = torch.Generator().manual_seed(random_seed)
    train_loader = DataLoader(
        GraphIndexDataset(train_indices),
        batch_size=int(gnn_config["batch_size"]),
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        generator=generator,
    )
    validation_loader = DataLoader(
        GraphIndexDataset(validation_indices),
        batch_size=int(gnn_config["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    model = _build_graph_model(vocabulary, config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(gnn_config["learning_rate"]),
        weight_decay=float(gnn_config["weight_decay"]),
    )
    criterion = nn.BCEWithLogitsLoss()
    best_f1 = -1.0
    best_roc_auc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    patience_used = 0
    history: list[dict[str, Any]] = []
    training_started = time.perf_counter()

    for epoch in range(1, int(gnn_config["max_epochs"]) + 1):
        model.train()
        epoch_loss = 0.0
        epoch_rows = 0
        for raw_batch in train_loader:
            batch = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = criterion(logits, batch["label"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += float(loss.item()) * len(batch["label"])
            epoch_rows += int(len(batch["label"]))

        validation_metrics, _, _, _, validation_loss = _evaluate_graph_model(
            model, validation_loader, device
        )
        train_loss = epoch_loss / max(epoch_rows, 1)
        history.append(
            {
                "variant": variant_name,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                **{f"validation_{key}": value for key, value in validation_metrics.items() if key != "confusion_matrix"},
            }
        )
        print(
            f"[{variant_name}] epoch={epoch:02d} train_loss={train_loss:.4f} "
            f"val_loss={validation_loss:.4f} f1={validation_metrics['f1']:.4f} "
            f"roc_auc={validation_metrics['roc_auc']:.4f}",
            flush=True,
        )

        improved = validation_metrics["f1"] > (
            best_f1 + float(gnn_config["minimum_improvement"])
        ) or (
            abs(validation_metrics["f1"] - best_f1)
            <= float(gnn_config["minimum_improvement"])
            and validation_metrics["roc_auc"] > best_roc_auc
        )
        if improved:
            best_f1 = float(validation_metrics["f1"])
            best_roc_auc = float(validation_metrics["roc_auc"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_used = 0
        else:
            patience_used += 1
            if patience_used >= int(gnn_config["early_stopping_patience"]):
                break

    if best_state is None:
        raise RuntimeError(f"No checkpoint was selected for {variant_name}")
    model.load_state_dict(best_state)
    final_metrics, graph_ids, labels, scores, validation_loss = _evaluate_graph_model(
        model, validation_loader, device
    )
    checkpoint = {
        "model_state_dict": best_state,
        "model_class": "TypedGraphSAGE",
        "variant": variant_name,
        "shuffle_edge_targets": shuffle_edge_targets,
        "model_config": {
            "node_type_count": len(vocabulary["node_type_to_id"]),
            "entity_count": len(vocabulary["entity_token_to_id"]),
            "base_relation_count": base_relation_count,
            "numeric_feature_count": len(vocabulary["numeric_feature_names"]),
            **gnn_config,
        },
        "normalization": normalization,
        "best_epoch": best_epoch,
        "validation_metrics": final_metrics,
        "test_split_status": "sealed_not_evaluated",
    }
    torch.save(checkpoint, model_path)
    loaded_checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    reloaded_model = _build_graph_model(vocabulary, config).to(device)
    reloaded_model.load_state_dict(loaded_checkpoint["model_state_dict"])
    _, reloaded_ids, _, reloaded_scores, _ = _evaluate_graph_model(
        reloaded_model, validation_loader, device
    )
    if not np.array_equal(graph_ids, reloaded_ids):
        raise RuntimeError("Reloaded graph prediction order changed")
    reload_difference = float(np.max(np.abs(scores - reloaded_scores)))

    prediction_frame = pd.DataFrame(
        {
            "graph_index": graph_ids,
            "label": labels,
            f"{variant_name}__score": scores,
            f"{variant_name}__prediction": (scores >= 0.5).astype(np.int8),
        }
    )
    result = {
        "description": (
            "typed bidirectional GraphSAGE with relation and edge-value messages"
            if not shuffle_edge_targets
            else "same model with deterministic within-graph target permutation"
        ),
        "edge_ablation": (
            "none"
            if not shuffle_edge_targets
            else "target endpoints permuted within each graph; source degrees, target degrees, edge count, and relation multiset preserved"
        ),
        "metrics": final_metrics,
        "threshold": 0.5,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_validation_loss": validation_loss,
        "training_seconds": float(time.perf_counter() - training_started),
        "model_file": model_path.name,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "reload_max_abs_score_difference": reload_difference,
    }
    return result, prediction_frame, history


def check_graph_training_stack(
    config_path: Path | str = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Run a one-batch forward/backward smoke test without saving a model."""

    config = load_config(config_path)
    store, vocabulary, _, normalization = _load_gnn_store(config_path)
    train_id = vocabulary["split_to_id"]["train"]
    train_indices = np.flatnonzero(store["split_ids"] == train_id)[:4]
    batch = _collate_graph_batch(
        train_indices.tolist(),
        store=store,
        relation_count=len(vocabulary["edge_type_to_id"]),
        edge_mean=np.asarray(normalization["edge_log_mean"], dtype=np.float32),
        edge_scale=np.asarray(normalization["edge_log_scale"], dtype=np.float32),
        shuffle_edge_targets=False,
        shuffle_seed=int(config["project"]["random_seed"]) + 5000,
    )
    model = _build_graph_model(vocabulary, config)
    logits = model(batch)
    loss = nn.BCEWithLogitsLoss()(logits, batch["label"])
    loss.backward()
    return {
        "graphs": int(len(train_indices)),
        "nodes": int(len(batch["node_type"])),
        "directed_edges_including_inverse": int(len(batch["edge_source"])),
        "logit_shape": list(logits.shape),
        "loss_is_finite": bool(torch.isfinite(loss).item()),
        "gradient_is_finite": bool(
            all(
                parameter.grad is None or torch.isfinite(parameter.grad).all().item()
                for parameter in model.parameters()
            )
        ),
    }


def train_graph_neural_models(
    config_path: Path | str = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train the typed GNN and shuffled-edge ablation on validation only."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    store, vocabulary, manifest, normalization = _load_gnn_store(config_path)
    split_to_id = vocabulary["split_to_id"]
    train_indices = np.flatnonzero(store["split_ids"] == split_to_id["train"])
    validation_indices = np.flatnonzero(
        store["split_ids"] == split_to_id["validation"]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = [
        (
            "relational_graphsage",
            False,
            paths.artifact_directory / config["output"]["gnn_model_file"],
        ),
        (
            "shuffled_edges",
            True,
            paths.artifact_directory / config["output"]["gnn_shuffled_model_file"],
        ),
    ]
    variant_results: dict[str, Any] = {}
    prediction_frames: list[pd.DataFrame] = []
    history_rows: list[dict[str, Any]] = []
    for variant_name, shuffle_edges, model_path in variants:
        result, predictions, history = _train_one_graph_variant(
            variant_name=variant_name,
            shuffle_edge_targets=shuffle_edges,
            store=store,
            vocabulary=vocabulary,
            normalization=normalization,
            config=config,
            train_indices=train_indices,
            validation_indices=validation_indices,
            model_path=model_path,
            device=device,
        )
        variant_results[variant_name] = result
        prediction_frames.append(predictions)
        history_rows.extend(history)

    predictions = prediction_frames[0]
    predictions = predictions.merge(
        prediction_frames[1].drop(columns=["label"]),
        on="graph_index",
        how="inner",
        validate="one_to_one",
    )
    manifest_lookup = manifest.set_index("graph_index")
    predictions.insert(
        1,
        "package_id",
        predictions["graph_index"].map(manifest_lookup["package_id"]),
    )
    if not (predictions["graph_index"].to_numpy() == validation_indices).all():
        raise RuntimeError("GNN predictions do not exactly match validation indices")

    control_path = (
        paths.artifact_directory / config["output"]["control_baseline_report_file"]
    )
    with control_path.open("r", encoding="utf-8") as handle:
        control_report = json.load(handle)
    best_control_name = control_report["best_validation_control"]
    best_control_metrics = control_report["controls"][best_control_name]["metrics"]
    gnn_metrics = variant_results["relational_graphsage"]["metrics"]
    shuffled_metrics = variant_results["shuffled_edges"]["metrics"]
    comparison = {
        "structure_free_control": best_control_name,
        "gnn_minus_structure_free_f1": float(
            gnn_metrics["f1"] - best_control_metrics["f1"]
        ),
        "gnn_minus_structure_free_roc_auc": float(
            gnn_metrics["roc_auc"] - best_control_metrics["roc_auc"]
        ),
        "gnn_minus_shuffled_f1": float(
            gnn_metrics["f1"] - shuffled_metrics["f1"]
        ),
        "gnn_minus_shuffled_roc_auc": float(
            gnn_metrics["roc_auc"] - shuffled_metrics["roc_auc"]
        ),
    }
    positive_deltas = (
        comparison["gnn_minus_structure_free_f1"] > 0
        and comparison["gnn_minus_shuffled_f1"] > 0
    )
    comparison["validation_interpretation"] = (
        "provisional structural benefit; confidence intervals and sealed-test confirmation remain required"
        if positive_deltas
        else "graph topology has not demonstrated added value on validation under the preregistered controls"
    )
    report = {
        "project": config["project"]["name"],
        "experiment": "typed_relational_graphsage_validation",
        "architecture": "native PyTorch typed bidirectional GraphSAGE",
        "device": str(device),
        "torch_version": torch.__version__,
        "random_seed": int(config["project"]["random_seed"]),
        "training_rows": int(len(train_indices)),
        "validation_rows": int(len(validation_indices)),
        "test_rows_held_out": int(
            np.sum(store["split_ids"] == split_to_id["test"])
        ),
        "test_split_status": "sealed_not_evaluated",
        "hyperparameters": config["gnn"],
        "normalization_fit_split": "train",
        "variants": variant_results,
        "comparison": comparison,
        "leakage_controls": {
            "package_identifier_used_as_feature": False,
            "validation_used_for_gradient_updates": False,
            "validation_used_for_early_stopping": True,
            "test_labels_used_for_training_selection_or_reporting": False,
        },
    }
    report_path = paths.artifact_directory / config["output"]["gnn_report_file"]
    predictions_path = (
        paths.artifact_directory / config["output"]["gnn_predictions_file"]
    )
    history_path = paths.artifact_directory / config["output"]["gnn_history_file"]
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    predictions.to_csv(predictions_path, index=False)
    pd.DataFrame(history_rows).to_csv(history_path, index=False)
    return report, predictions


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _create_validation_partitions(
    store: dict[str, np.ndarray],
    vocabulary: dict[str, Any],
    manifest: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Partition validation groups into selection, calibration-fit, and check."""

    validation_indices = np.flatnonzero(
        store["split_ids"] == vocabulary["split_to_id"]["validation"]
    )
    validation_manifest = manifest.iloc[validation_indices].copy()
    labels = store["labels"][validation_indices].astype(np.int8)
    groups = validation_manifest["leakage_group"].astype(str).to_numpy()
    calibration_config = config["calibration"]
    splitter = StratifiedGroupKFold(
        n_splits=int(calibration_config["validation_partition_folds"]),
        shuffle=True,
        random_state=int(config["project"]["random_seed"]),
    )
    fold_ids = np.full(len(validation_indices), -1, dtype=np.int8)
    for fold_id, (_, fold_rows) in enumerate(
        splitter.split(np.zeros(len(labels)), labels, groups)
    ):
        fold_ids[fold_rows] = fold_id
    if np.any(fold_ids < 0):
        raise RuntimeError("Not all validation rows received an internal fold")

    selection_folds = set(calibration_config["model_selection_folds"])
    fit_fold = int(calibration_config["calibration_fit_fold"])
    check_fold = int(calibration_config["calibration_check_fold"])
    partition_labels = np.full(len(validation_indices), "", dtype=object)
    partition_labels[np.isin(fold_ids, list(selection_folds))] = "model_selection"
    partition_labels[fold_ids == fit_fold] = "calibration_fit"
    partition_labels[fold_ids == check_fold] = "calibration_check"
    if np.any(partition_labels == ""):
        raise ValueError("Validation fold configuration leaves rows unassigned")

    partition_frame = validation_manifest[
        ["graph_index", "package_id", "leakage_group", "label"]
    ].copy()
    partition_frame["internal_fold"] = fold_ids
    partition_frame["calibration_partition"] = partition_labels
    partitions = {
        name: partition_frame.loc[
            partition_frame["calibration_partition"] == name, "graph_index"
        ].to_numpy(dtype=np.int64)
        for name in ["model_selection", "calibration_fit", "calibration_check"]
    }
    group_sets = {
        name: set(
            partition_frame.loc[
                partition_frame["calibration_partition"] == name,
                "leakage_group",
            ].astype(str)
        )
        for name in partitions
    }
    for first_name, first_groups in group_sets.items():
        for second_name, second_groups in group_sets.items():
            if first_name < second_name and first_groups.intersection(second_groups):
                raise RuntimeError(
                    f"Leakage groups overlap: {first_name} and {second_name}"
                )
    return partitions, partition_frame


def _predict_graph_checkpoint(
    *,
    model_path: Path,
    graph_indices: np.ndarray,
    store: dict[str, np.ndarray],
    vocabulary: dict[str, Any],
    normalization: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
) -> pd.DataFrame:
    """Predict approved graph indices from one frozen checkpoint."""

    collate = partial(
        _collate_graph_batch,
        store=store,
        relation_count=len(vocabulary["edge_type_to_id"]),
        edge_mean=np.asarray(normalization["edge_log_mean"], dtype=np.float32),
        edge_scale=np.asarray(normalization["edge_log_scale"], dtype=np.float32),
        shuffle_edge_targets=False,
        shuffle_seed=int(config["project"]["random_seed"]) + 5000,
    )
    loader = DataLoader(
        GraphIndexDataset(graph_indices),
        batch_size=int(config["gnn"]["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model = _build_graph_model(vocabulary, config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, graph_ids, labels, scores, _ = _evaluate_graph_model(model, loader, device)
    return pd.DataFrame(
        {
            "graph_index": graph_ids,
            "label": labels,
            "gnn_raw_score": scores,
        }
    )


def _score_to_logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def _fit_platt_calibrator(
    scores: np.ndarray, labels: np.ndarray, random_seed: int
) -> dict[str, Any]:
    calibrator = LogisticRegression(
        solver="lbfgs",
        C=1_000_000.0,
        max_iter=2000,
        random_state=random_seed,
    )
    calibrator.fit(_score_to_logit(scores), np.asarray(labels, dtype=np.int8))
    return {
        "method": "platt_scaling",
        "input": "logit_of_raw_probability",
        "score_clip": [1e-6, 1.0 - 1e-6],
        "model": calibrator,
    }


def _apply_platt_calibrator(
    calibrator_artifact: dict[str, Any], scores: np.ndarray
) -> np.ndarray:
    return calibrator_artifact["model"].predict_proba(
        _score_to_logit(scores)
    )[:, 1]


def freeze_and_calibrate_models(
    config_path: Path | str = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Freeze selected models, estimate uncertainty, and validate calibration."""

    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    paths = resolve_paths(config)
    store, vocabulary, manifest, normalization = _load_gnn_store(config_path)
    partitions, partition_frame = _create_validation_partitions(
        store, vocabulary, manifest, config
    )
    train_indices = np.flatnonzero(
        store["split_ids"] == vocabulary["split_to_id"]["train"]
    )
    test_indices = np.flatnonzero(
        store["split_ids"] == vocabulary["split_to_id"]["test"]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen_gnn_path = (
        paths.artifact_directory / config["output"]["frozen_gnn_model_file"]
    )
    gnn_training_result, _, gnn_history = _train_one_graph_variant(
        variant_name="frozen_relational_graphsage",
        shuffle_edge_targets=False,
        store=store,
        vocabulary=vocabulary,
        normalization=normalization,
        config=config,
        train_indices=train_indices,
        validation_indices=partitions["model_selection"],
        model_path=frozen_gnn_path,
        device=device,
    )

    gnn_partition_predictions = []
    for partition_name, graph_indices in partitions.items():
        frame = _predict_graph_checkpoint(
            model_path=frozen_gnn_path,
            graph_indices=graph_indices,
            store=store,
            vocabulary=vocabulary,
            normalization=normalization,
            config=config,
            device=device,
        )
        frame["calibration_partition"] = partition_name
        gnn_partition_predictions.append(frame)
    gnn_predictions = pd.concat(gnn_partition_predictions, ignore_index=True)

    prepared_frame, preparation_report = load_prepared_dataset(config_path)
    package_column = config["data"]["package_column"]
    label_column = config["data"]["label_column"]
    feature_columns = numeric_baseline_features(prepared_frame, preparation_report)
    train_frame = prepared_frame[prepared_frame["__split"] == "train"]
    frozen_xgboost = build_xgboost_baseline(int(config["project"]["random_seed"]))
    frozen_xgboost.fit(
        train_frame[feature_columns], train_frame[label_column].astype(int)
    )
    frozen_xgboost_path = (
        paths.artifact_directory / config["output"]["frozen_xgboost_model_file"]
    )
    joblib.dump(frozen_xgboost, frozen_xgboost_path)

    prepared_lookup = prepared_frame.set_index(package_column, drop=False)
    prediction_frame = partition_frame.merge(
        gnn_predictions.drop(columns=["label"]),
        on=["graph_index", "calibration_partition"],
        how="left",
        validate="one_to_one",
    )
    package_order = prediction_frame["package_id"].tolist()
    xgboost_features = prepared_lookup.loc[package_order, feature_columns]
    xgboost_labels = prepared_lookup.loc[package_order, label_column].astype(int).to_numpy()
    if not np.array_equal(xgboost_labels, prediction_frame["label"].to_numpy()):
        raise RuntimeError("Prepared-table and graph labels disagree")
    prediction_frame["xgboost_raw_score"] = frozen_xgboost.predict_proba(
        xgboost_features
    )[:, 1]

    calibration_fit = prediction_frame[
        prediction_frame["calibration_partition"] == "calibration_fit"
    ]
    random_seed = int(config["project"]["random_seed"])
    calibrators = {
        "gnn": _fit_platt_calibrator(
            calibration_fit["gnn_raw_score"].to_numpy(),
            calibration_fit["label"].to_numpy(),
            random_seed,
        ),
        "xgboost": _fit_platt_calibrator(
            calibration_fit["xgboost_raw_score"].to_numpy(),
            calibration_fit["label"].to_numpy(),
            random_seed + 1,
        ),
    }
    calibrator_paths = {
        "gnn": paths.artifact_directory / config["output"]["gnn_calibrator_file"],
        "xgboost": paths.artifact_directory
        / config["output"]["xgboost_calibrator_file"],
    }
    for model_name, calibrator in calibrators.items():
        joblib.dump(calibrator, calibrator_paths[model_name])
        prediction_frame[f"{model_name}_calibrated_score"] = _apply_platt_calibrator(
            calibrator, prediction_frame[f"{model_name}_raw_score"].to_numpy()
        )

    selection = prediction_frame[
        prediction_frame["calibration_partition"] == "model_selection"
    ].copy()
    calibration_check = prediction_frame[
        prediction_frame["calibration_partition"] == "calibration_check"
    ].copy()
    bootstrap_iterations = int(config["calibration"]["bootstrap_iterations"])
    confidence = float(config["calibration"]["confidence_level"])
    selection_results: dict[str, Any] = {}
    for offset, model_name in enumerate(["gnn", "xgboost"]):
        scores = selection[f"{model_name}_raw_score"].to_numpy()
        labels = selection["label"].to_numpy()
        selection_results[model_name] = {
            "metrics": binary_classification_metrics(
                labels, (scores >= 0.5).astype(np.int8), scores
            ),
            "grouped_bootstrap": grouped_bootstrap_classification_intervals(
                labels,
                scores,
                selection["leakage_group"].to_numpy(),
                iterations=bootstrap_iterations,
                confidence=confidence,
                random_seed=random_seed + offset,
            ),
        }
    paired_comparison = paired_grouped_bootstrap_differences(
        selection["label"].to_numpy(),
        selection["gnn_raw_score"].to_numpy(),
        selection["xgboost_raw_score"].to_numpy(),
        selection["leakage_group"].to_numpy(),
        iterations=bootstrap_iterations,
        confidence=confidence,
        random_seed=random_seed + 100,
    )

    calibration_results: dict[str, Any] = {}
    deployment_calibration: dict[str, Any] = {}
    bin_count = int(config["calibration"]["reliability_bin_count"])
    for model_name in ["gnn", "xgboost"]:
        labels = calibration_check["label"].to_numpy()
        raw_scores = calibration_check[f"{model_name}_raw_score"].to_numpy()
        calibrated_scores = calibration_check[
            f"{model_name}_calibrated_score"
        ].to_numpy()
        calibration_results[model_name] = {
            "raw": {
                "classification": binary_classification_metrics(
                    labels, (raw_scores >= 0.5).astype(np.int8), raw_scores
                ),
                "calibration": probability_calibration_metrics(
                    labels, raw_scores, bin_count
                ),
            },
            "platt_calibrated": {
                "classification": binary_classification_metrics(
                    labels,
                    (calibrated_scores >= 0.5).astype(np.int8),
                    calibrated_scores,
                ),
                "calibration": probability_calibration_metrics(
                    labels, calibrated_scores, bin_count
                ),
            },
            "calibrator_file": calibrator_paths[model_name].name,
        }
        raw_quality = calibration_results[model_name]["raw"]["calibration"]
        calibrated_quality = calibration_results[model_name]["platt_calibrated"][
            "calibration"
        ]
        platt_accepted = (
            calibrated_quality["brier_score"] < raw_quality["brier_score"]
            and calibrated_quality["log_loss"] < raw_quality["log_loss"]
        )
        selected_method = "platt_scaling" if platt_accepted else "identity"
        prediction_frame[f"{model_name}_deployment_score"] = (
            prediction_frame[f"{model_name}_calibrated_score"]
            if platt_accepted
            else prediction_frame[f"{model_name}_raw_score"]
        )
        deployment_calibration[model_name] = {
            "selected_method": selected_method,
            "platt_accepted": platt_accepted,
            "acceptance_rule": (
                "Platt must reduce both Brier score and log loss on the "
                "calibration-check partition; otherwise retain identity mapping."
            ),
            "reason": (
                "Platt improved both proper scoring rules."
                if platt_accepted
                else "Platt did not improve both proper scoring rules on calibration-check."
            ),
            "risk_score_label": (
                "Platt-calibrated malicious probability"
                if platt_accepted
                else "calibration-checked model probability (identity mapping)"
            ),
        }

    partition_summary = {}
    for partition_name in partitions:
        frame = prediction_frame[
            prediction_frame["calibration_partition"] == partition_name
        ]
        partition_summary[partition_name] = {
            "rows": int(len(frame)),
            "groups": int(frame["leakage_group"].nunique()),
            "benign": int((frame["label"] == 0).sum()),
            "malicious": int((frame["label"] == 1).sum()),
        }
    report = {
        "project": config["project"]["name"],
        "experiment": "model_freezing_uncertainty_and_calibration",
        "test_split_status": "sealed_not_evaluated",
        "test_rows_held_out": int(len(test_indices)),
        "validation_partition_policy": {
            "method": "four-fold stratified group split inside validation",
            "group_key": "leakage_group",
            "partitions": partition_summary,
            "group_overlap": 0,
            "model_selection_purpose": "GNN early stopping and frozen-model comparison",
            "calibration_fit_purpose": "Platt scaling fit only",
            "calibration_check_purpose": "independent calibration diagnostics only",
        },
        "frozen_gnn_training": gnn_training_result,
        "frozen_gnn_training_history": gnn_history,
        "selection_results": selection_results,
        "paired_selection_comparison": {
            "first": "gnn",
            "second": "xgboost",
            **paired_comparison,
        },
        "calibration_method": {
            "candidate": "Platt scaling",
            "fit_input": "logit of clipped raw probability",
            "chosen_before_calibration_check": True,
            "deployment_acceptance_gate": (
                "Accept only when both Brier score and log loss improve on "
                "calibration-check; otherwise use identity mapping."
            ),
        },
        "calibration_check_results": calibration_results,
        "deployment_calibration": deployment_calibration,
        "limitations": [
            "Internal validation partitions are smaller than the final sealed test set.",
            "Selection confidence intervals describe the frozen development protocol, not final test performance.",
            "Calibration-check metrics are independent of calibrator fitting but still belong to the development validation split.",
        ],
    }
    report_path = (
        paths.artifact_directory / config["output"]["calibration_report_file"]
    )
    predictions_path = (
        paths.artifact_directory / config["output"]["calibration_predictions_file"]
    )
    prediction_frame.to_csv(predictions_path, index=False)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    files_to_freeze = {
        "config": config_path,
        "pipeline_code": config_path.parent / "src" / "pipeline.py",
        "model_code": config_path.parent / "src" / "models.py",
        "evaluation_code": config_path.parent / "src" / "evaluation.py",
        "graph_tensor": paths.artifact_directory
        / config["output"]["graph_tensor_file"],
        "graph_vocabulary": paths.artifact_directory
        / config["output"]["graph_vocabulary_file"],
        "split_manifest": paths.artifact_directory
        / config["output"]["split_manifest_file"],
        "frozen_gnn": frozen_gnn_path,
        "frozen_xgboost": frozen_xgboost_path,
        "gnn_calibrator": calibrator_paths["gnn"],
        "xgboost_calibrator": calibrator_paths["xgboost"],
        "calibration_report": report_path,
        "calibration_predictions": predictions_path,
    }
    freeze_manifest = {
        "project": config["project"]["name"],
        "freeze_stage": "pre_test_model_and_calibration_freeze",
        "test_split_status": "sealed_not_evaluated",
        "frozen_decisions": {
            "tabular_model": "XGBoost with existing fixed hyperparameters",
            "graph_model": "Typed bidirectional GraphSAGE",
            "graph_hyperparameters": config["gnn"],
            "calibration_method": deployment_calibration,
            "classification_threshold": 0.5,
            "primary_metric": config["experiment"]["primary_metric"],
        },
        "sha256": {
            name: _sha256_file(path) for name, path in files_to_freeze.items()
        },
        "sealed_test_protocol": {
            "current_status": "do_not_evaluate",
            "rows": int(len(test_indices)),
            "allowed_future_action": (
                "One final evaluation of the frozen model files and calibrators, "
                "after explainability and dashboard decisions are frozen."
            ),
            "prohibited_after_unsealing": [
                "hyperparameter tuning",
                "threshold tuning",
                "calibrator refitting",
                "feature or graph-schema changes based on test outcomes",
                "selective omission of unfavorable model or ablation results",
            ],
            "reporting_requirement": (
                "Report XGBoost, GNN, structure-free, and shuffled-edge results "
                "together with calibration metrics and limitations."
            ),
        },
    }
    freeze_path = (
        paths.artifact_directory / config["output"]["model_freeze_manifest_file"]
    )
    with freeze_path.open("w", encoding="utf-8") as handle:
        json.dump(freeze_manifest, handle, indent=2, ensure_ascii=False)
    return report, prediction_frame


def graph_model_status() -> dict[str, Any]:
    """Describe the boundary between completed baselines and the graph stage."""

    return {
        "gnn_implemented": True,
        "graph_tensors_ready": True,
        "structure_free_controls_complete": True,
        "shuffled_edge_ablation_complete": True,
        "model_freeze_complete": True,
        "uncertainty_estimation_complete": True,
        "calibration_check_complete": True,
        "deployment_calibration": (
            "identity mapping retained because Platt scaling worsened proper scores"
        ),
        "test_split_status": "sealed_not_evaluated",
        "validation_conclusion": (
            "The relation-aware GNN beats the no-topology linear control, but its "
            "advantage over shuffled edges is small and it remains below XGBoost."
        ),
        "next_step": (
            "Develop and quantitatively evaluate graph explanations on development "
            "partitions before the one-time sealed-test evaluation."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SupplyTrace-GNN model training")
    parser.add_argument(
        "--train-baselines",
        action="store_true",
        help="Train RF, XGBoost, and MLP on train and evaluate on validation",
    )
    parser.add_argument(
        "--train-graph-controls",
        action="store_true",
        help=(
            "Train graph-shortcut and structure-free controls on train and "
            "evaluate on validation"
        ),
    )
    parser.add_argument(
        "--check-gnn",
        action="store_true",
        help="Run a one-batch GNN forward/backward smoke test",
    )
    parser.add_argument(
        "--train-gnn",
        action="store_true",
        help="Train typed GraphSAGE and the shuffled-edge ablation",
    )
    parser.add_argument(
        "--freeze-calibrate",
        action="store_true",
        help=(
            "Freeze selected XGBoost/GNN models, estimate uncertainty, and "
            "fit/evaluate probability calibration without test"
        ),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if (
        not args.train_baselines
        and not args.train_graph_controls
        and not args.check_gnn
        and not args.train_gnn
        and not args.freeze_calibrate
    ):
        parser.print_help()
        return

    if args.train_baselines:
        report, _ = train_tabular_baselines(args.config)
        summary = {
            name: {
                "f1": details["metrics"]["f1"],
                "roc_auc": details["metrics"]["roc_auc"],
                "pr_auc": details["metrics"]["pr_auc"],
                "training_seconds": details["training_seconds"],
            }
            for name, details in report["models"].items()
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Best validation model: {report['best_validation_model']}")

    if args.train_graph_controls:
        report, _ = train_graph_control_baselines(args.config)
        summary = {
            name: {
                "f1": details["metrics"]["f1"],
                "roc_auc": details["metrics"]["roc_auc"],
                "pr_auc": details["metrics"]["pr_auc"],
                "training_seconds": details["training_seconds"],
            }
            for name, details in report["controls"].items()
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Best validation control: {report['best_validation_control']}")

    if args.check_gnn:
        print(json.dumps(check_graph_training_stack(args.config), indent=2))

    if args.train_gnn:
        report, _ = train_graph_neural_models(args.config)
        summary = {
            name: {
                "f1": details["metrics"]["f1"],
                "roc_auc": details["metrics"]["roc_auc"],
                "pr_auc": details["metrics"]["pr_auc"],
                "best_epoch": details["best_epoch"],
                "training_seconds": details["training_seconds"],
            }
            for name, details in report["variants"].items()
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(json.dumps(report["comparison"], indent=2, ensure_ascii=False))

    if args.freeze_calibrate:
        report, _ = freeze_and_calibrate_models(args.config)
        summary = {
            "validation_partitions": report["validation_partition_policy"][
                "partitions"
            ],
            "selection_metrics": {
                name: details["metrics"]
                for name, details in report["selection_results"].items()
            },
            "paired_f1_difference": report["paired_selection_comparison"][
                "intervals"
            ]["f1"],
            "calibration_check": {
                name: {
                    "raw_brier": details["raw"]["calibration"]["brier_score"],
                    "calibrated_brier": details["platt_calibrated"][
                        "calibration"
                    ]["brier_score"],
                    "raw_ece": details["raw"]["calibration"][
                        "expected_calibration_error"
                    ],
                    "calibrated_ece": details["platt_calibrated"][
                        "calibration"
                    ]["expected_calibration_error"],
                }
                for name, details in report["calibration_check_results"].items()
            },
            "deployment_calibration": report["deployment_calibration"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    print("The test split remains sealed.")


if __name__ == "__main__":
    main()
