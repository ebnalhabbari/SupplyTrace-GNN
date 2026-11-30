"""Streamlit dashboard and dashboard-data adapter for SupplyTrace-GNN.

The package-investigation views consume saved development artifacts and never
retrain a model. The final-results view reads only the immutable aggregate
one-time test report; it never exposes or re-scores individual test packages.
``build_dashboard_case_bundle`` is the contract between the research pipeline
and the package-level visual interface.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import html
import io
import json
import time
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import networkx as nx
import pandas as pd

try:
    import streamlit as st
except ModuleNotFoundError:  # Keep the data adapter usable in non-UI environments.
    st = None

from models import graph_model_status
from pipeline import DEFAULT_CONFIG, load_config, resolve_paths


DASHBOARD_BUNDLE_VERSION = "1.3"
DEVELOPMENT_SPLIT = "validation"
MAX_STAGED_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 500
MAX_ARCHIVE_MEMBER_BYTES = 25 * 1024 * 1024
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_ARCHIVE_COMPRESSION_RATIO = 200.0
ALLOWED_UPLOAD_SUFFIXES = (".whl", ".zip", ".tar.gz", ".tar.bz2", ".gz", ".bz2")


def _require_file(path: Path, purpose: str) -> Path:
    """Return an artifact path or fail with an actionable message."""

    if not path.is_file():
        raise FileNotFoundError(f"Missing {purpose} artifact: {path}")
    return path


def _load_json(path: Path, purpose: str) -> dict[str, Any]:
    """Load one required JSON artifact."""

    with _require_file(path, purpose).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_gzip_jsonl(path: Path, purpose: str) -> list[dict[str, Any]]:
    """Load a small compressed JSONL artifact."""

    rows: list[dict[str, Any]] = []
    with gzip.open(_require_file(path, purpose), "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _find_gzip_jsonl_record(
    path: Path,
    package_id: str,
    purpose: str,
) -> dict[str, Any]:
    """Read one package record without retaining the full graph corpus."""

    with gzip.open(_require_file(path, purpose), "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("package_id") == package_id:
                return record
    raise KeyError(f"Package {package_id!r} was not found in {path.name}")


@lru_cache(maxsize=2)
def _load_dashboard_graph_records(
    path_text: str,
    approved_package_ids: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Scan the graph corpus once and retain only approved dashboard cases."""

    path = Path(path_text)
    approved = set(approved_package_ids)
    records: dict[str, dict[str, Any]] = {}
    with gzip.open(_require_file(path, "behavior evidence graph"), "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            package_id = str(record.get("package_id"))
            if package_id in approved:
                records[package_id] = record
                if len(records) == len(approved):
                    break
    missing = approved.difference(records)
    if missing:
        preview = ", ".join(sorted(missing)[:3])
        raise KeyError(f"Approved dashboard graphs are missing: {preview}")
    return records


def _load_csv(path: Path, purpose: str) -> pd.DataFrame:
    """Load one required tabular artifact."""

    return pd.read_csv(_require_file(path, purpose))


def _sha256_path(path: Path) -> str:
    """Hash one artifact without loading it into the dashboard data model."""

    digest = hashlib.sha256()
    with _require_file(path, "hash verification").open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_final_test_summary(
    config_path: Path | str = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Load and verify the immutable aggregate result from the one-time test."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    artifact_dir = paths.artifact_directory
    report_path = artifact_dir / "final_test_results.json"
    predictions_path = artifact_dir / "final_test_predictions.csv"
    manifest_path = artifact_dir / config["output"]["model_freeze_manifest_file"]
    report = _load_json(report_path, "final test result")
    manifest = _load_json(manifest_path, "model freeze manifest")
    final_stage = manifest.get("final_test_stage", {})
    if final_stage.get("status") != "completed_once":
        raise RuntimeError("The one-time final evaluation is not marked complete")
    if manifest.get("test_split_status") != "evaluated_once_frozen":
        raise RuntimeError("The final test state is not frozen")
    if final_stage.get("results_sha256") != _sha256_path(report_path):
        raise RuntimeError("Final result hash does not match the freeze manifest")
    if final_stage.get("predictions_sha256") != _sha256_path(predictions_path):
        raise RuntimeError("Final prediction hash does not match the freeze manifest")
    if report.get("protocol", {}).get("execution_count") != 1:
        raise RuntimeError("Final result does not declare a single test execution")
    return {
        "report": report,
        "freeze": {
            "status": final_stage["status"],
            "test_split_status": manifest["test_split_status"],
            "protocol_status": manifest["sealed_test_protocol"]["current_status"],
            "results_file": final_stage["results_file"],
            "results_sha256": final_stage["results_sha256"],
            "predictions_file": final_stage["predictions_file"],
            "predictions_sha256": final_stage["predictions_sha256"],
            "post_test_tuning_permitted": bool(
                final_stage["post_test_tuning_permitted"]
            ),
        },
    }


def _one_package_row(
    frame: pd.DataFrame,
    package_column: str,
    package_id: str,
    purpose: str,
) -> pd.Series:
    """Return exactly one package row from an artifact table."""

    matches = frame.loc[frame[package_column].astype(str) == package_id]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {purpose} row for {package_id!r}; found {len(matches)}"
        )
    return matches.iloc[0]


def _prediction_record(
    score: float,
    threshold: float = 0.5,
    *,
    score_kind: str,
) -> dict[str, Any]:
    """Create one JSON-safe model prediction record."""

    numeric_score = float(score)
    predicted_label = int(numeric_score >= threshold)
    return {
        "malicious_probability": numeric_score,
        "risk_percent": round(100.0 * numeric_score, 2),
        "predicted_label": predicted_label,
        "predicted_class": "malicious" if predicted_label else "benign",
        "threshold": float(threshold),
        "score_kind": score_kind,
    }


def _risk_band(score: float) -> str:
    """Map malicious-class probability to a display-only risk band."""

    if score >= 0.80:
        return "critical"
    if score >= 0.60:
        return "high"
    if score >= 0.30:
        return "moderate"
    return "low"


def _node_label(node: dict[str, Any], package_id: str) -> str:
    """Return a concise label without inventing unavailable evidence."""

    if node.get("type") == "package":
        return package_id
    for key in ("name", "category", "requirement", "syscall"):
        value = node.get(key)
        if value not in (None, ""):
            return str(value)
    return str(node.get("id", "unknown"))


def _development_metrics(
    baseline_report: dict[str, Any],
    gnn_report: dict[str, Any],
    control_report: dict[str, Any],
) -> dict[str, Any]:
    """Return validated metrics intended for Research mode."""

    return {
        "random_forest": baseline_report["models"]["random_forest"]["metrics"],
        "xgboost": baseline_report["models"]["xgboost"]["metrics"],
        "mlp": baseline_report["models"]["mlp"]["metrics"],
        "typed_graphsage": gnn_report["variants"]["relational_graphsage"]["metrics"],
        "shuffled_edge_graphsage": gnn_report["variants"]["shuffled_edges"]["metrics"],
        "structure_free_pooled": control_report["controls"][
            "structure_free_pooled"
        ]["metrics"],
    }


def _agreement_summary(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize agreement without implying that agreement proves correctness."""

    compared_names = ["typed_graphsage", "xgboost", "random_forest", "mlp"]
    compared = {
        name: models[name]["predicted_label"]
        for name in compared_names
        if name in models
    }
    label_counts = Counter(compared.values())
    largest_count = max(label_counts.values())
    leaders = [label for label, count in label_counts.items() if count == largest_count]
    consensus_label = leaders[0] if len(leaders) == 1 else None
    if largest_count == len(compared):
        status = "unanimous"
    elif consensus_label is None:
        status = "split"
    else:
        status = "majority"
    return {
        "status": status,
        "models_compared": list(compared),
        "agreeing_models": int(largest_count),
        "total_models": len(compared),
        "consensus_label": consensus_label,
        "consensus_class": (
            None
            if consensus_label is None
            else "malicious" if consensus_label else "benign"
        ),
        "gnn_xgboost_agree": (
            models["typed_graphsage"]["predicted_label"]
            == models["xgboost"]["predicted_label"]
        ),
        "interpretation": "Model agreement is supporting context, not proof of correctness.",
    }


def load_dashboard_case_catalog(
    config_path: Path | str = DEFAULT_CONFIG,
    *,
    mode: str = "analyst",
) -> list[dict[str, Any]]:
    """List explainable development cases that are safe to show.

    The current catalog intentionally contains only the 40 explained
    calibration-check packages. Test packages are rejected even if another
    artifact is accidentally added later.
    """

    if mode not in {"analyst", "research"}:
        raise ValueError("Dashboard mode must be 'analyst' or 'research'")

    config = load_config(config_path)
    paths = resolve_paths(config)
    artifact_dir = paths.artifact_directory
    explanations = _load_gzip_jsonl(
        artifact_dir / "graph_explanations.jsonl.gz",
        "graph explanation",
    )
    manifest = _load_csv(
        artifact_dir / config["output"]["graph_tensor_manifest_file"],
        "graph manifest",
    )
    calibration = _load_csv(
        artifact_dir / config["output"]["calibration_predictions_file"],
        "calibration prediction",
    )
    manifest_by_package = manifest.set_index("package_id", drop=False)
    calibration_by_package = calibration.set_index("package_id", drop=False)

    catalog: list[dict[str, Any]] = []
    for explanation in explanations:
        package_id = str(explanation["package_id"])
        if package_id not in manifest_by_package.index:
            raise ValueError(f"Explanation package missing from graph manifest: {package_id}")
        if package_id not in calibration_by_package.index:
            raise ValueError(f"Explanation package missing from calibration data: {package_id}")
        manifest_row = manifest_by_package.loc[package_id]
        calibration_row = calibration_by_package.loc[package_id]
        if isinstance(manifest_row, pd.DataFrame) or isinstance(
            calibration_row, pd.DataFrame
        ):
            raise ValueError(f"Duplicate dashboard package identifier: {package_id}")
        split = str(manifest_row["split"])
        if split != DEVELOPMENT_SPLIT:
            raise RuntimeError(
                f"Dashboard catalog refuses non-development package {package_id!r} "
                f"from split {split!r}"
            )
        if str(calibration_row["calibration_partition"]) != "calibration_check":
            raise RuntimeError(
                f"Explained package {package_id!r} is not in calibration_check"
            )
        score = float(calibration_row["gnn_deployment_score"])
        entry = {
            "package_id": package_id,
            "graph_index": int(manifest_row["graph_index"]),
            "split": split,
            "sample_scope": "development_calibration_check",
            "predicted_label": int(score >= 0.5),
            "predicted_class": "malicious" if score >= 0.5 else "benign",
            "malicious_probability": score,
            "risk_percent": round(score * 100.0, 2),
            "risk_band": _risk_band(score),
            "explanation_available": True,
            "ground_truth_visibility": "research_mode_only",
        }
        if mode == "research":
            entry["ground_truth"] = {
                "label": int(manifest_row["label"]),
                "class": (
                    "malicious" if int(manifest_row["label"]) else "benign"
                ),
            }
        catalog.append(entry)
    return sorted(
        catalog,
        key=lambda row: (-row["malicious_probability"], row["package_id"]),
    )


def build_dashboard_case_bundle(
    package_id: str,
    config_path: Path | str = DEFAULT_CONFIG,
    *,
    mode: str = "analyst",
) -> dict[str, Any]:
    """Build the complete, JSON-safe dashboard record for one package.

    Only explained validation/calibration-check cases are accepted. The
    function never performs inference or calibration fitting; it composes
    already frozen development artifacts for presentation.
    """

    if mode not in {"analyst", "research"}:
        raise ValueError("Dashboard mode must be 'analyst' or 'research'")

    config = load_config(config_path)
    paths = resolve_paths(config)
    artifact_dir = paths.artifact_directory
    catalog_by_package = {
        row["package_id"]: row
        for row in load_dashboard_case_catalog(config_path, mode=mode)
    }
    if package_id not in catalog_by_package:
        raise KeyError(
            f"Package {package_id!r} is not an approved explained development case"
        )
    catalog_entry = catalog_by_package[package_id]

    approved_package_ids = tuple(sorted(catalog_by_package))
    graph_records = _load_dashboard_graph_records(
        str((artifact_dir / config["output"]["graph_data_file"]).resolve()),
        approved_package_ids,
    )
    graph = graph_records[package_id]
    explanation = _find_gzip_jsonl_record(
        artifact_dir / "graph_explanations.jsonl.gz",
        package_id,
        "graph explanation",
    )
    if graph["split"] != DEVELOPMENT_SPLIT:
        raise RuntimeError("The dashboard must not load a sealed test graph")
    if int(graph["label"]) != int(explanation["true_label"]):
        raise ValueError("Graph and explanation labels disagree")

    baseline_predictions = _load_csv(
        artifact_dir / config["output"]["baseline_predictions_file"],
        "baseline prediction",
    )
    gnn_predictions = _load_csv(
        artifact_dir / config["output"]["gnn_predictions_file"],
        "GNN prediction",
    )
    control_predictions = _load_csv(
        artifact_dir / config["output"]["control_baseline_predictions_file"],
        "graph control prediction",
    )
    calibration_predictions = _load_csv(
        artifact_dir / config["output"]["calibration_predictions_file"],
        "calibration prediction",
    )
    baseline_row = _one_package_row(
        baseline_predictions, "Package_Name", package_id, "baseline prediction"
    )
    gnn_row = _one_package_row(
        gnn_predictions, "package_id", package_id, "GNN prediction"
    )
    control_row = _one_package_row(
        control_predictions, "package_id", package_id, "graph control prediction"
    )
    calibration_row = _one_package_row(
        calibration_predictions,
        "package_id",
        package_id,
        "calibration prediction",
    )

    baseline_report = _load_json(
        artifact_dir / config["output"]["baseline_report_file"],
        "baseline result",
    )
    gnn_report = _load_json(
        artifact_dir / config["output"]["gnn_report_file"],
        "GNN result",
    )
    control_report = _load_json(
        artifact_dir / config["output"]["control_baseline_report_file"],
        "graph control result",
    )
    explanation_report = _load_json(
        artifact_dir / "explainability_validation_report.json",
        "explainability result",
    )
    graph_report = _load_json(
        artifact_dir / config["output"]["graph_validation_file"],
        "graph validation",
    )
    freeze_manifest = _load_json(
        artifact_dir / config["output"]["model_freeze_manifest_file"],
        "model freeze manifest",
    )
    calibration_report = _load_json(
        artifact_dir / config["output"]["calibration_report_file"],
        "calibration and uncertainty report",
    )

    threshold = float(freeze_manifest["frozen_decisions"]["classification_threshold"])
    models = {
        "typed_graphsage": _prediction_record(
            calibration_row["gnn_deployment_score"],
            threshold,
            score_kind="calibration-checked identity probability",
        ),
        "xgboost": _prediction_record(
            calibration_row["xgboost_deployment_score"],
            threshold,
            score_kind="calibration-checked identity probability",
        ),
        "random_forest": _prediction_record(
            baseline_row["random_forest__score"],
            threshold,
            score_kind="validation probability",
        ),
        "mlp": _prediction_record(
            baseline_row["mlp__score"],
            threshold,
            score_kind="validation probability",
        ),
        "shuffled_edge_graphsage": _prediction_record(
            gnn_row["shuffled_edges__score"],
            threshold,
            score_kind="validation ablation probability",
        ),
        "structure_free_pooled": _prediction_record(
            control_row["structure_free_pooled__score"],
            threshold,
            score_kind="validation control probability",
        ),
    }
    development_metrics = _development_metrics(
        baseline_report, gnn_report, control_report
    )
    for name, metrics in development_metrics.items():
        models[name]["development_validation_metrics"] = metrics

    selected_edge_importance = {
        int(edge["local_edge_index"]): float(edge["importance"])
        for edge in explanation["top_edges"]
        if edge.get("selected")
    }
    selected_node_importance = {
        int(node["local_node_index"]): float(node["importance"])
        for node in explanation["top_nodes"]
        if node.get("selected")
    }
    graph_nodes: list[dict[str, Any]] = []
    for index, node in enumerate(graph["nodes"]):
        graph_nodes.append(
            {
                **{key: value for key, value in node.items() if key != "numeric_features"},
                "index": index,
                "label": _node_label(node, package_id),
                "selected_evidence": index in selected_node_importance,
                "explanation_importance": selected_node_importance.get(index),
            }
        )
    node_index_by_id = {node["id"]: node["index"] for node in graph_nodes}
    graph_edges: list[dict[str, Any]] = []
    for index, edge in enumerate(graph["edges"]):
        graph_edges.append(
            {
                **edge,
                "index": index,
                "source_index": int(node_index_by_id[edge["source"]]),
                "target_index": int(node_index_by_id[edge["target"]]),
                "selected_evidence": index in selected_edge_importance,
                "explanation_importance": selected_edge_importance.get(index),
            }
        )

    node_type_counts = Counter(node["type"] for node in graph_nodes)
    edge_type_counts = Counter(edge["type"] for edge in graph_edges)
    modality_types = {
        "process": ["process"],
        "dependency": ["dependency"],
        "system_call": ["syscall"],
        "directory_category": ["directory_category"],
        "network": ["network_evidence"],
        "behavior_pattern": ["behavior_pattern", "pattern_step"],
    }
    modalities = {
        name: {
            "available": any(node_type_counts[node_type] > 0 for node_type in types),
            "node_count": int(sum(node_type_counts[node_type] for node_type in types)),
        }
        for name, types in modality_types.items()
    }
    primary_score = float(models["typed_graphsage"]["malicious_probability"])
    calibration_decision = freeze_manifest["frozen_decisions"]["calibration_method"]
    calibration_check = calibration_report["calibration_check_results"]
    gnn_raw_calibration = calibration_check["gnn"]["raw"]["calibration"]
    xgboost_raw_calibration = calibration_check["xgboost"]["raw"]["calibration"]

    package_record = {
        "package_id": package_id,
        "distribution_key": graph["distribution_key"],
        "leakage_group": graph["leakage_group"],
        "graph_index": int(catalog_entry["graph_index"]),
        "split": graph["split"],
        "sample_scope": "development_calibration_check",
        "ground_truth_visibility": "research_mode_only",
    }
    if mode == "research":
        package_record["ground_truth"] = {
            "label": int(graph["label"]),
            "class": "malicious" if int(graph["label"]) else "benign",
        }

    return {
        "bundle_version": DASHBOARD_BUNDLE_VERSION,
        "project": config["project"]["name"],
        "display_mode": mode,
        "package": package_record,
        "decision": {
            "primary_model": "typed_graphsage",
            "prediction": models["typed_graphsage"],
            "risk_band": _risk_band(primary_score),
            "risk_band_policy": "display_only; classification uses the frozen threshold",
            "agreement": _agreement_summary(models),
        },
        "models": models,
        "graph": {
            "schema_version": graph["schema_version"],
            "representation": "typed runtime behavior-evidence graph",
            "node_count": len(graph_nodes),
            "edge_count": len(graph_edges),
            "node_type_counts": dict(sorted(node_type_counts.items())),
            "edge_type_counts": dict(sorted(edge_type_counts.items())),
            "nodes": graph_nodes,
            "edges": graph_edges,
            "core_evidence": {
                "shown_node_indices": sorted(selected_node_importance),
                "shown_edge_indices": sorted(selected_edge_importance),
                "selected_edge_count_in_full_explanation": int(
                    explanation["selected_edge_count"]
                ),
                "selected_numeric_feature_count": int(
                    explanation["selected_numeric_feature_count"]
                ),
                "note": "The UI shows top model-supporting evidence, not a causal path.",
            },
        },
        "trace_coverage": {
            "available_modalities": int(
                sum(item["available"] for item in modalities.values())
            ),
            "total_modalities": len(modalities),
            "modalities": modalities,
        },
        "explanation": {
            "available": True,
            "method": explanation["method"],
            "target_class": explanation["target_class"],
            "text_summary": explanation["text_summary"],
            "top_nodes": explanation["top_nodes"],
            "top_edges": explanation["top_edges"],
            "top_numeric_features": explanation["top_numeric_features"],
            "metrics": explanation["metrics"],
            "aggregate_development_metrics": explanation_report[
                "aggregate_metrics"
            ],
            "sample_scope": explanation_report["evaluation_sample"],
        },
        "calibration": {
            "gnn": calibration_decision["gnn"],
            "xgboost": calibration_decision["xgboost"],
            "calibration_partition": str(
                calibration_row["calibration_partition"]
            ),
            "check_rows": int(
                calibration_report["validation_partition_policy"]["partitions"][
                    "calibration_check"
                ]["rows"]
            ),
            "gnn_diagnostics": {
                "expected_calibration_error": float(
                    gnn_raw_calibration["expected_calibration_error"]
                ),
                "brier_score": float(gnn_raw_calibration["brier_score"]),
                "log_loss": float(gnn_raw_calibration["log_loss"]),
                "bin_count": int(gnn_raw_calibration["bin_count"]),
            },
            "xgboost_diagnostics": {
                "expected_calibration_error": float(
                    xgboost_raw_calibration["expected_calibration_error"]
                ),
                "brier_score": float(xgboost_raw_calibration["brier_score"]),
                "log_loss": float(xgboost_raw_calibration["log_loss"]),
                "bin_count": int(xgboost_raw_calibration["bin_count"]),
            },
        },
        "scientific_boundaries": {
            "not_claimed": graph_report["scientific_boundary"]["not_claimed"],
            "explanation_limitations": explanation_report["limitations"],
            "test_split_status": freeze_manifest["sealed_test_protocol"][
                "current_status"
            ],
            "dashboard_scope": (
                "package-level development evidence plus a separate immutable "
                "aggregate final-test report"
            ),
        },
        "provenance": {
            "graph_artifact": config["output"]["graph_data_file"],
            "prediction_artifacts": [
                config["output"]["baseline_predictions_file"],
                config["output"]["gnn_predictions_file"],
                config["output"]["control_baseline_predictions_file"],
                config["output"]["calibration_predictions_file"],
            ],
            "explanation_artifact": "graph_explanations.jsonl.gz",
            "aggregate_final_test_artifact": "final_test_results.json",
            "model_freeze_manifest": config["output"][
                "model_freeze_manifest_file"
            ],
        },
    }


def cached_dashboard_case_catalog(mode: str = "analyst") -> list[dict[str, Any]]:
    """Cache the small, development-only dashboard catalog."""

    return load_dashboard_case_catalog(mode=mode)


def cached_dashboard_case_bundle(
    package_id: str,
    mode: str = "analyst",
    bundle_version: str = DASHBOARD_BUNDLE_VERSION,
) -> dict[str, Any]:
    """Cache one composed dashboard record."""

    if bundle_version != DASHBOARD_BUNDLE_VERSION:
        raise ValueError("Unsupported dashboard bundle version")
    return build_dashboard_case_bundle(package_id, mode=mode)


def cached_final_test_summary() -> dict[str, Any]:
    """Cache the verified immutable final-test aggregate."""

    return load_final_test_summary()


UI_TEXT = {
    "mode": "Workspace mode",
    "catalog": "Evidence case catalog",
    "search": "Search package",
    "filter": "Prediction filter",
    "all": "All",
    "malicious": "Malicious",
    "benign": "Benign",
    "select": "Select a recorded package",
    "quick": "Quick evidence cases",
    "high_risk": "Highest-risk case",
    "low_risk": "Lowest-risk case",
    "prediction": "Prediction",
    "risk": "Malicious-class probability",
    "agreement": "Model agreement",
    "graph": "Evidence graph",
    "nodes": "nodes",
    "edges": "typed edges",
    "overview": "Overview",
    "graph_tab": "Evidence Graph",
    "explanation": "Explanation",
    "comparison": "Model Comparison",
    "final_results": "Final Test Results",
    "limits": "Confidence & Limits",
    "case_context": "Case context",
    "narrative": "Model evidence summary",
    "ranked": "Ranked supporting evidence",
    "coverage": "Runtime evidence coverage",
    "ground_truth": "Research-only ground truth",
    "context": "Include one-hop context",
    "inspector": "Evidence inspector",
    "features": "Most influential numeric evidence",
    "quality": "Explanation quality — development sample",
    "models": "Per-case predictions and development metrics",
    "calibration": "Calibration decision",
    "limitations": "Scientific limitations",
    "provenance": "Artifact provenance",
    "download": "Download case bundle (JSON)",
    "development": "Development case evidence",
}


MODEL_LABELS = {
    "typed_graphsage": "Typed GraphSAGE",
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "mlp": "MLP",
    "shuffled_edge_graphsage": "Shuffled-edge GraphSAGE",
    "structure_free_pooled": "Structure-free pooled",
}


NODE_COLORS = {
    "package": "#22d3ee",
    "process": "#a78bfa",
    "dependency": "#60a5fa",
    "syscall": "#f59e0b",
    "directory_category": "#34d399",
    "network_evidence": "#fb7185",
    "behavior_pattern": "#f472b6",
    "pattern_step": "#f9a8d4",
}


def _inject_dashboard_css() -> None:
    """Apply the compact cyber-console visual system."""

    st.markdown(
        f"""
        <style>
        :root {{
            --bg: #070b17;
            --card: #0f172a;
            --surface: #111c31;
            --border: #243047;
            --cyan: #22d3ee;
            --text: #f8fafc;
            --muted: #b7c3d4;
        }}
        .stApp {{
            color: var(--text);
            background-color: var(--bg);
            background-image:
              linear-gradient(rgba(30,41,59,.16) 1px, transparent 1px),
              linear-gradient(90deg, rgba(30,41,59,.16) 1px, transparent 1px),
              radial-gradient(circle at 82% 4%, rgba(34,211,238,.09), transparent 30%);
            background-size: 32px 32px, 32px 32px, auto;
        }}
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {{
            display: none !important;
            height: 0 !important;
        }}
        [data-testid="stSidebar"] {{
            background: rgba(10,16,31,.97);
            border-right: 1px solid var(--border);
            color: #dbeafe;
        }}
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {{
            color: #f8fafc !important;
            opacity: 1 !important;
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] label p,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
            color: #d7e2f0 !important;
            opacity: 1 !important;
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
            color: #aebbd0 !important;
            opacity: 1 !important;
        }}
        .block-container {{ max-width: 1680px; padding-top: 1.25rem; padding-bottom: 3rem; }}
        h1, h2, h3 {{ color:#f8fafc; letter-spacing: -.02em; }}
        code, pre, [data-testid="stMetricValue"] {{ direction: ltr; }}
        .stButton > button, .stDownloadButton > button {{
            border: 1px solid #2b3a55;
            border-radius: .7rem;
            background: #111c31;
            color: #dbeafe;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: var(--cyan);
            color: white;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background: #0b1325;
            border-color: #263550;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: .35rem;
            border-bottom: 1px solid var(--border);
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: .7rem .7rem 0 0;
            padding: .65rem 1rem;
            color: #aebbd0;
        }}
        .stTabs [aria-selected="true"] {{
            color: var(--cyan);
            background: rgba(34,211,238,.08);
        }}
        .console-header {{
            display:flex; align-items:center; justify-content:space-between; gap:1rem;
            border:1px solid var(--border); border-radius:1rem;
            padding:1rem 1.15rem; margin-bottom:1rem;
            background:linear-gradient(120deg, rgba(15,23,42,.98), rgba(12,25,45,.94));
            box-shadow:0 18px 55px rgba(0,0,0,.18);
        }}
        .console-brand {{display:flex; align-items:center; gap:.8rem;}}
        .shield-mark {{
            width:44px;height:44px;border-radius:13px;display:grid;place-items:center;
            color:#67e8f9;background:rgba(34,211,238,.1);border:1px solid rgba(34,211,238,.36);
            box-shadow:0 0 28px rgba(34,211,238,.16);font-size:1.35rem;
        }}
        .brand-title {{font-weight:850;font-size:1.12rem;letter-spacing:.025em;direction:ltr;}}
        .brand-subtitle {{font-size:.77rem;color:var(--muted);margin-top:.1rem;}}
        .context-badges {{display:flex;gap:.45rem;flex-wrap:wrap;justify-content:flex-end;}}
        .context-badge {{
            padding:.36rem .62rem;border-radius:.55rem;border:1px solid var(--border);
            background:#0a1222;color:#cbd5e1;font-size:.72rem;font-family:monospace;
        }}
        .context-badge strong {{color:#67e8f9;}}
        .summary-grid {{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.85rem;margin:.65rem 0 1.1rem;}}
        .summary-card {{
            min-height:138px;padding:1rem;border-radius:1rem;border:1px solid var(--border);
            background:linear-gradient(145deg,rgba(15,23,42,.97),rgba(11,19,36,.97));
            box-shadow:0 14px 30px rgba(0,0,0,.16);
        }}
        .summary-label {{font-size:.7rem;color:var(--muted);text-transform:uppercase;letter-spacing:.09em;font-family:monospace;}}
        .summary-value {{font-size:1.42rem;font-weight:850;margin-top:.65rem;line-height:1.1;}}
        .summary-note {{font-size:.72rem;color:var(--muted);margin-top:.55rem;line-height:1.45;}}
        .calibration-chip {{display:inline-flex;margin-top:.55rem;padding:.28rem .48rem;border-radius:.48rem;white-space:nowrap;
            border:1px solid rgba(34,211,238,.3);background:rgba(34,211,238,.08);
            color:#bff6ff;font:700 .68rem ui-monospace,monospace;}}
        .risk-wrap {{display:flex;align-items:center;justify-content:space-between;gap:.7rem;}}
        .risk-ring {{
            width:72px;height:72px;border-radius:50%;display:grid;place-items:center;position:relative;flex:none;
        }}
        .risk-ring::after {{content:'';position:absolute;inset:8px;border-radius:50%;background:#0f172a;}}
        .risk-ring span {{z-index:1;font-size:.92rem;font-weight:850;font-family:monospace;direction:ltr;}}
        .section-card {{
            border:1px solid var(--border);border-radius:1rem;background:rgba(15,23,42,.88);
            padding:1rem 1.05rem;margin:.45rem 0 .9rem;
        }}
        .section-kicker {{font-size:.7rem;color:#67e8f9;text-transform:uppercase;letter-spacing:.1em;font-family:monospace;margin-bottom:.45rem;}}
        .evidence-row {{
            display:grid;grid-template-columns:minmax(0,1fr) auto;gap:1rem;align-items:center;
            padding:.7rem .8rem;margin:.45rem 0;border:1px solid #263550;border-radius:.75rem;background:#0b1325;
        }}
        .evidence-title {{font-size:.83rem;font-weight:720;color:#e2e8f0;overflow-wrap:anywhere;}}
        .evidence-meta {{font-size:.69rem;color:var(--muted);margin-top:.18rem;font-family:monospace;}}
        .importance {{font-size:.75rem;color:#fbbf24;font-weight:750;font-family:monospace;direction:ltr;}}
        .coverage-grid {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.6rem;}}
        .coverage-card {{padding:.7rem;border:1px solid #263550;border-radius:.7rem;background:#0b1325;}}
        .coverage-name {{font-size:.72rem;color:#cbd5e1;overflow-wrap:anywhere;}}
        .coverage-value {{font-size:1rem;font-weight:800;color:#67e8f9;margin-top:.25rem;font-family:monospace;}}
        .research-only {{border-left:3px solid #8b5cf6;background:rgba(139,92,246,.08);padding:.8rem 1rem;border-radius:.65rem;}}
        .scope-note {{font-size:.75rem;color:#94a3b8;border:1px dashed #334155;border-radius:.7rem;padding:.65rem .8rem;background:rgba(2,6,23,.45);}}
        @media (max-width: 1050px) {{ .summary-grid {{grid-template-columns:repeat(2,minmax(0,1fr));}} }}
        @media (max-width: 680px) {{
            .summary-grid,.coverage-grid {{grid-template-columns:1fr;}}
            .console-header {{align-items:flex-start;flex-direction:column;}}
            .context-badges {{justify-content:flex-start;}}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _risk_color(bundle: dict[str, Any]) -> str:
    """Return a stable semantic color for the selected prediction."""

    score = bundle["decision"]["prediction"]["malicious_probability"]
    if score >= 0.60:
        return "#fb7185"
    if score >= 0.30:
        return "#f59e0b"
    return "#34d399"


def _summary_cards_html(bundle: dict[str, Any], labels: dict[str, str]) -> str:
    """Render the four compact decision cards using only bundle values."""

    prediction = bundle["decision"]["prediction"]
    agreement = bundle["decision"]["agreement"]
    graph = bundle["graph"]
    color = _risk_color(bundle)
    risk = float(prediction["risk_percent"])
    calibration_ece = float(
        bundle["calibration"]["gnn_diagnostics"]["expected_calibration_error"]
    )
    predicted_class = html.escape(str(prediction["predicted_class"]).upper())
    agreement_status = html.escape(str(agreement["status"]).upper())
    graph_note = (
        f"{graph['node_count']} {labels['nodes']} · "
        f"{graph['edge_count']} {labels['edges']}"
    )
    return f"""
    <div class="summary-grid">
      <div class="summary-card">
        <div class="summary-label">{labels['prediction']}</div>
        <div class="summary-value" style="color:{color}">{predicted_class}</div>
        <div class="summary-note">Typed GraphSAGE · frozen threshold {prediction['threshold']:.2f}</div>
      </div>
      <div class="summary-card">
        <div class="risk-wrap">
          <div>
            <div class="summary-label">{labels['risk']}</div>
            <div class="summary-value" style="color:{color}">{bundle['decision']['risk_band'].upper()}</div>
            <div class="summary-note">Probability: {risk:.1f}% · identity mapping</div>
            <div class="calibration-chip">Check ECE: {100.0 * calibration_ece:.2f}%</div>
          </div>
          <div class="risk-ring" style="background:conic-gradient({color} {risk:.2f}%,#1e293b 0)"><span>{risk:.1f}%</span></div>
        </div>
      </div>
      <div class="summary-card">
        <div class="summary-label">{labels['agreement']}</div>
        <div class="summary-value" style="color:#67e8f9">{agreement['agreeing_models']}/{agreement['total_models']}</div>
        <div class="summary-note">{agreement_status} · GNN/XGBoost agree: {str(agreement['gnn_xgboost_agree']).lower()}</div>
      </div>
      <div class="summary-card">
        <div class="summary-label">{labels['graph']}</div>
        <div class="summary-value" style="color:#67e8f9">{graph['node_count']} / {graph['edge_count']}</div>
        <div class="summary-note">{html.escape(graph_note)} · typed runtime evidence</div>
      </div>
    </div>
    """


def _graph_subset(
    bundle: dict[str, Any],
    include_context: bool,
    max_nodes: int | None = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return explanatory evidence plus a bounded amount of immediate context."""

    nodes = bundle["graph"]["nodes"]
    edges = bundle["graph"]["edges"]
    if include_context and max_nodes is None:
        return nodes, edges
    selected_edges = [edge for edge in edges if edge["selected_evidence"]]
    selected_indices = set(bundle["graph"]["core_evidence"]["shown_node_indices"])
    selected_indices.add(0)
    for edge in selected_edges:
        selected_indices.update((edge["source_index"], edge["target_index"]))

    visible_indices = set(selected_indices)
    if include_context:
        context_candidates: list[int] = []
        for edge in edges:
            source = edge["source_index"]
            target = edge["target_index"]
            if source in selected_indices or target in selected_indices:
                context_candidates.extend((source, target))
        for index in context_candidates:
            if max_nodes is not None and len(visible_indices) >= max_nodes:
                break
            visible_indices.add(index)

    visible_nodes = [node for node in nodes if node["index"] in visible_indices]
    visible_edges = [
        edge
        for edge in edges
        if edge["source_index"] in visible_indices
        and edge["target_index"] in visible_indices
    ]
    return visible_nodes, visible_edges


def _build_evidence_graph_html(
    bundle: dict[str, Any],
    include_context: bool = True,
    max_nodes: int | None = 42,
) -> str:
    """Build a self-contained SVG for the real explanatory evidence graph."""

    nodes, edges = _graph_subset(bundle, include_context, max_nodes=max_nodes)
    graph = nx.Graph()
    for node in nodes:
        graph.add_node(node["index"])
    for edge in edges:
        graph.add_edge(edge["source_index"], edge["target_index"])

    if not nodes:
        return "<div>No graph evidence is available for this case.</div>"
    if len(nodes) == 1:
        positions = {nodes[0]["index"]: (0.0, 0.0)}
    else:
        positions = nx.spring_layout(graph, seed=42, k=1.35 / (len(nodes) ** 0.5))

    width, height, margin = 1100, 590, 55
    xs = [float(position[0]) for position in positions.values()]
    ys = [float(position[1]) for position in positions.values()]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    def scale(value: float, low: float, high: float, size: float) -> float:
        if high == low:
            return size / 2
        return margin + (value - low) * (size - 2 * margin) / (high - low)

    coordinates = {
        index: (
            scale(float(position[0]), x_min, x_max, width),
            scale(float(position[1]), y_min, y_max, height),
        )
        for index, position in positions.items()
    }
    accent = _risk_color(bundle)
    edge_svg: list[str] = []
    for edge in edges:
        x1, y1 = coordinates[edge["source_index"]]
        x2, y2 = coordinates[edge["target_index"]]
        selected = bool(edge["selected_evidence"])
        stroke = accent if selected else "#334155"
        stroke_width = 3.1 if selected else 1.15
        opacity = 0.95 if selected else 0.43
        relation = html.escape(str(edge["type"]))
        importance = edge.get("explanation_importance")
        tip = f"{relation}"
        if importance is not None:
            tip += f" · importance {float(importance):.3f}"
        edge_svg.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{stroke_width}" opacity="{opacity}">'
            f"<title>{tip}</title></line>"
        )

    node_svg: list[str] = []
    for node in nodes:
        x, y = coordinates[node["index"]]
        selected = bool(node["selected_evidence"])
        fill = NODE_COLORS.get(node["type"], "#94a3b8")
        radius = 12 if selected else 8
        stroke = accent if selected else "#0f172a"
        stroke_width = 3 if selected else 1.5
        raw_label = str(node["label"])
        short_label = raw_label if len(raw_label) <= 19 else raw_label[:17] + "…"
        tip = html.escape(f"{node['type']} · {raw_label}")
        if node.get("explanation_importance") is not None:
            tip += html.escape(
                f" · importance {float(node['explanation_importance']):.3f}"
            )
        label = html.escape(short_label)
        label_markup = (
            ""
            if len(nodes) > 60 and not selected
            else f'<text x="{x + radius + 4:.1f}" y="{y + 3:.1f}" fill="#cbd5e1" '
            f'font-size="10" font-family="ui-monospace,monospace">{label}</text>'
        )
        node_svg.append(
            f'<g><circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width}"><title>{tip}</title></circle>'
            f'{label_markup}</g>'
        )

    legend_items = "".join(
        f'<span><i style="background:{color}"></i>{html.escape(node_type)}</span>'
        for node_type, color in NODE_COLORS.items()
        if any(node["type"] == node_type for node in nodes)
    )
    return f"""
    <html><head><style>
      body{{margin:0;background:#0a1120;color:#e2e8f0;font-family:Inter,Segoe UI,sans-serif}}
      .frame{{border:1px solid #243047;border-radius:16px;overflow:hidden;background:
        radial-gradient(circle at 50% 46%,rgba(34,211,238,.055),transparent 42%),#0a1120}}
      .bar{{display:flex;justify-content:space-between;gap:12px;align-items:center;padding:10px 14px;
        border-bottom:1px solid #243047;font-size:12px;color:#94a3b8}}
      .legend{{display:flex;gap:12px;flex-wrap:wrap}} .legend span{{display:flex;align-items:center;gap:5px}}
      .legend i{{width:8px;height:8px;border-radius:50%;display:inline-block}}
      .accent{{color:#67e8f9;font-family:monospace}}
      svg{{width:100%;height:auto;display:block}}
    </style></head><body><div class="frame">
      <div class="bar"><div class="legend">{legend_items}</div>
      <div class="accent">{len(nodes)} shown nodes · {len(edges)} shown edges</div></div>
      <svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Model-supporting evidence graph">
        {''.join(edge_svg)}{''.join(node_svg)}
      </svg>
    </div></body></html>
    """


def _build_animated_evidence_cards_html(
    bundle: dict[str, Any],
    animation_token: int = 0,
) -> str:
    """Build a staged card replay from real ranked explanation evidence."""

    top_edges = [
        edge for edge in bundle["explanation"]["top_edges"] if edge.get("selected")
    ]
    chosen_edges: list[dict[str, Any]] = []
    node_records: dict[int, dict[str, Any]] = {}
    for edge in top_edges:
        source = edge["source"]
        target = edge["target"]
        proposed = set(node_records)
        proposed.update(
            (int(source["local_node_index"]), int(target["local_node_index"]))
        )
        if len(proposed) > 6:
            continue
        chosen_edges.append(edge)
        node_records[int(source["local_node_index"])] = source
        node_records[int(target["local_node_index"])] = target
        if len(chosen_edges) >= 6:
            break

    for node in bundle["explanation"]["top_nodes"]:
        index = int(node["local_node_index"])
        if (
            node.get("selected")
            and index not in node_records
            and len(node_records) < 6
        ):
            node_records[index] = {
                "local_node_index": index,
                "node_type": node["node_type"],
                "entity": node["entity"],
            }

    package_index = next(
        (
            index
            for index, node in node_records.items()
            if node["node_type"] == "package"
        ),
        next(iter(node_records)),
    )
    ordered_indices = [package_index] + [
        index for index in node_records if index != package_index
    ]
    positions = [
        (35, 225),
        (385, 45),
        (385, 205),
        (385, 365),
        (760, 120),
        (760, 325),
    ]
    coordinates = {
        index: positions[position]
        for position, index in enumerate(ordered_indices[: len(positions)])
    }
    card_width, card_height = 310, 106
    predicted_malicious = bool(
        bundle["decision"]["prediction"]["predicted_label"]
    )
    accent = "#fb7185" if predicted_malicious else "#34d399"
    accent_fill = "#2b0d19" if predicted_malicious else "#08251c"
    verdict = (
        "MALICIOUS MODEL-SUPPORTING SUBGRAPH"
        if predicted_malicious
        else "BENIGN MODEL-SUPPORTING SUBGRAPH"
    )
    final_delay = 1.1 + 0.62 * len(coordinates)
    subgraph_coordinates = [
        coordinates[index]
        for index in ordered_indices
        if index != package_index and index in coordinates
    ]
    if not subgraph_coordinates:
        subgraph_coordinates = list(coordinates.values())
    verdict_x = max(12, min(x for x, _ in subgraph_coordinates) - 24)
    verdict_y = max(24, min(y for _, y in subgraph_coordinates) - 18)
    verdict_right = min(
        1128,
        max(x + card_width for x, _ in subgraph_coordinates) + 24,
    )
    verdict_bottom = min(
        520,
        max(y + card_height for _, y in subgraph_coordinates) + 24,
    )
    verdict_width = verdict_right - verdict_x
    verdict_height = verdict_bottom - verdict_y

    edge_svg: list[str] = []
    for position, edge in enumerate(chosen_edges):
        source_index = int(edge["source"]["local_node_index"])
        target_index = int(edge["target"]["local_node_index"])
        if source_index not in coordinates or target_index not in coordinates:
            continue
        source_x, source_y = coordinates[source_index]
        target_x, target_y = coordinates[target_index]
        x1 = source_x + card_width
        y1 = source_y + card_height / 2
        x2 = target_x
        y2 = target_y + card_height / 2
        if target_x <= source_x:
            x1 = source_x + card_width / 2
            y1 = source_y + card_height
            x2 = target_x + card_width / 2
            y2 = target_y
        delay = 0.65 + 0.62 * (position + 1)
        relation = html.escape(str(edge["relation"]))
        label_x = (x1 + x2) / 2
        label_y = (y1 + y2) / 2 - 7
        edge_svg.append(
            f'<g class="edge" style="--delay:{delay:.2f}s;--final:{final_delay:.2f}s">'
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" />'
            f'<text x="{label_x:.1f}" y="{label_y:.1f}">{relation}</text></g>'
        )

    importance_by_index = {
        int(node["local_node_index"]): float(node["importance"])
        for node in bundle["explanation"]["top_nodes"]
    }
    card_svg: list[str] = []
    terminal_rows: list[str] = []
    for position, index in enumerate(ordered_indices[: len(positions)]):
        node = node_records[index]
        x, y = coordinates[index]
        delay = 0.35 + 0.62 * position
        node_type = html.escape(str(node["node_type"]).replace("_", " ").upper())
        entity = str(node["entity"])
        if node["node_type"] == "package":
            entity = str(bundle["package"]["package_id"])
        elif "::" in entity:
            entity = entity.split("::", 1)[1]
        display_entity = entity if len(entity) <= 34 else entity[:31] + "…"
        importance = importance_by_index.get(index)
        detail = (
            f"Model importance {importance:.3f}"
            if importance is not None
            else "Supporting graph context"
        )
        card_svg.append(
            f'<g transform="translate({x},{y})"><g class="card" '
            f'style="--delay:{delay:.2f}s;--final:{final_delay:.2f}s">'
            f'<rect class="card-glow" width="{card_width}" height="{card_height}" rx="13" />'
            f'<rect class="card-shell" width="{card_width}" height="{card_height}" rx="13" />'
            f'<rect class="card-tag" x="11" y="10" width="{card_width - 22}" height="29" rx="6" />'
            f'<text class="tag-text" x="20" y="30">{node_type}</text>'
            f'<text class="entity-text" x="18" y="67">{html.escape(display_entity)}</text>'
            f'<text class="detail-text" x="18" y="92">{html.escape(detail)}</text>'
            '</g></g>'
        )
        terminal_rows.append(
            f'<div class="terminal-line" style="--delay:{delay:.2f}s">'
            f'<span>[rank {position + 1:02d}]</span> {node_type} :: '
            f'{html.escape(display_entity)}</div>'
        )

    terminal_rows.append(
        f'<div class="terminal-line terminal-final" style="--delay:{final_delay:.2f}s">'
        f'<span>[final]</span> {verdict}</div>'
    )

    return f"""
    <html><head><style>
      :root{{--accent:{accent};--accent-fill:{accent_fill}}}
      body{{margin:0;background:#08101f;color:#e2e8f0;font-family:Inter,Segoe UI,sans-serif;overflow:hidden}}
      .frame{{height:755px;border:1px solid #243047;border-radius:16px;background:
        linear-gradient(rgba(30,41,59,.22) 1px,transparent 1px),
        linear-gradient(90deg,rgba(30,41,59,.22) 1px,transparent 1px),#08101f;
        background-size:30px 30px;overflow:hidden;position:relative}}
      .topbar{{height:48px;display:flex;align-items:center;justify-content:space-between;padding:0 16px;
        border-bottom:1px solid #243047;background:rgba(8,16,31,.94);font:12px ui-monospace,monospace}}
      .scan{{color:#67e8f9}} .scope{{color:#94a3b8}}
      svg{{width:100%;height:auto;display:block}}
      .edge{{opacity:0;animation:edge-in .35s var(--delay) forwards}}
      .edge line{{stroke:#22d3ee;stroke-width:2.4;stroke-dasharray:8 6;
        animation:edge-final .45s var(--final) forwards}}
      .edge text{{fill:#94a3b8;font:10.5px ui-monospace,monospace;text-anchor:middle}}
      .card{{opacity:0;transform-box:fill-box;transform-origin:center;
        animation:card-in .45s var(--delay) cubic-bezier(.2,.9,.25,1.3) forwards}}
      .card-glow{{fill:none;stroke:#67e8f9;stroke-width:5;opacity:0;
        filter:drop-shadow(0 0 4px #22d3ee) drop-shadow(0 0 13px #22d3ee);
        animation:card-focus .62s var(--delay) ease-in-out forwards}}
      .card-shell{{fill:#0f1a2d;stroke:#22d3ee;stroke-width:2;
        animation:card-final .45s var(--final) forwards}}
      .card-tag{{fill:#15233a;animation:tag-final .45s var(--final) forwards}}
      .tag-text{{fill:#67e8f9;font:800 13px ui-monospace,monospace}}
      .entity-text{{fill:#f8fafc;font:800 17px ui-monospace,monospace}}
      .detail-text{{fill:#b7c3d4;font:13px Inter,Segoe UI,sans-serif}}
      .verdict-box{{opacity:0;fill:rgba(0,0,0,0);stroke:var(--accent);stroke-width:2.5;
        stroke-dasharray:9 7;animation:verdict-in .5s {final_delay:.2f}s forwards}}
      .verdict-bg{{opacity:0;fill:var(--accent);animation:verdict-in .5s {final_delay:.2f}s forwards}}
      .verdict-text{{opacity:0;fill:white;font:700 12px ui-monospace,monospace;
        animation:verdict-in .5s {final_delay:.2f}s forwards}}
      .terminal{{height:154px;margin:0 14px 12px;border:1px solid #243047;border-radius:11px;
        background:rgba(4,9,19,.96);padding:10px 13px;box-sizing:border-box;overflow:hidden;
        font:11.5px/1.55 ui-monospace,Consolas,monospace;color:#9fb0c5}}
      .terminal-title{{color:#67e8f9;font-weight:800;letter-spacing:.08em;margin-bottom:4px}}
      .terminal-line{{opacity:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
        animation:log-in .18s var(--delay) forwards,log-settle .25s calc(var(--delay) + .5s) forwards}}
      .terminal-line span{{color:#67e8f9}}
      .terminal-final{{color:var(--accent);font-weight:800;animation:log-in .2s var(--delay) forwards}}
      @media (max-width:700px){{
        .topbar{{height:62px;align-items:flex-start;justify-content:center;flex-direction:column;gap:3px}}
        .scan,.scope{{font-size:10px}}
      }}
      @keyframes card-in{{from{{opacity:0;transform:scale(.82)}}to{{opacity:1;transform:scale(1)}}}}
      @keyframes card-focus{{
        0%{{opacity:0;stroke-width:3}}
        18%{{opacity:.95;stroke-width:6}}
        68%{{opacity:.72;stroke-width:5}}
        100%{{opacity:0;stroke-width:3}}
      }}
      @keyframes edge-in{{to{{opacity:1}}}}
      @keyframes log-in{{from{{opacity:0;transform:translateX(-8px)}}to{{opacity:1;transform:translateX(0);color:#e6fbff}}}}
      @keyframes log-settle{{to{{opacity:.68;color:#9fb0c5}}}}
      @keyframes card-final{{to{{fill:var(--accent-fill);stroke:var(--accent);filter:drop-shadow(0 0 7px var(--accent))}}}}
      @keyframes tag-final{{to{{fill:color-mix(in srgb,var(--accent) 28%,#111827)}}}}
      @keyframes edge-final{{to{{stroke:var(--accent);stroke-width:3;filter:drop-shadow(0 0 5px var(--accent))}}}}
      @keyframes verdict-in{{to{{opacity:1}}}}
    </style></head><body>
      <!-- animation-token:{animation_token} -->
      <div class="frame"><div class="topbar">
        <span class="scan">ANALYZING RECORDED EVIDENCE · ranked explanation order</span>
        <span class="scope">Not a chronological execution path</span>
      </div>
      <svg width="1140" height="535" viewBox="0 0 1140 535" role="img" aria-label="Animated evidence-card replay">
        <rect class="verdict-box" x="{verdict_x}" y="{verdict_y}" width="{verdict_width}" height="{verdict_height}" rx="22" />
        <rect class="verdict-bg" x="{verdict_x + 18}" y="{verdict_y - 15}" width="370" height="30" rx="8" />
        <text class="verdict-text" x="{verdict_x + 32}" y="{verdict_y + 5}">{verdict}</text>
        {''.join(edge_svg)}
        {''.join(card_svg)}
      </svg>
      <div class="terminal"><div class="terminal-title">EXPLANATION LOG · SAVED RANKING</div>
        {''.join(terminal_rows)}
      </div></div>
    </body></html>
    """


def _evidence_rows_html(bundle: dict[str, Any], limit: int = 6) -> str:
    """Render the strongest selected edges as compact ranked findings."""

    rows: list[str] = []
    selected = [
        edge for edge in bundle["explanation"]["top_edges"] if edge.get("selected")
    ][:limit]
    for rank, edge in enumerate(selected, start=1):
        source = str(edge["source"]["entity"])
        target = str(edge["target"]["entity"])
        relation = str(edge["relation"])
        rows.append(
            '<div class="evidence-row">'
            '<div>'
            f'<div class="evidence-title">{rank:02d} · {html.escape(source)} → {html.escape(target)}</div>'
            f'<div class="evidence-meta">{html.escape(relation)} · count {float(edge["count"]):g}</div>'
            '</div>'
            f'<div class="importance">{float(edge["importance"]):.3f}</div>'
            '</div>'
        )
    return "".join(rows) or '<div class="scope-note">No selected edge evidence.</div>'


def _model_comparison_frame(bundle: dict[str, Any]) -> pd.DataFrame:
    """Create a presentation table without mixing case scores and global metrics."""

    research_roles = {
        "typed_graphsage": "Primary graph model",
        "xgboost": "Primary tabular baseline",
        "random_forest": "Tabular baseline",
        "mlp": "Tabular baseline",
        "shuffled_edge_graphsage": "Topology ablation",
        "structure_free_pooled": "Structure-free control",
    }
    rows: list[dict[str, Any]] = []
    for model_name, prediction in bundle["models"].items():
        metrics = prediction.get("development_validation_metrics", {})
        rows.append(
            {
                "Model": MODEL_LABELS.get(model_name, model_name),
                "Case malicious probability": float(
                    prediction["malicious_probability"]
                ),
                "Case prediction": prediction["predicted_class"],
                "Validation F1": metrics.get("f1"),
                "Validation ROC-AUC": metrics.get("roc_auc"),
                "Research role": research_roles.get(model_name, "Comparator"),
                "Role": prediction["score_kind"],
            }
        )
    return pd.DataFrame(rows)


def _render_header(bundle: dict[str, Any], labels: dict[str, str]) -> None:
    """Render project identity and the scientific evaluation scope."""

    package_name = html.escape(str(bundle["package"]["package_id"]))
    test_status = str(bundle["scientific_boundaries"]["test_split_status"])
    test_label = (
        "EVALUATED ONCE · LOCKED"
        if test_status.startswith("evaluated_once")
        else "SEALED"
    )
    st.markdown(
        f"""
        <div class="console-header">
          <div class="console-brand">
            <div class="shield-mark">⌬</div>
            <div>
              <div class="brand-title">SupplyTrace-GNN</div>
              <div class="brand-subtitle">Explainable malicious-package detection using typed runtime behavior evidence graphs</div>
            </div>
          </div>
          <div class="context-badges">
            <span class="context-badge">Dataset: <strong>QUT-DV25</strong></span>
            <span class="context-badge">Case: <strong>{package_name}</strong></span>
            <span class="context-badge">Scope: <strong>{labels['development']}</strong></span>
            <span class="context-badge">Test: <strong>{test_label}</strong></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_overview(
    bundle: dict[str, Any],
    labels: dict[str, str],
    mode: str,
) -> None:
    """Render the analyst-facing decision narrative and evidence summary."""

    st.markdown(f"### {labels['case_context']}")
    package = bundle["package"]
    context_columns = st.columns(4)
    context_columns[0].metric("Graph index", package["graph_index"])
    context_columns[1].metric("Dataset split", package["split"])
    context_columns[2].metric(
        "Observed modalities",
        f"{bundle['trace_coverage']['available_modalities']}/{bundle['trace_coverage']['total_modalities']}",
    )
    context_columns[3].metric(
        "Selected evidence",
        len(bundle["graph"]["core_evidence"]["shown_edge_indices"]),
    )
    with st.expander("Package identity and leakage group"):
        st.code(
            f"package_id: {package['package_id']}\n"
            f"distribution_key: {package['distribution_key']}\n"
            f"leakage_group: {package['leakage_group']}\n"
            f"sample_scope: {package['sample_scope']}"
        )

    st.markdown(f"### {labels['narrative']}")
    st.markdown(
        f'<div class="section-card"><div class="section-kicker">GNNExplainer-style local evidence</div>'
        f'<div>{html.escape(str(bundle["explanation"]["text_summary"]))}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f"### {labels['ranked']}")
    st.markdown(_evidence_rows_html(bundle), unsafe_allow_html=True)

    st.markdown(f"### {labels['coverage']}")
    coverage_cards = []
    for modality, status in bundle["trace_coverage"]["modalities"].items():
        availability = "available" if status["available"] else "not observed"
        coverage_cards.append(
            '<div class="coverage-card">'
            f'<div class="coverage-name">{html.escape(modality.replace("_", " ").title())}</div>'
            f'<div class="coverage-value">{status["node_count"]}</div>'
            f'<div class="summary-note">{availability}</div>'
            '</div>'
        )
    st.markdown(
        f'<div class="coverage-grid">{"".join(coverage_cards)}</div>',
        unsafe_allow_html=True,
    )

    if mode == "research":
        truth = bundle["package"]["ground_truth"]
        st.markdown(f"### {labels['ground_truth']}")
        st.markdown(
            f'<div class="research-only"><strong>{html.escape(truth["class"].upper())}</strong> '
            f'· label {truth["label"]} · visible only in Research mode</div>',
            unsafe_allow_html=True,
        )


def _render_graph(
    bundle: dict[str, Any],
    labels: dict[str, str],
    animation_token: int,
) -> None:
    """Render explanatory edges first, with optional bounded context."""

    view_mode = st.radio(
        "Evidence view",
        options=[
            "Animated evidence cards",
            "Expanded graph context",
            "Complete graph",
        ],
        horizontal=True,
    )
    if view_mode == "Animated evidence cards":
        graph_html = _build_animated_evidence_cards_html(
            bundle,
            animation_token=animation_token,
        )
        graph_alt = "Animated ranked evidence-card replay"
        graph_height = 790
        scope_message = (
            "The animation reveals ranked saved evidence; it does not claim "
            "chronological execution."
        )
    elif view_mode == "Expanded graph context":
        include_context = st.toggle(labels["context"], value=True)
        graph_html = _build_evidence_graph_html(
            bundle,
            include_context,
            max_nodes=42,
        )
        graph_alt = "Expanded typed runtime evidence graph"
        graph_height = 680
        scope_message = (
            "This view combines the explanatory subgraph with bounded local context."
        )
    else:
        graph_html = _build_evidence_graph_html(
            bundle,
            include_context=True,
            max_nodes=None,
        )
        graph_alt = "Complete typed runtime evidence graph"
        graph_height = 680
        scope_message = (
            "This view displays every node and edge available in the saved package graph."
        )

    graph_data_uri = "data:text/html;charset=utf-8;base64," + base64.b64encode(
        graph_html.encode("utf-8")
    ).decode("ascii")
    st.iframe(
        graph_data_uri,
        width="stretch",
        height=graph_height,
        alt=graph_alt,
    )
    st.markdown(
        f'<div class="scope-note">{scope_message} Highlighted elements are '
        'model-supporting evidence, not proof of developer intent.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(f"### {labels['inspector']}")
    candidate_nodes = bundle["explanation"]["top_nodes"][:12]
    node_options = list(range(len(candidate_nodes)))
    selected_option = st.selectbox(
        "Inspect an influential entity",
        options=node_options,
        format_func=lambda index: (
            f"{candidate_nodes[index]['node_type']} · "
            f"{candidate_nodes[index]['entity']}"
        ),
        key=f"evidence_inspector_{bundle['package']['package_id']}",
    )
    inspected = candidate_nodes[selected_option]
    local_index = int(inspected["local_node_index"])
    connected_edges = [
        edge
        for edge in bundle["explanation"]["top_edges"]
        if int(edge["source"]["local_node_index"]) == local_index
        or int(edge["target"]["local_node_index"]) == local_index
    ]
    inspector_columns = st.columns(4)
    inspector_columns[0].metric("Node type", inspected["node_type"])
    inspector_columns[1].metric("Local index", local_index)
    inspector_columns[2].metric(
        "Importance", f"{float(inspected['importance']):.3f}"
    )
    inspector_columns[3].metric("Ranked connections", len(connected_edges))
    st.code(str(inspected["entity"]))
    if connected_edges:
        related_rows = []
        for edge in connected_edges:
            related_rows.append(
                {
                    "Relation": edge["relation"],
                    "Source": edge["source"]["entity"],
                    "Target": edge["target"]["entity"],
                    "Importance": float(edge["importance"]),
                    "Selected": bool(edge["selected"]),
                }
            )
        st.dataframe(
            pd.DataFrame(related_rows),
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No ranked explanatory edge is directly attached to this node.")

    edge_rows = []
    for edge in bundle["explanation"]["top_edges"][:10]:
        edge_rows.append(
            {
                "Relation": edge["relation"],
                "Source": edge["source"]["entity"],
                "Target": edge["target"]["entity"],
                "Importance": float(edge["importance"]),
                "Selected": bool(edge["selected"]),
            }
        )
    with st.expander("Inspect ranked typed edges"):
        st.dataframe(pd.DataFrame(edge_rows), hide_index=True, width="stretch")


def _render_explanation(
    bundle: dict[str, Any],
    labels: dict[str, str],
    mode: str,
) -> None:
    """Render local evidence contributions and guarded explanation metrics."""

    st.markdown(f"### {labels['features']}")
    features = bundle["explanation"]["top_numeric_features"][:10]
    maximum = max((float(item["importance"]) for item in features), default=1.0)
    for item in features:
        left, right = st.columns([4, 1])
        with left:
            st.caption(str(item["feature"]).replace("__", " · ").replace("_", " "))
            st.progress(
                min(float(item["importance"]) / maximum, 1.0),
                text=f"importance {float(item['importance']):.3f}",
            )
        with right:
            st.metric("Normalized value", f"{float(item['normalized_value']):.2f}")

    metrics = bundle["explanation"]["metrics"]
    st.markdown("### Recorded evidence intervention")
    cols = st.columns(3)
    cols[0].metric(
        "Original target probability",
        f"{float(metrics['original_target_probability']):.3f}",
    )
    cols[1].metric(
        "Joint necessity drop",
        f"{float(metrics['joint_necessity_drop']):.3f}",
    )
    cols[2].metric(
        "Joint sufficiency gap",
        f"{float(metrics['joint_sufficiency_gap']):.3f}",
    )
    st.caption(
        "These are saved counterfactual explanation results; the dashboard does "
        "not rerun or simulate the model when a control is clicked."
    )

    st.markdown(f"### {labels['quality']}")
    if mode == "research":
        aggregate = bundle["explanation"]["aggregate_development_metrics"]
        key_metrics = [
            ("Joint fidelity+", "joint_fidelity_plus"),
            ("Joint necessity", "joint_necessity_drop"),
            ("Joint sufficiency gap", "joint_sufficiency_gap"),
            ("Joint sparsity", "joint_sparsity"),
            ("Edge stability", "edge_selection_stability_jaccard"),
            ("Feature stability", "feature_selection_stability_jaccard"),
        ]
        with st.container(border=True):
            st.markdown("#### Research XAI quality card")
            st.caption(
                f"Method: {bundle['explanation']['method']} · aggregate development sample; "
                "these values are not sealed-test results."
            )
            for row_start in (0, 3):
                columns = st.columns(3)
                for column, (label, key) in zip(
                    columns,
                    key_metrics[row_start : row_start + 3],
                ):
                    summary = aggregate.get(key, {})
                    value = summary.get("mean") if isinstance(summary, dict) else summary
                    column.metric(
                        label,
                        "—" if value is None else f"{float(value):.3f}",
                    )
            with st.expander("Complete case-level explanation metrics"):
                st.json(metrics)
    else:
        st.info(
            "Quantitative explanation-quality metrics are intentionally limited "
            "to Research mode. Analyst mode shows the supporting evidence only."
        )


def _render_model_comparison(
    bundle: dict[str, Any],
    labels: dict[str, str],
    mode: str,
) -> None:
    """Keep per-case probabilities distinct from dataset-level metrics."""

    st.markdown(f"### {labels['models']}")
    frame = _model_comparison_frame(bundle)
    for _, row in frame.iterrows():
        name_column, bar_column, value_column = st.columns([2.2, 4, 1])
        name_column.write(f"**{row['Model']}**")
        bar_column.progress(float(row["Case malicious probability"]))
        value_column.code(f"{float(row['Case malicious probability']):.4f}")
    formatted = frame.copy()
    for column in (
        "Case malicious probability",
        "Validation F1",
        "Validation ROC-AUC",
    ):
        formatted[column] = formatted[column].map(
            lambda value: "—" if pd.isna(value) else f"{float(value):.4f}"
        )
    if mode == "research":
        lookup = frame.set_index("Model")
        highlighted_models = [
            "Typed GraphSAGE",
            "XGBoost",
            "Shuffled-edge GraphSAGE",
            "Structure-free pooled",
        ]
        with st.container(border=True):
            st.markdown("#### Research comparison — models and controls")
            st.caption(
                "Primary models are shown beside the shuffled-edge topology "
                "ablation and the structure-free control."
            )
            columns = st.columns(4)
            for column, model_name in zip(columns, highlighted_models):
                value = lookup.loc[model_name, "Validation F1"]
                column.metric(
                    model_name,
                    "—" if pd.isna(value) else f"{float(value):.4f}",
                )
            st.dataframe(formatted, hide_index=True, width="stretch")
    else:
        st.dataframe(formatted, hide_index=True, width="stretch")

    status = graph_model_status()
    st.warning(status["validation_conclusion"])
    st.caption(
        "Case probabilities answer what each model predicted for this package. "
        "Validation F1 and ROC-AUC are dataset-level development metrics."
    )


def _render_final_test_results(
    final_summary: dict[str, Any],
    mode: str,
) -> None:
    """Render the immutable aggregate from the single final-test execution."""

    report = final_summary["report"]
    freeze = final_summary["freeze"]
    models = report["models"]
    answer = report["research_question_answer"]
    comparison = report["paired_grouped_bootstrap_comparisons"]
    model_order = ["xgboost", "gnn", "shuffled_edge_gnn", "structure_free"]
    display_names = {
        "xgboost": "XGBoost",
        "gnn": "Typed GraphSAGE",
        "shuffled_edge_gnn": "Shuffled-edge GNN",
        "structure_free": "Structure-free pooled",
    }

    st.markdown("### One-time frozen test evaluation")
    st.caption(
        "This is a dataset-level result and does not change with the selected "
        "development case. No individual test package is exposed in the dashboard."
    )
    st.success(
        "Evaluation completed once and locked · no retraining, threshold tuning, "
        "calibrator refit, or post-test model selection."
    )

    summary_columns = st.columns(4)
    best_model = str(answer["best_test_model"])
    summary_columns[0].metric("Best final model", display_names[best_model])
    summary_columns[1].metric(
        "Best F1",
        f"{100.0 * float(models[best_model]['metrics']['f1']):.2f}%",
    )
    summary_columns[2].metric(
        "Test packages",
        f"{int(report['test_set']['rows']):,}",
    )
    summary_columns[3].metric(
        "Topology evidence",
        "Supported" if answer["does_graph_structure_show_incremental_test_value"] else "Not supported",
    )

    rows: list[dict[str, Any]] = []
    for model_name in model_order:
        result = models[model_name]
        metrics = result["metrics"]
        interval = result["grouped_bootstrap_95_ci"]["intervals"]["f1"]
        confusion = metrics["confusion_matrix"]
        rows.append(
            {
                "Model": display_names[model_name],
                "Accuracy": float(metrics["accuracy"]),
                "Precision": float(metrics["precision"]),
                "Recall": float(metrics["recall"]),
                "F1": float(metrics["f1"]),
                "F1 95% CI": (
                    f"[{float(interval['lower']):.4f}, "
                    f"{float(interval['upper']):.4f}]"
                ),
                "ROC-AUC": float(metrics["roc_auc"]),
                "PR-AUC": float(metrics["pr_auc"]),
                "FP": int(confusion["fp"]),
                "FN": int(confusion["fn"]),
            }
        )
    result_frame = pd.DataFrame(rows)
    metric_columns = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    formatted = result_frame.copy()
    for column in metric_columns:
        formatted[column] = formatted[column].map(lambda value: f"{float(value):.4f}")

    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("#### Frozen model comparison")
        st.dataframe(formatted, hide_index=True, width="stretch")
    with right:
        st.markdown("#### Final F1 ranking")
        chart_frame = result_frame[["Model", "F1"]].set_index("Model")
        st.bar_chart(chart_frame, color="#22d3ee", height=300)

    st.markdown("#### Research-question evidence")
    evidence_columns = st.columns(3)
    comparison_specs = [
        (
            "GNN − XGBoost",
            comparison["gnn_minus_xgboost"]["intervals"]["f1"],
        ),
        (
            "GNN − Structure-free",
            comparison["gnn_minus_structure_free"]["intervals"]["f1"],
        ),
        (
            "GNN − Shuffled-edge",
            comparison["gnn_minus_shuffled_edge"]["intervals"]["f1"],
        ),
    ]
    for column, (title, interval) in zip(evidence_columns, comparison_specs):
        point = 100.0 * float(interval["point_difference"])
        lower = 100.0 * float(interval["lower"])
        upper = 100.0 * float(interval["upper"])
        with column:
            with st.container(border=True):
                st.metric(title, f"{point:+.2f} pp")
                st.caption(f"Grouped-bootstrap 95% CI [{lower:+.2f}, {upper:+.2f}] pp")

    if answer["does_graph_structure_show_incremental_test_value"]:
        st.info(
            "Final conclusion: graph topology contributes a small, statistically "
            "supported improvement over both graph controls, while XGBoost remains "
            "the strongest final classifier."
        )
    else:
        st.warning(
            "Final conclusion: the predeclared grouped-bootstrap rule did not show "
            "a reliable incremental topology benefit."
        )

    if mode == "research":
        st.markdown("#### Calibration and error analysis")
        calibration_rows = []
        for model_name in model_order:
            result = models[model_name]
            calibration = result["calibration"]
            confusion = result["metrics"]["confusion_matrix"]
            calibration_rows.append(
                {
                    "Model": display_names[model_name],
                    "Brier score": float(calibration["brier_score"]),
                    "Log loss": float(calibration["log_loss"]),
                    "ECE": float(calibration["expected_calibration_error"]),
                    "TN": int(confusion["tn"]),
                    "FP": int(confusion["fp"]),
                    "FN": int(confusion["fn"]),
                    "TP": int(confusion["tp"]),
                }
            )
        calibration_frame = pd.DataFrame(calibration_rows)
        for column in ["Brier score", "Log loss", "ECE"]:
            calibration_frame[column] = calibration_frame[column].map(
                lambda value: f"{float(value):.4f}"
            )
        st.dataframe(calibration_frame, hide_index=True, width="stretch")

        with st.expander("Frozen protocol and artifact verification"):
            protocol = report["protocol"]
            protocol_rows = {
                "Execution count": protocol["execution_count"],
                "Training performed": protocol["model_training_performed"],
                "Hyperparameter tuning": protocol["hyperparameter_tuning_performed"],
                "Threshold tuning": protocol["threshold_tuning_performed"],
                "Calibrator refit": protocol["calibrator_refitting_performed"],
                "Threshold": protocol["classification_threshold"],
                "Evaluation status": freeze["protocol_status"],
                "Post-test tuning permitted": freeze["post_test_tuning_permitted"],
                "Results SHA-256": freeze["results_sha256"],
                "Predictions SHA-256": freeze["predictions_sha256"],
            }
            st.json(protocol_rows)

        st.markdown("#### Final-test limitations")
        for limitation in report["limitations"]:
            st.markdown(f"- {limitation}")

    st.download_button(
        "Download final aggregate results (JSON)",
        data=json.dumps(report, ensure_ascii=False, indent=2),
        file_name=freeze["results_file"],
        mime="application/json",
    )


def _render_limitations(bundle: dict[str, Any], labels: dict[str, str]) -> None:
    """Expose calibration status, unavailable evidence, and provenance."""

    st.markdown(f"### {labels['calibration']}")
    calibration = bundle["calibration"]
    left, right = st.columns(2)
    with left:
        st.markdown("**Typed GraphSAGE**")
        st.write(calibration["gnn"]["risk_score_label"])
        st.caption(calibration["gnn"]["reason"])
    with right:
        st.markdown("**XGBoost**")
        st.write(calibration["xgboost"]["risk_score_label"])
        st.caption(calibration["xgboost"]["reason"])
    diagnostic_columns = st.columns(3)
    gnn_diagnostics = calibration["gnn_diagnostics"]
    diagnostic_columns[0].metric(
        "GNN calibration-check ECE",
        f"{100.0 * float(gnn_diagnostics['expected_calibration_error']):.2f}%",
    )
    diagnostic_columns[1].metric(
        "GNN Brier score",
        f"{float(gnn_diagnostics['brier_score']):.4f}",
    )
    diagnostic_columns[2].metric(
        "GNN log loss",
        f"{float(gnn_diagnostics['log_loss']):.4f}",
    )
    st.caption(
        f"Calibration diagnostics use {calibration['check_rows']} independent "
        f"calibration-check rows and {gnn_diagnostics['bin_count']} reliability bins. "
        "ECE is a dataset-level calibration diagnostic, not a per-package ± interval."
    )
    st.info(
        "Platt scaling was rejected because it did not improve both Brier score "
        "and log loss on calibration-check. Displayed scores therefore use the "
        "identity mapping."
    )

    st.markdown(f"### {labels['limitations']}")
    for limitation in bundle["scientific_boundaries"]["explanation_limitations"]:
        st.markdown(f"- {limitation}")
    with st.expander("Evidence the dataset does not support"):
        for item in bundle["scientific_boundaries"]["not_claimed"]:
            st.markdown(f"- {item}")

    st.markdown(f"### {labels['provenance']}")
    with st.expander("Show source artifacts"):
        st.json(bundle["provenance"])
    test_status = bundle["scientific_boundaries"]["test_split_status"]
    if str(test_status).startswith("evaluated_once"):
        st.success(
            "The final test was evaluated once and is now locked. Package-level "
            "views remain development calibration-check evidence; aggregate final "
            "metrics are available in Final Test Results."
        )
    else:
        st.warning(
            "The final test has not been completed. Package-level views display "
            "development calibration-check evidence only."
        )


def _analyze_staged_upload(uploaded_file: Any) -> dict[str, Any]:
    """Inspect a staged archive without installing, importing, or executing it."""

    filename = str(uploaded_file.name)
    declared_size = int(getattr(uploaded_file, "size", 0))
    report: dict[str, Any] = {
        "filename": filename,
        "size_bytes": declared_size,
        "sha256": "not-computed",
        "analysis_mode": "safe_intake_only",
        "intake_status": "rejected",
        "archive_members": [],
        "archive_member_count": 0,
        "total_uncompressed_bytes": 0,
        "policy_violations": [],
        "supported_recorded_trace": False,
    }

    if declared_size <= 0:
        report["policy_violations"].append("The uploaded file is empty")
        report["message"] = "The upload was rejected because it is empty."
        return report
    if declared_size > MAX_STAGED_UPLOAD_BYTES:
        report["policy_violations"].append(
            f"Upload exceeds the {MAX_STAGED_UPLOAD_BYTES // (1024 * 1024)} MB intake limit"
        )
        report["message"] = "The upload was rejected before archive inspection."
        return report
    if not filename.casefold().endswith(ALLOWED_UPLOAD_SUFFIXES):
        report["policy_violations"].append("Unsupported package-archive extension")
        report["message"] = "The upload was rejected before archive inspection."
        return report

    payload = uploaded_file.getvalue()
    report["size_bytes"] = len(payload)
    report["sha256"] = hashlib.sha256(payload).hexdigest()
    if len(payload) != declared_size:
        report["policy_violations"].append(
            "The declared upload size does not match the received payload"
        )
        report["message"] = "The upload failed its integrity check."
        return report

    archive_stream = io.BytesIO(payload)
    if not zipfile.is_zipfile(archive_stream):
        report["intake_status"] = "accepted_limited"
        report["message"] = (
            "The file passed size and fingerprint checks. Its format is staged only; "
            "bounded member inspection currently supports ZIP and wheel archives. "
            "No package code was executed."
        )
        return report

    archive_stream.seek(0)
    try:
        with zipfile.ZipFile(archive_stream) as archive:
            members = archive.infolist()
            report["archive_member_count"] = len(members)
            if len(members) > MAX_ARCHIVE_MEMBERS:
                report["policy_violations"].append(
                    f"Archive contains more than {MAX_ARCHIVE_MEMBERS} members"
                )

            safe_member_names: list[str] = []
            seen_member_names: set[str] = set()
            total_uncompressed = 0
            for item in members[: MAX_ARCHIVE_MEMBERS + 1]:
                if item.is_dir():
                    continue
                normalized_name = item.filename.replace("\\", "/")
                member_path = PurePosixPath(normalized_name)
                unix_mode = (item.external_attr >> 16) & 0o170000
                ratio = item.file_size / max(item.compress_size, 1)
                total_uncompressed += item.file_size

                if (
                    not normalized_name
                    or "\x00" in normalized_name
                    or member_path.is_absolute()
                    or ".." in member_path.parts
                    or (member_path.parts and ":" in member_path.parts[0])
                ):
                    report["policy_violations"].append(
                        f"Unsafe archive path: {item.filename!r}"
                    )
                    continue
                if normalized_name in seen_member_names:
                    report["policy_violations"].append(
                        f"Duplicate archive member path: {item.filename!r}"
                    )
                    continue
                seen_member_names.add(normalized_name)
                if unix_mode == 0o120000:
                    report["policy_violations"].append(
                        f"Symbolic-link member is not permitted: {item.filename!r}"
                    )
                    continue
                if item.flag_bits & 0x1:
                    report["policy_violations"].append(
                        f"Encrypted archive member is not supported: {item.filename!r}"
                    )
                    continue
                if item.file_size > MAX_ARCHIVE_MEMBER_BYTES:
                    report["policy_violations"].append(
                        f"Archive member exceeds the per-member limit: {item.filename!r}"
                    )
                    continue
                if ratio > MAX_ARCHIVE_COMPRESSION_RATIO:
                    report["policy_violations"].append(
                        f"Suspicious compression ratio for: {item.filename!r}"
                    )
                    continue
                safe_member_names.append(item.filename)

            report["total_uncompressed_bytes"] = total_uncompressed
            report["archive_members"] = safe_member_names[:100]
            if total_uncompressed > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                report["policy_violations"].append(
                    "Archive exceeds the total uncompressed-size limit"
                )
    except (OSError, RuntimeError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        report["policy_violations"].append(
            f"Archive metadata could not be read safely: {type(exc).__name__}"
        )

    if report["policy_violations"]:
        report["message"] = (
            "The archive was rejected by the safe-intake policy. No member was "
            "extracted and no package code was executed."
        )
        return report

    report["intake_status"] = "accepted"
    report["message"] = (
        "The archive passed bounded metadata inspection. No member was extracted, "
        "and the package was not installed, imported, or executed."
    )
    return report


def _render_upload_analysis_result(report: dict[str, Any]) -> None:
    """Render a completed safe-intake or recorded-trace analysis."""

    st.markdown("### Analysis result")
    summary = st.columns(4)
    summary[0].metric("Analysis mode", report["analysis_mode"].replace("_", " ").title())
    summary[1].metric("Archive members", report.get("archive_member_count", 0))
    summary[2].metric("Execution", "Not used")
    digest = str(report.get("sha256", "not-computed"))
    summary[3].metric("SHA-256", digest[:12] + ("…" if len(digest) > 12 else ""))
    if report.get("intake_status") == "rejected":
        st.error(report["message"])
        for violation in report.get("policy_violations", []):
            st.markdown(f"- {violation}")
        return
    st.success(report["message"])

    st.warning(
        "A GNN prediction was not produced. Runtime execution and cross-environment "
        "inference remain blocked until an isolated collector and a validated "
        "QUT-compatible evidence adapter are implemented."
    )


def _build_upload_live_intake_html(
    filename: str,
    *,
    phase: str,
    active_step: int | None = None,
    trace_found: bool | None = None,
) -> str:
    """Build the safe, non-executing upload analysis visualization."""

    steps = [
        ("VALIDATE", "Input validation", "Name, size, and archive type"),
        ("HASH", "Immutable fingerprint", "SHA-256 package identity"),
        ("INSPECT", "Archive inspection", "Members read without execution"),
        ("TRACE", "Trace discovery", "Supported recorded evidence"),
        ("ASSESS", "Readiness assessment", "Productization boundary"),
    ]
    cards: list[str] = []
    log_rows: list[str] = []
    for index, (short_name, title, detail) in enumerate(steps):
        if phase == "complete":
            state = "warning" if index == 3 and trace_found is False else "complete"
        elif phase == "running" and active_step is not None:
            if index < active_step:
                state = "complete"
            elif index == active_step:
                state = "active"
            else:
                state = "pending"
        else:
            state = "pending"

        badge = {
            "active": "ANALYZING",
            "complete": "COMPLETE",
            "warning": "NOT FOUND",
            "pending": "WAITING",
        }[state]
        cards.append(
            f'<div class="upload-stage {state}">'
            f'<div class="upload-stage-top"><span>0{index + 1} · {short_name}</span>'
            f'<strong>{badge}</strong></div>'
            f'<div class="upload-stage-title">{html.escape(title)}</div>'
            f'<div class="upload-stage-detail">{html.escape(detail)}</div>'
            '</div>'
        )
        if state in {"active", "complete", "warning"}:
            log_message = detail
            if state == "warning":
                log_message = "No supported recorded trace was detected"
            log_rows.append(
                f'<div class="upload-log-row {state}"><span>[0{index + 1}]</span> '
                f'{html.escape(title)} · {html.escape(log_message)}</div>'
            )

    if phase == "idle":
        status = "WAITING FOR PACKAGE"
        status_class = "pending"
    elif phase == "ready":
        status = "READY · PRESS START ANALYSIS"
        status_class = "ready"
    elif phase == "running":
        status = f"ANALYZING · STEP {(active_step or 0) + 1}/5"
        status_class = "active"
    else:
        status = "SAFE INTAKE COMPLETE · PACKAGE NOT EXECUTED"
        status_class = "complete"

    terminal = "".join(log_rows) or (
        '<div class="upload-log-empty">No analysis events yet. Selection alone '
        'never starts processing.</div>'
    )
    return f"""
    <style>
      .upload-live{{border:1px solid #243047;border-radius:16px;overflow:hidden;
        background:linear-gradient(rgba(30,41,59,.18) 1px,transparent 1px),
        linear-gradient(90deg,rgba(30,41,59,.18) 1px,transparent 1px),#08101f;
        background-size:28px 28px;margin:.35rem 0 1rem}}
      .upload-live-head{{display:flex;justify-content:space-between;gap:16px;align-items:center;
        padding:14px 16px;border-bottom:1px solid #243047;background:rgba(8,16,31,.94)}}
      .upload-live-title{{color:#f8fafc;font-weight:800;font-size:1.02rem}}
      .upload-live-file{{color:#94a3b8;font:12px ui-monospace,Consolas,monospace;
        overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:45%}}
      .upload-live-status{{margin:14px 16px 2px;padding:10px 13px;border:1px solid #334155;
        border-radius:10px;color:#94a3b8;font:800 12px ui-monospace,Consolas,monospace}}
      .upload-live-status.ready,.upload-live-status.active{{border-color:#22d3ee;color:#67e8f9}}
      .upload-live-status.active{{box-shadow:0 0 20px rgba(34,211,238,.2)}}
      .upload-live-status.complete{{border-color:#34d399;color:#6ee7b7}}
      .upload-stage-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;
        padding:14px 16px}}
      .upload-stage{{min-height:120px;padding:12px;border:1px solid #28364c;border-radius:12px;
        background:#0d1728;transition:.25s ease}}
      .upload-stage-top{{display:flex;justify-content:space-between;gap:7px;color:#7f8da3;
        font:10px ui-monospace,Consolas,monospace}}
      .upload-stage-top strong{{font-size:9px;color:#7f8da3}}
      .upload-stage-title{{margin-top:15px;color:#dbe7f5;font-weight:800;font-size:13px}}
      .upload-stage-detail{{margin-top:7px;color:#91a0b5;font-size:11px;line-height:1.4}}
      .upload-stage.active{{border-color:#22d3ee;box-shadow:0 0 10px #22d3ee,0 0 25px rgba(34,211,238,.25);
        transform:translateY(-2px)}}
      .upload-stage.active .upload-stage-top,.upload-stage.active .upload-stage-top strong{{color:#67e8f9}}
      .upload-stage.complete{{border-color:#34d399;background:#08251c}}
      .upload-stage.complete .upload-stage-top,.upload-stage.complete .upload-stage-top strong{{color:#6ee7b7}}
      .upload-stage.warning{{border-color:#f59e0b;background:#2a1c08}}
      .upload-stage.warning .upload-stage-top,.upload-stage.warning .upload-stage-top strong{{color:#fbbf24}}
      .upload-terminal{{margin:0 16px 16px;padding:11px 13px;min-height:88px;border:1px solid #243047;
        border-radius:11px;background:#040913;font:11px/1.6 ui-monospace,Consolas,monospace}}
      .upload-terminal-title{{color:#67e8f9;font-weight:800;margin-bottom:4px}}
      .upload-log-row{{color:#9fb0c5}} .upload-log-row span{{color:#67e8f9}}
      .upload-log-row.complete{{color:#a7f3d0}} .upload-log-row.warning{{color:#fcd34d}}
      .upload-log-empty{{color:#64748b}}
      @media(max-width:900px){{.upload-stage-grid{{grid-template-columns:1fr 1fr}}
        .upload-live-head{{align-items:flex-start;flex-direction:column}}
        .upload-live-file{{max-width:100%}}}}
      @media(max-width:520px){{.upload-stage-grid{{grid-template-columns:1fr}}}}
    </style>
    <div class="upload-live">
      <div class="upload-live-head"><div class="upload-live-title">LIVE INTAKE ANALYSIS</div>
      <div class="upload-live-file">{html.escape(filename)}</div></div>
      <div class="upload-live-status {status_class}">{status}</div>
      <div class="upload-stage-grid">{''.join(cards)}</div>
      <div class="upload-terminal"><div class="upload-terminal-title">SAFE INTAKE LOG · NO PACKAGE EXECUTION</div>
      {terminal}</div>
    </div>
    """


def _render_upload_workspace(
    uploaded_file: Any | None,
    *,
    start_analysis_requested: bool,
) -> None:
    """Render explicit upload, user-triggered analysis, and safe results."""

    filename = "No package selected"
    if uploaded_file is not None:
        filename = html.escape(str(uploaded_file.name))
    st.markdown(
        f"""
        <div class="console-header">
          <div class="console-brand">
            <div class="shield-mark">⌬</div>
            <div>
              <div class="brand-title">SupplyTrace-GNN · Package Intake</div>
              <div class="brand-subtitle">Future isolated runtime-analysis workflow</div>
            </div>
          </div>
          <div class="context-badges">
            <span class="context-badge">Input: <strong>{filename}</strong></span>
            <span class="context-badge">Collector: <strong>NOT CONNECTED</strong></span>
            <span class="context-badge">Execution: <strong>DISABLED</strong></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("## Upload-to-analysis pipeline")
    st.info(
        "Experimental product extension · excluded from the QUT-DV25 research "
        "evaluation, model comparison, and final-test results."
    )
    st.write(
        "Selecting a file only stages it. Analysis starts only after you press "
        "**Start analysis**. Uploaded archives are never installed, imported, or "
        "executed by this safe intake workflow."
    )
    selection_key = None
    if uploaded_file is None:
        st.session_state.pop("staged_upload_key", None)
        st.session_state.pop("upload_analysis_result", None)
        st.info("Choose a Python package archive from the sidebar to stage it here.")
    else:
        selection_key = (
            f"{getattr(uploaded_file, 'file_id', '')}:"
            f"{uploaded_file.name}:{uploaded_file.size}"
        )
        if st.session_state.get("staged_upload_key") != selection_key:
            st.session_state["staged_upload_key"] = selection_key
            st.session_state.pop("upload_analysis_result", None)
        size_mb = float(uploaded_file.size) / (1024 * 1024)
        details = st.columns(3)
        details[0].metric("Filename", uploaded_file.name)
        details[1].metric("Size", f"{size_mb:.2f} MB")
        details[2].metric("Intake status", "Ready to analyze")

    existing_result = st.session_state.get("upload_analysis_result")
    st.markdown("### Live Intake Analysis")
    live_analysis = st.empty()
    if uploaded_file is None:
        live_analysis.markdown(
            _build_upload_live_intake_html(
                "No package selected",
                phase="idle",
            ),
            unsafe_allow_html=True,
        )
    elif existing_result:
        live_analysis.markdown(
            _build_upload_live_intake_html(
                str(uploaded_file.name),
                phase="complete",
                trace_found=bool(existing_result.get("supported_recorded_trace")),
            ),
            unsafe_allow_html=True,
        )
    else:
        live_analysis.markdown(
            _build_upload_live_intake_html(
                str(uploaded_file.name),
                phase="ready",
            ),
            unsafe_allow_html=True,
        )

    if start_analysis_requested and uploaded_file is not None:
        with st.status("Analyzing staged input…", expanded=True) as status:
            progress = st.progress(0)
            analysis_steps = [
                (15, "Validating filename, size, and archive format"),
                (35, "Computing the immutable SHA-256 fingerprint"),
                (60, "Inspecting archive members without extraction or execution"),
                (82, "Detecting supported recorded-trace evidence"),
                (100, "Preparing the evidence summary"),
            ]
            for step_index, (percent, message) in enumerate(analysis_steps):
                live_analysis.markdown(
                    _build_upload_live_intake_html(
                        str(uploaded_file.name),
                        phase="running",
                        active_step=step_index,
                    ),
                    unsafe_allow_html=True,
                )
                st.write(message)
                progress.progress(percent)
                time.sleep(0.28)
            result = _analyze_staged_upload(uploaded_file)
            st.session_state["upload_analysis_result"] = result
            live_analysis.markdown(
                _build_upload_live_intake_html(
                    str(uploaded_file.name),
                    phase="complete",
                    trace_found=bool(result.get("supported_recorded_trace")),
                ),
                unsafe_allow_html=True,
            )
            status.update(label="Analysis completed", state="complete", expanded=False)
            existing_result = result

    if existing_result:
        _render_upload_analysis_result(existing_result)
    else:
        st.caption(
            "No analysis has started. Selecting a file never triggers analysis "
            "automatically."
        )

    st.markdown("### Productization roadmap")
    roadmap = st.columns(3)
    with roadmap[0]:
        st.markdown(
            '<div class="section-card"><div class="section-kicker">AVAILABLE NOW</div>'
            '<strong>Safe package intake</strong><br><span class="summary-note">'
            'Validation, hashing, and bounded non-executing archive metadata inspection.'
            '</span></div>',
            unsafe_allow_html=True,
        )
    with roadmap[1]:
        st.markdown(
            '<div class="section-card"><div class="section-kicker">FUTURE MILESTONE</div>'
            '<strong>Isolated runtime collector</strong><br><span class="summary-note">'
            'Disposable sandbox, restricted network policy, event capture, and cleanup.'
            '</span></div>',
            unsafe_allow_html=True,
        )
    with roadmap[2]:
        st.markdown(
            '<div class="section-card"><div class="section-kicker">FUTURE MILESTONE</div>'
            '<strong>Validated inference adapter</strong><br><span class="summary-note">'
            'QUT-compatible schema mapping, frozen-model inference, explanation, and library storage.'
            '</span></div>',
            unsafe_allow_html=True,
        )


def _render_recorded_staging_screen(
    package_id: str,
    labels: dict[str, str],
) -> None:
    """Keep the Evidence Graph tab ready while waiting for explicit analysis."""

    package_name = html.escape(package_id)
    st.markdown(
        f"""
        <div class="console-header">
          <div class="console-brand">
            <div class="shield-mark">⌬</div>
            <div>
              <div class="brand-title">SupplyTrace-GNN</div>
              <div class="brand-subtitle">Explainable malicious-package detection using typed runtime behavior evidence graphs</div>
            </div>
          </div>
          <div class="context-badges">
            <span class="context-badge">Dataset: <strong>QUT-DV25</strong></span>
            <span class="context-badge">Case: <strong>{package_name}</strong></span>
            <span class="context-badge">State: <strong>READY · NOT STARTED</strong></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tabs = st.tabs(
        [
            labels["overview"],
            labels["graph_tab"],
            labels["explanation"],
            labels["comparison"],
            labels["final_results"],
            labels["limits"],
        ],
        default=labels["graph_tab"],
        key="package_workspace_tabs",
    )
    ready_html = f"""
    <html><head><style>
      body{{margin:0;background:#08101f;color:#e2e8f0;font-family:Inter,Segoe UI,sans-serif;overflow:hidden}}
      .frame{{height:610px;border:1px solid #243047;border-radius:16px;background:
        linear-gradient(rgba(30,41,59,.22) 1px,transparent 1px),
        linear-gradient(90deg,rgba(30,41,59,.22) 1px,transparent 1px),#08101f;
        background-size:30px 30px;position:relative;overflow:hidden}}
      .topbar{{height:48px;display:flex;align-items:center;justify-content:space-between;padding:0 18px;
        border-bottom:1px solid #243047;background:rgba(8,16,31,.94);font:12px ui-monospace,monospace}}
      .ready{{color:#67e8f9}} .scope{{color:#94a3b8}}
      .canvas{{height:562px;display:flex;align-items:center;justify-content:center;position:relative}}
      .ghost{{position:absolute;width:220px;height:82px;border:1px dashed #334155;border-radius:13px;background:#0d1728aa}}
      .g1{{left:8%;top:42%}} .g2{{left:39%;top:18%}} .g3{{right:8%;top:42%}} .g4{{left:39%;bottom:13%}}
      .line{{position:absolute;height:1px;background:#243047;transform-origin:left center}}
      .l1{{width:250px;left:26%;top:47%;transform:rotate(-25deg)}}
      .l2{{width:250px;left:56%;top:30%;transform:rotate(25deg)}}
      .message{{position:relative;z-index:3;width:430px;text-align:center;padding:25px 30px;border:1px solid #22d3ee;
        border-radius:16px;background:#0b1628;box-shadow:0 0 28px rgba(34,211,238,.12)}}
      .title{{font:800 22px ui-monospace,monospace;color:#f8fafc;margin-bottom:10px}}
      .copy{{font-size:14px;line-height:1.55;color:#b7c3d4}}
      .pulse{{width:12px;height:12px;border-radius:50%;background:#22d3ee;display:inline-block;margin-right:8px;
        box-shadow:0 0 0 rgba(34,211,238,.5);animation:pulse 1.6s infinite}}
      @keyframes pulse{{0%{{box-shadow:0 0 0 0 rgba(34,211,238,.45)}}70%{{box-shadow:0 0 0 14px rgba(34,211,238,0)}}100%{{box-shadow:0 0 0 0 rgba(34,211,238,0)}}}}
    </style></head><body><div class="frame">
      <div class="topbar"><span class="ready">GRAPH CANVAS · READY</span><span class="scope">Selected case: {package_name}</span></div>
      <div class="canvas"><div class="ghost g1"></div><div class="ghost g2"></div><div class="ghost g3"></div><div class="ghost g4"></div>
      <div class="line l1"></div><div class="line l2"></div>
      <div class="message"><div class="title"><span class="pulse"></span>READY TO ANALYZE</div>
      <div class="copy">Press <strong>Start Analysis</strong> in the sidebar. Nodes, typed links, and the explanation log will appear here sequentially.</div></div>
      </div></div></body></html>
    """
    ready_uri = "data:text/html;charset=utf-8;base64," + base64.b64encode(
        ready_html.encode("utf-8")
    ).decode("ascii")
    with tabs[1]:
        st.markdown("### Evidence Graph · Ready")
        st.iframe(
            ready_uri,
            width="stretch",
            height=635,
            alt="Evidence graph ready for explicit analysis",
        )
        st.caption(
            "Selection does not start analysis. Press Start Analysis to reveal "
            "the recorded evidence in this graph workspace."
        )
    waiting_message = (
        "Select a package and press Start Analysis. This section will remain "
        "locked until that explicit action starts the graph analysis."
    )
    for tab_index in (0, 2, 3, 4, 5):
        with tabs[tab_index]:
            st.info(waiting_message)


def main() -> None:
    """Render the final evidence-first dashboard on the stable case bundle."""

    if st is None:
        raise RuntimeError(
            "Streamlit is not installed. Install requirements.txt before running "
            "the dashboard."
        )

    st.set_page_config(
        page_title="SupplyTrace-GNN Investigation Console",
        page_icon="⌬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        labels = UI_TEXT
        st.markdown("### Analysis source")
        source_mode = st.radio(
            "Choose input type",
            options=["Recorded QUT-DV25 case", "Upload package"],
            label_visibility="collapsed",
        )
        mode_label = st.radio(
            labels["mode"],
            options=["Analyst", "Research"],
            horizontal=True,
            help="Ground truth is available only in Research mode.",
        )
        mode = mode_label.lower()
        uploaded_package = None
        upload_start_analysis = False
        recorded_start_analysis = False
        selected_recorded_package = None
        package_id = None
        if source_mode == "Upload package":
            st.markdown("### Package upload")
            uploaded_package = st.file_uploader(
                "Python package archive",
                type=["whl", "zip", "gz", "bz2"],
                help=(
                    "Accepted for staging only (maximum 25 MB). The file will "
                    "not be installed, imported, extracted, or executed."
                ),
            )
            st.caption(
                "Runtime execution remains disabled until the isolated collector "
                "milestone is complete. Safe-intake limit: 25 MB."
            )
            if uploaded_package is None:
                st.session_state.pop("staged_upload_key", None)
                st.session_state.pop("upload_analysis_result", None)
            else:
                upload_selection_key = (
                    f"{getattr(uploaded_package, 'file_id', '')}:"
                    f"{uploaded_package.name}:{uploaded_package.size}"
                )
                if st.session_state.get("staged_upload_key") != upload_selection_key:
                    st.session_state["staged_upload_key"] = upload_selection_key
                    st.session_state.pop("upload_analysis_result", None)
            upload_button_label = (
                "Run Analysis Again"
                if st.session_state.get("upload_analysis_result")
                else "Start Analysis"
            )
            upload_start_analysis = st.button(
                upload_button_label,
                type="primary",
                icon=":material/play_arrow:",
                disabled=uploaded_package is None,
                help="Choose a package first; selection alone never starts analysis.",
                width="stretch",
                key="start_upload_analysis",
            )
        else:
            catalog = cached_dashboard_case_catalog(mode)
            st.markdown(f"### {labels['catalog']}")
            pending_search = st.session_state.pop(
                "pending_recorded_package_search",
                None,
            )
            if pending_search is not None:
                st.session_state["recorded_package_search"] = pending_search
            pending_filter = st.session_state.pop(
                "pending_recorded_prediction_filter",
                None,
            )
            if pending_filter is not None:
                st.session_state["recorded_prediction_filter"] = pending_filter
            search = st.text_input(
                labels["search"],
                placeholder="package name…",
                key="recorded_package_search",
            )
            filter_labels = [labels["all"], labels["malicious"], labels["benign"]]
            prediction_filter = st.radio(
                labels["filter"],
                filter_labels,
                horizontal=True,
                key="recorded_prediction_filter",
            )
            filtered_catalog = catalog
            if search.strip():
                query = search.casefold().strip()
                filtered_catalog = [
                    row
                    for row in filtered_catalog
                    if query in row["package_id"].casefold()
                ]
            if prediction_filter == labels["malicious"]:
                filtered_catalog = [
                    row for row in filtered_catalog if row["predicted_label"] == 1
                ]
            elif prediction_filter == labels["benign"]:
                filtered_catalog = [
                    row for row in filtered_catalog if row["predicted_label"] == 0
                ]

            if not filtered_catalog:
                st.warning("No package matches the current search and filter.")
                filtered_catalog = catalog
            options = [row["package_id"] for row in filtered_catalog]
            active = st.session_state.get("active_package")
            selected_index = options.index(active) if active in options else 0
            selected_recorded_package = st.selectbox(
                labels["select"],
                options,
                index=selected_index,
            )
            st.session_state["active_package"] = selected_recorded_package
            recorded_workspace_started = bool(
                st.session_state.get("recorded_analysis_started")
                or st.session_state.get("analyzed_recorded_package")
            )
            if recorded_workspace_started:
                st.session_state["recorded_analysis_started"] = True
            if (
                st.session_state.get("staged_recorded_package")
                != selected_recorded_package
            ):
                st.session_state["staged_recorded_package"] = selected_recorded_package
                if recorded_workspace_started:
                    st.session_state["analyzed_recorded_package"] = (
                        selected_recorded_package
                    )
                    st.session_state.setdefault(
                        f"recorded_analysis_token::{selected_recorded_package}",
                        1,
                    )
                else:
                    st.session_state.pop("analyzed_recorded_package", None)
            recorded_start_analysis = st.button(
                "Start Analysis",
                type="primary",
                icon=":material/play_arrow:",
                help=(
                    "The first press opens the investigation workspace. After "
                    "that, package navigation stays open and this button replays "
                    "the currently selected graph analysis."
                ),
                width="stretch",
                key="start_recorded_analysis",
            )
            if recorded_start_analysis:
                st.session_state["recorded_analysis_started"] = True
                st.session_state["analyzed_recorded_package"] = (
                    selected_recorded_package
                )
                analysis_token_key = (
                    f"recorded_analysis_token::{selected_recorded_package}"
                )
                st.session_state[analysis_token_key] = (
                    int(st.session_state.get(analysis_token_key, 0)) + 1
                )
            elif recorded_workspace_started:
                st.session_state["analyzed_recorded_package"] = (
                    selected_recorded_package
                )
            package_id = st.session_state.get("analyzed_recorded_package")

            st.markdown(f"#### {labels['quick']}")
            quick_left, quick_right = st.columns(2)
            highest = max(catalog, key=lambda row: row["malicious_probability"])
            lowest = min(catalog, key=lambda row: row["malicious_probability"])
            if quick_left.button(labels["high_risk"], width="stretch"):
                st.session_state["active_package"] = highest["package_id"]
                st.session_state["pending_recorded_package_search"] = ""
                st.session_state["pending_recorded_prediction_filter"] = labels[
                    "all"
                ]
                st.rerun()
            if quick_right.button(labels["low_risk"], width="stretch"):
                st.session_state["active_package"] = lowest["package_id"]
                st.session_state["pending_recorded_package_search"] = ""
                st.session_state["pending_recorded_prediction_filter"] = labels[
                    "all"
                ]
                st.rerun()

            st.divider()
            st.caption(
                f"{len(catalog)} explained calibration-check cases · "
                "individual final-test cases remain unavailable"
            )

    _inject_dashboard_css()
    if source_mode == "Upload package":
        _render_upload_workspace(
            uploaded_package,
            start_analysis_requested=upload_start_analysis,
        )
        return

    if selected_recorded_package is None:
        raise RuntimeError("No recorded dashboard package is available")
    if package_id is None:
        _render_recorded_staging_screen(selected_recorded_package, labels)
        return
    bundle = cached_dashboard_case_bundle(
        package_id,
        mode,
        DASHBOARD_BUNDLE_VERSION,
    )
    final_summary = cached_final_test_summary()
    _render_header(bundle, labels)

    export_left, export_right = st.columns([5, 1])
    with export_left:
        st.markdown(
            '<div class="scope-note">Loaded from frozen development artifacts. '
            'The package view never reads a final-test graph; the Final Test Results '
            'tab reads only the immutable aggregate report.</div>',
            unsafe_allow_html=True,
        )
    with export_right:
        st.download_button(
            labels["download"],
            data=json.dumps(bundle, ensure_ascii=False, indent=2),
            file_name=f"{package_id}_dashboard_case.json",
            mime="application/json",
            width="stretch",
        )

    animation_token = int(
        st.session_state.get(f"recorded_analysis_token::{package_id}", 1)
    )
    st.markdown(_summary_cards_html(bundle, labels), unsafe_allow_html=True)
    tabs = st.tabs(
        [
            labels["overview"],
            labels["graph_tab"],
            labels["explanation"],
            labels["comparison"],
            labels["final_results"],
            labels["limits"],
        ],
        default=labels["graph_tab"],
        key="package_workspace_tabs",
    )
    with tabs[0]:
        _render_overview(bundle, labels, mode)
    with tabs[1]:
        _render_graph(bundle, labels, animation_token)
    with tabs[2]:
        _render_explanation(bundle, labels, mode)
    with tabs[3]:
        _render_model_comparison(bundle, labels, mode)
    with tabs[4]:
        _render_final_test_results(final_summary, mode)
    with tabs[5]:
        _render_limitations(bundle, labels)


if st is not None:
    cached_dashboard_case_catalog = st.cache_data(show_spinner=False)(
        cached_dashboard_case_catalog
    )
    cached_dashboard_case_bundle = st.cache_data(show_spinner=False)(
        cached_dashboard_case_bundle
    )
    cached_final_test_summary = st.cache_data(show_spinner=False)(
        cached_final_test_summary
    )


if __name__ == "__main__":
    main()
