"""Dataset loading and preparation for SupplyTrace-GNN.

This file owns all data-related work. The implemented first milestone audits
QUT-DV25, merges its six sources, and creates deterministic leakage-safe data
splits. Graph construction follows only after the supported behavioral
relations have been defined explicitly.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import re
from collections import Counter
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from packaging.utils import (
    InvalidSdistFilename,
    InvalidWheelFilename,
    canonicalize_name,
    parse_sdist_filename,
    parse_wheel_filename,
)
from packaging.requirements import InvalidRequirement, Requirement
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved paths used by the data pipeline."""

    data_directory: Path
    artifact_directory: Path
    audit_file: Path
    prepared_table_file: Path
    split_manifest_file: Path
    preparation_report_file: Path


def load_config(config_path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load the project configuration.

    The file uses JSON syntax, which is also valid YAML. This keeps the
    familiar ``config.yaml`` name without requiring a YAML dependency.
    """

    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    required_sections = {"project", "data", "output", "experiment", "graph"}
    missing = required_sections.difference(config)
    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")
    return config


def _confined_project_path(value: Any, *, purpose: str) -> Path:
    """Resolve one configured relative path and keep it inside the project root."""

    relative = Path(str(value))
    if relative.is_absolute():
        raise ValueError(f"{purpose} must be relative to the project root")
    root = PROJECT_ROOT.resolve()
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{purpose} escapes the project root: {value!r}") from exc
    return resolved


def _confined_child_path(base: Path, value: Any, *, purpose: str) -> Path:
    """Resolve one configured child path and keep it inside its declared base."""

    relative = Path(str(value))
    if relative.is_absolute():
        raise ValueError(f"{purpose} must be a relative path")
    resolved_base = base.resolve()
    resolved = (resolved_base / relative).resolve()
    try:
        resolved.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(f"{purpose} escapes {resolved_base}: {value!r}") from exc
    return resolved


def resolve_paths(config: dict[str, Any]) -> ProjectPaths:
    """Resolve configured paths relative to the project root."""

    data_directory = _confined_project_path(
        config["data"]["directory"], purpose="Data directory"
    )
    artifact_directory = _confined_project_path(
        config["output"]["directory"], purpose="Artifact directory"
    )
    artifact_directory.mkdir(parents=True, exist_ok=True)
    for key, value in config["output"].items():
        if key == "directory":
            continue
        _confined_child_path(
            artifact_directory,
            value,
            purpose=f"Configured output {key!r}",
        )
    return ProjectPaths(
        data_directory=data_directory,
        artifact_directory=artifact_directory,
        audit_file=_confined_child_path(
            artifact_directory,
            config["output"]["audit_file"],
            purpose="Audit output",
        ),
        prepared_table_file=_confined_child_path(
            artifact_directory,
            config["output"]["prepared_table_file"],
            purpose="Prepared-table output",
        ),
        split_manifest_file=_confined_child_path(
            artifact_directory,
            config["output"]["split_manifest_file"],
            purpose="Split-manifest output",
        ),
        preparation_report_file=_confined_child_path(
            artifact_directory,
            config["output"]["preparation_report_file"],
            purpose="Preparation-report output",
        ),
    )


def configured_csv_paths(config: dict[str, Any], paths: ProjectPaths) -> list[Path]:
    """Return the six configured QUT-DV25 CSV paths and validate existence."""

    csv_paths = [
        _confined_child_path(
            paths.data_directory,
            name,
            purpose="Configured dataset file",
        )
        for name in config["data"]["csv_files"]
    ]
    missing = [str(path) for path in csv_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing configured CSV files:\n" + "\n".join(missing))
    return csv_paths


def _source_name(path: Path) -> str:
    """Convert a QUT-DV25 file name into a short stable source name."""

    name = path.stem
    name = name.removeprefix("QUT-DV25_").removesuffix("_Traces")
    return name.lower()


def _load_source_frame(
    csv_path: Path,
    package_column: str,
    package_aliases: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load one source while preserving and normalizing package identifiers.

    The raw identifier series is returned separately so the audit can report
    source-level formatting problems without changing the original CSV file.
    """

    frame = pd.read_csv(csv_path, low_memory=False, dtype={package_column: "string"})
    raw_identifiers = frame[package_column].copy()
    if package_aliases:
        frame[package_column] = frame[package_column].replace(package_aliases)
    return frame, raw_identifiers


def _count_semicolon_items(series: pd.Series) -> pd.Series:
    """Count dependency items stored as semicolon-delimited text."""

    return series.fillna("").map(
        lambda value: len([item for item in str(value).split(";") if item.strip()])
    )


def _count_comma_items(series: pd.Series) -> pd.Series:
    """Count syscall or process items stored as comma-delimited text."""

    return series.fillna("").map(
        lambda value: len([item for item in str(value).split(",") if item.strip()])
    )


def _audit_specialized_integrity(source: str, frame: pd.DataFrame) -> dict[str, Any]:
    """Run checks whose meaning depends on the trace source schema."""

    checks: dict[str, Any] = {}

    if source == "install":
        pairs = [
            ("Total_Dependency_Count", "Total_Dependencies"),
            ("Direct_Dependency_Count", "Direct_Dependencies"),
            ("Indirect_Dependency_Count", "Indirect_Dependencies"),
        ]
        checks["dependency_list_count_mismatches"] = {
            list_column: int(
                (_count_semicolon_items(frame[list_column]) != frame[count_column]).sum()
            )
            for count_column, list_column in pairs
        }

    elif source == "syscall":
        categories = [
            "File",
            "Memory",
            "Network",
            "Process_Management",
            "IO",
            "Time",
            "IPC",
            "Filesystem",
            "Security",
            "Miscellaneous",
        ]
        checks["syscall_list_count_mismatches"] = {
            category: int(
                (
                    _count_comma_items(frame[f"Unique_{category}_Operations_List"])
                    != frame[f"Unique_{category}_Operations"]
                ).sum()
            )
            for category in categories
        }

    elif source == "tcp":
        def transition_total(value: Any) -> int | None:
            try:
                parsed = ast.literal_eval(str(value))
                return int(sum(parsed.values())) if isinstance(parsed, dict) else None
            except (SyntaxError, ValueError, TypeError, AttributeError):
                return None

        totals = frame["State_Transition"].map(transition_total)
        checks["unparseable_state_transition_rows"] = int(totals.isna().sum())
        checks["state_transition_total_mismatches"] = int(
            (totals.fillna(-1) != frame["Total_Entries"]).sum()
        )

    elif source == "opensnoop":
        directory_columns = [
            "Root_DIR_Installation",
            "Temporary_DIR_Installation",
            "Home_DIR_Installation",
            "User_Access",
            "Sys_Access",
            "Etc_DIR_Installation",
            "Other_DIR_Installation",
        ]
        checks["directory_category_sum_mismatches"] = int(
            (frame[directory_columns].sum(axis=1) != frame["Total_Paths"]).sum()
        )
        checks["rows_where_total_paths_equals_total_error"] = int(
            (frame["Total_Paths"] == frame["Total_Error"]).sum()
        )

    elif source == "pattern":
        pattern_columns = [column for column in frame if column.startswith("Pattern_")]
        available = frame[pattern_columns].notna().sum(axis=1)
        checks["available_pattern_count_distribution"] = {
            str(count): int(rows)
            for count, rows in available.value_counts().sort_index().items()
        }
        checks["pattern_count_distribution_by_label"] = {
            str(label): {
                str(count): int(rows)
                for count, rows in available[frame["Level"] == label]
                .value_counts()
                .sort_index()
                .items()
            }
            for label in sorted(frame["Level"].dropna().unique())
        }

    return checks


def audit_dataset(config_path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Inspect every configured CSV and return a serializable audit report."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    package_column = config["data"]["package_column"]
    label_column = config["data"]["label_column"]
    package_aliases = config["data"].get("package_aliases", {})

    report: dict[str, Any] = {
        "project": config["project"]["name"],
        "data_directory": str(paths.data_directory),
        "package_column": package_column,
        "label_column": label_column,
        "label_meanings": config["data"].get("label_meanings", {}),
        "package_identifier_aliases": package_aliases,
        "sources": {},
        "cross_source": {},
    }
    package_sets: dict[str, set[str]] = {}
    raw_package_sets: dict[str, set[str]] = {}
    label_maps: dict[str, pd.Series] = {}

    for csv_path in configured_csv_paths(config, paths):
        source = _source_name(csv_path)
        frame, raw_identifiers = _load_source_frame(
            csv_path, package_column, package_aliases
        )
        required = {package_column, label_column}
        missing_columns = sorted(required.difference(frame.columns))
        if missing_columns:
            raise ValueError(f"{csv_path.name} is missing columns: {missing_columns}")

        raw_package_sets[source] = set(raw_identifiers.dropna().astype(str))
        package_sets[source] = set(frame[package_column].dropna().astype(str))
        label_maps[source] = (
            frame[[package_column, label_column]]
            .dropna(subset=[package_column])
            .drop_duplicates(subset=[package_column])
            .set_index(package_column)[label_column]
        )

        numeric_columns = [
            column
            for column in frame.select_dtypes(include="number").columns
            if column != label_column
        ]
        report["sources"][source] = {
            "file": csv_path.name,
            "file_size_bytes": int(csv_path.stat().st_size),
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "unique_packages": int(frame[package_column].nunique(dropna=True)),
            "duplicate_package_rows": int(frame.duplicated(package_column, keep=False).sum()),
            "duplicate_exact_rows": int(frame.duplicated(keep=False).sum()),
            "missing_cells": int(frame.isna().sum().sum()),
            "missing_by_column": {
                column: int(count)
                for column, count in frame.isna().sum().items()
                if count
            },
            "negative_numeric_cells": int(
                (frame[numeric_columns] < 0).sum().sum()
            )
            if numeric_columns
            else 0,
            "label_counts": {
                str(key): int(value)
                for key, value in frame[label_column].value_counts(dropna=False).to_dict().items()
            },
            "column_names": frame.columns.tolist(),
            "column_types": {
                column: str(dtype) for column, dtype in frame.dtypes.items()
            },
            "integrity_checks": _audit_specialized_integrity(source, frame),
        }

    raw_all_packages = set().union(*raw_package_sets.values())
    raw_shared_packages = (
        set.intersection(*raw_package_sets.values()) if raw_package_sets else set()
    )
    all_packages = set().union(*package_sets.values())
    shared_packages = set.intersection(*package_sets.values()) if package_sets else set()
    raw_coverage_exceptions = {
        package: sorted(
            source for source, packages in raw_package_sets.items() if package in packages
        )
        for package in sorted(raw_all_packages - raw_shared_packages)
    }
    report["cross_source"]["raw_union_package_count"] = len(raw_all_packages)
    report["cross_source"]["raw_packages_in_every_source"] = len(raw_shared_packages)
    report["cross_source"]["raw_package_coverage_exceptions"] = raw_coverage_exceptions
    report["cross_source"]["union_package_count"] = len(all_packages)
    report["cross_source"]["packages_in_every_source"] = len(shared_packages)
    report["cross_source"]["package_counts_by_source"] = {
        source: len(packages) for source, packages in package_sets.items()
    }

    combined_labels = pd.concat(label_maps, axis=1)
    disagreements = combined_labels.nunique(axis=1, dropna=True) > 1
    report["cross_source"]["packages_with_label_disagreement"] = int(disagreements.sum())
    report["cross_source"]["observed_labels"] = sorted(
        {str(value) for series in label_maps.values() for value in series.dropna().unique()}
    )
    report["dataset_structure"] = {
        "grain": "one aggregated row per package in each source",
        "source_count": len(package_sets),
        "shared_package_count_after_identifier_normalization": len(shared_packages),
        "has_timestamp_column": False,
        "has_raw_event_rows": False,
        "non_identifier_columns_after_merge": int(
            sum(len(source_report["column_names"]) - 2 for source_report in report["sources"].values())
        ),
    }
    return report


def save_audit(report: dict[str, Any], config_path: Path | str = DEFAULT_CONFIG) -> Path:
    """Save the audit report as readable JSON and return its path."""

    config = load_config(config_path)
    target = resolve_paths(config).audit_file
    with target.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return target


def build_merged_feature_table(
    config_path: Path | str = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Merge the six package-level feature tables without duplicate columns."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    package_column = config["data"]["package_column"]
    label_column = config["data"]["label_column"]
    package_aliases = config["data"].get("package_aliases", {})
    merged: pd.DataFrame | None = None

    for csv_path in configured_csv_paths(config, paths):
        source = _source_name(csv_path)
        frame, _ = _load_source_frame(csv_path, package_column, package_aliases)
        feature_columns = [
            column for column in frame.columns if column not in {package_column, label_column}
        ]
        frame = frame[[package_column, label_column, *feature_columns]].copy()
        frame = frame.rename(columns={column: f"{source}__{column}" for column in feature_columns})

        if merged is None:
            merged = frame
        else:
            source_label = f"__label_{source}"
            frame = frame.rename(columns={label_column: source_label})
            merged = merged.merge(
                frame,
                on=package_column,
                how="outer",
                validate="one_to_one",
            )
            conflict = (
                merged[label_column].notna()
                & merged[source_label].notna()
                & (merged[label_column] != merged[source_label])
            )
            if conflict.any():
                packages = merged.loc[conflict, package_column].astype(str).tolist()
                raise ValueError(f"Label disagreement for packages: {packages[:10]}")
            merged[label_column] = merged[label_column].fillna(merged[source_label])
            merged = merged.drop(columns=[source_label])

    if merged is None:
        raise RuntimeError("No configured CSV files were loaded.")
    return merged


def distribution_group_key(package_identifier: Any) -> str:
    """Return a conservative distribution-level key for leakage-safe grouping.

    QUT-DV25 stores most malicious identifiers as source archive names while
    most benign identifiers are plain project names.  The archive suffix and
    version must therefore never become model features.  When possible we use
    Python packaging's filename parser; malformed research samples fall back
    to a deliberately conservative filename heuristic.
    """

    raw = str(package_identifier).strip()
    lowered = raw.lower()

    if lowered.endswith(".whl"):
        try:
            name, _, _, _ = parse_wheel_filename(raw)
            return str(canonicalize_name(name))
        except InvalidWheelFilename:
            pass

    if lowered.endswith((".tar.gz", ".zip")):
        try:
            name, _ = parse_sdist_filename(raw)
            return str(canonicalize_name(name))
        except InvalidSdistFilename:
            stem = re.sub(r"(?:\.tar\.gz|\.zip)$", "", raw, flags=re.IGNORECASE)
            version_match = re.match(
                r"^(?P<name>.+)-v?\d[0-9A-Za-z.!+_~-]*$",
                stem,
                flags=re.IGNORECASE,
            )
            if version_match:
                stem = version_match.group("name")
            return str(canonicalize_name(stem))

    return str(canonicalize_name(raw))


def _feature_fingerprints(frame: pd.DataFrame, feature_columns: list[str]) -> pd.Series:
    """Create stable exact-row fingerprints without using package names or labels."""

    hashes = pd.util.hash_pandas_object(frame[feature_columns], index=False)
    return hashes.map(lambda value: f"{int(value):016x}")


def _connected_leakage_groups(
    distribution_keys: pd.Series,
    feature_fingerprints: pd.Series,
    group_exact_feature_duplicates: bool,
) -> pd.Series:
    """Join related versions, aliases, and exact feature duplicates into groups."""

    row_count = len(distribution_keys)
    parent = list(range(row_count))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    def union_matching(values: pd.Series) -> None:
        first_seen: dict[str, int] = {}
        for position, value in enumerate(values.astype(str)):
            if value in first_seen:
                union(position, first_seen[value])
            else:
                first_seen[value] = position

    union_matching(distribution_keys)
    if group_exact_feature_duplicates:
        union_matching(feature_fingerprints)

    roots = [find(position) for position in range(row_count)]
    stable_roots = {root: number for number, root in enumerate(sorted(set(roots)), start=1)}
    return pd.Series(
        [f"G{stable_roots[root]:05d}" for root in roots],
        index=distribution_keys.index,
        dtype="string",
    )


def _choose_group_holdout(
    frame: pd.DataFrame,
    candidate_indices: np.ndarray,
    target_fraction: float,
    random_seed: int,
) -> np.ndarray:
    """Choose the stratified group fold closest to a requested row fraction."""

    if not 0.0 < target_fraction < 1.0:
        raise ValueError(f"Holdout fraction must be between 0 and 1, got {target_fraction}")

    subset = frame.iloc[candidate_indices]
    split_count = max(2, round(1.0 / target_fraction))
    splitter = StratifiedGroupKFold(
        n_splits=split_count,
        shuffle=True,
        random_state=random_seed,
    )
    overall_rate = float(subset["Level"].mean())
    candidates: list[tuple[float, np.ndarray]] = []
    placeholder = np.zeros(len(subset), dtype=np.int8)

    for _, local_holdout in splitter.split(
        placeholder,
        subset["Level"].to_numpy(),
        groups=subset["__leakage_group"].to_numpy(),
    ):
        holdout = subset.iloc[local_holdout]
        fraction_error = abs((len(holdout) / len(subset)) - target_fraction)
        balance_error = abs(float(holdout["Level"].mean()) - overall_rate)
        candidates.append((fraction_error + balance_error, candidate_indices[local_holdout]))

    return min(candidates, key=lambda candidate: candidate[0])[1]


def _pairwise_overlap_counts(
    frame: pd.DataFrame,
    column: str,
) -> dict[str, int]:
    """Count identifier overlap between every pair of prepared splits."""

    values = {
        split: set(frame.loc[frame["__split"] == split, column].astype(str))
        for split in ("train", "validation", "test")
    }
    return {
        "train_validation": len(values["train"] & values["validation"]),
        "train_test": len(values["train"] & values["test"]),
        "validation_test": len(values["validation"] & values["test"]),
    }


def prepare_dataset(
    config_path: Path | str = DEFAULT_CONFIG,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge QUT-DV25 and create reproducible leakage-safe data splits."""

    config = load_config(config_path)
    package_column = config["data"]["package_column"]
    label_column = config["data"]["label_column"]
    random_seed = int(config["project"]["random_seed"])
    test_size = float(config["experiment"]["test_size"])
    validation_size = float(config["experiment"]["validation_size"])

    if test_size + validation_size >= 1.0:
        raise ValueError("test_size + validation_size must be less than 1")

    frame = build_merged_feature_table(config_path).reset_index(drop=True)
    if frame[package_column].isna().any():
        raise ValueError("Package identifiers must not be missing")
    if frame[package_column].duplicated().any():
        raise ValueError("Package identifiers must be unique before splitting")
    if set(frame[label_column].dropna().unique()) != {0, 1}:
        raise ValueError("Expected binary labels {0, 1}")

    original_feature_columns = [
        column for column in frame.columns if column not in {package_column, label_column}
    ]
    constant_columns = [
        column
        for column in original_feature_columns
        if frame[column].nunique(dropna=False) <= 1
    ]
    duplicate_column_pairs: list[tuple[str, str]] = []
    retained_for_comparison: list[str] = []
    duplicate_columns: list[str] = []
    for column in original_feature_columns:
        duplicate_of = next(
            (
                retained
                for retained in retained_for_comparison
                if frame[column].equals(frame[retained])
            ),
            None,
        )
        if duplicate_of is None:
            retained_for_comparison.append(column)
        else:
            duplicate_column_pairs.append((duplicate_of, column))
            duplicate_columns.append(column)

    removed_redundant_columns = list(dict.fromkeys(constant_columns + duplicate_columns))
    if removed_redundant_columns:
        frame = frame.drop(columns=removed_redundant_columns)
    feature_columns = [
        column
        for column in original_feature_columns
        if column not in removed_redundant_columns
    ]
    frame["__distribution_key"] = frame[package_column].map(distribution_group_key)
    frame["__feature_fingerprint"] = _feature_fingerprints(frame, feature_columns)
    frame["__leakage_group"] = _connected_leakage_groups(
        frame["__distribution_key"],
        frame["__feature_fingerprint"],
        bool(config["experiment"].get("group_exact_feature_duplicates", True)),
    )

    group_label_counts = frame.groupby("__leakage_group")[label_column].nunique()
    conflicting_groups = group_label_counts[group_label_counts > 1]

    all_indices = np.arange(len(frame))
    test_indices = _choose_group_holdout(frame, all_indices, test_size, random_seed)
    remaining_indices = np.setdiff1d(all_indices, test_indices, assume_unique=True)
    relative_validation_size = validation_size / (1.0 - test_size)
    validation_indices = _choose_group_holdout(
        frame,
        remaining_indices,
        relative_validation_size,
        random_seed + 1,
    )
    train_indices = np.setdiff1d(
        remaining_indices,
        validation_indices,
        assume_unique=True,
    )

    frame["__split"] = ""
    frame.loc[train_indices, "__split"] = "train"
    frame.loc[validation_indices, "__split"] = "validation"
    frame.loc[test_indices, "__split"] = "test"

    split_summaries: dict[str, Any] = {}
    for split in ("train", "validation", "test"):
        split_frame = frame[frame["__split"] == split]
        split_summaries[split] = {
            "rows": int(len(split_frame)),
            "fraction": float(len(split_frame) / len(frame)),
            "leakage_groups": int(split_frame["__leakage_group"].nunique()),
            "distribution_groups": int(split_frame["__distribution_key"].nunique()),
            "label_counts": {
                str(label): int(count)
                for label, count in split_frame[label_column].value_counts().sort_index().items()
            },
            "malicious_fraction": float(split_frame[label_column].mean()),
        }

    overlap_checks = {
        column: _pairwise_overlap_counts(frame, column)
        for column in (
            package_column,
            "__distribution_key",
            "__feature_fingerprint",
            "__leakage_group",
        )
    }
    if any(count for checks in overlap_checks.values() for count in checks.values()):
        raise RuntimeError(f"Leakage-safe split validation failed: {overlap_checks}")

    missingness_by_label = frame.groupby(label_column)[feature_columns].apply(
        lambda group: group.isna().mean()
    )
    missingness_gaps = (
        missingness_by_label.loc[1] - missingness_by_label.loc[0]
    ).abs().sort_values(ascending=False)
    identifier_style = frame[package_column].astype(str).str.contains(
        r"\.(?:tar\.gz|zip|whl)$", case=False, regex=True
    )
    identifier_style_table = pd.crosstab(frame[label_column], identifier_style)

    report: dict[str, Any] = {
        "project": config["project"]["name"],
        "strategy": config["experiment"]["split_strategy"],
        "random_seed": random_seed,
        "input": {
            "rows": int(len(frame)),
            "original_behavior_feature_columns": len(original_feature_columns),
            "prepared_behavior_feature_columns": len(feature_columns),
            "labels": {
                str(label): int(count)
                for label, count in frame[label_column].value_counts().sort_index().items()
            },
        },
        "grouping": {
            "distribution_groups": int(frame["__distribution_key"].nunique()),
            "multirow_distribution_groups": int(
                (frame["__distribution_key"].value_counts() > 1).sum()
            ),
            "exact_feature_duplicate_groups": int(
                (frame["__feature_fingerprint"].value_counts() > 1).sum()
            ),
            "leakage_groups": int(frame["__leakage_group"].nunique()),
            "mixed_label_leakage_groups": int(len(conflicting_groups)),
            "mixed_label_group_examples": conflicting_groups.index[:20].tolist(),
        },
        "splits": split_summaries,
        "overlap_checks": overlap_checks,
        "leakage_controls": {
            "package_identifier_excluded_from_model_features": True,
            "label_excluded_from_model_features": True,
            "same_distribution_kept_in_one_split": True,
            "exact_feature_duplicates_kept_in_one_split": bool(
                config["experiment"].get("group_exact_feature_duplicates", True)
            ),
            "preprocessing_fit_scope": "Fit on train only in the modeling stage",
        },
        "diagnostics": {
            "removed_constant_columns": constant_columns,
            "removed_exact_duplicate_columns": duplicate_columns,
            "exact_duplicate_column_pairs": [
                {"retained": retained, "removed": removed}
                for retained, removed in duplicate_column_pairs
            ],
            "archive_style_identifier_counts_by_label": {
                str(label): {
                    "plain": int(identifier_style_table.loc[label].get(False, 0)),
                    "archive_filename": int(identifier_style_table.loc[label].get(True, 0)),
                }
                for label in identifier_style_table.index
            },
            "top_absolute_missingness_gaps_by_label": {
                column: float(gap) for column, gap in missingness_gaps.head(15).items()
            },
        },
        "model_feature_policy": {
            "allowed_columns": feature_columns,
            "excluded_columns": [
                package_column,
                label_column,
                "__distribution_key",
                "__feature_fingerprint",
                "__leakage_group",
                "__split",
            ],
        },
    }
    return frame, report


def save_prepared_dataset(
    frame: pd.DataFrame,
    report: dict[str, Any],
    config_path: Path | str = DEFAULT_CONFIG,
) -> dict[str, Path]:
    """Persist the prepared table, compact split manifest, and audit report."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    package_column = config["data"]["package_column"]
    label_column = config["data"]["label_column"]

    frame.to_csv(paths.prepared_table_file, index=False, compression="gzip")
    manifest_columns = [
        package_column,
        "__distribution_key",
        "__feature_fingerprint",
        "__leakage_group",
        label_column,
        "__split",
    ]
    frame[manifest_columns].to_csv(paths.split_manifest_file, index=False)
    with paths.preparation_report_file.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return {
        "prepared_table": paths.prepared_table_file,
        "split_manifest": paths.split_manifest_file,
        "preparation_report": paths.preparation_report_file,
    }


def load_prepared_dataset(
    config_path: Path | str = DEFAULT_CONFIG,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate the prepared table and its feature policy report."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    if not paths.prepared_table_file.is_file():
        raise FileNotFoundError(
            f"Prepared data not found: {paths.prepared_table_file}. Run --prepare first."
        )
    if not paths.preparation_report_file.is_file():
        raise FileNotFoundError(
            f"Preparation report not found: {paths.preparation_report_file}. Run --prepare first."
        )

    frame = pd.read_csv(paths.prepared_table_file, low_memory=False)
    with paths.preparation_report_file.open("r", encoding="utf-8") as handle:
        report = json.load(handle)

    required_columns = {
        config["data"]["package_column"],
        config["data"]["label_column"],
        "__distribution_key",
        "__feature_fingerprint",
        "__leakage_group",
        "__split",
    }
    missing = sorted(required_columns.difference(frame.columns))
    if missing:
        raise ValueError(f"Prepared table is missing required columns: {missing}")
    if set(frame["__split"].unique()) != {"train", "validation", "test"}:
        raise ValueError("Prepared table must contain train, validation, and test splits")

    allowed_features = report["model_feature_policy"]["allowed_columns"]
    missing_features = sorted(set(allowed_features).difference(frame.columns))
    if missing_features:
        raise ValueError(f"Prepared model features are missing: {missing_features}")
    return frame, report


# ---------------------------------------------------------------------------
# Typed runtime behavior-evidence graph construction
# ---------------------------------------------------------------------------

PROCESS_RELATIONS = {
    "filetop__Read_Processes": "has_read_process",
    "filetop__Write_Processes": "has_write_process",
    "filetop__Read_Data_Transfer_Processes": "has_read_transfer_process",
    "filetop__Write_Data_Transfer_Processes": "has_write_transfer_process",
    "filetop__File_Access_Processes": "has_file_access_process",
}

DEPENDENCY_RELATIONS = {
    "install__Total_Dependencies": "depends_on",
    "install__Direct_Dependencies": "directly_depends_on",
    "install__Indirect_Dependencies": "indirectly_depends_on",
}

SYSCALL_RELATIONS = {
    "syscall__Unique_System_Calls_List": "performs_syscall",
    "syscall__Unique_File_Operations_List": "performs_file_syscall",
    "syscall__Unique_Memory_Operations_List": "performs_memory_syscall",
    "syscall__Unique_Network_Operations_List": "performs_network_syscall",
    "syscall__Unique_Process_Management_Operations_List": "performs_process_syscall",
    "syscall__Unique_IO_Operations_List": "performs_io_syscall",
    "syscall__Unique_Time_Operations_List": "performs_time_syscall",
    "syscall__Unique_IPC_Operations_List": "performs_ipc_syscall",
    "syscall__Unique_Filesystem_Operations_List": "performs_filesystem_syscall",
    "syscall__Unique_Security_Operations_List": "performs_security_syscall",
    "syscall__Unique_Miscellaneous_Operations_List": "performs_misc_syscall",
}

DIRECTORY_EVIDENCE = {
    "opensnoop__Root_DIR_Installation": "root",
    "opensnoop__Temporary_DIR_Installation": "temporary",
    "opensnoop__Home_DIR_Installation": "home",
    "opensnoop__User_Access": "user",
    "opensnoop__Sys_Access": "system",
    "opensnoop__Etc_DIR_Installation": "etc",
    "opensnoop__Other_DIR_Installation": "other",
}

NETWORK_METRICS = {
    "tcp__Total_Entries": "total_entries",
    "tcp__Unique_C-COMM": "unique_commands",
    "tcp__Python_Related_Process": "python_related_processes",
    "tcp__Local_IP_Address_Access": "local_ip_access_count",
    "tcp__Remote_IP_Address_Access": "remote_ip_access_count",
    "tcp__Local_Port_Access": "local_port_access_count",
    "tcp__Remote_Port_Access": "remote_port_access_count",
}

PATTERN_COLUMNS = [f"pattern__Pattern_{rank}" for rank in range(1, 11)]

GRAPH_SCHEMA: dict[str, Any] = {
    "schema_version": "1.0",
    "graph_unit": "one package installation behavior-evidence graph",
    "node_types": {
        "package": "One root node; package name is traceability metadata, never a model feature.",
        "process": "Observed process name from Filetop aggregate process lists.",
        "dependency": "Parsed dependency identity from installation evidence.",
        "syscall": "Observed unique system-call name.",
        "directory_category": "Aggregated accessed directory category, not an exact path.",
        "network_evidence": "TCP metric or observed state-transition evidence, not a destination.",
        "behavior_pattern": "One ranked three-step pattern supplied by QUT-DV25.",
        "pattern_step": "A position in an observed behavior pattern.",
    },
    "edge_types": {
        **{relation: "package -> process" for relation in PROCESS_RELATIONS.values()},
        **{relation: "package -> dependency" for relation in DEPENDENCY_RELATIONS.values()},
        **{relation: "package -> syscall" for relation in SYSCALL_RELATIONS.values()},
        "accesses_directory_category": "package -> directory_category; edge carries aggregate count",
        "has_network_metric": "package -> network_evidence; edge carries aggregate count",
        "has_network_transition": "package -> network_evidence; edge carries observed count",
        "exhibits_pattern": "package -> behavior_pattern; edge carries pattern rank",
        "pattern_has_step": "behavior_pattern -> pattern_step; edge carries position",
        "followed_by": "pattern_step -> pattern_step within one supplied pattern",
        "matches_syscall": "pattern_step -> syscall",
    },
    "package_features": (
        "The 47 numeric aggregated runtime features selected by the preparation report. "
        "They are stored on the package node and will be normalized using train only."
    ),
    "explicitly_unsupported_claims": [
        "exact file paths for the full dataset",
        "exact IP addresses or domain destinations for the full dataset",
        "parent-child process spawning relations",
        "event timestamps",
        "complete chronological replay",
        "causal execution paths",
    ],
    "future_vectorization_policy": {
        "entity_vocabulary": "fit on train split only",
        "unknown_validation_test_entities": "map to an unknown token",
        "package_identifier": "excluded from model inputs",
        "label_and_split_metadata": "excluded from model inputs",
    },
}


def _split_evidence_list(value: Any, delimiter: str) -> list[str]:
    """Split one aggregate evidence cell into normalized unique tokens."""

    if pd.isna(value):
        return []
    seen: set[str] = set()
    tokens: list[str] = []
    for raw_token in str(value).split(delimiter):
        token = re.sub(r"\s+", " ", raw_token.strip().lower())
        if token and token not in seen:
            seen.add(token)
            tokens.append(token)
    return tokens


def _dependency_identity(token: str, installed_form: bool) -> str:
    """Extract a stable dependency name while retaining a safe fallback."""

    if installed_form:
        try:
            name, _ = parse_sdist_filename(f"{token}.tar.gz")
            return str(canonicalize_name(name))
        except InvalidSdistFilename:
            pass
    try:
        return str(canonicalize_name(Requirement(token).name))
    except InvalidRequirement:
        fallback = re.sub(r"\s+", " ", token.strip().lower())
        return fallback


def _json_numeric(value: Any) -> int | float | None:
    """Convert a pandas scalar to a JSON-safe number without inventing values."""

    if pd.isna(value):
        return None
    numeric = float(value)
    return int(numeric) if numeric.is_integer() else numeric


def build_behavior_evidence_graph(
    row: pd.Series,
    numeric_feature_columns: list[str],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Build one typed graph using only relations directly supported by QUT-DV25."""

    package_node = "package:root"
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    edge_keys: set[tuple[str, str, str]] = set()
    diagnostics = {
        "unparseable_tcp_transition_cells": 0,
        "self_dependency_tokens_removed": 0,
    }

    def add_node(node_id: str, node_type: str, **attributes: Any) -> None:
        if node_id not in nodes:
            nodes[node_id] = {"id": node_id, "type": node_type, **attributes}

    def add_edge(
        source: str,
        target: str,
        relation: str,
        **attributes: Any,
    ) -> None:
        key = (source, target, relation)
        if key not in edge_keys:
            edge_keys.add(key)
            edges.append(
                {
                    "source": source,
                    "target": target,
                    "type": relation,
                    **attributes,
                }
            )

    package_features = {
        column: _json_numeric(row[column]) for column in numeric_feature_columns
    }
    add_node(package_node, "package", numeric_features=package_features)

    for column, relation in PROCESS_RELATIONS.items():
        for process in _split_evidence_list(row[column], ","):
            node_id = f"process:{process}"
            add_node(node_id, "process", name=process)
            add_edge(package_node, node_id, relation)

    for column, relation in DEPENDENCY_RELATIONS.items():
        installed_form = column == "install__Total_Dependencies"
        for token in _split_evidence_list(row[column], ";"):
            dependency = _dependency_identity(token, installed_form)
            if dependency == str(row["__distribution_key"]):
                diagnostics["self_dependency_tokens_removed"] += 1
                continue
            node_id = f"dependency:{dependency}"
            add_node(node_id, "dependency", name=dependency)
            add_edge(package_node, node_id, relation)

    for column, relation in SYSCALL_RELATIONS.items():
        for syscall in _split_evidence_list(row[column], ","):
            node_id = f"syscall:{syscall}"
            add_node(node_id, "syscall", name=syscall)
            add_edge(package_node, node_id, relation)

    for column, category in DIRECTORY_EVIDENCE.items():
        count = _json_numeric(row[column])
        if count is not None and count > 0:
            node_id = f"directory_category:{category}"
            add_node(node_id, "directory_category", category=category)
            add_edge(
                package_node,
                node_id,
                "accesses_directory_category",
                count=count,
            )

    for column, metric in NETWORK_METRICS.items():
        count = _json_numeric(row[column])
        if count is not None and count > 0:
            node_id = f"network_evidence:metric:{metric}"
            add_node(node_id, "network_evidence", kind="metric", name=metric)
            add_edge(package_node, node_id, "has_network_metric", count=count)

    transition_value = row["tcp__State_Transition"]
    if not pd.isna(transition_value):
        try:
            parsed_transitions = ast.literal_eval(str(transition_value))
            if not isinstance(parsed_transitions, dict):
                raise ValueError("TCP transition value is not a dictionary")
            for transition, count_value in sorted(parsed_transitions.items()):
                count = _json_numeric(count_value)
                if count is not None and count > 0:
                    normalized = re.sub(r"\s+", " ", str(transition).strip().lower())
                    node_id = f"network_evidence:transition:{normalized}"
                    add_node(
                        node_id,
                        "network_evidence",
                        kind="state_transition",
                        name=normalized,
                    )
                    add_edge(
                        package_node,
                        node_id,
                        "has_network_transition",
                        count=count,
                    )
        except (SyntaxError, ValueError, TypeError):
            diagnostics["unparseable_tcp_transition_cells"] += 1

    for rank, column in enumerate(PATTERN_COLUMNS, start=1):
        if pd.isna(row[column]):
            continue
        steps = _split_evidence_list(row[column], "->")
        if not steps:
            continue
        pattern_id = f"behavior_pattern:{rank}"
        add_node(
            pattern_id,
            "behavior_pattern",
            rank=rank,
            sequence_length=len(steps),
        )
        add_edge(package_node, pattern_id, "exhibits_pattern", rank=rank)
        previous_step_id: str | None = None
        for position, syscall in enumerate(steps, start=1):
            step_id = f"pattern_step:{rank}:{position}"
            syscall_id = f"syscall:{syscall}"
            add_node(step_id, "pattern_step", position=position, syscall=syscall)
            add_node(syscall_id, "syscall", name=syscall)
            add_edge(pattern_id, step_id, "pattern_has_step", position=position)
            add_edge(step_id, syscall_id, "matches_syscall")
            if previous_step_id is not None:
                add_edge(previous_step_id, step_id, "followed_by")
            previous_step_id = step_id

    graph = {
        "schema_version": GRAPH_SCHEMA["schema_version"],
        "package_id": str(row["Package_Name"]),
        "distribution_key": str(row["__distribution_key"]),
        "leakage_group": str(row["__leakage_group"]),
        "label": int(row["Level"]),
        "split": str(row["__split"]),
        "nodes": list(nodes.values()),
        "edges": edges,
    }
    return graph, diagnostics


def validate_behavior_evidence_graph(graph: dict[str, Any]) -> list[str]:
    """Return structural validation errors for one serialized graph."""

    errors: list[str] = []
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    node_ids = [node.get("id") for node in nodes]
    node_id_set = set(node_ids)
    allowed_node_types = set(GRAPH_SCHEMA["node_types"])
    allowed_edge_types = set(GRAPH_SCHEMA["edge_types"])

    if len(node_ids) != len(node_id_set):
        errors.append("duplicate_node_ids")
    if sum(node.get("type") == "package" for node in nodes) != 1:
        errors.append("package_node_count_not_one")
    if any(node.get("type") not in allowed_node_types for node in nodes):
        errors.append("unsupported_node_type")
    if any(edge.get("type") not in allowed_edge_types for edge in edges):
        errors.append("unsupported_edge_type")
    if any(
        edge.get("source") not in node_id_set or edge.get("target") not in node_id_set
        for edge in edges
    ):
        errors.append("edge_endpoint_missing")
    if graph.get("label") not in {0, 1}:
        errors.append("invalid_label")
    if graph.get("split") not in {"train", "validation", "test"}:
        errors.append("invalid_split")

    if node_ids:
        adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_id_set}
        for edge in edges:
            source = edge.get("source")
            target = edge.get("target")
            if source in adjacency and target in adjacency:
                adjacency[source].add(target)
                adjacency[target].add(source)
        visited: set[str] = set()
        pending = ["package:root"] if "package:root" in adjacency else []
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            pending.extend(adjacency[current] - visited)
        if visited != node_id_set:
            errors.append("graph_not_connected_to_package")
    return errors


def _distribution_summary(values: list[int]) -> dict[str, float | int]:
    """Summarize graph-size values for the validation report."""

    array = np.asarray(values, dtype=float)
    return {
        "minimum": int(array.min()),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "maximum": int(array.max()),
    }


def build_and_save_behavior_graphs(
    config_path: Path | str = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Build, validate, and save all package graphs as one compressed JSONL file."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    frame, preparation_report = load_prepared_dataset(config_path)
    allowed_features = preparation_report["model_feature_policy"]["allowed_columns"]
    numeric_features = [
        column
        for column in allowed_features
        if column in frame.columns and pd.api.types.is_numeric_dtype(frame[column])
    ]
    graph_path = paths.artifact_directory / config["output"]["graph_data_file"]
    schema_path = paths.artifact_directory / config["output"]["graph_schema_file"]
    validation_path = (
        paths.artifact_directory / config["output"]["graph_validation_file"]
    )

    with schema_path.open("w", encoding="utf-8") as handle:
        json.dump(GRAPH_SCHEMA, handle, indent=2, ensure_ascii=False)

    node_type_counts: Counter[str] = Counter()
    edge_type_counts: Counter[str] = Counter()
    graphs_with_node_type: Counter[str] = Counter()
    node_counts: list[int] = []
    edge_counts: list[int] = []
    train_node_counts_by_label: dict[int, list[int]] = {0: [], 1: []}
    train_edge_counts_by_label: dict[int, list[int]] = {0: [], 1: []}
    train_graphs_with_node_type_by_label: dict[int, Counter[str]] = {
        0: Counter(),
        1: Counter(),
    }
    diagnostics: Counter[str] = Counter()

    with graph_path.open("wb") as raw_handle:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw_handle,
            mtime=0,
        ) as compressed_handle:
            with io.TextIOWrapper(
                compressed_handle,
                encoding="utf-8",
                newline="\n",
            ) as handle:
                for _, row in frame.iterrows():
                    graph, graph_diagnostics = build_behavior_evidence_graph(
                        row,
                        numeric_features,
                    )
                    errors = validate_behavior_evidence_graph(graph)
                    if errors:
                        raise ValueError(
                            f"Invalid graph for package {graph['package_id']}: {errors}"
                        )
                    node_counts.append(len(graph["nodes"]))
                    edge_counts.append(len(graph["edges"]))
                    present_types = {node["type"] for node in graph["nodes"]}
                    graphs_with_node_type.update(present_types)
                    if graph["split"] == "train":
                        train_node_counts_by_label[graph["label"]].append(
                            len(graph["nodes"])
                        )
                        train_edge_counts_by_label[graph["label"]].append(
                            len(graph["edges"])
                        )
                        train_graphs_with_node_type_by_label[graph["label"]].update(
                            present_types
                        )
                    node_type_counts.update(node["type"] for node in graph["nodes"])
                    edge_type_counts.update(edge["type"] for edge in graph["edges"])
                    diagnostics.update(graph_diagnostics)
                    handle.write(
                        json.dumps(
                            graph,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    )
                    handle.write("\n")

    sha256 = hashlib.sha256()
    with graph_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha256.update(chunk)

    round_trip_graphs = 0
    round_trip_errors = 0
    with gzip.open(graph_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            graph = json.loads(line)
            round_trip_graphs += 1
            if validate_behavior_evidence_graph(graph):
                round_trip_errors += 1

    split_label_counts = {
        split: {
            str(label): int(count)
            for label, count in split_frame["Level"].value_counts().sort_index().items()
        }
        for split, split_frame in frame.groupby("__split", sort=False)
    }
    node_type_presence_rates = {
        node_type: {
            str(label): (
                train_graphs_with_node_type_by_label[label][node_type]
                / int(((frame["Level"] == label) & (frame["__split"] == "train")).sum())
            )
            for label in (0, 1)
        }
        for node_type in GRAPH_SCHEMA["node_types"]
    }
    node_type_presence_gaps = {
        node_type: abs(rates["1"] - rates["0"])
        for node_type, rates in node_type_presence_rates.items()
    }
    flagged_presence_gaps = {
        node_type: gap
        for node_type, gap in node_type_presence_gaps.items()
        if gap >= 0.10
    }
    report: dict[str, Any] = {
        "project": config["project"]["name"],
        "schema_version": GRAPH_SCHEMA["schema_version"],
        "graph_file": graph_path.name,
        "graph_file_size_bytes": int(graph_path.stat().st_size),
        "graph_file_sha256": sha256.hexdigest(),
        "graphs": int(len(frame)),
        "split_label_counts": split_label_counts,
        "numeric_package_features": len(numeric_features),
        "node_count_per_graph": _distribution_summary(node_counts),
        "edge_count_per_graph": _distribution_summary(edge_counts),
        "train_only_graph_size_by_label": {
            str(label): {
                "node_count": _distribution_summary(train_node_counts_by_label[label]),
                "edge_count": _distribution_summary(train_edge_counts_by_label[label]),
            }
            for label in (0, 1)
        },
        "total_nodes_by_type": dict(sorted(node_type_counts.items())),
        "total_edges_by_type": dict(sorted(edge_type_counts.items())),
        "graphs_containing_node_type": dict(sorted(graphs_with_node_type.items())),
        "train_graphs_containing_node_type_by_label": {
            str(label): dict(
                sorted(train_graphs_with_node_type_by_label[label].items())
            )
            for label in (0, 1)
        },
        "construction_diagnostics": dict(diagnostics),
        "structural_shortcut_diagnostics": {
            "node_type_presence_rate_by_label": node_type_presence_rates,
            "absolute_presence_rate_gap": node_type_presence_gaps,
            "presence_gaps_at_least_0_10": flagged_presence_gaps,
            "mean_node_count_difference_malicious_minus_benign": float(
                np.mean(train_node_counts_by_label[1])
                - np.mean(train_node_counts_by_label[0])
            ),
            "mean_edge_count_difference_malicious_minus_benign": float(
                np.mean(train_edge_counts_by_label[1])
                - np.mean(train_edge_counts_by_label[0])
            ),
            "label_diagnostic_scope": "train only; validation and test labels excluded",
            "required_future_controls": [
                "graph-size-only baseline",
                "node-type-presence-only baseline",
                "modality ablation",
                "structure-free pooled-node baseline",
                "shuffled-edge baseline",
            ],
        },
        "validation": {
            "graphs_validated_before_write": int(len(frame)),
            "round_trip_graphs_read": round_trip_graphs,
            "round_trip_validation_errors": round_trip_errors,
            "all_graphs_connected_to_package": round_trip_errors == 0,
            "supported_node_types_only": round_trip_errors == 0,
            "supported_edge_types_only": round_trip_errors == 0,
            "test_labels_used_for_vocabulary_or_training": False,
        },
        "scientific_boundary": {
            "representation": "typed runtime behavior-evidence graph",
            "not_claimed": GRAPH_SCHEMA["explicitly_unsupported_claims"],
        },
    }
    with validation_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return report


ENTITY_VOCAB_NODE_TYPES = {
    "process",
    "dependency",
    "syscall",
    "directory_category",
    "network_evidence",
}


def _graph_node_entity_token(node: dict[str, Any]) -> str | None:
    """Return a typed symbolic token for evidence nodes, never package identity."""

    node_type = node["type"]
    if node_type not in ENTITY_VOCAB_NODE_TYPES:
        return None
    value = node.get("name", node.get("category"))
    if value is None:
        return None
    return f"{node_type}::{str(value).strip().lower()}"


def tensorize_behavior_graphs(
    config_path: Path | str = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Create a train-vocabulary NumPy/CSR bundle for later GNN training."""

    config = load_config(config_path)
    paths = resolve_paths(config)
    graph_path = paths.artifact_directory / config["output"]["graph_data_file"]
    if not graph_path.is_file():
        raise FileNotFoundError(f"Graph data not found: {graph_path}. Run --build-graphs first.")

    _, preparation_report = load_prepared_dataset(config_path)
    numeric_features = [
        column
        for column in preparation_report["model_feature_policy"]["allowed_columns"]
        if column
        not in preparation_report["model_feature_policy"]["excluded_columns"]
    ]
    prepared_frame, _ = load_prepared_dataset(config_path)
    numeric_features = [
        column
        for column in numeric_features
        if pd.api.types.is_numeric_dtype(prepared_frame[column])
    ]

    node_type_to_id = {
        node_type: index
        for index, node_type in enumerate(GRAPH_SCHEMA["node_types"])
    }
    edge_type_to_id = {
        edge_type: index
        for index, edge_type in enumerate(GRAPH_SCHEMA["edge_types"])
    }
    split_to_id = {"train": 0, "validation": 1, "test": 2}

    train_tokens: set[str] = set()
    train_graphs_seen = 0
    with gzip.open(graph_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            graph = json.loads(line)
            if graph["split"] != "train":
                continue
            train_graphs_seen += 1
            for node in graph["nodes"]:
                token = _graph_node_entity_token(node)
                if token is not None:
                    train_tokens.add(token)

    entity_token_to_id = {"<NONE>": 0, "<UNK>": 1}
    entity_token_to_id.update(
        {token: index for index, token in enumerate(sorted(train_tokens), start=2)}
    )
    identifier_feature_enabled = False
    vocabulary = {
        "schema_version": GRAPH_SCHEMA["schema_version"],
        "fitted_on_split": "train",
        "train_graphs_seen": train_graphs_seen,
        "node_type_to_id": node_type_to_id,
        "edge_type_to_id": edge_type_to_id,
        "entity_token_to_id": entity_token_to_id,
        "special_entity_ids": {"none": 0, "unknown": 1},
        "split_to_id": split_to_id,
        "numeric_feature_names": numeric_features,
        "package_identifier_used_as_token": identifier_feature_enabled,
    }
    vocabulary_path = (
        paths.artifact_directory / config["output"]["graph_vocabulary_file"]
    )
    with vocabulary_path.open("w", encoding="utf-8") as handle:
        json.dump(vocabulary, handle, indent=2, ensure_ascii=False)

    node_type_ids = array("H")
    node_entity_ids = array("I")
    edge_sources = array("I")
    edge_targets = array("I")
    edge_type_ids = array("H")
    edge_counts = array("f")
    edge_ordinals = array("f")
    graph_node_ptr = array("Q", [0])
    graph_edge_ptr = array("Q", [0])
    entity_bag_indices = array("I")
    entity_bag_data = array("f")
    entity_bag_indptr = array("Q", [0])
    package_numeric_rows: list[list[float]] = []
    node_type_count_rows: list[list[int]] = []
    edge_type_count_rows: list[list[int]] = []
    labels = array("b")
    split_ids = array("b")
    manifest_rows: list[dict[str, Any]] = []
    oov_counts: Counter[str] = Counter()
    entity_counts: Counter[str] = Counter()

    with gzip.open(graph_path, "rt", encoding="utf-8") as handle:
        for graph_index, line in enumerate(handle):
            graph = json.loads(line)
            split = graph["split"]
            node_offset = len(node_type_ids)
            local_node_index = {
                node["id"]: position for position, node in enumerate(graph["nodes"])
            }
            node_type_counts = [0] * len(node_type_to_id)
            edge_type_counts = [0] * len(edge_type_to_id)
            entity_bag: Counter[int] = Counter()

            package_nodes = [
                node for node in graph["nodes"] if node["type"] == "package"
            ]
            if len(package_nodes) != 1:
                raise ValueError(
                    f"Expected one package node in graph {graph['package_id']}"
                )
            package_features = package_nodes[0]["numeric_features"]
            package_numeric_rows.append(
                [
                    float(package_features[column])
                    if package_features[column] is not None
                    else float("nan")
                    for column in numeric_features
                ]
            )

            for node in graph["nodes"]:
                node_type_id = node_type_to_id[node["type"]]
                node_type_ids.append(node_type_id)
                node_type_counts[node_type_id] += 1
                token = _graph_node_entity_token(node)
                if token is None:
                    entity_id = 0
                else:
                    entity_counts[split] += 1
                    entity_id = entity_token_to_id.get(token, 1)
                    if entity_id == 1:
                        oov_counts[split] += 1
                    entity_bag[entity_id] += 1
                node_entity_ids.append(entity_id)

            for edge in graph["edges"]:
                edge_type_id = edge_type_to_id[edge["type"]]
                edge_sources.append(node_offset + local_node_index[edge["source"]])
                edge_targets.append(node_offset + local_node_index[edge["target"]])
                edge_type_ids.append(edge_type_id)
                edge_type_counts[edge_type_id] += 1
                edge_counts.append(float(edge.get("count", 1.0)))
                edge_ordinals.append(
                    float(edge.get("position", edge.get("rank", 0.0)))
                )

            for entity_id, count in sorted(entity_bag.items()):
                entity_bag_indices.append(entity_id)
                entity_bag_data.append(float(count))
            entity_bag_indptr.append(len(entity_bag_indices))
            node_type_count_rows.append(node_type_counts)
            edge_type_count_rows.append(edge_type_counts)
            labels.append(int(graph["label"]))
            split_ids.append(split_to_id[split])
            graph_node_ptr.append(len(node_type_ids))
            graph_edge_ptr.append(len(edge_type_ids))
            manifest_rows.append(
                {
                    "graph_index": graph_index,
                    "package_id": graph["package_id"],
                    "distribution_key": graph["distribution_key"],
                    "leakage_group": graph["leakage_group"],
                    "label": graph["label"],
                    "split": split,
                    "node_start": node_offset,
                    "node_end": len(node_type_ids),
                    "edge_start": int(graph_edge_ptr[-2]),
                    "edge_end": len(edge_type_ids),
                }
            )

    arrays = {
        "node_type_ids": np.frombuffer(node_type_ids, dtype=np.uint16),
        "node_entity_ids": np.frombuffer(node_entity_ids, dtype=np.uint32),
        "edge_sources": np.frombuffer(edge_sources, dtype=np.uint32),
        "edge_targets": np.frombuffer(edge_targets, dtype=np.uint32),
        "edge_type_ids": np.frombuffer(edge_type_ids, dtype=np.uint16),
        "edge_counts": np.frombuffer(edge_counts, dtype=np.float32),
        "edge_ordinals": np.frombuffer(edge_ordinals, dtype=np.float32),
        "graph_node_ptr": np.frombuffer(graph_node_ptr, dtype=np.uint64),
        "graph_edge_ptr": np.frombuffer(graph_edge_ptr, dtype=np.uint64),
        "package_numeric_features": np.asarray(package_numeric_rows, dtype=np.float32),
        "node_type_counts": np.asarray(node_type_count_rows, dtype=np.int32),
        "edge_type_counts": np.asarray(edge_type_count_rows, dtype=np.int32),
        "entity_bag_indices": np.frombuffer(entity_bag_indices, dtype=np.uint32),
        "entity_bag_data": np.frombuffer(entity_bag_data, dtype=np.float32),
        "entity_bag_indptr": np.frombuffer(entity_bag_indptr, dtype=np.uint64),
        "labels": np.frombuffer(labels, dtype=np.int8),
        "split_ids": np.frombuffer(split_ids, dtype=np.int8),
        "numeric_feature_names": np.asarray(numeric_features, dtype="U"),
    }
    graph_count = len(manifest_rows)
    if arrays["graph_node_ptr"][-1] != len(arrays["node_type_ids"]):
        raise RuntimeError("Final node pointer does not match flattened node count")
    if arrays["graph_edge_ptr"][-1] != len(arrays["edge_type_ids"]):
        raise RuntimeError("Final edge pointer does not match flattened edge count")
    if arrays["entity_bag_indptr"][-1] != len(arrays["entity_bag_indices"]):
        raise RuntimeError("Entity-bag CSR pointer does not match stored entries")
    if len(arrays["graph_node_ptr"]) != graph_count + 1:
        raise RuntimeError("Graph node pointer length is invalid")
    if len(arrays["graph_edge_ptr"]) != graph_count + 1:
        raise RuntimeError("Graph edge pointer length is invalid")
    if len(arrays["edge_sources"]) and (
        arrays["edge_sources"].max() >= len(arrays["node_type_ids"])
        or arrays["edge_targets"].max() >= len(arrays["node_type_ids"])
    ):
        raise RuntimeError("Flattened edge endpoint exceeds node array")

    tensor_path = paths.artifact_directory / config["output"]["graph_tensor_file"]
    np.savez_compressed(tensor_path, **arrays)
    manifest_path = (
        paths.artifact_directory / config["output"]["graph_tensor_manifest_file"]
    )
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    sha256 = hashlib.sha256()
    with tensor_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha256.update(chunk)

    oov_report = {
        split: {
            "evidence_nodes": int(entity_counts[split]),
            "unknown_evidence_nodes": int(oov_counts[split]),
            "unknown_rate": (
                float(oov_counts[split] / entity_counts[split])
                if entity_counts[split]
                else 0.0
            ),
        }
        for split in split_to_id
    }
    report = {
        "project": config["project"]["name"],
        "graph_schema_version": GRAPH_SCHEMA["schema_version"],
        "vocabulary_fit_split": "train",
        "graph_count": graph_count,
        "train_graphs_used_for_vocabulary": train_graphs_seen,
        "node_type_count": len(node_type_to_id),
        "edge_type_count": len(edge_type_to_id),
        "entity_vocabulary_size_including_special_tokens": len(entity_token_to_id),
        "numeric_feature_count": len(numeric_features),
        "oov_by_split": oov_report,
        "tensor_shapes": {
            name: list(value.shape) for name, value in arrays.items()
        },
        "tensor_file": tensor_path.name,
        "tensor_file_size_bytes": int(tensor_path.stat().st_size),
        "tensor_file_sha256": sha256.hexdigest(),
        "validation": {
            "graph_pointers_valid": True,
            "edge_endpoints_valid": True,
            "entity_csr_valid": True,
            "package_identifier_used_as_feature": False,
            "validation_entities_used_for_vocabulary": False,
            "test_entities_used_for_vocabulary": False,
            "test_labels_used_for_training_or_selection": False,
        },
    }
    report_path = (
        paths.artifact_directory
        / config["output"]["graph_tensorization_report_file"]
    )
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="SupplyTrace-GNN data pipeline")
    parser.add_argument("--audit", action="store_true", help="Audit the configured QUT-DV25 files")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Merge QUT-DV25 and create leakage-safe train/validation/test splits",
    )
    parser.add_argument(
        "--build-graphs",
        action="store_true",
        help="Build and validate typed package behavior-evidence graphs",
    )
    parser.add_argument(
        "--tensorize-graphs",
        action="store_true",
        help="Fit train-only graph vocabularies and create the NumPy/CSR bundle",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to config.yaml")
    args = parser.parse_args()

    if (
        not args.audit
        and not args.prepare
        and not args.build_graphs
        and not args.tensorize_graphs
    ):
        parser.print_help()
        return

    if args.audit:
        report = audit_dataset(args.config)
        output_path = save_audit(report, args.config)
        print(json.dumps(report["cross_source"], indent=2, ensure_ascii=False))
        print(f"Audit saved to: {output_path}")

    if args.prepare:
        frame, report = prepare_dataset(args.config)
        output_paths = save_prepared_dataset(frame, report, args.config)
        print(json.dumps(report["splits"], indent=2, ensure_ascii=False))
        for name, path in output_paths.items():
            print(f"{name}: {path}")

    if args.build_graphs:
        report = build_and_save_behavior_graphs(args.config)
        summary = {
            "graphs": report["graphs"],
            "node_count_per_graph": report["node_count_per_graph"],
            "edge_count_per_graph": report["edge_count_per_graph"],
            "round_trip_validation_errors": report["validation"][
                "round_trip_validation_errors"
            ],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.tensorize_graphs:
        report = tensorize_behavior_graphs(args.config)
        summary = {
            "graph_count": report["graph_count"],
            "entity_vocabulary_size": report[
                "entity_vocabulary_size_including_special_tokens"
            ],
            "oov_by_split": report["oov_by_split"],
            "tensor_file_size_bytes": report["tensor_file_size_bytes"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
