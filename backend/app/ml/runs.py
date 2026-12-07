"""Trusted, application-created Phase 2/3 run artifacts."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

RUNS_DIR = Path(os.environ.get("DATAFORGE_RUNS_DIR", "artifacts/runs"))
RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def dataset_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, (pd.Timestamp, datetime)): return value.isoformat()
    if pd.isna(value): return None
    return str(value)


def package_versions() -> dict[str, str | None]:
    packages = ("pandas", "numpy", "scikit-learn", "joblib", "fastapi")
    result: dict[str, str | None] = {}
    for package in packages:
        try: result[package] = version(package)
        except PackageNotFoundError: result[package] = None
    return result


def create_run(*, file_name: str, dataset_path: Path, result: dict[str, Any], target: str, test_size: float, random_state: int) -> dict[str, Any]:
    """Persist the winning fitted pipeline and its evaluation/training evidence atomically."""
    run_id = uuid.uuid4().hex
    run_dir = RUNS_DIR / run_id
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{run_id}-", dir=RUNS_DIR))
    try:
        artifact = result.pop("_artifact")
        pipeline = artifact["pipeline"]
        model_inputs = list(artifact["x_train"].columns)
        try:
            transformed = [str(value) for value in pipeline.named_steps["preprocess"].get_feature_names_out()]
        except Exception:
            transformed = model_inputs
        mapping = result["feature_preparation"].get("feature_groups", {})
        encoded_mapping = {}
        for original, source_fields in mapping.items():
            encoded_mapping[original] = [name for name in transformed if any(name == f"numeric__{field}" or name.startswith(f"categorical__{field}_") or name == f"categorical__{field}" for field in source_fields)]
        metadata = {
            "run_id": run_id,
            "dataset_filename": Path(file_name).name,
            "dataset_sha256": dataset_sha256(dataset_path),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "target": target,
            "problem_type": result["problem_type"]["problem_type"],
            "selected_model": result["best_model"],
            "model_configuration": artifact["model_config"],
            "preprocessing_configuration": {"numeric": "median imputation + standard scaling", "categorical": "most frequent imputation + one-hot encoding"},
            "original_feature_names": list(mapping),
            "model_input_feature_names": model_inputs,
            "transformed_feature_names": transformed,
            "transformed_feature_mapping": mapping,
            "encoded_feature_mapping": encoded_mapping,
            "excluded_features": result["feature_preparation"].get("excluded_features", {}),
            "split_configuration": result["split"],
            "cross_validation_configuration": {"folds": next(model["cross_validation"]["folds"] for model in result["models"] if model["model"] == result["best_model"]), "random_state": random_state},
            "benchmark_metrics": result,
            "package_versions": package_versions(),
            "status": "complete",
        }
        joblib.dump(artifact, staging / "model.joblib", compress=3)
        for name, value in (("metadata.json", metadata), ("metrics.json", result), ("feature_mapping.json", mapping)):
            (staging / name).write_text(json.dumps(value, default=_json_default, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(staging, run_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return metadata


def _run_dir(run_id: str) -> Path:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("Invalid analysis run ID")
    return RUNS_DIR / run_id


def load_metadata(run_id: str) -> dict[str, Any]:
    path = _run_dir(run_id) / "metadata.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise KeyError("Analysis run not found") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("Analysis run metadata is missing or corrupted") from exc


def load_artifact(run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load only under the application-owned runs directory; never accept user paths."""
    metadata = load_metadata(run_id)
    path = _run_dir(run_id) / "model.joblib"
    try:
        artifact = joblib.load(path)
    except Exception as exc:
        raise RuntimeError("Analysis model artifact is missing, corrupted, or incompatible") from exc
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise RuntimeError("Analysis model artifact has an invalid structure")
    return metadata, artifact
