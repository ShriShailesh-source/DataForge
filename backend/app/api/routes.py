from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.app.cleaning.cleaner import clean_dataset
from backend.app.eda.eda import generate_eda
from backend.app.ingestion.loader import load_dataset
from backend.app.profiling.profile import profile_dataset
from backend.app.profiling.visuals import visual_summary
from backend.app.quality.quality import run_quality_checks
from backend.app.reports.report import generate_report
from backend.app.ml.benchmark import run_benchmark
from backend.app.ml.runs import create_run, load_metadata
from backend.app.ml import phase3

_phase2_results: dict[str, dict[str, Any]] = {}
DATASET_DIR = Path("datasets")

router = APIRouter()
logger = logging.getLogger(__name__)


class LocalExplanationRequest(BaseModel):
    row_index: int = Field(ge=0)
    permutations: int = Field(
        default=phase3.LOCAL_EXPLANATION_DEFAULT_PERMUTATIONS,
        ge=phase3.LOCAL_EXPLANATION_MIN_PERMUTATIONS,
        le=phase3.LOCAL_EXPLANATION_MAX_PERMUTATIONS,
    )
    background_rows: int = Field(
        default=phase3.LOCAL_EXPLANATION_DEFAULT_BACKGROUND_ROWS,
        ge=phase3.LOCAL_EXPLANATION_MIN_BACKGROUND_ROWS,
        le=phase3.LOCAL_EXPLANATION_MAX_BACKGROUND_ROWS,
    )
    seed: int = 42


class WhatIfRequest(BaseModel):
    row_index: int = Field(ge=0)
    changes: dict[str, Any] = Field(min_length=1)


class AblationRequest(BaseModel):
    features: list[str] | None = None
    max_features: int = Field(default=5, ge=1, le=10)


def _phase3_error(exc: Exception) -> HTTPException:
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc).strip("'"))
    if isinstance(exc, (ValueError, IndexError)):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, NotImplementedError):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, RuntimeError):
        return HTTPException(status_code=500, detail=str(exc))
    return HTTPException(status_code=500, detail="Phase 3 analysis failed")


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    file_extension = Path(file.filename).suffix.lower()
    allowed = {".csv", ".xlsx", ".xls"}
    if file_extension not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_extension}")

    storage_dir = Path("datasets")
    storage_dir.mkdir(exist_ok=True)
    upload_path = storage_dir / file.filename
    content = await file.read()
    upload_path.write_bytes(content)

    try:
        loaded = load_dataset(upload_path)
    except Exception as exc:  # pragma: no cover - API validation path
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "file_name": loaded["file_name"],
        "file_type": loaded["file_type"],
        "rows": loaded["rows"],
        "columns": loaded["columns"],
        "schema": loaded["schema"],
        "preview": loaded["preview"],
        "status": loaded["status"],
    }


@router.post("/analyze")
async def analyze_dataset(file_name: str) -> dict[str, Any]:
    dataset_path = DATASET_DIR / file_name
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")

    result = load_dataset(dataset_path)
    df = result["dataframe"]
    profile = profile_dataset(df)
    quality = run_quality_checks(df)
    eda = generate_eda(df)
    report = generate_report(df)
    cleaned = clean_dataset(df, remove_duplicates=True, fill_missing=True)

    return {
        # The loader's internal DataFrame is used for processing but is not JSON serializable.
        "dataset": {key: value for key, value in result.items() if key != "dataframe"},
        "profiling": profile,
        "visuals": visual_summary(df),
        "quality": quality,
        "eda": eda,
        "report": report,
        "cleaned_dataset": {
            "rows": len(cleaned["cleaned_df"]),
            "columns": len(cleaned["cleaned_df"].columns),
            "transformation_log": cleaned["transformation_log"],
        },
    }


@router.get("/report")
async def get_report(file_name: str) -> dict[str, Any]:
    dataset_path = Path("datasets") / file_name
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")

    result = load_dataset(dataset_path)
    return generate_report(result["dataframe"])


@router.get("/visuals/summary")
def dataset_visual_summary(file_name: str, top_n: int = 10) -> dict[str, Any]:
    """Bounded chart data for one named dataset; never returns source rows."""
    if not 1 <= top_n <= 50:
        raise HTTPException(status_code=422, detail="top_n must be between 1 and 50")
    dataset_path = DATASET_DIR / Path(file_name).name
    if Path(file_name).name != file_name or not dataset_path.is_file():
        raise HTTPException(status_code=404, detail="Dataset not found")
    return visual_summary(load_dataset(dataset_path)["dataframe"], top_n=top_n)


@router.post("/phase2/analyze")
def analyze_phase2(file_name: str, target: str | None = None, test_size: float = .2, random_state: int = 42) -> dict[str, Any]:
    if not 0.1 <= test_size <= .5:
        raise HTTPException(status_code=400, detail="test_size must be between 0.1 and 0.5")
    dataset_path = DATASET_DIR / file_name
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")
    result = run_benchmark(load_dataset(dataset_path)["dataframe"], target=target, test_size=test_size, random_state=random_state, include_artifacts=True)
    if result.get("status") == "complete":
        if "_artifact" not in result:
            logger.error("Phase 2 returned a completed benchmark without a fitted artifact for %s", file_name)
            raise HTTPException(status_code=500, detail="Phase 2 completed without a fitted artifact; restart the current backend and rerun the benchmark")
        try:
            metadata = create_run(file_name=file_name, dataset_path=dataset_path, result=result, target=result["selected_target"], test_size=test_size, random_state=random_state)
            run_id = metadata.get("run_id")
            if not isinstance(run_id, str) or len(run_id) != 32 or any(char not in "0123456789abcdef" for char in run_id):
                raise RuntimeError("Persisted run did not return a valid run ID")
            result["run_id"] = run_id
        except Exception as exc:
            logger.exception("Could not persist analysis run")
            raise HTTPException(status_code=500, detail="Could not persist analysis run") from exc
    _phase2_results[file_name] = result
    return result


@router.post("/phase3/analyze")
def analyze_phase3(file_name: str, target: str | None = None, test_size: float = .2, random_state: int = 42) -> dict[str, Any]:
    """Run the existing Phase 2 benchmark and persist the exact selected fitted pipeline."""
    return analyze_phase2(file_name=file_name, target=target, test_size=test_size, random_state=random_state)


@router.get("/phase3/{run_id}/summary")
def phase3_summary(run_id: str) -> dict[str, Any]:
    try:
        metadata = load_metadata(run_id)
        return {key: metadata[key] for key in ("run_id", "dataset_filename", "dataset_sha256", "created_at", "target", "problem_type", "selected_model", "model_configuration", "preprocessing_configuration", "original_feature_names", "model_input_feature_names", "transformed_feature_names", "transformed_feature_mapping", "encoded_feature_mapping", "excluded_features", "split_configuration", "cross_validation_configuration", "package_versions", "status")} | {"benchmark_metrics": metadata["benchmark_metrics"]}
    except Exception as exc:
        raise _phase3_error(exc) from exc


@router.get("/phase3/{run_id}/input-schema")
def phase3_input_schema(run_id: str) -> dict[str, Any]:
    try:
        return phase3.what_if_schema(run_id)
    except Exception as exc:
        raise _phase3_error(exc) from exc


@router.get("/phase3/{run_id}/global-importance")
def phase3_global_importance(run_id: str, repeats: int = 10, seed: int = 42) -> dict[str, Any]:
    try:
        return phase3.global_importance(run_id, repeats=repeats, seed=seed)
    except Exception as exc:
        raise _phase3_error(exc) from exc


@router.post("/phase3/{run_id}/local-explanation")
def phase3_local_explanation(run_id: str, request: LocalExplanationRequest) -> dict[str, Any]:
    try:
        return phase3.local_explanation(run_id, request.row_index, permutations=request.permutations, background_rows=request.background_rows, seed=request.seed)
    except Exception as exc:
        raise _phase3_error(exc) from exc


@router.post("/phase3/{run_id}/what-if")
def phase3_what_if(run_id: str, request: WhatIfRequest) -> dict[str, Any]:
    try:
        return phase3.what_if(run_id, request.row_index, request.changes)
    except Exception as exc:
        raise _phase3_error(exc) from exc


@router.post("/phase3/{run_id}/ablation")
def phase3_ablation(run_id: str, request: AblationRequest) -> dict[str, Any]:
    try:
        return phase3.ablation(run_id, features=request.features, max_features=request.max_features)
    except Exception as exc:
        raise _phase3_error(exc) from exc


@router.get("/phase3/{run_id}/stability")
def phase3_stability(run_id: str, repeats: int = 3, top_k: int = 5, seed: int = 42) -> dict[str, Any]:
    try:
        return phase3.stability(run_id, repeats=repeats, top_k=top_k, seed=seed)
    except Exception as exc:
        raise _phase3_error(exc) from exc


def _phase2_value(file_name: str, key: str | None = None) -> dict[str, Any]:
    result = _phase2_results.get(file_name)
    if result is None:
        raise HTTPException(status_code=404, detail="Run /phase2/analyze first")
    return result if key is None else {key: result.get(key)}


@router.get("/phase2/targets")
def phase2_targets(file_name: str) -> dict[str, Any]:
    return _phase2_value(file_name, "target_detection")


@router.get("/phase2/problem-type")
def phase2_problem(file_name: str) -> dict[str, Any]:
    return _phase2_value(file_name, "problem_type")


@router.get("/phase2/features")
def phase2_features(file_name: str) -> dict[str, Any]:
    return _phase2_value(file_name, "feature_preparation")


@router.get("/phase2/benchmark")
def phase2_benchmark(file_name: str) -> dict[str, Any]:
    return _phase2_value(file_name, "models")


@router.get("/phase2/best-model")
def phase2_best_model(file_name: str) -> dict[str, Any]:
    return _phase2_value(file_name, "best_model")


@router.get("/phase2/report")
def phase2_report(file_name: str) -> dict[str, Any]:
    dataset_path = DATASET_DIR / file_name
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")
    report = generate_report(load_dataset(dataset_path)["dataframe"])
    report["phase2"] = _phase2_value(file_name)
    return report
