import json

import numpy as np
import pandas as pd
import pytest

from backend.app.ml import phase3
from backend.app.ml.benchmark import run_benchmark
from backend.app.ml import runs
from backend.app.ml.research import build_synthetic_suite


@pytest.fixture
def persisted_classification_run(tmp_path, monkeypatch):
    rng = np.random.default_rng(23)
    n = 100
    signal = rng.normal(size=n)
    category = np.where(signal > 0, "high", "low")
    target = (signal > 0).astype(int)
    frame = pd.DataFrame({"signal": signal, "segment": category, "noise": rng.normal(size=n), "Outcome": target})
    source = tmp_path / "classification.csv"
    frame.to_csv(source, index=False)
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")
    result = run_benchmark(frame, "Outcome", random_state=11, include_artifacts=True)
    assert result["status"] == "complete"
    evaluation_x = result["_artifact"]["x_test"].copy()
    expected = result["_artifact"]["pipeline"].predict(evaluation_x)
    metadata = runs.create_run(file_name=source.name, dataset_path=source, result=result, target="Outcome", test_size=.2, random_state=11)
    return metadata["run_id"], metadata, evaluation_x, expected


def test_run_artifact_hash_mapping_and_reload_predictions(persisted_classification_run, tmp_path):
    run_id, metadata, evaluation_x, expected = persisted_classification_run
    loaded_metadata, artifact = runs.load_artifact(run_id)
    assert len(metadata["dataset_sha256"]) == 64
    assert loaded_metadata["transformed_feature_mapping"] == {"signal": ["signal"], "segment": ["segment"], "noise": ["noise"]}
    np.testing.assert_allclose(artifact["pipeline"].predict(evaluation_x), expected)
    assert runs.RUN_ID_PATTERN.fullmatch(run_id)
    second_result = dict(metadata["benchmark_metrics"])
    second_result["_artifact"] = artifact
    second = runs.create_run(file_name=metadata["dataset_filename"], dataset_path=tmp_path / "classification.csv", result=second_result, target=metadata["target"], test_size=.2, random_state=11)
    assert second["run_id"] != run_id
    assert (runs.RUNS_DIR / run_id / "metrics.json").exists()
    assert not list(runs.RUNS_DIR.glob(f".{run_id}-*"))
    json.loads((runs.RUNS_DIR / run_id / "metadata.json").read_text())


def test_global_local_what_if_ablation_and_stability(persisted_classification_run):
    run_id, _, _, _ = persisted_classification_run
    importance = phase3.global_importance(run_id, repeats=3)
    assert importance["features"]
    assert importance["features"][0]["feature"] in {"signal", "segment", "noise"}
    explanation = phase3.local_explanation(run_id, 0)
    assert explanation["method"].startswith("model-agnostic sampled Shapley")
    assert explanation["features"]
    assert explanation["explained_output"] == pytest.approx(explanation["baseline_output"] + sum(item["contribution"] for item in explanation["features"]) + explanation["additivity_residual"])
    assert explanation["permutations"] == phase3.LOCAL_EXPLANATION_DEFAULT_PERMUTATIONS
    assert explanation["background_rows"] == phase3.LOCAL_EXPLANATION_DEFAULT_BACKGROUND_ROWS
    assert explanation["configuration"]["training_rows"] > explanation["background_rows"]
    assert explanation["configuration"]["estimated_model_predictions"] <= phase3.LOCAL_EXPLANATION_MAX_MODEL_PREDICTIONS
    repeated = phase3.local_explanation(run_id, 0)
    assert repeated["features"] == explanation["features"]
    assert repeated["baseline_output"] == explanation["baseline_output"]
    scenario = phase3.what_if(run_id, 0, {"segment": "high"})
    assert scenario["validation_status"].startswith("valid marginal values")
    assert isinstance(scenario["empirical_support"]["within_empirical_support"], bool)
    with pytest.raises(ValueError, match="observed categories"):
        phase3.what_if(run_id, 0, {"segment": "never-seen"})
    artifact = runs.load_artifact(run_id)[1]
    upper = float(artifact["x_train"]["signal"].max())
    with pytest.raises(ValueError, match="training range"):
        phase3.what_if(run_id, 0, {"signal": upper + 1})
    with pytest.raises(ValueError, match="finite numerical"):
        phase3.what_if(run_id, 0, {"signal": "not-a-number"})
    ablation = phase3.ablation(run_id, features=["signal"], max_features=1)
    assert ablation["features"][0]["folds"] == 5
    stable = phase3.stability(run_id, repeats=2)
    assert stable["folds_evaluated"] == 2
    assert stable["pairwise_spearman_mean"] is not None
    assert stable["rank_variation"]["signal"]["std_rank"] >= 0


def test_corrupt_and_unknown_run_are_reported(persisted_classification_run):
    run_id, _, _, _ = persisted_classification_run
    with pytest.raises(ValueError):
        runs.load_metadata("not-a-valid-run-id")
    (runs.RUNS_DIR / run_id / "model.joblib").write_bytes(b"broken")
    with pytest.raises(RuntimeError, match="corrupted"):
        runs.load_artifact(run_id)


def test_phase3_api_json_responses(persisted_classification_run):
    from fastapi.encoders import jsonable_encoder
    from fastapi import HTTPException
    from backend.app.api import routes
    run_id, _, _, _ = persisted_classification_run
    summary = routes.phase3_summary(run_id)
    importance = routes.phase3_global_importance(run_id, repeats=2)
    default_request = routes.LocalExplanationRequest(row_index=0)
    assert default_request.permutations == phase3.LOCAL_EXPLANATION_DEFAULT_PERMUTATIONS
    assert default_request.background_rows == phase3.LOCAL_EXPLANATION_DEFAULT_BACKGROUND_ROWS
    local = routes.phase3_local_explanation(run_id, routes.LocalExplanationRequest(row_index=0, permutations=4, background_rows=2))
    json.dumps(jsonable_encoder({"summary": summary, "importance": importance, "local": local}))
    with pytest.raises(HTTPException) as oversized:
        routes.phase3_local_explanation(
            run_id,
            routes.LocalExplanationRequest(row_index=0, permutations=128, background_rows=64),
        )
    assert oversized.value.status_code == 422
    assert "model predictions" in oversized.value.detail
    assert "per-request limit of 5,000" in oversized.value.detail
    assert "Try " in oversized.value.detail
    with pytest.raises(HTTPException) as unknown:
        routes.phase3_summary("not-a-run")
    assert unknown.value.status_code == 422
    with pytest.raises(HTTPException) as missing:
        routes.phase3_summary("0" * 32)
    assert missing.value.status_code == 404
    with pytest.raises(HTTPException) as invalid_row:
        routes.phase3_local_explanation(run_id, routes.LocalExplanationRequest(row_index=1000))
    assert invalid_row.value.status_code == 422


def test_local_explanation_reports_bounded_background_sampling(persisted_classification_run):
    run_id, _, _, _ = persisted_classification_run
    explanation = phase3.local_explanation(run_id, 0, permutations=4, background_rows=64, seed=9)
    configuration = explanation["configuration"]
    assert configuration["training_rows"] == 80
    assert configuration["background_rows"] == 64
    assert configuration["background_rows"] < configuration["training_rows"]
    assert configuration["seed"] == 9
    assert configuration["background_sampling"] == "uniform sample without replacement from training rows"


@pytest.mark.parametrize("problem_type", ["classification", "regression"])
def test_phase2_api_persists_and_returns_phase3_run_id(tmp_path, monkeypatch, problem_type):
    from fastapi.testclient import TestClient
    from backend.app.api import routes
    from backend.app.main import app

    rng = np.random.default_rng(321)
    signal = rng.normal(size=120)
    if problem_type == "classification":
        target = (signal > 0).astype(int)
    else:
        target = 7 + 2.5 * signal + rng.normal(scale=.2, size=len(signal))
    frame = pd.DataFrame({"signal": signal, "noise": rng.normal(size=len(signal)), "target": target})
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    source = dataset_dir / f"{problem_type}.csv"
    frame.to_csv(source, index=False)
    monkeypatch.setattr(routes, "DATASET_DIR", dataset_dir)
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")

    client = TestClient(app)
    http_response = client.post("/phase2/analyze", params={"file_name": source.name, "target": "target", "random_state": 37})
    assert http_response.status_code == 200
    response = http_response.json()

    run_id = response["run_id"]
    assert response["status"] == "complete"
    assert runs.RUN_ID_PATTERN.fullmatch(run_id)
    metadata, artifact = runs.load_artifact(run_id)
    assert metadata["run_id"] == run_id
    assert metadata["problem_type"] == response["problem_type"]["problem_type"]
    assert artifact["pipeline"].predict(artifact["x_test"]).shape[0] == len(artifact["y_test"])
    summary_response = client.get(f"/phase3/{run_id}/summary")
    assert summary_response.status_code == 200
    assert summary_response.json()["run_id"] == run_id


@pytest.mark.parametrize("persisted_id", [None, "not-a-valid-run-id"])
def test_phase2_rejects_missing_or_invalid_persisted_run_id(tmp_path, monkeypatch, persisted_id):
    from fastapi import HTTPException
    from backend.app.api import routes

    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    source = dataset_dir / "stub.csv"
    source.write_text("target\n1\n", encoding="utf-8")
    monkeypatch.setattr(routes, "DATASET_DIR", dataset_dir)
    monkeypatch.setattr(routes, "run_benchmark", lambda *args, **kwargs: {"status": "complete", "selected_target": "target", "_artifact": {"pipeline": object()}})

    def fake_create_run(**kwargs):
        kwargs["result"].pop("_artifact")
        return {"run_id": persisted_id}

    monkeypatch.setattr(routes, "create_run", fake_create_run)
    with pytest.raises(HTTPException) as exc:
        routes.analyze_phase2(source.name, target="target")
    assert exc.value.status_code == 500


def test_phase2_rejects_complete_benchmark_without_persistable_artifact(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from backend.app.api import routes

    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    (dataset_dir / "no-artifact.csv").write_text("target\n1\n", encoding="utf-8")
    monkeypatch.setattr(routes, "DATASET_DIR", dataset_dir)
    monkeypatch.setattr(routes, "run_benchmark", lambda *args, **kwargs: {"status": "complete", "selected_target": "target"})
    with pytest.raises(HTTPException, match="completed without a fitted artifact") as exc:
        routes.analyze_phase2("no-artifact.csv", target="target")
    assert exc.value.status_code == 500


def test_regression_explanations_and_decision_analysis(tmp_path, monkeypatch):
    rng = np.random.default_rng(81)
    n = 90
    signal = rng.normal(size=n)
    frame = pd.DataFrame({"signal": signal, "segment": np.where(signal > 0, "high", "low"), "noise": rng.normal(size=n), "event_date": pd.date_range("2021-01-01", periods=n, freq="D").astype(str), "revenue": 12 + 3 * signal + rng.normal(scale=.1, size=n)})
    source = tmp_path / "regression.csv"
    frame.to_csv(source, index=False)
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "regression-runs")
    result = run_benchmark(frame, "revenue", random_state=19, include_artifacts=True)
    assert result["problem_type"]["problem_type"] == "regression"
    metadata = runs.create_run(file_name=source.name, dataset_path=source, result=result, target="revenue", test_size=.2, random_state=19)
    run_id = metadata["run_id"]

    global_result = phase3.global_importance(run_id, repeats=2)
    assert global_result["metric"] == "neg_root_mean_squared_error"
    local = phase3.local_explanation(run_id, 0, permutations=4, background_rows=2)
    assert isinstance(local["prediction"], float)
    assert local["class_probabilities"] is None
    artifact = runs.load_artifact(run_id)[1]
    in_range = float(artifact["x_train"]["signal"].median())
    scenario = phase3.what_if(run_id, 0, {"signal": in_range})
    assert isinstance(scenario["prediction_difference"], float)
    date_scenario = phase3.what_if(run_id, 0, {"event_date": "2024-02-29"})
    assert date_scenario["original_input"]["event_date"] != date_scenario["modified_input"]["event_date"]
    assert date_scenario["modified_input"]["event_date"] == "2024-02-29"
    assert date_scenario["modified_prediction"] == pytest.approx(
        artifact["pipeline"].predict(pd.DataFrame([{
            **artifact["x_test"].iloc[0].to_dict(),
            "event_date_year": 2024,
            "event_date_month": 2,
            "event_date_day": 29,
            "event_date_day_of_week": 3,
        }], columns=artifact["x_test"].columns))[0]
    )
    with pytest.raises(ValueError, match="valid date"):
        phase3.what_if(run_id, 0, {"event_date": "not-a-date"})
    with pytest.raises(ValueError, match="excluded or unavailable"):
        phase3.what_if(run_id, 0, {"event_date_year": 2024})
    assert phase3.ablation(run_id, features=["signal"], max_features=1)["features"][0]["folds"] == 5
    assert phase3.stability(run_id, repeats=2)["folds_evaluated"] == 2
    from fastapi.encoders import jsonable_encoder
    from backend.app.api import routes
    response = routes.phase3_global_importance(run_id, repeats=2)
    local_response = routes.phase3_local_explanation(run_id, routes.LocalExplanationRequest(row_index=0, permutations=4, background_rows=2))
    scenario_response = routes.phase3_what_if(run_id, routes.WhatIfRequest(row_index=0, changes={"event_date": "2024-02-29"}))
    json.dumps(jsonable_encoder({"global": response, "local": local_response, "what_if": scenario_response}))


def test_multiclass_local_explanation_reports_all_class_probabilities(tmp_path, monkeypatch):
    rng = np.random.default_rng(92)
    signal = rng.normal(size=150)
    target = np.where(signal < -.55, "low", np.where(signal > .55, "high", "middle"))
    frame = pd.DataFrame({"signal": signal, "noise": rng.normal(size=len(signal)), "Outcome": target})
    source = tmp_path / "multiclass.csv"
    frame.to_csv(source, index=False)
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "multiclass-runs")
    result = run_benchmark(frame, "Outcome", random_state=13, include_artifacts=True)
    assert result["problem_type"]["problem_type"] == "multiclass_classification"
    metadata = runs.create_run(file_name=source.name, dataset_path=source, result=result, target="Outcome", test_size=.2, random_state=13)
    explanation = phase3.local_explanation(metadata["run_id"], 0, permutations=4, background_rows=2)
    assert set(explanation["class_probabilities"]) == {"low", "middle", "high"}
    assert explanation["explained_class"] == explanation["prediction"]


def test_unsupported_classifier_explanation_method_is_reported(persisted_classification_run, monkeypatch):
    run_id, metadata, _, _ = persisted_classification_run
    artifact = runs.load_artifact(run_id)[1]

    class PredictOnly:
        classes_ = np.array([0, 1])

        def predict(self, _x):
            return np.array([0])

    artifact["pipeline"] = PredictOnly()
    monkeypatch.setattr(phase3, "load_artifact", lambda _run_id: (metadata, artifact))
    with pytest.raises(NotImplementedError, match="does not support probability explanations"):
        phase3.local_explanation(run_id, 0, permutations=4, background_rows=2)


def test_research_synthetic_suite_is_seeded_and_covers_known_properties():
    suite = build_synthetic_suite(rows=300, seed=31)
    same = build_synthetic_suite(rows=300, seed=31)
    assert set(suite) == {"strong_signal", "weak_signal", "correlated_redundant", "nonlinear", "irrelevant_noise", "categorical_signal", "missing_values", "misleading_target_proxy"}
    for name in suite:
        pd.testing.assert_frame_equal(suite[name], same[name])
        assert suite[name]["Outcome"].nunique() == 2
    correlated = suite["correlated_redundant"].corr(numeric_only=True).loc["driver", "redundant_proxy"]
    assert correlated > .99
    assert suite["missing_values"]["signal"].isna().any()
    assert suite["misleading_target_proxy"]["target_proxy"].corr(suite["misleading_target_proxy"]["Outcome"]) > .8
    with pytest.raises(ValueError, match="100 rows"):
        build_synthetic_suite(rows=50)
