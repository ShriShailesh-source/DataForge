import numpy as np
import pandas as pd

from backend.app.ml.benchmark import run_benchmark
from backend.app.ml.target_detection import detect_problem_type, detect_targets, identifier_reason


def test_target_detection_ranks_named_target_and_rejects_identifier():
    df = pd.DataFrame({"record_id": range(40), "Outcome": [0, 1] * 20, "age": range(40)})
    result = detect_targets(df)
    assert result["selected_target"] == "Outcome"
    assert next(c for c in result["candidates"] if c["column"] == "record_id")["rejected"]


def test_target_detection_returns_uncertainty_for_ambiguous_candidates():
    df = pd.DataFrame({"a": [0, 1] * 20, "b": [1, 0] * 20})
    result = detect_targets(df)
    assert result["selected_target"] is None
    assert result["message"] == "No sufficiently reliable target detected."


def test_numeric_classification_and_regression_problem_detection():
    assert detect_problem_type(pd.Series([0, 1] * 20))["problem_type"] == "binary_classification"
    assert detect_problem_type(pd.Series(["a", "b", "c"] * 10))["problem_type"] == "multiclass_classification"
    assert detect_problem_type(pd.Series(np.linspace(1, 100, 100)))["problem_type"] == "regression"


def test_identifier_detection_by_name_and_uuid():
    assert identifier_reason("customer_id", pd.Series(range(20)))
    assert identifier_reason("token", pd.Series([f"00000000-0000-0000-0000-{i:012d}" for i in range(20)]))


def test_classification_benchmark_categorical_missing_stratifies_and_selects_model():
    rng = np.random.default_rng(3)
    n = 120
    df = pd.DataFrame({"id": range(n), "kind": rng.choice(["red", "blue", "green"], n), "amount": rng.normal(size=n), "constant": 1, "Outcome": [0] * 90 + [1] * 30})
    df.loc[::13, "amount"] = np.nan
    out = run_benchmark(df, "Outcome")
    assert out["status"] == "complete"
    assert out["split"]["stratified"]
    assert out["class_imbalance"]["detected"]
    assert out["best_model"] in {x["model"] for x in out["models"]}
    assert all("training_metrics" in x and "cross_validation" in x and "test_metrics" in x for x in out["models"])
    assert out["feature_preparation"]["excluded_features"]["id"]
    assert out["feature_preparation"]["excluded_features"]["constant"]
    assert out["primary_metric"].startswith("f1_weighted")


def test_regression_benchmark_datetime_and_rmse_selection():
    n = 100
    df = pd.DataFrame({"x": np.arange(n, dtype=float), "when": pd.date_range("2024-01-01", periods=n), "price": np.arange(n, dtype=float) * 2 + 4})
    out = run_benchmark(df, "price")
    assert out["status"] == "complete"
    assert out["problem_type"]["problem_type"] == "regression"
    assert out["primary_metric"].startswith("rmse")
    assert any("day_of_week" in c for c in out["feature_preparation"]["features_used"])
    assert all("rmse" in x["test_metrics"] for x in out["models"])


def test_phase2_api_endpoint(tmp_path, monkeypatch):
    from backend.app.api import routes

    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    pd.DataFrame({"x": range(40), "Outcome": [0, 1] * 20}).to_csv(dataset_dir / "demo.csv", index=False)
    monkeypatch.setattr(routes, "DATASET_DIR", dataset_dir)
    monkeypatch.setattr(routes, "run_benchmark", lambda *args, **kwargs: {"status": "complete", "best_model": "test baseline", "selected_target": "Outcome", "_artifact": {}})
    def persist_stub(**kwargs):
        kwargs["result"].pop("_artifact")
        return {"run_id": "a" * 32}
    monkeypatch.setattr(routes, "create_run", persist_stub)
    response = routes.analyze_phase2(file_name="demo.csv", target="Outcome")
    assert response["status"] == "complete"
    assert response["run_id"] == "a" * 32
    assert routes.phase2_best_model(file_name="demo.csv")["best_model"] == "test baseline"
