"""Run reproducible explainability benchmarks on scikit-learn's built-in datasets."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer, load_diabetes

from backend.app.ml.benchmark import run_benchmark
from backend.app.ml.phase3 import global_importance, stability
from backend.app.ml import runs
from backend.app.ml.runs import create_run


SEED = 42


def public_datasets() -> dict[str, tuple[pd.DataFrame, str, str]]:
    """Return local sklearn dataset frames with explicit targets and source IDs."""
    cancer = load_breast_cancer(as_frame=True)
    cancer_frame = cancer.data.copy()
    cancer_frame["target"] = cancer.target
    diabetes = load_diabetes(as_frame=True)
    diabetes_frame = diabetes.data.copy()
    diabetes_frame["target"] = diabetes.target
    return {
        "sklearn_breast_cancer": (cancer_frame, "target", "sklearn.datasets.load_breast_cancer"),
        "sklearn_diabetes": (diabetes_frame, "target", "sklearn.datasets.load_diabetes"),
    }


def run_public_suite(*, seed: int = SEED) -> dict[str, Any]:
    """Evaluate the current pipeline; no network access or downloaded data is used."""
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="dataforge-public-benchmark-") as directory:
        base = Path(directory)
        previous_runs_dir = runs.RUNS_DIR
        runs.RUNS_DIR = base / "runs"
        try:
            for name, (frame, target, source_id) in public_datasets().items():
                dataset_path = base / f"{name}.csv"
                frame.to_csv(dataset_path, index=False)
                started = time.perf_counter()
                benchmark = run_benchmark(frame, target=target, random_state=seed, cv_folds=5, include_artifacts=True)
                benchmark_seconds = time.perf_counter() - started
                if benchmark.get("status") != "complete":
                    results.append({"dataset": name, "source": source_id, "status": "failed", "message": benchmark.get("message", "Benchmark did not complete"), "benchmark_seconds": benchmark_seconds})
                    continue
                run = create_run(file_name=dataset_path.name, dataset_path=dataset_path, result=benchmark, target=target, test_size=.2, random_state=seed)
                explanation_started = time.perf_counter()
                importance = global_importance(run["run_id"], repeats=5, seed=seed)
                explanation_stability = stability(run["run_id"], repeats=3, top_k=5, seed=seed)
                results.append({
                    "dataset": name,
                    "source": source_id,
                    "rows": int(len(frame)),
                    "features": int(len(frame.columns) - 1),
                    "target": target,
                    "status": "complete",
                    "seed": seed,
                    "selected_model": run["selected_model"],
                    "problem_type": run["problem_type"],
                    "test_metrics": next(model["test_metrics"] for model in run["benchmark_metrics"]["models"] if model["model"] == run["selected_model"]),
                    "cross_validation": next(model["cross_validation"] for model in run["benchmark_metrics"]["models"] if model["model"] == run["selected_model"]),
                    "global_feature_importance": importance["features"],
                    "explanation_stability": {key: explanation_stability[key] for key in ("folds_evaluated", "pairwise_spearman_mean", "pairwise_spearman_std", "top_k_overlap_mean", "top_k_overlap_std", "rank_variation")},
                    "runtime_seconds": {"benchmark_including_model_selection": round(benchmark_seconds, 6), "global_importance_and_stability": round(time.perf_counter() - explanation_started, 6), "global_importance": importance["computation_seconds"], "stability": explanation_stability["computation_seconds"]},
                    "dataset_sha256": run["dataset_sha256"],
                })
        finally:
            runs.RUNS_DIR = previous_runs_dir
    return {
        "schema_version": 1,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "methodology": {
            "seed": seed,
            "datasets": "scikit-learn built-in breast cancer classification and diabetes regression datasets; loaded locally without external downloads",
            "split": "80/20 held-out test split, random_state=seed; classification is stratified",
            "preprocessing": "DataForge's existing train-only median imputation and standard scaling for numeric features; most-frequent imputation and one-hot encoding for categorical features",
            "model_selection": "Existing three baseline model families selected using 5-fold shuffled cross-validation on training rows; test metrics reported only for selected model",
            "global_importance": "5-repeat grouped permutation importance on held-out test rows using weighted F1 for classification and negative RMSE scoring for regression",
            "explanation_stability": "Grouped permutation feature rankings across 3 matched validation folds; reports pairwise Spearman rank correlation, top-5 overlap, and per-feature rank variation",
            "runtime": "Wall-clock seconds measured in-process; machine, OS, BLAS/OpenMP runtime, and current software versions affect timings",
            "limitations": [
                "These are small, curated teaching datasets; they do not represent the range, scale, drift, missingness, or data collection issues of production datasets.",
                "Results are one seeded split and one benchmark configuration, not evidence of generalization to all real-world datasets.",
                "Permutation importance and rank stability are model- and sample-dependent; correlation can redistribute feature importance.",
                "The diabetes dataset has only 442 rows; performance and explanation estimates have substantial sampling uncertainty.",
            ],
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=Path("reports/phase3_public_benchmarks.json"))
    args = parser.parse_args()
    report = run_public_suite(seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {len(report['results'])} public dataset results to {args.output}")


if __name__ == "__main__":
    main()
