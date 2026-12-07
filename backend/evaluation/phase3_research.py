"""Run a reproducible Phase 3 experiment suite over known synthetic signals."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.ingestion.loader import load_dataset
from backend.app.ml.benchmark import run_benchmark
from backend.app.ml.phase3 import ablation, global_importance, local_explanation, stability, what_if
from backend.app.ml.research import build_synthetic_suite
from backend.app.ml.runs import create_run, load_artifact


def run_suite(*, rows: int = 400, seed: int = 42) -> dict[str, Any]:
    results = []
    for name, frame in build_synthetic_suite(rows=rows, seed=seed).items():
        with tempfile.TemporaryDirectory(prefix="dataforge-phase3-") as directory:
            source = Path(directory) / f"{name}.csv"
            frame.to_csv(source, index=False)
            dataset = load_dataset(source)["dataframe"]
            tracemalloc.start()
            tracemalloc.reset_peak()
            started = time.perf_counter()
            benchmark = run_benchmark(dataset, target="Outcome", random_state=seed, include_artifacts=True)
            benchmark_seconds = time.perf_counter() - started
            if benchmark.get("status") != "complete":
                tracemalloc.stop()
                results.append({"scenario": name, "status": "failed", "message": benchmark.get("message", "Benchmark did not complete")})
                continue
            baseline = next(model["cross_validation"] for model in benchmark["models"] if model["model"] == benchmark["best_model"])
            run = create_run(file_name=source.name, dataset_path=source, result=benchmark, target="Outcome", test_size=.2, random_state=seed)
            explanation_started = time.perf_counter()
            importance = global_importance(run["run_id"], repeats=5, seed=seed)
            local = local_explanation(run["run_id"], row_index=0, permutations=8, background_rows=12, seed=seed)
            ablation_result = ablation(run["run_id"], features=[item["feature"] for item in importance["features"][:2]], max_features=2)
            _, saved = load_artifact(run["run_id"])
            x_train, x_test = saved["x_train"], saved["x_test"]
            scenario_change = None
            for feature, fields in run["transformed_feature_mapping"].items():
                if len(fields) != 1:
                    continue
                column = fields[0]
                values = x_train[column]
                if values.empty:
                    continue
                if __import__("pandas").api.types.is_numeric_dtype(values):
                    current = x_test.iloc[0][column]
                    candidate = float(values.median())
                    if pd.isna(current) or candidate != float(current):
                        scenario_change = {feature: candidate}
                        break
                    alternate = float(values.min()) if candidate != float(values.min()) else float(values.max())
                    if alternate != float(current):
                        scenario_change = {feature: alternate}
                        break
                else:
                    choices = [value for value in values.dropna().unique().tolist() if value != x_test.iloc[0][column]]
                    if choices:
                        scenario_change = {feature: choices[0]}
                        break
            scenario_result = what_if(run["run_id"], row_index=0, changes=scenario_change) if scenario_change else None
            stability_result = stability(run["run_id"], repeats=3, top_k=5, seed=seed)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            results.append({
                "scenario": name,
                "status": "complete",
                "run_id": run["run_id"],
                "selected_model": run["selected_model"],
                "problem_type": run["problem_type"],
                "primary_cv_metric": baseline,
                "benchmark_seconds": round(benchmark_seconds, 6),
                "explanation_analysis_seconds": round(time.perf_counter() - explanation_started, 6),
                "python_tracemalloc_peak_bytes": peak_bytes,
                "global_importance": importance["features"],
                "local_additivity_residual": local["additivity_residual"],
                "local_explanation_seconds": local["computation_seconds"],
                "what_if": {key: scenario_result[key] for key in ("changed_features", "prediction_difference", "difference_semantics", "validation_status", "empirical_support")} if scenario_result else None,
                "feature_ablation": ablation_result["features"],
                "stability": {key: stability_result[key] for key in ("folds_evaluated", "pairwise_spearman_mean", "pairwise_spearman_std", "top_k_overlap_mean", "top_k_overlap_std")},
            })
    return {"methodology": {"dataset_rows": rows, "seed": seed, "scenarios": len(results), "primary_evaluation": "selected baseline cross-validation metric", "global_importance": "5-repeat grouped permutation on held-out rows", "local_explanation": "sampled Shapley estimator with 12 training background rows and 8 permutations", "what_if": "one valid univariate scenario per dataset where an editable feature is available", "ablation": "selected model configuration, matched folds, first two ranked features", "stability": "grouped permutation rankings across 3 matched folds", "memory": "Python tracemalloc peak only; native library allocations are not included", "limitations": ["Synthetic results validate code paths and known data-generating properties, not real-world generalization.", "The benchmark's pre-split feature exclusion and test-set exploration limitations still apply."]}, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("reports/phase3_research_results.json"))
    args = parser.parse_args()
    report = run_suite(rows=args.rows, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {len(report['results'])} scenario results to {args.output}")


if __name__ == "__main__":
    main()
