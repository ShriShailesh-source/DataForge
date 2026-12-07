"""Explainability and decision-analysis operations over persisted Phase 2 runs."""
from __future__ import annotations

from itertools import combinations
from time import perf_counter
from typing import Any
from datetime import date, datetime

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.app.ml.benchmark import derive_datetime_features
from backend.app.ml.runs import load_artifact


def what_if_schema(run_id: str) -> dict[str, Any]:
    """Expose editable input domains from the selected saved run only."""
    metadata, artifact = load_artifact(run_id)
    frame = artifact["x_train_original"]
    features = []
    for name in frame.columns:
        series = frame[name].dropna()
        if pd.api.types.is_bool_dtype(frame[name]):
            features.append({"name": str(name), "type": "boolean", "values": [False, True]})
        elif pd.api.types.is_numeric_dtype(frame[name]):
            features.append({"name": str(name), "type": "numeric", "min": float(series.min()) if len(series) else None, "max": float(series.max()) if len(series) else None, "median": float(series.median()) if len(series) else None})
        elif pd.api.types.is_datetime64_any_dtype(frame[name]) or "date" in str(name).lower() or "time" in str(name).lower():
            features.append({"name": str(name), "type": "date", "values": sorted(series.astype(str).unique().tolist())[:100]})
        else:
            features.append({"name": str(name), "type": "categorical", "values": sorted(series.astype(str).unique().tolist())[:100]})
    return {"run_id": metadata["run_id"], "dataset_filename": metadata["dataset_filename"], "target": metadata["target"], "problem_type": metadata["problem_type"], "features": features}

LIMITATIONS = [
    "Feature contributions describe this fitted model, not causal effects.",
    "Correlated features can share or distort importance.",
]
LOCAL_EXPLANATION_DEFAULT_PERMUTATIONS = 16
LOCAL_EXPLANATION_MIN_PERMUTATIONS = 4
LOCAL_EXPLANATION_MAX_PERMUTATIONS = 128
LOCAL_EXPLANATION_DEFAULT_BACKGROUND_ROWS = 16
LOCAL_EXPLANATION_MIN_BACKGROUND_ROWS = 2
LOCAL_EXPLANATION_MAX_BACKGROUND_ROWS = 64
LOCAL_EXPLANATION_MAX_MODEL_PREDICTIONS = 5000


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, (pd.Timestamp, datetime, date)): return value.isoformat()
    if value is None or (np.isscalar(value) and pd.isna(value)): return None
    return value


def _problem(metadata: dict[str, Any]) -> bool:
    return metadata["problem_type"] in {"binary_classification", "multiclass_classification"}


def _scoring(metadata: dict[str, Any]) -> str:
    return "f1_weighted" if _problem(metadata) else "neg_root_mean_squared_error"


def _groups(metadata: dict[str, Any], columns: list[str]) -> dict[str, list[str]]:
    mapping = metadata.get("transformed_feature_mapping", {})
    return {str(name): [col for col in fields if col in columns] for name, fields in mapping.items() if any(col in columns for col in fields)}


def _support_diagnostic(training: pd.DataFrame, scenario: pd.DataFrame) -> dict[str, Any]:
    """Flag unusual joint input combinations using a sampled nearest-neighbour reference."""
    sample = training.sample(n=min(128, len(training)), random_state=42).reset_index(drop=True)
    numeric = [column for column in sample if pd.api.types.is_numeric_dtype(sample[column])]
    categorical = [column for column in sample if column not in numeric]
    dimensions = len(numeric) + len(categorical)
    pairwise_squared = np.zeros((len(sample), len(sample)), dtype=float)
    scenario_squared = np.zeros(len(sample), dtype=float)
    for column in numeric:
        series = sample[column].astype(float)
        median = float(series.median())
        scale = float(series.quantile(.75) - series.quantile(.25))
        if not np.isfinite(scale) or scale <= 0:
            scale = float(series.std())
        scale = scale if np.isfinite(scale) and scale > 0 else 1.0
        values = series.fillna(median).to_numpy(dtype=float)
        delta = (values[:, None] - values[None, :]) / scale
        pairwise_squared += delta * delta
        scenario_value = scenario.iloc[0][column]
        scenario_value = median if pd.isna(scenario_value) else float(scenario_value)
        scenario_delta = (values - scenario_value) / scale
        scenario_squared += scenario_delta * scenario_delta
    for column in categorical:
        values = sample[column].map(lambda value: "<missing>" if pd.isna(value) else str(value)).to_numpy()
        delta = values[:, None] != values[None, :]
        pairwise_squared += delta
        scenario_value = scenario.iloc[0][column]
        scenario_value = "<missing>" if pd.isna(scenario_value) else str(scenario_value)
        scenario_squared += values != scenario_value
    if dimensions:
        pairwise = np.sqrt(pairwise_squared / dimensions)
        np.fill_diagonal(pairwise, np.inf)
        sample_distances = pairwise.min(axis=1)
        threshold = float(np.quantile(sample_distances, .95))
        nearest_scenario = float(np.sqrt(scenario_squared / dimensions).min())
    else:
        threshold = nearest_scenario = 0.0
    within = nearest_scenario <= threshold
    return {"within_empirical_support": bool(within), "nearest_reference_distance": nearest_scenario, "reference_95th_percentile_nearest_neighbour_distance": threshold, "reference_rows": len(sample), "features_evaluated": dimensions, "method": "95th percentile of sampled leave-one-out nearest-neighbour distances; numeric features scaled by training IQR"}


def _score(pipeline: Any, x: pd.DataFrame, y: pd.Series, scoring: str) -> float:
    return float(get_scorer(scoring)(pipeline, x, y))


def _group_permutation(pipeline: Any, x: pd.DataFrame, y: pd.Series, groups: dict[str, list[str]], scoring: str, repeats: int, seed: int) -> dict[str, dict[str, float]]:
    baseline = _score(pipeline, x, y, scoring)
    rng = np.random.default_rng(seed)
    output: dict[str, dict[str, float]] = {}
    for name, columns in groups.items():
        values = []
        for _ in range(repeats):
            order = rng.permutation(len(x))
            changed = x.copy()
            changed.loc[:, columns] = x.iloc[order][columns].to_numpy()
            values.append(baseline - _score(pipeline, changed, y, scoring))
        output[name] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
    return output


def global_importance(run_id: str, *, repeats: int = 10, seed: int = 42) -> dict[str, Any]:
    if not 1 <= repeats <= 50:
        raise ValueError("repeats must be between 1 and 50")
    metadata, artifact = load_artifact(run_id)
    start = perf_counter()
    x, y = artifact["x_test"], artifact["y_test"]
    scoring = _scoring(metadata)
    groups = _groups(metadata, list(x.columns))
    if len(groups) > 200: raise ValueError("Global importance is limited to 200 original feature groups per request")
    results = _group_permutation(artifact["pipeline"], x, y, groups, scoring, repeats, seed)
    ranking = [{"feature": name, **scores} for name, scores in results.items()]
    ranking.sort(key=lambda item: item["mean"], reverse=True)
    for rank, item in enumerate(ranking, start=1): item["rank"] = rank
    return {"run_id": run_id, "method": "held-out grouped permutation importance", "metric": scoring, "evaluation_rows": len(x), "repeats": repeats, "seed": seed, "features": ranking, "computation_seconds": round(perf_counter() - start, 6), "interpretation": "Importance is the decrease in held-out score after permuting the original feature group.", "limitations": LIMITATIONS}


def _outputs(pipeline: Any, x: pd.DataFrame, classification: bool, class_index: int | None = None) -> np.ndarray:
    if classification:
        if not hasattr(pipeline, "predict_proba"):
            raise NotImplementedError("The selected model does not expose class probabilities for local explanation.")
        probabilities = np.asarray(pipeline.predict_proba(x))
        if probabilities.ndim != 2:
            raise NotImplementedError("The model returned an unsupported probability structure.")
        return probabilities[:, class_index]
    return np.asarray(pipeline.predict(x), dtype=float).reshape(-1)


def local_explanation(
    run_id: str,
    row_index: int,
    *,
    permutations: int = LOCAL_EXPLANATION_DEFAULT_PERMUTATIONS,
    background_rows: int = LOCAL_EXPLANATION_DEFAULT_BACKGROUND_ROWS,
    seed: int = 42,
) -> dict[str, Any]:
    if not LOCAL_EXPLANATION_MIN_PERMUTATIONS <= permutations <= LOCAL_EXPLANATION_MAX_PERMUTATIONS:
        raise ValueError(
            f"permutations must be between {LOCAL_EXPLANATION_MIN_PERMUTATIONS} and {LOCAL_EXPLANATION_MAX_PERMUTATIONS}"
        )
    if not LOCAL_EXPLANATION_MIN_BACKGROUND_ROWS <= background_rows <= LOCAL_EXPLANATION_MAX_BACKGROUND_ROWS:
        raise ValueError(
            f"background_rows must be between {LOCAL_EXPLANATION_MIN_BACKGROUND_ROWS} and {LOCAL_EXPLANATION_MAX_BACKGROUND_ROWS}"
        )
    metadata, artifact = load_artifact(run_id)
    x_eval = artifact["x_test"]
    if not 0 <= row_index < len(x_eval): raise IndexError("row_index is outside the held-out evaluation rows")
    x_train = artifact["x_train"]
    if x_train.empty:
        raise ValueError("The saved run has no training rows available for local explanations")
    row = x_eval.iloc[[row_index]].copy()
    groups = _groups(metadata, list(row.columns))
    if not groups:
        raise ValueError("The saved run has no explainable original feature groups")
    sampled_background_rows = min(background_rows, len(x_train))
    estimated_model_predictions = sampled_background_rows * (1 + len(groups) * permutations) + 1
    if estimated_model_predictions > LOCAL_EXPLANATION_MAX_MODEL_PREDICTIONS:
        max_permutations = min(
            LOCAL_EXPLANATION_MAX_PERMUTATIONS,
            ((LOCAL_EXPLANATION_MAX_MODEL_PREDICTIONS - 1) // sampled_background_rows - 1) // len(groups),
        )
        max_background_rows = min(
            LOCAL_EXPLANATION_MAX_BACKGROUND_ROWS,
            (LOCAL_EXPLANATION_MAX_MODEL_PREDICTIONS - 1) // (1 + len(groups) * permutations),
        )
        recommendations = []
        if max_permutations >= LOCAL_EXPLANATION_MIN_PERMUTATIONS:
            recommendations.append(
                f"permutations <= {max_permutations} with {sampled_background_rows} background rows"
            )
        if max_background_rows >= LOCAL_EXPLANATION_MIN_BACKGROUND_ROWS:
            recommendations.append(
                f"background_rows <= {max_background_rows} with {permutations} permutations"
            )
        guidance = (
            f"Try {' or '.join(recommendations)}."
            if recommendations
            else "This run has too many feature groups for the minimum supported settings."
        )
        raise ValueError(
            f"Local explanation estimates {estimated_model_predictions:,} model predictions, exceeding the "
            f"per-request limit of {LOCAL_EXPLANATION_MAX_MODEL_PREDICTIONS:,} for {len(groups)} feature groups. {guidance}"
        )

    start = perf_counter()
    pipeline = artifact["pipeline"]
    classification = _problem(metadata)
    if classification:
        if not hasattr(pipeline, "predict_proba"): raise NotImplementedError("Selected model does not support probability explanations.")
        classes = [str(item) for item in pipeline.classes_]
        probabilities = np.asarray(pipeline.predict_proba(row))[0]
        class_index = int(np.argmax(probabilities))
        predicted = classes[class_index]
        predicted_output = float(probabilities[class_index])
        output_scale = "probability of selected predicted class"
    else:
        class_index = None
        classes = []
        predicted = float(pipeline.predict(row)[0])
        predicted_output = predicted
        output_scale = "model prediction"

    background = x_train.sample(n=sampled_background_rows, random_state=seed)
    rng = np.random.default_rng(seed)
    contributions = {name: [] for name in groups}
    baselines = []
    for _, base in background.iterrows():
        baseline_row = pd.DataFrame([base.to_dict()], columns=background.columns)
        baseline = float(_outputs(pipeline, baseline_row, classification, class_index)[0])
        baselines.append(baseline)
        for _ in range(permutations):
            order = list(groups)
            rng.shuffle(order)
            current = baseline_row.copy()
            before = baseline
            for feature in order:
                fields = groups[feature]
                for field in fields:
                    current[field] = row.iloc[0][field]
                after = float(_outputs(pipeline, current, classification, class_index)[0])
                contributions[feature].append(after - before)
                before = after
    baseline_output = float(np.mean(baselines))
    feature_values = []
    for name, values in contributions.items():
        feature_values.append({"feature": name, "value": _json_scalar(row.iloc[0][groups[name][0]]) if len(groups[name]) == 1 else "derived date features", "contribution": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0})
    feature_values.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return {
        "run_id": run_id,
        "row_index": row_index,
        "method": "model-agnostic sampled Shapley values over original feature groups",
        "model": metadata["selected_model"],
        "target": metadata["target"],
        "problem_type": metadata["problem_type"],
        "prediction": predicted,
        "class_probabilities": {name: float(probabilities[i]) for i, name in enumerate(classes)} if classification else None,
        "explained_class": predicted if classification else None,
        "output_scale": output_scale,
        "baseline_output": baseline_output,
        "explained_output": predicted_output,
        "additivity_residual": predicted_output - (baseline_output + sum(item["contribution"] for item in feature_values)),
        "features": feature_values,
        "permutations": permutations,
        "background_rows": len(background),
        "computation_seconds": round(perf_counter() - start, 6),
        "configuration": {
            "permutations": permutations,
            "requested_background_rows": background_rows,
            "background_rows": len(background),
            "training_rows": len(x_train),
            "feature_groups": len(groups),
            "estimated_model_predictions": estimated_model_predictions,
            "maximum_model_predictions": LOCAL_EXPLANATION_MAX_MODEL_PREDICTIONS,
            "seed": seed,
            "background_sampling": "uniform sample without replacement from training rows",
        },
        "limitations": LIMITATIONS + ["Sampled Shapley values depend on the training-background sample and feature dependence assumptions."],
    }


def what_if(run_id: str, row_index: int, changes: dict[str, Any]) -> dict[str, Any]:
    metadata, artifact = load_artifact(run_id)
    x_test = artifact["x_test"]
    if not 0 <= row_index < len(x_test): raise IndexError("row_index is outside the held-out evaluation rows")
    if not changes: raise ValueError("At least one feature change is required")
    groups = metadata.get("transformed_feature_mapping", {})
    if len(groups) > 200: raise ValueError("What-if support checks are limited to 200 original feature groups per request")
    x0 = x_test.iloc[[row_index]].copy()
    x1 = x0.copy()
    original_rows = artifact.get("x_test_original")
    if original_rows is not None:
        original_input = original_rows.iloc[[row_index]].copy()
    else:
        # Older Phase 3 artifacts contain only engineered model inputs.
        original_input = x0.copy()
    modified_input = original_input.copy()
    train = artifact["x_train"]
    for name, value in changes.items():
        if name not in groups: raise ValueError(f"Feature '{name}' is excluded or unavailable for scenarios")
        fields = groups[name]
        is_datetime = len(fields) == 4 and fields == [f"{name}_{part}" for part in ("year", "month", "day", "day_of_week")]
        if is_datetime:
            if isinstance(value, bool) or not isinstance(value, (str, date, datetime, pd.Timestamp)):
                raise ValueError(f"Date feature '{name}' requires a valid date string")
            parsed = pd.to_datetime(value, errors="coerce")
            if pd.isna(parsed):
                raise ValueError(f"Date feature '{name}' must be a valid date")
            derived = derive_datetime_features(pd.Series([parsed]), name)
            x1.loc[:, fields] = derived.loc[:, fields].to_numpy()
            if name not in modified_input.columns:
                raise ValueError(f"Original date input '{name}' is unavailable for scenarios")
            modified_input.loc[:, name] = value
            continue
        if len(fields) != 1: raise ValueError(f"Feature '{name}' cannot be edited as a single input")
        column = fields[0]
        if column not in x1: raise ValueError(f"Feature '{name}' is unavailable in the fitted pipeline")
        series = train[column]
        if pd.api.types.is_numeric_dtype(series):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value): raise ValueError(f"Feature '{name}' requires a finite numerical value")
            low, high = float(series.min()), float(series.max())
            if value < low or value > high: raise ValueError(f"Feature '{name}' must be within the training range [{low:g}, {high:g}]")
            x1.loc[:, column] = value
            if name in modified_input.columns: modified_input.loc[:, name] = value
        else:
            allowed = [v for v in series.dropna().unique().tolist()]
            if value not in allowed: raise ValueError(f"Feature '{name}' must be one of the observed categories")
            x1.loc[:, column] = value
            if name in modified_input.columns: modified_input.loc[:, name] = value
    pipeline = artifact["pipeline"]
    classification = _problem(metadata)
    start = perf_counter()
    support = _support_diagnostic(train, x1)
    original_prediction = pipeline.predict(x0)[0]
    changed_prediction = pipeline.predict(x1)[0]
    original_probabilities = pipeline.predict_proba(x0)[0] if classification and hasattr(pipeline, "predict_proba") else None
    changed_probabilities = pipeline.predict_proba(x1)[0] if classification and hasattr(pipeline, "predict_proba") else None
    classes = [str(item) for item in pipeline.classes_] if original_probabilities is not None else []
    difference = float(changed_prediction != original_prediction) if classification else float(changed_prediction - original_prediction)
    validation = "valid marginal values; scenario appears within empirical joint support" if support["within_empirical_support"] else "valid marginal values; scenario appears outside empirical joint support and should be interpreted cautiously"
    return {"run_id": run_id, "row_index": row_index, "original_input": {key: _json_scalar(value) for key, value in original_input.iloc[0].to_dict().items()}, "modified_input": {key: _json_scalar(value) for key, value in modified_input.iloc[0].to_dict().items()}, "changed_features": list(changes), "original_prediction": _json_scalar(original_prediction), "modified_prediction": _json_scalar(changed_prediction), "prediction_difference": difference, "difference_semantics": "class changed (0/1)" if classification else "modified minus original prediction", "original_class_probabilities": {name: float(original_probabilities[i]) for i, name in enumerate(classes)} if original_probabilities is not None else None, "modified_class_probabilities": {name: float(changed_probabilities[i]) for i, name in enumerate(classes)} if changed_probabilities is not None else None, "validation_status": validation, "empirical_support": support, "computation_seconds": round(perf_counter() - start, 6), "limitations": ["This is the fitted model response to modified inputs, not a causal effect or guaranteed real-world outcome.", "Joint support is a nearest-neighbour heuristic over a bounded sample, not a domain-validity guarantee."]}


def _preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric = [column for column in x if pd.api.types.is_numeric_dtype(x[column])]
    categorical = [column for column in x if column not in numeric]
    transformers = []
    if numeric: transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]), numeric))
    if categorical: transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    return ColumnTransformer(transformers, remainder="drop")


def ablation(run_id: str, *, features: list[str] | None = None, max_features: int = 5) -> dict[str, Any]:
    if not 1 <= max_features <= 10: raise ValueError("max_features must be between 1 and 10")
    metadata, artifact = load_artifact(run_id)
    groups = metadata.get("transformed_feature_mapping", {})
    selected = features or list(groups)[:max_features]
    if len(selected) > max_features: raise ValueError(f"At most {max_features} features may be evaluated per request")
    unknown = [name for name in selected if name not in groups]
    if unknown: raise ValueError(f"Unknown or excluded features: {', '.join(unknown)}")
    start = perf_counter()
    x, y = artifact["x_train"], artifact["y_train"]
    folds = artifact["cv_splits"]
    scoring = _scoring(metadata)
    baseline_scores = cross_validate(artifact["pipeline"], x, y, cv=folds, scoring=scoring, error_score="raise")["test_score"]
    baseline = -baseline_scores if scoring.startswith("neg_") else baseline_scores
    results = []
    for feature in selected:
        removed = groups[feature]
        remaining = x.drop(columns=removed, errors="ignore")
        if remaining.empty: raise ValueError(f"Removing '{feature}' would leave no model features")
        pipe = Pipeline([("preprocess", _preprocessor(remaining)), ("model", clone(artifact["pipeline"].named_steps["model"]))])
        scores = cross_validate(pipe, remaining, y, cv=folds, scoring=scoring, error_score="raise")["test_score"]
        values = -scores if scoring.startswith("neg_") else scores
        results.append({"feature": feature, "baseline_mean": float(np.mean(baseline)), "baseline_std": float(np.std(baseline)), "ablated_mean": float(np.mean(values)), "ablated_std": float(np.std(values)), "metric_change": float(np.mean(values) - np.mean(baseline)), "folds": len(folds)})
    return {"run_id": run_id, "method": "retrain selected model configuration without original feature group", "metric": "f1_weighted (higher is better)" if _problem(metadata) else "RMSE (lower is better)", "features": results, "computation_seconds": round(perf_counter() - start, 6), "limitations": ["Measures predictive dependence under the recorded training folds and model configuration; it is not causal evidence."]}


def stability(run_id: str, *, repeats: int = 3, top_k: int = 5, seed: int = 42) -> dict[str, Any]:
    if not 2 <= repeats <= 5: raise ValueError("repeats must be between 2 and 5 folds")
    if not 1 <= top_k <= 20: raise ValueError("top_k must be between 1 and 20")
    metadata, artifact = load_artifact(run_id)
    x, y = artifact["x_train"], artifact["y_train"]
    folds = artifact["cv_splits"]
    scoring = _scoring(metadata)
    groups = _groups(metadata, list(x.columns))
    if len(groups) > 100: raise ValueError("Stability analysis is limited to 100 original feature groups per request")
    rankings = []
    start = perf_counter()
    for fold_index, (train_index, valid_index) in enumerate(folds[:repeats]):
        model = clone(artifact["pipeline"])
        model.fit(x.iloc[train_index], y.iloc[train_index])
        imp = _group_permutation(model, x.iloc[valid_index], y.iloc[valid_index], groups, scoring, repeats=3, seed=seed + fold_index)
        rankings.append([name for name, _ in sorted(imp.items(), key=lambda item: item[1]["mean"], reverse=True)])
    correlations = []
    overlaps = []
    k = min(top_k, len(groups))
    for a, b in combinations(rankings, 2):
        rank_a = {name: index for index, name in enumerate(a)}
        rank_b = {name: index for index, name in enumerate(b)}
        corr = spearmanr([rank_a[name] for name in groups], [rank_b[name] for name in groups]).statistic if len(groups) > 1 else 1.0
        correlations.append(float(corr) if np.isfinite(corr) else 0.0)
        overlaps.append(len(set(a[:k]) & set(b[:k])) / k if k else 1.0)
    rank_variation = {}
    for feature in groups:
        ranks = [ranking.index(feature) + 1 for ranking in rankings if feature in ranking]
        rank_variation[feature] = {"mean_rank": float(np.mean(ranks)), "std_rank": float(np.std(ranks))}
    return {"run_id": run_id, "method": "grouped permutation importance on matched cross-validation validation folds", "metric": scoring, "folds_evaluated": len(rankings), "repeats_per_feature_per_fold": 3, "top_k": k, "fold_rankings": rankings, "rank_variation": rank_variation, "pairwise_spearman_mean": float(np.mean(correlations)) if correlations else None, "pairwise_spearman_std": float(np.std(correlations)) if correlations else None, "top_k_overlap_mean": float(np.mean(overlaps)) if overlaps else None, "top_k_overlap_std": float(np.std(overlaps)) if overlaps else None, "computation_seconds": round(perf_counter() - start, 6), "interpretation": "Measures explanation ranking variability across fitted fold models; it is distinct from prediction accuracy.", "limitations": LIMITATIONS}
