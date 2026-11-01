from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate, train_test_split, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from backend.app.ml.target_detection import detect_problem_type, detect_targets, identifier_reason

SEED = 42


def _features(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict[str, str]]:
    x = df.drop(columns=[target]).copy()
    excluded: dict[str, str] = {}
    for col in list(x.columns):
        s = x[col]
        if s.nunique(dropna=True) <= 1:
            excluded[str(col)] = "constant feature"
            x = x.drop(columns=[col]); continue
        reason = identifier_reason(str(col), s)
        if reason:
            excluded[str(col)] = reason
            x = x.drop(columns=[col]); continue
        # Parse date strings only when most nonmissing values parse.
        if not pd.api.types.is_datetime64_any_dtype(s) and not pd.api.types.is_numeric_dtype(s):
            values = s.dropna().astype(str)
            date_named = re.search(r"date|time|created|updated|timestamp", str(col), re.I)
            date_shaped = not values.empty and values.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}").mean() >= .8
            if date_named or date_shaped:
                parsed = pd.to_datetime(s, errors="coerce")
                if parsed.notna().sum() >= max(3, int(.8 * s.notna().sum())) and s.notna().sum() > 0:
                    x[col] = parsed
        if pd.api.types.is_datetime64_any_dtype(x[col]):
            dt = pd.to_datetime(x[col], errors="coerce")
            for part in ("year", "month", "day", "day_of_week"):
                x[f"{col}_{part}"] = getattr(dt.dt, part)
            x = x.drop(columns=[col])
    return x, excluded


def run_benchmark(df: pd.DataFrame, target: str | None = None, *, test_size: float = .2, random_state: int = SEED, cv_folds: int = 5) -> dict[str, Any]:
    detection = detect_targets(df)
    target = target or detection["selected_target"]
    if not target or target not in df.columns:
        return {"status": "uncertain", "target_detection": detection, "message": detection["message"] or "Choose a valid target column.", "problem_type": None}
    y = df[target]
    problem = detect_problem_type(y)
    if problem["problem_type"] == "uncertain":
        return {"status": "uncertain", "target_detection": detection, "selected_target": target, "problem_type": problem, "message": "Problem type is uncertain; benchmarking was not run."}
    keep = y.notna()
    data = df.loc[keep].reset_index(drop=True)
    y = data[target].reset_index(drop=True)
    X, excluded = _features(data, target)
    if X.shape[1] == 0:
        return {"status": "error", "selected_target": target, "problem_type": problem, "message": "No usable features remain after exclusions.", "excluded_features": excluded}
    cat = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X if c not in cat]
    transformers = []
    if num:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]), num))
    if cat:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)), ("encode", OneHotEncoder(handle_unknown="ignore"))]), cat))
    prep = ColumnTransformer(transformers, remainder="drop")
    is_clf = problem["problem_type"].endswith("classification")
    counts = y.value_counts()
    stratify = y if is_clf and counts.min() >= 2 else None
    if len(data) < 10 or (is_clf and counts.min() < 2):
        return {"status": "error", "selected_target": target, "problem_type": problem, "message": "At least 10 rows and two examples per class are required for a reproducible benchmark."}
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)
    models = {"Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced" if is_clf and counts.min()/len(y) < .2 else None), "Decision Tree": DecisionTreeClassifier(random_state=random_state, class_weight="balanced" if is_clf and counts.min()/len(y) < .2 else None), "Random Forest": RandomForestClassifier(n_estimators=120, random_state=random_state, class_weight="balanced" if is_clf and counts.min()/len(y) < .2 else None, n_jobs=1)} if is_clf else {"Ridge Regression": Ridge(), "Decision Tree": DecisionTreeRegressor(random_state=random_state), "Random Forest": RandomForestRegressor(n_estimators=120, random_state=random_state, n_jobs=1)}
    folds = min(cv_folds, int(counts.min()) if is_clf else len(y_train))
    folds = max(2, folds)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state) if is_clf else KFold(n_splits=folds, shuffle=True, random_state=random_state)
    cv_scoring = {"primary": "f1_weighted" if is_clf else "neg_root_mean_squared_error"}
    if is_clf: cv_scoring.update({"accuracy": "accuracy", "precision": "precision_weighted", "recall": "recall_weighted"})
    else: cv_scoring.update({"mae": "neg_mean_absolute_error", "r2": "r2"})
    scores, failures = [], []
    for name, model in models.items():
        pipe = Pipeline([("preprocess", prep), ("model", model)])
        try:
            cv = cross_validate(pipe, X_train, y_train, cv=splitter, scoring=cv_scoring, error_score="raise")
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            train_pred = pipe.predict(X_train)
            if is_clf:
                metrics = {"accuracy": float(accuracy_score(y_test, pred)), "precision_weighted": float(precision_score(y_test, pred, average="weighted", zero_division=0)), "recall_weighted": float(recall_score(y_test, pred, average="weighted", zero_division=0)), "f1_weighted": float(f1_score(y_test, pred, average="weighted", zero_division=0))}
                train_metrics = {"accuracy": float(accuracy_score(y_train, train_pred)), "precision_weighted": float(precision_score(y_train, train_pred, average="weighted", zero_division=0)), "recall_weighted": float(recall_score(y_train, train_pred, average="weighted", zero_division=0)), "f1_weighted": float(f1_score(y_train, train_pred, average="weighted", zero_division=0))}
            else:
                metrics = {"mae": float(mean_absolute_error(y_test, pred)), "rmse": float(np.sqrt(mean_squared_error(y_test, pred))), "r2": float(r2_score(y_test, pred))}
                train_metrics = {"mae": float(mean_absolute_error(y_train, train_pred)), "rmse": float(np.sqrt(mean_squared_error(y_train, train_pred))), "r2": float(r2_score(y_train, train_pred))}
            primary = "f1_weighted" if is_clf else "rmse"
            score = float(np.mean(cv["test_primary"])) * (1 if is_clf else -1)
            cv_result = {"mean": float(np.mean(cv["test_primary"])) * (1 if is_clf else -1), "std": float(np.std(cv["test_primary"])), "folds": folds, "metric": primary}
            scores.append({"model": name, "training_metrics": train_metrics, "test_metrics": metrics, "cross_validation": cv_result, "selection_score": score})
        except Exception as exc:
            failures.append({"model": name, "reason": str(exc)})
    if not scores:
        return {"status": "error", "message": "All baseline models failed.", "failures": failures}
    winner = max(scores, key=lambda item: item["selection_score"]) if is_clf else min(scores, key=lambda item: item["selection_score"])
    # Feature counts here describe raw engineered input, with all fitted transforms kept inside each train-only pipeline.
    return {"status": "complete", "target_detection": detection, "selected_target": target, "target_confidence": next((c["confidence"] for c in detection["candidates"] if c["column"] == target), None), "problem_type": problem, "feature_preparation": {"features_used": list(X.columns), "feature_count": len(X.columns), "excluded_features": excluded, "numeric_features": num, "categorical_features": cat}, "split": {"train_rows": len(X_train), "test_rows": len(X_test), "test_size": test_size, "random_state": random_state, "stratified": bool(stratify is not None)}, "class_distribution": {str(k): int(v) for k,v in y.value_counts().items()} if is_clf else None, "class_imbalance": {"detected": bool(is_clf and counts.min()/counts.max() < .5), "minority_majority_ratio": float(counts.min()/counts.max())} if is_clf else None, "models": scores, "failures": failures, "best_model": winner["model"], "primary_metric": "f1_weighted (maximize)" if is_clf else "rmse (minimize)", "limitations": ["Baseline scores depend on dataset size and may not generalize.", "No hyperparameter tuning or explainability is performed."]}
