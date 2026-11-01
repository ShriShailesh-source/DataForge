from __future__ import annotations

import re
from typing import Any

import pandas as pd

ID_NAME = re.compile(r"(^|[_\s-])(id|uuid|guid|key|index|number)([_\s-]|$)", re.I)
TARGET_NAME = re.compile(r"(target|label|outcome|class| y$|^y$|response|churn|survived|diagnosis|species|price|sales|revenue|score)", re.I)


def identifier_reason(name: str, series: pd.Series) -> str | None:
    values = series.dropna()
    if values.empty:
        return None
    ratio = values.nunique() / len(values)
    name_id = bool(ID_NAME.search(str(name)))
    text_uuid = values.astype(str).str.match(r"^[0-9a-f]{8}-[0-9a-f-]{27,}$", case=False).mean() > .8
    sequential = pd.api.types.is_numeric_dtype(series) and ratio > .9 and values.is_monotonic_increasing
    if text_uuid:
        return "UUID-like values"
    if name_id and ratio > .5:
        return "identifier-like column name with mostly unique values"
    if ratio > .98 and (name_id or sequential):
        return "nearly every value is unique, consistent with a record identifier"
    return None


def detect_targets(df: pd.DataFrame, *, minimum_confidence: float = .62) -> dict[str, Any]:
    candidates = []
    n = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        unique = int(s.nunique(dropna=True))
        ratio = unique / n
        supports: list[str] = []
        against: list[str] = []
        score = .25
        ident = identifier_reason(str(col), s)
        if ident:
            score -= .55
            against.append(f"Likely identifier: {ident}")
        elif ID_NAME.search(str(col)):
            against.append("Identifier-like name")
            score -= .25
        else:
            supports.append("Not an obvious identifier")
        if unique <= 1:
            score = 0
            against.append("Constant or empty column")
        elif unique == 2:
            score += .34
            supports.append("Two distinct labels suit binary classification")
        elif not pd.api.types.is_numeric_dtype(s) and 2 < unique <= min(30, max(2, n // 2)):
            score += .30
            supports.append("Repeated categorical labels suit classification")
        elif pd.api.types.is_numeric_dtype(s):
            if unique >= 8 and ratio >= .15:
                score += .20
                supports.append("Multiple numeric values may represent a continuous outcome")
            elif unique <= 20:
                score += .08
                supports.append("Discrete numeric values may represent encoded classes")
        if ratio > .95 and unique > 10:
            score -= .25
            against.append("Very high unique-value ratio")
        if TARGET_NAME.search(str(col)):
            score += .25
            supports.append("Column name suggests an outcome or target")
        score = max(0., min(1., score))
        if not supports and not against:
            against.append("Insufficient target evidence")
        candidates.append({"column": str(col), "confidence": round(score, 3), "candidate_type": "numeric" if pd.api.types.is_numeric_dtype(s) else "categorical", "reasons_supporting": supports, "reasons_against": against, "selected": False, "rejected": score < .25 or unique <= 1})
    candidates.sort(key=lambda x: (-x["confidence"], x["column"]))
    selected = None
    if candidates and candidates[0]["confidence"] >= minimum_confidence:
        # Require a meaningful margin when the top candidates are similarly plausible.
        if len(candidates) == 1 or candidates[0]["confidence"] - candidates[1]["confidence"] >= .08:
            selected = candidates[0]["column"]
            candidates[0]["selected"] = True
    return {"candidates": candidates, "selected_target": selected, "confidence": candidates[0]["confidence"] if selected else None, "message": None if selected else "No sufficiently reliable target detected."}


def detect_problem_type(y: pd.Series) -> dict[str, Any]:
    values = y.dropna()
    n, unique = len(values), int(values.nunique())
    ratio = unique / max(n, 1)
    if unique < 2:
        return {"problem_type": "uncertain", "confidence": 0., "reasoning": "Target has fewer than two observed values."}
    discrete_numeric = pd.api.types.is_numeric_dtype(values) and (unique <= min(20, max(2, int(n ** .5))) or ratio < .05)
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values) or discrete_numeric:
        kind = "binary_classification" if unique == 2 else "multiclass_classification"
        reason = "Target has a small set of repeated labels; numeric values are treated as encoded classes when discrete."
        conf = .9 if unique <= 20 else .72
    elif unique >= 8 and ratio >= .05:
        kind, conf, reason = "regression", .85, "Numeric target has many distinct values relative to dataset size, consistent with a continuous outcome."
    else:
        kind, conf, reason = "uncertain", .45, "Numeric target is ambiguous between discrete classes and a continuous outcome."
    return {"problem_type": kind, "confidence": conf, "reasoning": reason}
