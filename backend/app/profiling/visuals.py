from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def visual_summary(frame: pd.DataFrame, *, top_n: int = 10, max_bins: int = 24) -> dict[str, Any]:
    """Return bounded, data-backed chart inputs without returning raw rows."""
    columns: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        common = {"column": str(name), "missing_count": int(series.isna().sum()), "rows": int(len(series))}
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
            if values.size:
                bins = min(max_bins, max(1, int(np.ceil(np.sqrt(values.size)))) )
                counts, edges = np.histogram(values, bins=bins)
                stats = pd.Series(values).describe(percentiles=[.25, .5, .75])
                columns.append({**common, "kind": "numeric", "histogram": [{"start": float(edges[i]), "end": float(edges[i+1]), "count": int(counts[i])} for i in range(len(counts))], "statistics": {key: float(stats[key]) for key in ("mean", "std", "min", "25%", "50%", "75%", "max") if key in stats}})
            else:
                columns.append({**common, "kind": "numeric", "histogram": [], "statistics": {}})
        else:
            counts = series.dropna().astype(str).value_counts()
            shown = counts.head(top_n)
            columns.append({**common, "kind": "categorical", "unique_count": int(counts.size), "top_categories": [{"value": str(key), "count": int(value), "percentage": float(value / max(1, counts.sum()) * 100)} for key, value in shown.items()], "other_count": int(counts.iloc[top_n:].sum())})

    numeric = frame.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    corr = numeric.corr(method="pearson", min_periods=2).replace([np.inf, -np.inf], np.nan)
    return {"rows": int(len(frame)), "columns": int(len(frame.columns)), "missing_cells": int(frame.isna().sum().sum()), "correlation": {str(key): {str(k): (float(v) if pd.notna(v) else None) for k, v in values.items()} for key, values in corr.to_dict().items()}, "features": columns}
