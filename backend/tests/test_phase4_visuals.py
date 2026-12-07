import pandas as pd
import pytest

from backend.app.profiling.visuals import visual_summary


def test_visual_summary_has_real_bounded_histograms_categories_and_missingness():
    frame = pd.DataFrame({"amount": [1, 2, 3, 4, None], "group": ["a", "a", "b", "c", None], "constant": [7, 7, 7, 7, 7]})
    result = visual_summary(frame, top_n=2)
    assert result["rows"] == 5
    assert result["missing_cells"] == 2
    amount = next(item for item in result["features"] if item["column"] == "amount")
    assert sum(bucket["count"] for bucket in amount["histogram"]) == 4
    assert amount["statistics"]["mean"] == pytest.approx(2.5)
    group = next(item for item in result["features"] if item["column"] == "group")
    assert sum(item["count"] for item in group["top_categories"]) + group["other_count"] == 4
    assert result["correlation"]["amount"]["constant"] is None


def test_visual_summary_empty_and_all_missing_columns():
    result = visual_summary(pd.DataFrame({"x": pd.Series([float("nan"), float("nan")], dtype=float), "label": [None, None]}))
    assert result["rows"] == 2
    assert result["missing_cells"] == 4
    assert next(x for x in result["features"] if x["column"] == "x")["histogram"] == []
    assert result["correlation"]["x"]["x"] is None
