"""Deterministic synthetic datasets for reproducible Phase 3 method evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_synthetic_suite(*, rows: int = 400, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Create known-signal classification datasets; outputs are fixtures, not research results."""
    if rows < 100:
        raise ValueError("At least 100 rows are required for these synthetic fixtures")
    suite: dict[str, pd.DataFrame] = {}

    def rng_for(offset: int) -> np.random.Generator:
        return np.random.default_rng(seed + offset)

    rng = rng_for(0)
    signal = rng.normal(size=rows)
    suite["strong_signal"] = pd.DataFrame({"signal": signal, "noise": rng.normal(size=rows), "Outcome": (signal > 0).astype(int)})

    rng = rng_for(1)
    signal = rng.normal(size=rows)
    probabilities = 1 / (1 + np.exp(-0.35 * signal))
    suite["weak_signal"] = pd.DataFrame({"weak_signal": signal, "noise": rng.normal(size=rows), "Outcome": rng.binomial(1, probabilities)})

    rng = rng_for(2)
    driver = rng.normal(size=rows)
    suite["correlated_redundant"] = pd.DataFrame({"driver": driver, "redundant_proxy": driver + rng.normal(scale=.03, size=rows), "noise": rng.normal(size=rows), "Outcome": (driver > 0).astype(int)})

    rng = rng_for(3)
    curve = rng.uniform(-np.pi, np.pi, rows)
    suite["nonlinear"] = pd.DataFrame({"curve": curve, "noise": rng.normal(size=rows), "Outcome": (np.sin(2 * curve) > 0).astype(int)})

    rng = rng_for(4)
    signal = rng.normal(size=rows)
    suite["irrelevant_noise"] = pd.DataFrame({"signal": signal, "noise_a": rng.normal(size=rows), "noise_b": rng.normal(size=rows), "noise_c": rng.normal(size=rows), "Outcome": (signal > 0).astype(int)})

    rng = rng_for(5)
    category = rng.choice(["low", "middle", "high"], size=rows)
    probabilities = pd.Series(category).map({"low": .1, "middle": .5, "high": .9}).to_numpy()
    suite["categorical_signal"] = pd.DataFrame({"category": category, "noise": rng.normal(size=rows), "Outcome": rng.binomial(1, probabilities)})

    rng = rng_for(6)
    signal = rng.normal(size=rows)
    missing = rng.random(rows) < .12
    signal_with_missing: list[float | None] = signal.astype(object).tolist()
    for index in np.flatnonzero(missing): signal_with_missing[index] = None
    suite["missing_values"] = pd.DataFrame({"signal": signal_with_missing, "category": rng.choice(["a", "b", "c"], rows), "Outcome": (signal > 0).astype(int)})

    rng = rng_for(7)
    driver = rng.normal(size=rows)
    target = (driver > 0).astype(int)
    leaked_target_proxy = target.copy()
    flips = rng.random(rows) < .08
    leaked_target_proxy[flips] = 1 - leaked_target_proxy[flips]
    suite["misleading_target_proxy"] = pd.DataFrame({"true_signal": driver, "target_proxy": leaked_target_proxy, "Outcome": target})

    return suite
