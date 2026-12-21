"""Evaluation statistics: bootstrap confidence intervals, McNemar's test, and latency percentiles."""
from __future__ import annotations

import math

import numpy as np


def bootstrap_ci(
    outcomes: list[bool],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean_pct, ci_low_pct, ci_high_pct) via percentile bootstrap."""
    if not outcomes:
        return 0.0, 0.0, 0.0
    arr = np.asarray(outcomes, dtype=np.float64)
    mean_pct = round(100.0 * float(np.mean(arr)), 2)
    if len(arr) == 1:
        return mean_pct, mean_pct, mean_pct
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = 100.0 * np.mean(arr[idx], axis=1)
    lo = round(float(np.percentile(means, 100.0 * (alpha / 2.0))), 2)
    hi = round(float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0))), 2)
    return mean_pct, lo, hi


def paired_bootstrap_delta_ci(
    a_outcomes: list[bool],
    b_outcomes: list[bool],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (delta_pct, ci_low_pct, ci_high_pct) for paired (a - b) via bootstrap resampling."""
    n = min(len(a_outcomes), len(b_outcomes))
    if n == 0:
        return 0.0, 0.0, 0.0
    diff = np.asarray(a_outcomes[:n], dtype=np.float64) - np.asarray(b_outcomes[:n], dtype=np.float64)
    delta_pct = round(100.0 * float(np.mean(diff)), 2)
    if n == 1:
        return delta_pct, delta_pct, delta_pct
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = 100.0 * np.mean(diff[idx], axis=1)
    lo = round(float(np.percentile(means, 100.0 * (alpha / 2.0))), 2)
    hi = round(float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0))), 2)
    return delta_pct, lo, hi


def format_p_value(p: float) -> str:
    """Format a p-value without ever printing statistically invalid '0.0'."""
    val = float(p)
    if val < 1e-6:
        return "<1e-6"
    return f"{val:.4g}"


def cluster_bootstrap_ci(
    outcomes: list[bool],
    cluster_ids: list[str],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean_pct, ci_low_pct, ci_high_pct) resampling whole prompt clusters with replacement."""
    n = min(len(outcomes), len(cluster_ids))
    if n == 0:
        return 0.0, 0.0, 0.0
    arr = np.asarray(outcomes[:n], dtype=np.float64)
    mean_pct = round(100.0 * float(np.mean(arr)), 2)
    buckets: dict[str, list[float]] = {}
    for cid, val in zip(cluster_ids[:n], arr, strict=True):
        buckets.setdefault(str(cid), []).append(float(val))
    clusters = list(buckets.values())
    if len(clusters) <= 1:
        return mean_pct, mean_pct, mean_pct
    sums = np.array([sum(c) for c in clusters], dtype=np.float64)
    cnts = np.array([len(c) for c in clusters], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_resamples, len(clusters)))
    means = 100.0 * (np.sum(sums[idx], axis=1) / np.maximum(np.sum(cnts[idx], axis=1), 1.0))
    lo = round(float(np.percentile(means, 100.0 * (alpha / 2.0))), 2)
    hi = round(float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0))), 2)
    return mean_pct, lo, hi


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply step-down Holm-Bonferroni family-wise error adjustment to a dict of p-values."""
    if not p_values:
        return {}
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, raw_p) in enumerate(ordered):
        adj = min(1.0, float(raw_p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[key] = float(running_max)
    return {k: adjusted[k] for k in p_values}


def mcnemar_test(prev_outcomes: list[bool], curr_outcomes: list[bool]) -> dict[str, float | int]:
    """Exact two-sided McNemar's test (with continuity-corrected chi2 fallback) on paired eval outcomes."""
    n = min(len(prev_outcomes), len(curr_outcomes))
    b = sum(1 for i in range(n) if prev_outcomes[i] and not curr_outcomes[i])  # regressed
    c = sum(1 for i in range(n) if not prev_outcomes[i] and curr_outcomes[i])  # improved
    discordant = b + c
    if discordant == 0:
        return {"improved": c, "regressed": b, "p_value": 1.0, "significant_05": 0}

    # Exact binomial two-sided p-value for small/medium discordant counts
    if discordant <= 50:
        k = min(b, c)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) * (0.5**discordant)
        p_val = min(1.0, 2.0 * tail)
    else:
        chi2 = ((abs(b - c) - 1.0) ** 2) / discordant
        p_val = math.erfc(math.sqrt(chi2 / 2.0))

    p_out = float(p_val) if p_val < 1e-6 else round(float(p_val), 8)
    return {
        "improved": c,
        "regressed": b,
        "p_value": p_out,
        "significant_05": int(p_val < 0.05),
    }


def latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "avg_ms": round(float(np.mean(arr)), 1),
        "p50_ms": round(float(np.percentile(arr, 50)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
    }
