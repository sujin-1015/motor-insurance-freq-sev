"""Evaluation metrics shared by all models (same definitions for GLM and XGBoost).

Frequency conventions: `y` = claim counts, `exposure` = exposure years, `mu` = predicted EXPECTED COUNT
(= predicted rate x exposure). Everything is exposure-weighted where ranking/binning is involved.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def poisson_deviance_terms(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    ratio = np.where(y > 0, y / mu, 1.0)
    return 2.0 * (np.where(y > 0, y * np.log(ratio), 0.0) - (y - mu))


def poisson_deviance(y, mu) -> float:
    """Total Poisson deviance."""
    return float(poisson_deviance_terms(y, mu).sum())


def gamma_deviance_terms(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    return 2.0 * (-np.log(y / mu) + (y - mu) / mu)


def gamma_deviance(y, mu, weight=None) -> float:
    terms = gamma_deviance_terms(y, mu)
    return float((terms if weight is None else terms * np.asarray(weight)).sum())


def tweedie_deviance_terms(y: np.ndarray, mu: np.ndarray, power: float = 1.5) -> np.ndarray:
    """Unit Tweedie deviance for 1 < power < 2 (compound Poisson-Gamma); y >= 0, mu > 0."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    p = power
    return 2.0 * (np.power(y, 2 - p) / ((1 - p) * (2 - p)) - y * np.power(mu, 1 - p) / (1 - p)
                  + np.power(mu, 2 - p) / (2 - p))


def equal_exposure_bins(exposure: np.ndarray, score: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin index 0..n_bins-1 by ascending score so every bin holds ~the same total exposure."""
    order = np.argsort(score, kind="mergesort")
    cum = np.cumsum(np.asarray(exposure)[order])
    share_before = (cum - np.asarray(exposure)[order]) / cum[-1]
    bins_sorted = np.minimum((share_before * n_bins).astype(int), n_bins - 1)
    out = np.empty(len(score), dtype=int)
    out[order] = bins_sorted
    return out


def calibration_table(y, exposure, mu, n_bins: int = 20) -> pd.DataFrame:
    y, exposure, mu = map(np.asarray, (y, exposure, mu))
    rate = mu / exposure
    b = equal_exposure_bins(exposure, rate, n_bins)
    df = pd.DataFrame({"bin": b, "y": y, "exposure": exposure, "mu": mu})
    g = df.groupby("bin").agg(exposure=("exposure", "sum"), claims=("y", "sum"), expected=("mu", "sum"))
    g["actual_freq"] = g["claims"] / g["exposure"]
    g["pred_freq"] = g["expected"] / g["exposure"]
    g["actual_over_expected"] = g["claims"] / g["expected"]
    return g.reset_index()


def lift_table(y, exposure, mu, n_bins: int = 10) -> pd.DataFrame:
    g = calibration_table(y, exposure, mu, n_bins)
    overall = g["claims"].sum() / g["exposure"].sum()
    g["lift_actual"] = g["actual_freq"] / overall
    g["lift_pred"] = g["pred_freq"] / overall
    return g


def lorenz_curve(y, exposure, mu) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative exposure share (x) vs cumulative claim share (y), policies sorted by ascending predicted rate.
    Policies with an identical predicted rate are merged, so ties never create spurious ordering."""
    y, exposure, mu = map(lambda a: np.asarray(a, dtype=float), (y, exposure, mu))
    rate = np.round(mu / exposure, 12)
    uniq, inv = np.unique(rate, return_inverse=True)
    e = np.bincount(inv, weights=exposure)
    c = np.bincount(inv, weights=y)
    x = np.concatenate([[0.0], np.cumsum(e) / e.sum()])
    yy = np.concatenate([[0.0], np.cumsum(c) / c.sum()])
    return x, yy


def gini(y, exposure, mu) -> float:
    """Exposure-weighted Gini = 1 - 2 * area under the Lorenz curve (0 = no ranking power)."""
    x, yy = lorenz_curve(y, exposure, mu)
    area = np.sum((x[1:] - x[:-1]) * (yy[1:] + yy[:-1]) / 2.0)
    return float(1.0 - 2.0 * area)


def summarize_frequency(y, exposure, mu, mu_null) -> dict:
    y, exposure, mu, mu_null = map(lambda a: np.asarray(a, dtype=float), (y, exposure, mu, mu_null))
    dev = poisson_deviance(y, mu)
    dev_null = poisson_deviance(y, mu_null)
    return {
        "n_policies": int(len(y)),
        "exposure": float(exposure.sum()),
        "claims": float(y.sum()),
        "mean_deviance_per_policy": dev / len(y),
        "deviance_per_exposure_year": dev / exposure.sum(),
        "null_mean_deviance_per_policy": dev_null / len(y),
        "deviance_improvement_vs_null_pct": 100.0 * (1.0 - dev / dev_null),
        "gini": gini(y, exposure, mu),
        "actual_over_expected": float(y.sum() / mu.sum()),
    }
