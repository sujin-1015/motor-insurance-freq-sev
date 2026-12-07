"""Metrics: deviances, equal-exposure bins, calibration, Lorenz/Gini."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import xlogy

from src import metrics


def test_poisson_deviance_zero_at_perfect_fit_and_matches_formula():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert metrics.poisson_deviance(y, y.clip(min=1e-12)) == pytest.approx(0.0, abs=1e-9)
    mu = np.array([0.5, 1.5, 1.5, 2.0])
    ref = 2 * np.sum(xlogy(y, y / mu) - (y - mu))
    assert metrics.poisson_deviance(y, mu) == pytest.approx(ref)
    assert (metrics.poisson_deviance_terms(y, mu) >= 0).all()


def test_poisson_deviance_agrees_with_sklearn():
    from sklearn.metrics import mean_poisson_deviance

    rng = np.random.default_rng(0)
    mu = rng.uniform(0.02, 1.0, 500)
    y = rng.poisson(mu).astype(float)
    assert metrics.poisson_deviance(y, mu) == pytest.approx(mean_poisson_deviance(y, mu) * len(y))


def test_gamma_and_tweedie_deviance():
    from sklearn.metrics import mean_gamma_deviance, mean_tweedie_deviance

    rng = np.random.default_rng(1)
    mu = rng.uniform(500, 3000, 300)
    y = rng.gamma(2.0, mu / 2.0)
    assert metrics.gamma_deviance(y, y) == pytest.approx(0.0, abs=1e-9)
    assert metrics.gamma_deviance(y, mu) == pytest.approx(mean_gamma_deviance(y, mu) * len(y))
    w = rng.integers(1, 4, 300)
    assert metrics.gamma_deviance(y, mu, weight=w) == pytest.approx(float((metrics.gamma_deviance_terms(y, mu) * w).sum()))
    y0 = np.where(rng.random(300) < 0.3, 0.0, y)
    assert metrics.tweedie_deviance_terms(y0, mu, 1.5).sum() == pytest.approx(mean_tweedie_deviance(y0, mu, power=1.5) * len(y0))


def test_equal_exposure_bins_balance_exposure():
    rng = np.random.default_rng(2)
    exposure = rng.uniform(0.05, 1.0, 20000)
    score = rng.normal(size=20000)
    b = metrics.equal_exposure_bins(exposure, score, 10)
    share = np.bincount(b, weights=exposure, minlength=10) / exposure.sum()
    assert set(b) == set(range(10))
    assert np.abs(share - 0.1).max() < 0.002
    order = np.argsort(score)
    assert (np.diff(b[order]) >= 0).all(), "bins must be ordered by ascending score"


def test_calibration_table_is_consistent():
    rng = np.random.default_rng(3)
    n = 30000
    exposure = rng.uniform(0.1, 1.0, n)
    rate = rng.uniform(0.02, 0.3, n)
    y = rng.poisson(rate * exposure)
    t = metrics.calibration_table(y, exposure, rate * exposure, n_bins=10)
    assert t["claims"].sum() == y.sum() and t["exposure"].sum() == pytest.approx(exposure.sum())
    # a correct model is calibrated in every bin up to Poisson noise (4 standard errors of the claim count)
    assert ((t["actual_over_expected"] - 1).abs() < 4 / np.sqrt(t["expected"])).all()
    assert t["pred_freq"].is_monotonic_increasing


def test_gini_perfect_random_and_inverse():
    rng = np.random.default_rng(4)
    n = 50000
    exposure = np.ones(n)
    rate = rng.uniform(0.01, 0.4, n)
    y = rng.poisson(rate)
    g_true = metrics.gini(y, exposure, rate)
    g_rand = metrics.gini(y, exposure, rng.uniform(0.01, 0.4, n))
    g_inv = metrics.gini(y, exposure, rate.max() - rate + 0.01)
    assert g_true > 0.2 and abs(g_rand) < 0.03 and g_inv < -0.2
    assert metrics.gini(y, exposure, np.full(n, 0.1)) == pytest.approx(0.0, abs=1e-9), "ties merged: constant score has no power"


def test_lorenz_curve_endpoints():
    x, yy = metrics.lorenz_curve(np.array([0, 1, 0, 2]), np.array([1.0, 1, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4]))
    assert x[0] == 0 and yy[0] == 0 and x[-1] == pytest.approx(1) and yy[-1] == pytest.approx(1)
    assert (np.diff(x) >= 0).all() and (np.diff(yy) >= 0).all()
