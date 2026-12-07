"""Scenario arithmetic: invariants, plus a regression against the committed Phase 5 result tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.scenario import BASE, SCENARIOS, evaluate, p0_from, premium_rates, run_all, simulate

SEG = np.array([[800.0, 96_000.0, 100_000.0], [100.0, 25_000.0, 20_000.0], [50.0, 17_500.0, 17_000.0],
                [20.0, 8_800.0, 7_500.0], [30.0, 22_400.0, 22_000.0]])  # exposure, expected loss, actual loss
KW = dict(expense=0.2, eps=1.0, theta=1.0, m=1.0)


def test_no_action_is_neutral_and_loss_ratio_equals_assumption():
    p0 = p0_from(SEG, BASE["lr0"])
    s = simulate(SEG, {}, p0, basis="expected", **KW)
    assert s["loss_ratio"] == pytest.approx(BASE["lr0"])
    assert s["combined_ratio"] == pytest.approx(BASE["lr0"] + KW["expense"])
    assert s["exposure"] == pytest.approx(SEG[:, 0].sum())
    r = evaluate(SEG, {}, p0, BASE, "expected")
    assert r["d_profit"] == 0 and r["d_loss_ratio_pp"] == 0 and r["retained_exposure_pct"] == pytest.approx(100)


def test_decline_removes_band_premium_loss_and_expense():
    p0 = p0_from(SEG, BASE["lr0"])
    base = simulate(SEG, {}, p0, basis="expected", **KW)
    s = simulate(SEG, {4: "decline"}, p0, basis="expected", **KW)
    assert s["exposure"] == pytest.approx(base["exposure"] - SEG[4, 0])
    assert s["premium"] == pytest.approx(base["premium"] - p0 * SEG[4, 0])
    assert s["loss"] == pytest.approx(base["loss"] - SEG[4, 1])
    assert s["profit"] == pytest.approx(s["premium"] * (1 - KW["expense"]) - s["loss"])


def test_rate_increase_without_lapse_is_pure_premium_gain():
    p0 = p0_from(SEG, BASE["lr0"])
    base = simulate(SEG, {}, p0, basis="expected", **KW)
    s = simulate(SEG, {4: 0.2}, p0, basis="expected", **{**KW, "eps": 0.0})
    assert s["loss"] == pytest.approx(base["loss"])
    assert s["premium"] == pytest.approx(base["premium"] + 0.2 * p0 * SEG[4, 0])
    assert s["exposure"] == pytest.approx(base["exposure"])


def test_lapse_is_capped_at_full_band_and_theta_shifts_loss():
    p0 = p0_from(SEG, BASE["lr0"])
    full = simulate(SEG, {4: 0.5}, p0, basis="expected", **{**KW, "eps": 10.0})
    assert full["exposure"] == pytest.approx(SEG[:, 0].sum() - SEG[4, 0])
    # lower-risk policies leave first (theta < 1) -> less loss removed -> lower profit
    a = simulate(SEG, {4: 0.1}, p0, basis="expected", **{**KW, "theta": 1.0})
    b = simulate(SEG, {4: 0.1}, p0, basis="expected", **{**KW, "theta": 0.8})
    assert b["loss"] > a["loss"] and b["profit"] < a["profit"]


def test_loss_ratio_moves_the_right_way_when_removing_unprofitable_band():
    p0 = p0_from(SEG, BASE["lr0"])
    res = run_all(SEG, p0, BASE, "expected")
    assert res["U5"]["d_loss_ratio_pp"] < res["U3"]["d_loss_ratio_pp"] < 0
    assert res["U10"]["retained_exposure_pct"] < res["U5"]["retained_exposure_pct"] < res["U3"]["retained_exposure_pct"]
    assert set(res) == {"BASE", *SCENARIOS}


def test_premium_rates_keep_total_and_reduce_to_flat_or_proportional():
    total = SEG[:, 1].sum() / BASE["lr0"]
    for k in (0.0, 0.5, 1.0):
        rates = premium_rates(SEG, BASE["lr0"], k)
        assert (rates * SEG[:, 0]).sum() == pytest.approx(total)
    assert premium_rates(SEG, BASE["lr0"], 0.0) == pytest.approx(np.full(5, p0_from(SEG, BASE["lr0"])))
    band_lr = SEG[:, 1] / (premium_rates(SEG, BASE["lr0"], 1.0) * SEG[:, 0])
    assert band_lr == pytest.approx(np.full(5, BASE["lr0"]))


def test_declining_does_not_change_loss_ratio_under_risk_proportional_rates():
    """With k = 1 every band has the same loss ratio, so removing a band cannot improve it."""
    rates = premium_rates(SEG, BASE["lr0"], 1.0)
    r = evaluate(SEG, {3: "decline", 4: "decline"}, rates, BASE, "expected")
    assert r["d_loss_ratio_pp"] == pytest.approx(0.0, abs=1e-9)
    # profit moves only because a book with combined ratio above / below 100% shrinks
    profitable = {**BASE, "lr0": 0.75}
    assert r["d_profit"] > 0
    assert evaluate(SEG, {4: "decline"}, premium_rates(SEG, 0.75, 1.0), profitable, "expected")["d_profit"] < 0


def test_regression_against_committed_phase5_tables():
    """Rebuild the 5-band array from the committed segment table and reproduce the committed base-case scenarios."""
    seg = pd.read_csv(config.TABLES_DIR / "p5_segments_test.csv")
    arr = np.column_stack([seg["exposure"], seg["expected_loss_cost"] * seg["exposure"], seg["actual_loss_cost"] * seg["exposure"]])
    p0 = p0_from(arr, BASE["lr0"])
    assert p0 == pytest.approx(seg["flat_premium_rate"].iloc[0])
    sc = pd.read_csv(config.TABLES_DIR / "p5_scenarios_base.csv").set_index("scenario")
    exp, real = run_all(arr, p0, BASE, "expected"), run_all(arr, p0, BASE, "realized")
    for sid in SCENARIOS:
        assert exp[sid]["d_profit_pct_of_base_premium"] == pytest.approx(sc.loc[sid, "exp_d_profit_pct_of_base_premium"], abs=1e-6)
        assert exp[sid]["d_loss_ratio_pp"] == pytest.approx(sc.loc[sid, "exp_d_loss_ratio_pp"], abs=1e-6)
        assert real[sid]["d_profit_pct_of_base_premium"] == pytest.approx(sc.loc[sid, "real_d_profit_pct_of_base_premium"], abs=1e-6)
