"""Scenario arithmetic for the Phase 5 simulation (numpy only; no data files, no models).

Shared by src/simulate.py (builds the result tables), app/streamlit_app.py (scenario sliders) and tests.
All loss-ratio / profit values produced here are ASSUMPTION-BASED simulation values, not observations.

Inputs: `seg` is an array (5 bands x [exposure, expected_loss, actual_loss]); bands are cut at exposure-weighted
percentiles (80/90/95/97%) of the TRAIN predicted loss cost.
"""
from __future__ import annotations

import numpy as np

# ---- baseline assumptions (illustrative; NOT estimated from the data)
BASE = {"lr0": 0.85, "expense": 0.20, "eps": 1.0, "theta": 1.0, "m": 1.0}
SENS = {"lr0": [0.75, 0.80, 0.85, 0.90], "expense": [0.15, 0.20, 0.25], "eps": [0.5, 1.0, 2.0],
        "theta": [0.8, 0.9, 1.0], "m": [0.9, 1.0, 1.1]}
SENS_LABEL = {"lr0": "현행 손해율 가정 (75~90%)", "expense": "사업비율 (15~25%)", "eps": "가격 탄력성 ε (0.5~2.0)",
              "theta": "이탈 계약의 상대 위험 θ (0.8~1.0)", "m": "손해액 수준 배수 m (0.9~1.1)"}
BAND_LABELS = ["하위 80%", "80~90%", "90~95%", "95~97%", "상위 3%"]

# band index: 0 <80%, 1 80-90%, 2 90-95%, 3 95-97%, 4 >=97% of train predicted loss cost
SCENARIOS = {
    "R10_10": ("상위 10% 요율 +10%", {2: .10, 3: .10, 4: .10}),
    "R10_20": ("상위 10% 요율 +20%", {2: .20, 3: .20, 4: .20}),
    "R10_30": ("상위 10% 요율 +30%", {2: .30, 3: .30, 4: .30}),
    "R20_10": ("상위 20% 요율 +10%", {1: .10, 2: .10, 3: .10, 4: .10}),
    "R20_20": ("상위 20% 요율 +20%", {1: .20, 2: .20, 3: .20, 4: .20}),
    "U3": ("상위 3% 인수 거절", {4: "decline"}),
    "U5": ("상위 5% 인수 거절", {3: "decline", 4: "decline"}),
    "U10": ("상위 10% 인수 거절", {2: "decline", 3: "decline", 4: "decline"}),
    "C1": ("상위 3% 거절 + 90~97% 요율 +20%", {4: "decline", 2: .20, 3: .20}),
    "C2": ("상위 5% 거절 + 90~95% +20% + 80~90% +10%", {3: "decline", 4: "decline", 2: .20, 1: .10}),
}


def simulate(seg: np.ndarray, actions: dict, p0: float | np.ndarray, *, expense: float, eps: float, theta: float,
             m: float, basis: str) -> dict:
    """Totals for one scenario. actions: {band: rate_increase (float) | "decline"}.

    p0 is the CURRENT premium per exposure year: one number (single flat rate) or one per band (see premium_rates).

    Lapse share of a band with rate increase r is min(1, eps * r); lapsers carry relative risk theta
    (theta < 1: lower-risk policies leave first). "decline" removes the band entirely.
    basis "expected" uses model-expected loss (times m); "realized" uses actual test loss.
    """
    exposure = seg[:, 0].copy()
    loss = (seg[:, 1] * m if basis == "expected" else seg[:, 2]).copy()
    rate = np.broadcast_to(np.asarray(p0, dtype=float), exposure.shape)
    premium = rate * exposure
    for b, a in actions.items():
        if a == "decline":
            ell, r, th = 1.0, 0.0, 1.0
        else:
            r, th = a, theta
            ell = min(1.0, eps * r)
        premium[b] = rate[b] * exposure[b] * (1 - ell) * (1 + r)
        loss[b] = loss[b] * (1 - ell * th)
        exposure[b] = exposure[b] * (1 - ell)
    prem, ls = premium.sum(), loss.sum()
    return {"exposure": exposure.sum(), "premium": prem, "loss": ls, "expense": expense * prem,
            "loss_ratio": ls / prem, "combined_ratio": ls / prem + expense, "profit": prem - ls - expense * prem}


def deltas(sim: dict, base: dict, base_premium: float) -> dict:
    return {"retained_exposure_pct": 100 * sim["exposure"] / base["exposure"],
            "loss_ratio": sim["loss_ratio"], "combined_ratio": sim["combined_ratio"],
            "d_loss_ratio_pp": 100 * (sim["loss_ratio"] - base["loss_ratio"]),
            "profit": sim["profit"], "d_profit": sim["profit"] - base["profit"],
            "d_profit_pct_of_base_premium": 100 * (sim["profit"] - base["profit"]) / base_premium}


def evaluate(seg: np.ndarray, actions: dict, p0: float, params: dict, basis: str) -> dict:
    """One scenario vs no action, with the Phase 5 deltas."""
    kw = {k: params[k] for k in ("eps", "theta", "m")}
    base = simulate(seg, {}, p0, expense=params["expense"], basis=basis, **kw)
    s = simulate(seg, actions, p0, expense=params["expense"], basis=basis, **kw)
    return {**s, **deltas(s, base, base["premium"])}


def run_all(seg: np.ndarray, p0: float, params: dict, basis: str) -> dict[str, dict]:
    kw = {k: params[k] for k in ("eps", "theta", "m")}
    base = simulate(seg, {}, p0, expense=params["expense"], basis=basis, **kw)
    out = {"BASE": {**base, **deltas(base, base, base["premium"])}}
    for sid, (_, actions) in SCENARIOS.items():
        s = simulate(seg, actions, p0, expense=params["expense"], basis=basis, **kw)
        out[sid] = {**s, **deltas(s, base, base["premium"])}
    return out


def p0_from(seg: np.ndarray, lr0: float) -> float:
    """Single flat premium per exposure year: portfolio expected loss / assumed loss ratio / exposure."""
    return seg[:, 1].sum() / lr0 / seg[:, 0].sum()


# how far the CURRENT rate is assumed to reflect risk already (0 = single flat rate, 1 = proportional to expected loss)
K_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def premium_rates(seg: np.ndarray, lr0: float, k: float = 0.0) -> np.ndarray:
    """Current premium per exposure year by band: proportional to (band expected loss cost) ** k.

    Total premium is the same for every k (portfolio expected loss / lr0), so only its split across bands changes.
    k = 0 reproduces p0_from; with k = 1 every band has the same loss ratio.
    """
    relativity = (seg[:, 1] / seg[:, 0]) ** k
    total = seg[:, 1].sum() / lr0
    return relativity * total / (relativity * seg[:, 0]).sum()
