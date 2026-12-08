"""Does the proposal survive a different severity term? Re-runs the Phase 5 arithmetic for every cap variant
and for a constant severity.

    python -m src.cap_sensitivity        # run after: src.severity final, src.premium, src.monotone

This is an after-the-fact sensitivity check, NOT a new model selection (the test split had already been seen).
Nothing is refitted: Phase 3 saved predictions for all variants. Only the severity term changes; the frequency
model, band percentiles, scenarios, assumptions and bootstrap seed are those of src/simulate.py.
All profit values are assumption-based simulation values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, severity as sv
from src.premium import SEV_VARIANT
from src.scenario import BASE, K_GRID, SCENARIOS, p0_from, premium_rates, run_all
from src.simulate import B, CUT_PCT, REFLECT_LR0, band_sums, load_frame, weighted_quantile

OUT = config.TABLES_DIR / "p5_cap_sensitivity.csv"
MODELS = {"xgboost_gamma": "XGBoost", "gamma_glm": "Gamma GLM"}


def evaluate_severity(prem: pd.DataFrame, sev_mu: np.ndarray) -> tuple[dict, np.ndarray]:
    """Scenario results when the (tail-scaled) severity prediction is `sev_mu`. Returns (summary, top-10% mask)."""
    df = prem.assign(exp_loss=prem["mu_freq_mono"] * sev_mu)
    rate = (df["exp_loss"] / df["exposure_c"]).to_numpy()
    tr = (df["split"] == "train").to_numpy()
    cuts = weighted_quantile(rate[tr], df["exposure_c"].to_numpy()[tr], CUT_PCT)
    df["band"] = np.searchsorted(cuts, rate, side="right")
    te = df[~tr].reset_index(drop=True)
    seg = band_sums(te)
    p0 = p0_from(seg, BASE["lr0"])
    exp_res, real_res = run_all(seg, p0, BASE, "expected"), run_all(seg, p0, BASE, "realized")

    # same paired bootstrap as simulate.py (same seed, same resamples for every variant)
    rng = np.random.default_rng(config.SEED)
    n = len(te)
    boot = {sid: [] for sid in SCENARIOS}
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        res = run_all(band_sums(te, cnt), p0, BASE, "realized")
        for sid in SCENARIOS:
            boot[sid].append(res[sid]["d_profit_pct_of_base_premium"])
    low = {sid: float(np.percentile(v, 2.5)) for sid, v in boot.items()}
    ok = [s for s in SCENARIOS if exp_res[s]["retained_exposure_pct"] >= 90 and low[s] > 0]
    selected = max(ok, key=lambda s: exp_res[s]["d_profit_pct_of_base_premium"]) if ok else ""

    # worst case over the current-rate assumptions used to choose the priority proposal (k, LR0, eps<=2, both bases)
    worst = {s: np.inf for s in ("R10_20", "C2")}
    for lr0 in REFLECT_LR0:
        for k in K_GRID:
            rates = premium_rates(seg, lr0, k)
            for eps in (0.5, 1.0, 2.0):
                for basis in ("expected", "realized"):
                    res = run_all(seg, rates, {**BASE, "lr0": lr0, "eps": eps}, basis)
                    for s in worst:
                        worst[s] = min(worst[s], res[s]["d_profit_pct_of_base_premium"])

    top10 = seg[2:].sum(axis=0)
    out = {"actual_over_expected": seg[:, 2].sum() / seg[:, 1].sum(),
           "top10_exposure_share": top10[0] / seg[:, 0].sum(),
           "top10_actual_loss_share": top10[2] / seg[:, 2].sum(),
           "rule_selected": selected}
    for s in ("R10_20", "C2"):
        out[f"{s}_exp_profit_pct"] = exp_res[s]["d_profit_pct_of_base_premium"]
        out[f"{s}_real_profit_pct"] = real_res[s]["d_profit_pct_of_base_premium"]
        out[f"{s}_real_ci_low"] = low[s]
        out[f"{s}_worst_profit_pct"] = worst[s]
    return out, df["band"].to_numpy() >= 2


def main() -> None:
    prem, _ = load_frame()
    pol, claims = sv.load_data()
    train_ids = pol.loc[(pol["split"] == "train") & pol["in_sev_pop"], "IDpol"]
    tr_claims = claims[claims["IDpol"].isin(train_ids)]
    saved = pd.read_parquet(sv.PRED_PATH).set_index("IDpol")
    full = saved.reindex(prem["IDpol"])
    if full.isna().any().any():
        raise ValueError("sev_predictions.parquet does not cover every policy")
    is_test = (prem["split"] == "test").to_numpy()

    rows, masks = [], {}
    for model in MODELS:
        for variant in sv.VARIANTS:
            mu = saved[f"mu_{model}_{variant}"]
            scale = sv.tail_scale(tr_claims, mu)
            out, mask = evaluate_severity(prem, full[f"mu_{model}_{variant}"].to_numpy() * scale)
            masks[(model, variant)] = mask
            rows.append({"model": model, "variant": variant, "tail_scale": scale, **out})
    # no severity model at all: every claim costs the train mean (what the written pipeline rule picks)
    out, mask = evaluate_severity(prem, np.full(len(prem), tr_claims["ClaimAmount"].mean()))
    masks[("constant", "mean")] = mask
    rows.append({"model": "constant", "variant": "mean", "tail_scale": 1.0, **out})
    res = pd.DataFrame(rows)

    adopted = masks[("xgboost_gamma", SEV_VARIANT)][is_test]
    res.insert(3, "top10_overlap_with_adopted",
               [float((masks[(m, v)][is_test] & adopted).sum() / adopted.sum()) for m, v in zip(res["model"], res["variant"])])
    res["adopted"] = (res["model"] == "xgboost_gamma") & (res["variant"] == SEV_VARIANT)

    # the adopted row must reproduce the committed Phase 5 result
    ref = pd.read_csv(config.TABLES_DIR / "p5_scenarios_base.csv").set_index("scenario")
    got = res[res["adopted"]].iloc[0]
    for s in ("R10_20", "C2"):
        if abs(got[f"{s}_exp_profit_pct"] - ref.loc[s, "exp_d_profit_pct_of_base_premium"]) > 1e-6:
            raise AssertionError(f"{s}: adopted variant does not reproduce p5_scenarios_base.csv")
    res.to_csv(OUT, index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
