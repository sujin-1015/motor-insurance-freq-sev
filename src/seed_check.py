"""Would the conclusions survive a different train/test split? Refit and re-evaluate with other split seeds.

    python -m src.seed_check     # run after: src.run_phase4

CRITERIA (written before running):
  1. "Monotone XGBoost frequency beats the GLM" holds only if its test Gini is higher in every seed.
  2. "Raising rates on the top 10% only (R10_20) does not lose" holds only if its worst case over the current-rate
     assumptions is positive in every seed.
  3. Pure-premium ranking, adopted pipeline vs GLM x GLM: call one better only if the sign agrees in at least
     9 of the 11 seeds; the same rule for XGBoost severity vs constant severity.
Seed 42 is the adopted split and must reproduce the committed results. Hyperparameters and round counts stay as
tuned on the seed-42 train split, which contains other seeds' test policies, so XGBoost is slightly favoured.
Random splits overlap, so the seeds are not independent replications. Profit values are assumption-based.
The adopted split (42) is not replaced by this script whatever the result.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from src import config, features, frequency as fq, metrics, severity as sv
from src.cap_sensitivity import evaluate_severity
from src.monotone import VARIANTS as MONO_VARIANTS, constraint_string
from src.pipeline_selection import claims_all
from src.premium import SEV_VARIANT
from src.split import make_split
from src.sql_runner import connect

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
OUT = config.TABLES_DIR / "seed_check.csv"


def run_seed(seed: int, pol: pd.DataFrame, claims: pd.DataFrame, base: pd.DataFrame, loss: pd.Series) -> dict:
    split = make_split(base, seed).set_index("IDpol")
    pol = pol.assign(split=split.loc[pol["IDpol"], "split"].to_numpy())
    train = pol[pol["split"] == "train"].reset_index(drop=True)
    is_test = (pol["split"] == "test").to_numpy()
    e_all = pol[features.EXPOSURE].to_numpy()

    spec = features.fit_glm_design(train)
    glm = fq.fit_glm(features.glm_matrix(train, spec), train[features.TARGET], train[features.EXPOSURE])
    mu_glm = fq.glm_mu(glm, features.glm_matrix(pol, spec, unseen_policy="ref"), e_all)

    best_f = json.loads(fq.BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    mono_tab = pd.read_csv(config.TABLES_DIR / "monotone_comparison.csv")
    rounds = int(mono_tab.loc[mono_tab["variant"] == "mono_bm", "n_rounds"].iloc[0])
    Xx_tr, cats = features.xgb_frame(train)
    Xx_all, _ = features.xgb_frame(pol, cats, unseen_policy="nan")
    params = fq.xgb_params({**best_f["params"], "monotone_constraints":
                            constraint_string(Xx_tr.columns.tolist(), MONO_VARIANTS["mono_bm"])})
    booster = xgb.train(params, fq.dmatrix(Xx_tr, train[features.EXPOSURE], train[features.TARGET]), num_boost_round=rounds)
    mu_mono = booster.predict(fq.dmatrix(Xx_all, e_all))

    sev_tr = train[train["in_sev_pop"]].reset_index(drop=True)
    tr_claims = claims[claims["IDpol"].isin(sev_tr["IDpol"])]
    thr = sv.thresholds(tr_claims)
    s_spec = features.fit_glm_design(sev_tr)
    tgt = sv.policy_targets(sv.transform_claims(tr_claims, SEV_VARIANT, thr)).reindex(sev_tr["IDpol"].to_numpy())
    ok = tgt["n"].notna().to_numpy()
    y, w = tgt["y"].to_numpy(), tgt["n"].to_numpy()
    gamma = sv.fit_gamma_glm(features.glm_matrix(sev_tr, s_spec)[ok], y[ok], w[ok])
    Xs_tr, s_cats = features.xgb_frame(sev_tr)
    Xs_all, _ = features.xgb_frame(pol, s_cats, unseen_policy="nan")
    best_s = json.loads(sv.BEST_PATH.read_text(encoding="utf-8"))["variants"][SEV_VARIANT]
    sbooster = xgb.train(sv.xgb_params(best_s["params"], float(np.average(y[ok], weights=w[ok]))),
                         sv._dm(Xs_tr[ok], y[ok], w[ok]), num_boost_round=best_s["n_rounds"])
    ids = pol["IDpol"].to_numpy()
    sev = {"glm": np.asarray(gamma.predict(features.glm_matrix(pol, s_spec, unseen_policy="ref"))),
           "xgb": sbooster.predict(sv._dm(Xs_all))}
    sev = {k: v * sv.tail_scale(tr_claims, pd.Series(v, index=ids)) for k, v in sev.items()}
    sev["const"] = np.full(len(pol), tr_claims["ClaimAmount"].mean())

    loss_raw = loss.reindex(ids).fillna(0.0).to_numpy()
    cap = thr[sv.EVAL_CAP_Q]
    raw = claims_all()
    loss_cap = raw.assign(c=np.minimum(raw["ClaimAmount"], cap)).groupby("IDpol")["c"].sum() \
        .reindex(ids).fillna(0.0).to_numpy()
    e, yc = e_all[is_test], pol[features.TARGET].to_numpy()[is_test]
    lt, lc = loss_raw[is_test], loss_cap[is_test]
    pp = {"glm_x_glm": mu_glm * sev["glm"], "mono_x_xgb": mu_mono * sev["xgb"],
          "mono_x_glm": mu_mono * sev["glm"], "mono_x_const": mu_mono * sev["const"]}
    row = {"seed": seed,
           "freq_gini_glm": metrics.gini(yc, e, mu_glm[is_test]), "freq_gini_mono": metrics.gini(yc, e, mu_mono[is_test]),
           "freq_dev_glm": float(metrics.poisson_deviance_terms(yc, mu_glm[is_test]).mean()),
           "freq_dev_mono": float(metrics.poisson_deviance_terms(yc, mu_mono[is_test]).mean())}
    for name, mu in pp.items():
        row[f"pp_gini_{name}"] = metrics.gini(lt, e, mu[is_test])
        row[f"pp_gini_capped_{name}"] = metrics.gini(lc, e, mu[is_test])

    frame = pd.DataFrame({"split": pol["split"], "exposure_c": e_all, "loss_raw": loss_raw, "mu_freq_mono": mu_mono})
    sim, _ = evaluate_severity(frame, sev["xgb"])
    row.update(sim)
    return row


def main() -> None:
    t0 = time.time()
    pol, claims = sv.load_data()
    con = connect(read_only=True)
    base = con.execute("SELECT IDpol, ClaimNb FROM raw_freq").df()
    loss = con.execute("SELECT IDpol, sev_amount FROM policy_clean").df().set_index("IDpol")["sev_amount"]
    con.close()
    saved = pd.read_parquet(config.SPLIT_PATH).set_index("IDpol")["split"]
    if not (make_split(base, config.SEED).set_index("IDpol")["split"] == saved.sort_index()).all():
        raise AssertionError("seed 42 does not reproduce the saved split")

    rows = []
    for seed in SEEDS:
        rows.append(run_seed(seed, pol, claims, base, loss))
        if seed == config.SEED:
            ref = pd.read_csv(config.TABLES_DIR / "p5_scenarios_base.csv").set_index("scenario")
            if abs(rows[0]["R10_20_exp_profit_pct"] - ref.loc["R10_20", "exp_d_profit_pct_of_base_premium"]) > 1e-6:
                raise AssertionError("seed 42 does not reproduce p5_scenarios_base.csv")
        pd.DataFrame(rows).to_csv(OUT, index=False)
        r = rows[-1]
        print(f"seed {seed}: freq gini glm={r['freq_gini_glm']:.3f} mono={r['freq_gini_mono']:.3f} | pp gini "
              f"glm={r['pp_gini_glm_x_glm']:.3f} adopted={r['pp_gini_mono_x_xgb']:.3f} const={r['pp_gini_mono_x_const']:.3f} | "
              f"R10_20 worst={r['R10_20_worst_profit_pct']:+.2f} C2 worst={r['C2_worst_profit_pct']:+.2f} "
              f"rule={r['rule_selected']} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
