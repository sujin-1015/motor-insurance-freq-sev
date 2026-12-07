"""Phase 4, step 1: refit the final frequency / severity models and assemble expected loss (pure premium).

    python -m src.premium

Pure premium (expected loss of a policy) = predicted claim count (frequency model, incl. exposure) x predicted
claim severity (cap p99.5 training target x tail-scale factor, see CLAUDE.md). Claim = claim with a recorded payment.
Pipelines: GLM x GLM, XGBoost x XGBoost, and a direct Tweedie GLM (sanity check of the multiplicative structure).
The refit is checked against the Phase 2/3 saved predictions (same seed, same data, same parameters).
Boosters are stored in data/processed/models/ for the explanation steps.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb

from src import config, features, frequency as fq, severity as sv
from src.sql_runner import connect

MODEL_DIR = config.PROCESSED_DIR / "models"
PREMIUM_PATH = config.PROCESSED_DIR / "premium_predictions.parquet"
TWEEDIE_POWER = 1.5
SEV_VARIANT = "cap_p995"


def _max_rel_diff(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))


def fit_frequency(pol: pd.DataFrame) -> tuple[dict, xgb.Booster]:
    train = pol[pol["split"] == "train"].reset_index(drop=True)
    spec = features.fit_glm_design(train)
    Xg_tr, Xg_all = features.glm_matrix(train, spec), features.glm_matrix(pol, spec)
    glm = fq.fit_glm(Xg_tr, train[features.TARGET], train[features.EXPOSURE])
    best = json.loads(fq.BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    Xx_tr, cats = features.xgb_frame(train)
    Xx_all, _ = features.xgb_frame(pol, cats)
    booster = xgb.train(fq.xgb_params(best["params"]), fq.dmatrix(Xx_tr, train[features.EXPOSURE], train[features.TARGET]),
                        num_boost_round=best["n_rounds"])
    out = {"glm": fq.glm_mu(glm, Xg_all, pol[features.EXPOSURE]),
           "xgb": booster.predict(fq.dmatrix(Xx_all, pol[features.EXPOSURE])),
           "spec": spec, "Xg_all": Xg_all, "Xg_tr": Xg_tr, "train": train, "glm_model": glm}
    return out, booster


def fit_tweedie(pol: pd.DataFrame, fqres: dict, loss_cap: np.ndarray) -> np.ndarray:
    """Direct Tweedie GLM on capped policy loss (offset log Exposure), same frozen GLM design."""
    tr = (pol["split"] == "train").to_numpy()
    model = sm.GLM(loss_cap[tr], fqres["Xg_all"][tr],
                   family=sm.families.Tweedie(var_power=TWEEDIE_POWER, link=sm.families.links.Log()),
                   offset=np.log(pol.loc[tr, features.EXPOSURE].to_numpy()))
    res = model.fit(maxiter=100)
    return np.asarray(res.predict(fqres["Xg_all"], offset=np.log(pol[features.EXPOSURE].to_numpy())))


def fit_severity(pol: pd.DataFrame, claims: pd.DataFrame) -> tuple[dict, xgb.Booster]:
    train = pol[(pol["split"] == "train") & pol["in_sev_pop"]].reset_index(drop=True)
    tr_claims = claims[claims["IDpol"].isin(train["IDpol"])]
    thr = sv.thresholds(tr_claims)
    spec = features.fit_glm_design(train)
    Xg_tr = features.glm_matrix(train, spec)
    Xg_all = features.glm_matrix(pol, spec, unseen_policy="ref")
    Xx_tr, cats = features.xgb_frame(train)
    Xx_all, _ = features.xgb_frame(pol, cats, unseen_policy="nan")
    tv = sv.transform_claims(tr_claims, SEV_VARIANT, thr)
    tgt = sv.policy_targets(tv).reindex(train["IDpol"].to_numpy())
    ok = tgt["n"].notna().to_numpy()
    y, w = tgt["y"].to_numpy(), tgt["n"].to_numpy()
    glm = sv.fit_gamma_glm(Xg_tr[ok], y[ok], w[ok])
    best = json.loads(sv.BEST_PATH.read_text(encoding="utf-8"))["variants"][SEV_VARIANT]
    bs = float(np.average(y[ok], weights=w[ok]))
    booster = xgb.train(sv.xgb_params(best["params"], bs), sv._dm(Xx_tr[ok], y[ok], w[ok]), num_boost_round=best["n_rounds"])
    ids = pol["IDpol"].to_numpy()
    mu = {"glm": pd.Series(np.asarray(glm.predict(Xg_all)), index=ids),
          "xgb": pd.Series(booster.predict(sv._dm(Xx_all)), index=ids)}
    scale = {k: sv.tail_scale(tr_claims, v) for k, v in mu.items()}
    return {"mu": mu, "scale": scale, "thr": thr, "train": train, "Xx_tr": Xx_tr}, booster


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pol, claims = sv.load_data()
    con = connect(read_only=True)
    loss = con.execute("SELECT IDpol, sev_amount FROM policy_clean").df().set_index("IDpol")["sev_amount"]
    raw_all = con.execute("SELECT IDpol, ClaimAmount FROM raw_sev WHERE IDpol IN (SELECT IDpol FROM raw_freq)").df()
    con.close()

    fqres, fbooster = fit_frequency(pol)
    fbooster.save_model(MODEL_DIR / "freq_xgb.json")
    sres, sbooster = fit_severity(pol, claims)
    sbooster.save_model(MODEL_DIR / "sev_xgb_cap_p995.json")

    cap = sres["thr"][sv.EVAL_CAP_Q]
    loss_cap = raw_all.assign(c=np.minimum(raw_all["ClaimAmount"], cap)).groupby("IDpol")["c"].sum() \
        .reindex(pol["IDpol"]).fillna(0.0).to_numpy()
    tw = fit_tweedie(pol, fqres, loss_cap)
    tr = (pol["split"] == "train").to_numpy()
    loss_raw = loss.reindex(pol["IDpol"]).to_numpy()
    tw_scale = float(loss_raw[tr].sum() / tw[tr].sum())

    ids = pol["IDpol"].to_numpy()
    out = pol[["IDpol", "split", "cv_fold", features.EXPOSURE, features.TARGET]].copy()
    out["loss_raw"] = loss_raw
    out["loss_cap_p995"] = loss_cap
    out["mu_freq_glm"], out["mu_freq_xgb"] = fqres["glm"], fqres["xgb"]
    for k in ("glm", "xgb"):
        out[f"sev_{k}_scaled"] = sres["mu"][k].reindex(ids).to_numpy() * sres["scale"][k]
        out[f"pp_{k}"] = out[f"mu_freq_{k}"] * out[f"sev_{k}_scaled"]
    out["pp_tweedie"] = tw * tw_scale
    out.to_parquet(PREMIUM_PATH, index=False)

    # ---- reproducibility checks against the saved Phase 2 / Phase 3 predictions
    f_saved = pd.read_parquet(fq.PRED_PATH).set_index("IDpol")
    s_saved = pd.read_parquet(sv.PRED_PATH).set_index("IDpol")
    chk = pd.DataFrame([
        {"check": "freq_glm_vs_phase2", "max_rel_diff": _max_rel_diff(out.set_index("IDpol").loc[f_saved.index, "mu_freq_glm"], f_saved["mu_glm"])},
        {"check": "freq_xgb_vs_phase2", "max_rel_diff": _max_rel_diff(out.set_index("IDpol").loc[f_saved.index, "mu_freq_xgb"], f_saved["mu_xgb"])},
        {"check": "sev_glm_vs_phase3", "max_rel_diff": _max_rel_diff(sres["mu"]["glm"].reindex(s_saved.index), s_saved[f"mu_gamma_glm_{SEV_VARIANT}"])},
        {"check": "sev_xgb_vs_phase3", "max_rel_diff": _max_rel_diff(sres["mu"]["xgb"].reindex(s_saved.index), s_saved[f"mu_xgboost_gamma_{SEV_VARIANT}"])},
    ])
    chk.to_csv(config.TABLES_DIR / "phase4_reproducibility_check.csv", index=False)
    pd.DataFrame([{"component": "sev_glm", "tail_scale": sres["scale"]["glm"]},
                  {"component": "sev_xgb", "tail_scale": sres["scale"]["xgb"]},
                  {"component": "tweedie_glm", "tail_scale": tw_scale}]).to_csv(
        config.TABLES_DIR / "phase4_tail_scales.csv", index=False)
    print(chk.to_string(index=False))
    print("tail scales", sres["scale"], "tweedie", tw_scale)


if __name__ == "__main__":
    main()
