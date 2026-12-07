"""Phase 3: claim-severity models. Gamma GLM (baseline, log link) vs XGBoost (reg:gamma).

    python -m src.severity tune    # CV on TRAIN only, per extreme-value variant; saves best params and OOF
    python -m src.severity final   # refit on full train, evaluate on TEST (once), tables and figures

Population: policies whose ClaimNb equals their number of severity rows (sev_n > 0, not is_mismatch).
Same split file and same frozen feature design as the frequency models; Exposure and ClaimNb are NOT features.
Target: per-policy average claim amount, weight = number of claims kept (identical fit to claim-level Gamma).

Extreme-value variants change only the TRAINING target (thresholds = train quantiles of per-claim amounts):
  none | cap_p99 | cap_p995 | cap_p999 | excl_p999 (drop claims above the p99.9 threshold).
Every variant is scored on the SAME two fixed evaluation targets: raw amounts and amounts capped at train p99.5.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb

from src import config, features, metrics
from src.sql_runner import connect

VARIANTS = ["none", "cap_p99", "cap_p995", "cap_p999", "excl_p999"]
VARIANT_Q = {"cap_p99": 0.99, "cap_p995": 0.995, "cap_p999": 0.999, "excl_p999": 0.999}
EVAL_CAP_Q = 0.995
N_CONFIGS = 12
EARLY_STOP = 50
MAX_ROUNDS = 2000
NTHREAD = 4

BEST_PATH = config.TABLES_DIR / "sev_xgb_best_params.json"
OOF_PATH = config.PROCESSED_DIR / "sev_oof.parquet"
PRED_PATH = config.PROCESSED_DIR / "sev_predictions.parquet"


# ------------------------------------------------------------------ data
def load_data():
    """Returns (policies with sev population flag, claims of the severity population)."""
    pol = features.load_policies()
    con = connect(read_only=True)
    extra = con.execute("SELECT IDpol, sev_n, is_mismatch FROM policy_clean").df()
    claims = con.execute(
        "SELECT s.IDpol, s.ClaimAmount FROM raw_sev s JOIN policy_clean p USING (IDpol) "
        "WHERE p.sev_n > 0 AND NOT p.is_mismatch ORDER BY s.IDpol, s.ClaimAmount"
    ).df()
    con.close()
    pol = pol.merge(extra, on="IDpol", how="left")
    pol["in_sev_pop"] = (pol["sev_n"] > 0) & (~pol["is_mismatch"])
    return pol, claims


def thresholds(train_claims: pd.DataFrame) -> dict[float, float]:
    return {q: float(np.quantile(train_claims["ClaimAmount"], q)) for q in (0.99, 0.995, 0.999)}


def transform_claims(claims: pd.DataFrame, variant: str, thr: dict[float, float]) -> pd.DataFrame:
    if variant == "none":
        return claims
    t = thr[VARIANT_Q[variant]]
    if variant.startswith("cap"):
        return claims.assign(ClaimAmount=np.minimum(claims["ClaimAmount"], t))
    return claims[claims["ClaimAmount"] <= t]


def policy_targets(claims_t: pd.DataFrame) -> pd.DataFrame:
    g = claims_t.groupby("IDpol")["ClaimAmount"].agg(n="count", y="mean")
    return g


# ------------------------------------------------------------------ fitting
def fit_gamma_glm(X: pd.DataFrame, y, w):
    model = sm.GLM(np.asarray(y), X, family=sm.families.Gamma(link=sm.families.links.Log()), var_weights=np.asarray(w))
    return model.fit(maxiter=100)


def xgb_params(cfg: dict, base_score: float) -> dict:
    return {"objective": "reg:gamma", "eval_metric": "gamma-deviance", "tree_method": "hist",
            "seed": config.SEED, "nthread": NTHREAD, "base_score": base_score, **cfg}


def sample_configs(n: int) -> list[dict]:
    rng = np.random.default_rng(config.SEED)
    space = {"max_depth": [1, 2, 3, 4], "eta": [0.02, 0.05], "min_child_weight": [10, 30, 100, 300],
             "subsample": [0.7, 1.0], "colsample_bytree": [0.5, 0.8, 1.0], "reg_lambda": [1, 10, 100]}
    base = {"max_depth": 2, "eta": 0.05, "min_child_weight": 30, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10}
    configs, seen = [base], {json.dumps(base, sort_keys=True)}
    while len(configs) < n:
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    return configs


def _dm(X, y=None, w=None):
    return xgb.DMatrix(X, label=y, weight=w, enable_categorical=True)


# ------------------------------------------------------------------ evaluation (claim level, fixed targets)
def eval_claims(claims: pd.DataFrame, mu: pd.Series, target: str, thr: dict, scale: float = 1.0) -> dict:
    """Claim-level Gamma deviance of policy-level predictions `mu` (indexed by IDpol) on a fixed target."""
    y = claims["ClaimAmount"].to_numpy()
    if target == "cap_p995":
        y = np.minimum(y, thr[EVAL_CAP_Q])
    m = mu.reindex(claims["IDpol"]).to_numpy() * scale
    terms = metrics.gamma_deviance_terms(y, m)
    return {"n_claims": len(y), "mean_deviance": float(terms.mean()),
            "actual_over_predicted_mean": float(y.sum() / m.sum()),
            "top10_claims_share_of_deviance": float(np.sort(terms)[-10:].sum() / terms.sum())}


def tail_scale(claims_raw: pd.DataFrame, mu: pd.Series) -> float:
    """Global factor that makes the average prediction match the average RAW claim (computed on training data)."""
    return float(claims_raw["ClaimAmount"].sum() / mu.reindex(claims_raw["IDpol"]).sum())


def score_row(claims, mu, thr, scale_from=None) -> dict:
    """Metrics of one prediction vector on both fixed targets; `scale_from` = (claims, mu) used for the tail scale."""
    sc = tail_scale(*(scale_from or (claims, mu)))
    raw, cap = eval_claims(claims, mu, "raw", thr), eval_claims(claims, mu, "cap_p995", thr)
    raw_s = eval_claims(claims, mu, "raw", thr, sc)
    return {"n_claims": raw["n_claims"], "dev_raw": raw["mean_deviance"], "dev_cap_p995": cap["mean_deviance"],
            "ae_mean_raw": raw["actual_over_predicted_mean"], "ae_mean_cap_p995": cap["actual_over_predicted_mean"],
            "top10_share_of_raw_deviance": raw["top10_claims_share_of_deviance"],
            "tail_scale": sc, "dev_raw_tail_scaled": raw_s["mean_deviance"],
            "ae_mean_raw_tail_scaled": raw_s["actual_over_predicted_mean"]}


# ------------------------------------------------------------------ stages
def tune() -> None:
    t0 = time.time()
    pol, claims = load_data()
    train = pol[(pol["split"] == "train") & pol["in_sev_pop"]].reset_index(drop=True)
    tr_claims = claims[claims["IDpol"].isin(train["IDpol"])]
    thr = thresholds(tr_claims)
    pd.DataFrame([{"quantile": q, "threshold": v} for q, v in thr.items()]).to_csv(
        config.TABLES_DIR / "sev_cap_thresholds.csv", index=False)
    print("train claims", len(tr_claims), "thresholds", {k: round(v, 2) for k, v in thr.items()}, flush=True)

    spec = features.fit_glm_design(train)
    Xg = features.glm_matrix(train, spec)
    Xx, _ = features.xgb_frame(train)
    folds = train["cv_fold"].to_numpy()
    ids = train["IDpol"].to_numpy()
    rows, best_params, oof_cols = [], {}, {"IDpol": ids}

    for variant in VARIANTS:
        tv = transform_claims(tr_claims, variant, thr)
        tgt = policy_targets(tv).reindex(ids)          # NaN for policies with no kept claim
        fit_ok = tgt["n"].notna().to_numpy()
        y = tgt["y"].to_numpy()
        w = tgt["n"].to_numpy()

        # --- GLM out-of-fold
        glm_oof = np.zeros(len(train))
        for k in range(config.N_FOLDS):
            tr = (folds != k) & fit_ok
            res = fit_gamma_glm(Xg[tr], y[tr], w[tr])
            glm_oof[folds == k] = np.asarray(res.predict(Xg[folds == k]))
        oof_cols[f"glm_{variant}"] = glm_oof

        # --- XGBoost random search
        best = None
        for i, cfg in enumerate(sample_configs(N_CONFIGS)):
            oof, iters = np.zeros(len(train)), []
            for k in range(config.N_FOLDS):
                tr, va = (folds != k) & fit_ok, (folds == k) & fit_ok
                bs = float(np.average(y[tr], weights=w[tr]))
                booster = xgb.train(xgb_params(cfg, bs), _dm(Xx[tr], y[tr], w[tr]), num_boost_round=MAX_ROUNDS,
                                    evals=[(_dm(Xx[va], y[va], w[va]), "val")], early_stopping_rounds=EARLY_STOP,
                                    verbose_eval=False)
                iters.append(int(booster.best_iteration) + 1)
                oof[folds == k] = booster.predict(_dm(Xx[folds == k]), iteration_range=(0, booster.best_iteration + 1))
            # selection criterion: claim-level deviance on the variant's OWN training target (train OOF only)
            own = eval_claims(tv, pd.Series(oof, index=ids), "raw", thr)["mean_deviance"]
            if best is None or own < best["own"]:
                best = {"own": own, "cfg": cfg, "iters": iters, "oof": oof, "id": i}
        n_rounds = int(round(np.mean(best["iters"]) * 1.1))
        best_params[variant] = {"params": best["cfg"], "n_rounds": n_rounds, "config_id": best["id"]}
        oof_cols[f"xgb_{variant}"] = best["oof"]

        for model, oof in (("gamma_glm", glm_oof), ("xgboost_gamma", best["oof"])):
            mu = pd.Series(oof, index=ids)
            own = eval_claims(tv, mu, "raw", thr)["mean_deviance"]
            rows.append({"variant": variant, "model": model, "dataset": "train_cv_oof",
                         "dev_own_training_target": own, **score_row(tr_claims, mu, thr)})
        print(f"{variant}: done ({(time.time() - t0) / 60:.1f} min) best xgb cfg {best['cfg']} rounds={n_rounds}", flush=True)

    BEST_PATH.write_text(json.dumps({"variants": best_params, "seed": config.SEED}, indent=2), encoding="utf-8")
    pd.DataFrame(oof_cols).to_parquet(OOF_PATH, index=False)
    cv = pd.DataFrame(rows)
    cv.to_csv(config.TABLES_DIR / "sev_cv_scores.csv", index=False)
    print(cv[["variant", "model", "dev_raw", "dev_cap_p995", "ae_mean_raw", "top10_share_of_raw_deviance"]]
          .round(4).to_string(index=False))
    print(f"tune finished in {(time.time() - t0) / 60:.1f} min")


def final() -> None:
    from src import severity_report

    pol, claims = load_data()
    train = pol[(pol["split"] == "train") & pol["in_sev_pop"]].reset_index(drop=True)
    test = pol[(pol["split"] == "test") & pol["in_sev_pop"]].reset_index(drop=True)
    tr_claims = claims[claims["IDpol"].isin(train["IDpol"])]
    te_claims = claims[claims["IDpol"].isin(test["IDpol"])]
    thr = thresholds(tr_claims)
    best = json.loads(BEST_PATH.read_text(encoding="utf-8"))["variants"]

    spec = features.fit_glm_design(train)
    Xg_tr = features.glm_matrix(train, spec)
    Xx_tr, cats = features.xgb_frame(train)
    Xg_all = features.glm_matrix(pol, spec, unseen_policy="ref")
    Xx_all, _ = features.xgb_frame(pol, cats, unseen_policy="nan")
    all_ids = pol["IDpol"].to_numpy()
    tr_ids, te_ids = train["IDpol"].to_numpy(), test["IDpol"].to_numpy()
    in_tr = pol["IDpol"].isin(tr_ids).to_numpy()
    in_te = pol["IDpol"].isin(te_ids).to_numpy()

    preds, glm_models = {}, {}
    for variant in VARIANTS:
        tv = transform_claims(tr_claims, variant, thr)
        tgt = policy_targets(tv).reindex(tr_ids)
        ok = tgt["n"].notna().to_numpy()
        y, w = tgt["y"].to_numpy(), tgt["n"].to_numpy()
        res = fit_gamma_glm(Xg_tr[ok], y[ok], w[ok])
        glm_models[variant] = res
        bs = float(np.average(y[ok], weights=w[ok]))
        b = best[variant]
        booster = xgb.train(xgb_params(b["params"], bs), _dm(Xx_tr[ok], y[ok], w[ok]), num_boost_round=b["n_rounds"])
        preds[(variant, "gamma_glm")] = pd.Series(np.asarray(res.predict(Xg_all)), index=all_ids)
        preds[(variant, "xgboost_gamma")] = pd.Series(booster.predict(_dm(Xx_all)), index=all_ids)
    severity_report.write_all(pol, train, test, tr_claims, te_claims, thr, preds, glm_models, spec)


if __name__ == "__main__":
    {"tune": tune, "final": final}[sys.argv[1]]()
