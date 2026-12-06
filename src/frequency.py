"""Phase 2: claim-frequency models. Poisson GLM (baseline, log-Exposure offset) vs XGBoost (count:poisson).

    python -m src.frequency tune    # CV on TRAIN only: GLM OOF + XGBoost random search; saves best params
    python -m src.frequency final   # refit on full train, evaluate on TEST (done once), tables and figures

Both models use the same policies, the same split file and the same metrics (src/metrics.py).
The test set is only read in `final`, after hyperparameters were fixed in `tune`.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb

from src import config, features, metrics

BEST_PARAMS_PATH = config.TABLES_DIR / "freq_xgb_best_params.json"
OOF_PATH = config.PROCESSED_DIR / "freq_oof.parquet"
PRED_PATH = config.PROCESSED_DIR / "freq_predictions.parquet"
N_CONFIGS = 14
EARLY_STOP = 30
MAX_ROUNDS = 1500


# ------------------------------------------------------------------ data
def load_split():
    df = features.load_policies()
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    return train, test


def null_mu(train_part: pd.DataFrame, target_part: pd.DataFrame) -> np.ndarray:
    rate = train_part[features.TARGET].sum() / train_part[features.EXPOSURE].sum()
    return rate * target_part[features.EXPOSURE].to_numpy()


# ------------------------------------------------------------------ GLM
def fit_glm(X: pd.DataFrame, y, exposure):
    model = sm.GLM(np.asarray(y), X, family=sm.families.Poisson(), offset=np.log(np.asarray(exposure)))
    return model.fit(maxiter=100)


def glm_mu(result, X: pd.DataFrame, exposure) -> np.ndarray:
    return np.asarray(result.predict(X, offset=np.log(np.asarray(exposure))))


# ------------------------------------------------------------------ XGBoost
def dmatrix(X: pd.DataFrame, exposure, y=None) -> xgb.DMatrix:
    return xgb.DMatrix(X, label=y, base_margin=np.log(np.asarray(exposure)), enable_categorical=True)


def xgb_params(cfg: dict) -> dict:
    return {
        "objective": "count:poisson", "eval_metric": "poisson-nloglik", "tree_method": "hist",
        "seed": config.SEED, "nthread": os.cpu_count() or 4, **cfg,
    }


def sample_configs(n: int) -> list[dict]:
    rng = np.random.default_rng(config.SEED)
    space = {
        "max_depth": [2, 3, 4, 5, 6], "eta": [0.05, 0.1], "min_child_weight": [5, 10, 20, 50, 100],
        "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.5, 0.7, 1.0], "reg_lambda": [1, 10, 50],
    }
    configs = [{"max_depth": 4, "eta": 0.1, "min_child_weight": 20, "subsample": 0.8,
                "colsample_bytree": 0.8, "reg_lambda": 10}]  # a sensible fixed starting point
    seen = {json.dumps(configs[0], sort_keys=True)}
    while len(configs) < n:
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    return configs


def cv_xgb(train: pd.DataFrame, Xtr: pd.DataFrame, cfg: dict):
    y = train[features.TARGET].to_numpy()
    e = train[features.EXPOSURE].to_numpy()
    folds = train["cv_fold"].to_numpy()
    oof = np.zeros(len(train))
    best_iters = []
    for k in range(config.N_FOLDS):
        tr, va = folds != k, folds == k
        dtr, dva = dmatrix(Xtr[tr], e[tr], y[tr]), dmatrix(Xtr[va], e[va], y[va])
        booster = xgb.train(xgb_params(cfg), dtr, num_boost_round=MAX_ROUNDS, evals=[(dva, "val")],
                            early_stopping_rounds=EARLY_STOP, verbose_eval=False)
        best_iters.append(int(booster.best_iteration) + 1)
        oof[va] = booster.predict(dva, iteration_range=(0, booster.best_iteration + 1))
    return oof, best_iters


# ------------------------------------------------------------------ stages
def tune() -> None:
    t0 = time.time()
    train, _ = load_split()
    y = train[features.TARGET].to_numpy()
    e = train[features.EXPOSURE].to_numpy()
    folds = train["cv_fold"].to_numpy()
    mu_null_oof = np.zeros(len(train))
    for k in range(config.N_FOLDS):
        mu_null_oof[folds == k] = null_mu(train[folds != k], train[folds == k])

    # --- GLM out-of-fold predictions (design learned from train only)
    spec = features.fit_glm_design(train)
    Xg = features.glm_matrix(train, spec)
    glm_oof = np.zeros(len(train))
    for k in range(config.N_FOLDS):
        res = fit_glm(Xg[folds != k], y[folds != k], e[folds != k])
        glm_oof[folds == k] = glm_mu(res, Xg[folds == k], e[folds == k])
    print(f"GLM CV done ({time.time() - t0:.0f}s)", flush=True)
    glm_summary = metrics.summarize_frequency(y, e, glm_oof, mu_null_oof)

    # --- XGBoost random search
    Xx, _ = features.xgb_frame(train)
    rows, best = [], None
    for i, cfg in enumerate(sample_configs(N_CONFIGS)):
        t1 = time.time()
        oof, iters = cv_xgb(train, Xx, cfg)
        s = metrics.summarize_frequency(y, e, oof, mu_null_oof)
        row = {"config_id": i, **cfg, "mean_best_iter": float(np.mean(iters)), "best_iters": json.dumps(iters),
               "cv_mean_deviance_per_policy": s["mean_deviance_per_policy"], "cv_gini": s["gini"],
               "seconds": round(time.time() - t1, 1)}
        rows.append(row)
        pd.DataFrame(rows).to_csv(config.TABLES_DIR / "freq_xgb_cv_search.csv", index=False)
        print(f"cfg {i}: dev={row['cv_mean_deviance_per_policy']:.6f} gini={row['cv_gini']:.4f} "
              f"iters={row['mean_best_iter']:.0f} ({row['seconds']}s)", flush=True)
        if best is None or row["cv_mean_deviance_per_policy"] < best[0]["cv_mean_deviance_per_policy"]:
            best = (row, cfg, oof, iters, s)

    row, cfg, oof, iters, xgb_summary = best
    n_rounds = int(round(np.mean(iters) * 1.1))  # slightly more rounds: final fit uses 25% more data than a CV fit
    BEST_PARAMS_PATH.write_text(json.dumps({"params": cfg, "n_rounds": n_rounds, "config_id": int(row["config_id"]),
                                            "seed": config.SEED}, indent=2), encoding="utf-8")
    pd.DataFrame({"IDpol": train["IDpol"], "mu_glm_oof": glm_oof, "mu_xgb_oof": oof, "mu_null_oof": mu_null_oof}
                 ).to_parquet(OOF_PATH, index=False)
    cv = pd.DataFrame([{"model": "poisson_glm", **glm_summary}, {"model": "xgboost_poisson", **xgb_summary}])
    cv.insert(1, "dataset", "train_cv_oof")
    cv.to_csv(config.TABLES_DIR / "freq_cv_scores.csv", index=False)
    print(cv.to_string(index=False))
    print(f"tune finished in {(time.time() - t0) / 60:.1f} min; best config {cfg}, n_rounds={n_rounds}")


def final() -> None:
    from src import frequency_report  # figures/tables (kept separate to keep this module small)

    train, test = load_split()
    spec = features.fit_glm_design(train)
    Xg_tr, Xg_te = features.glm_matrix(train, spec), features.glm_matrix(test, spec)
    glm = fit_glm(Xg_tr, train[features.TARGET], train[features.EXPOSURE])

    best = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    Xx_tr, cats = features.xgb_frame(train)
    Xx_te, _ = features.xgb_frame(test, cats)
    dtr = dmatrix(Xx_tr, train[features.EXPOSURE], train[features.TARGET])
    dte = dmatrix(Xx_te, test[features.EXPOSURE])
    booster = xgb.train(xgb_params(best["params"]), dtr, num_boost_round=best["n_rounds"])

    preds = {
        "train": {"poisson_glm": glm_mu(glm, Xg_tr, train[features.EXPOSURE]),
                  "xgboost_poisson": booster.predict(dtr)},
        "test": {"poisson_glm": glm_mu(glm, Xg_te, test[features.EXPOSURE]),
                 "xgboost_poisson": booster.predict(dte)},
    }
    frequency_report.write_all(train, test, preds, glm, booster, Xx_tr.columns.tolist(), spec, best)


if __name__ == "__main__":
    {"tune": tune, "final": final}[sys.argv[1]]()
