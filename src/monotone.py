"""Phase 4, step 3: monotone-constrained vs unconstrained frequency XGBoost.

    python -m src.monotone

Variants (same hyperparameters as the tuned Phase 2 model; only the number of rounds is re-selected by CV early stopping):
  unconstrained  - the Phase 2 model
  mono_bm        - BonusMalus must be non-decreasing (decided: business logic, higher malus = worse record)
  mono_bm_age    - additionally DrivAge non-increasing. NOT adopted: the train EDA shows the DrivAge effect is
                   flat after ~30 with small bumps, so a monotone age constraint is only a sensitivity check.
Same split, same metrics as Phase 2. Test is evaluated once per variant after the rounds are fixed by CV.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb

from src import config, features, frequency as fq, metrics
from src.premium import MODEL_DIR, PREMIUM_PATH

VARIANTS = {"unconstrained": {}, "mono_bm": {"BonusMalus": 1}, "mono_bm_age": {"BonusMalus": 1, "DrivAge": -1}}
MONO_PRED_PATH = config.PROCESSED_DIR / "monotone_predictions.parquet"


def constraint_string(cols: list[str], cons: dict[str, int]) -> str:
    return "(" + ",".join(str(cons.get(c, 0)) for c in cols) + ")"


def booster_path(variant: str):
    return MODEL_DIR / f"freq_xgb_{variant}.json"


def main() -> None:
    train, test = fq.load_split()
    pol_all = features.load_policies()
    Xx_tr, cats = features.xgb_frame(train)
    Xx_te, _ = features.xgb_frame(test, cats)
    Xx_all, _ = features.xgb_frame(pol_all, cats)
    cols = Xx_tr.columns.tolist()
    base = json.loads(fq.BEST_PARAMS_PATH.read_text(encoding="utf-8"))["params"]
    y, e = train[features.TARGET].to_numpy(), train[features.EXPOSURE].to_numpy()
    folds = train["cv_fold"].to_numpy()
    mu_null_oof = np.zeros(len(train))
    for k in range(config.N_FOLDS):
        mu_null_oof[folds == k] = fq.null_mu(train[folds != k], train[folds == k])

    prem = pd.read_parquet(PREMIUM_PATH).set_index("IDpol")
    te_prem = prem.loc[test["IDpol"]]
    rows, preds = [], {"IDpol": pol_all["IDpol"].to_numpy()}
    for name, cons in VARIANTS.items():
        params = fq.xgb_params({**base, "monotone_constraints": constraint_string(cols, cons)})
        oof, iters = np.zeros(len(train)), []
        for k in range(config.N_FOLDS):
            tr, va = folds != k, folds == k
            booster = xgb.train(params, fq.dmatrix(Xx_tr[tr], e[tr], y[tr]), num_boost_round=fq.MAX_ROUNDS,
                                evals=[(fq.dmatrix(Xx_tr[va], e[va], y[va]), "val")], early_stopping_rounds=fq.EARLY_STOP,
                                verbose_eval=False)
            iters.append(int(booster.best_iteration) + 1)
            oof[va] = booster.predict(fq.dmatrix(Xx_tr[va], e[va]), iteration_range=(0, booster.best_iteration + 1))
        n_rounds = int(round(np.mean(iters) * 1.1))
        final = xgb.train(params, fq.dmatrix(Xx_tr, e, y), num_boost_round=n_rounds)
        final.save_model(booster_path(name))
        mu_te = final.predict(fq.dmatrix(Xx_te, test[features.EXPOSURE]))
        preds[f"mu_freq_{name}"] = final.predict(fq.dmatrix(Xx_all, pol_all[features.EXPOSURE]))
        cv_s = metrics.summarize_frequency(y, e, oof, mu_null_oof)
        te_s = metrics.summarize_frequency(test[features.TARGET], test[features.EXPOSURE], mu_te,
                                           fq.null_mu(train, test))
        pp = mu_te * te_prem["sev_xgb_scaled"].to_numpy()
        pp_gini = metrics.gini(te_prem["loss_raw"].to_numpy(), te_prem["exposure_c"].to_numpy(), pp)
        pp_dev = metrics.tweedie_deviance_terms(te_prem["loss_raw"].to_numpy(), pp, 1.5).mean()
        for ds, s in (("train_cv_oof", cv_s), ("test", te_s)):
            rows.append({"variant": name, "constraints": json.dumps(cons), "n_rounds": n_rounds, "dataset": ds, **s,
                         **({"pp_gini_loss_cost": pp_gini, "pp_tweedie_deviance": pp_dev} if ds == "test" else {})})
        print(f"{name}: rounds={n_rounds} cv_dev={cv_s['mean_deviance_per_policy']:.6f} test_dev={te_s['mean_deviance_per_policy']:.6f} "
              f"test_gini={te_s['gini']:.4f} pp_gini={pp_gini:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(config.TABLES_DIR / "monotone_comparison.csv", index=False)
    pd.DataFrame(preds).to_parquet(MONO_PRED_PATH, index=False)


if __name__ == "__main__":
    main()
