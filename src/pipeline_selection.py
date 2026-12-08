"""Which pure-premium pipeline would a written rule pick, using TRAIN cross-validation only?

    python -m src.pipeline_selection     # run after: src.run_phase4

Why this exists: the adopted pipeline was assembled component by component, partly after test results had been
seen, and no train-CV table compared whole pipelines. This module adds that table.

SELECTION RULE (written after the test results were known, but before any train-CV pure-premium number was computed):
  1. Candidates: frequency {Poisson GLM, XGBoost with monotone BonusMalus} x severity {constant, Gamma GLM,
     XGBoost}, plus the direct Tweedie GLM. Unconstrained XGBoost frequency is shown as a benchmark only, because
     the BonusMalus effect has to be explainable.
  2. Primary metric: out-of-fold pure-premium Gini on raw loss (the project ranks policies by expected loss).
     Secondary: out-of-fold Tweedie deviance (power 1.5).
  3. "Best" = highest Gini among candidates. Another candidate is NOT distinguishable from it if the 95% paired
     bootstrap interval of the Gini difference includes 0 and its deviance is not significantly higher.
  4. Among the best and the candidates not distinguishable from it, take the simplest (order in SIMPLICITY).
Actual/expected is reported but not used: the tail scale sets it near 1 by construction.

Severity is predicted for every train policy of the held-out fold; cap threshold, tail scale and constant severity
are computed on the other folds. XGBoost hyperparameters and round counts were tuned on these same folds, so the
comparison slightly favours XGBoost. Intervals resample policies only (models are not refitted).
Test columns are descriptive: they are not used by the rule.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb

from src import config, features, frequency as fq, metrics, severity as sv
from src.bootstrap import WeightedGini
from src.monotone import MONO_PRED_PATH, VARIANTS as MONO_VARIANTS, constraint_string
from src.premium import PREMIUM_PATH, SEV_VARIANT, TWEEDIE_POWER

OUT = config.TABLES_DIR / "pipeline_selection.csv"
OOF_PATH = config.PROCESSED_DIR / "pipeline_oof.parquet"
B = 1000
ADOPTED = "mono_x_xgb"
GLM_GLM = "glm_x_glm"
SIMPLICITY = ["glm_x_const", "tweedie", "glm_x_glm", "mono_x_const", "mono_x_glm", "glm_x_xgb", "mono_x_xgb"]
BENCHMARKS = ["xgb_x_const", "xgb_x_glm", "xgb_x_xgb"]
FREQ = ["glm", "mono", "xgb"]
SEV = ["const", "glm", "xgb"]


def choose(table: pd.DataFrame) -> tuple[str, str, list[str]]:
    """Apply rule steps 3-4. `table` is indexed by pipeline with columns gini, diff_gini_lo/hi, diff_dev_lo
    (differences are `pipeline - best`). Returns (best, selected, pipelines not distinguishable from best)."""
    cand = table.loc[[p for p in SIMPLICITY if p in table.index]]
    best = cand["gini"].idxmax()
    same = [p for p, r in cand.iterrows()
            if p == best or (r["diff_gini_lo"] <= 0 <= r["diff_gini_hi"] and r["diff_dev_lo"] <= 0)]
    return best, same[0], same


# ------------------------------------------------------------------ out-of-fold predictions on train
def oof_predictions() -> pd.DataFrame:
    t0 = time.time()
    pol, claims = sv.load_data()
    train = pol[pol["split"] == "train"].reset_index(drop=True)
    ids = train["IDpol"].to_numpy()
    folds = train["cv_fold"].to_numpy()
    y, e = train[features.TARGET].to_numpy(), train[features.EXPOSURE].to_numpy()
    sev_pop = train[train["in_sev_pop"]].reset_index(drop=True)
    tr_claims = claims[claims["IDpol"].isin(sev_pop["IDpol"])]
    raw = claims_all()

    # frequency designs (same as src/premium.py and src/monotone.py)
    f_spec = features.fit_glm_design(train)
    Xg_f = features.glm_matrix(train, f_spec)
    Xx_f, _ = features.xgb_frame(train)
    best_f = json.loads(fq.BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    mono_tab = pd.read_csv(config.TABLES_DIR / "monotone_comparison.csv")
    mono_rounds = int(mono_tab.loc[mono_tab["variant"] == "mono_bm", "n_rounds"].iloc[0])
    f_setups = {
        "xgb": (fq.xgb_params(best_f["params"]), best_f["n_rounds"]),
        "mono": (fq.xgb_params({**best_f["params"], "monotone_constraints":
                                constraint_string(Xx_f.columns.tolist(), MONO_VARIANTS["mono_bm"])}), mono_rounds),
    }
    # severity designs (learned on the train severity population)
    s_spec = features.fit_glm_design(sev_pop)
    Xg_s = features.glm_matrix(sev_pop, s_spec)
    Xg_s_all = features.glm_matrix(train, s_spec, unseen_policy="ref")
    Xx_s, cats = features.xgb_frame(sev_pop)
    Xx_s_all, _ = features.xgb_frame(train, cats, unseen_policy="nan")
    best_s = json.loads(sv.BEST_PATH.read_text(encoding="utf-8"))["variants"][SEV_VARIANT]
    s_folds = sev_pop["cv_fold"].to_numpy()
    s_ids = sev_pop["IDpol"].to_numpy()

    loss_raw = raw.groupby("IDpol")["ClaimAmount"].sum().reindex(ids).fillna(0.0).to_numpy()
    out = {f"mu_{f}": np.zeros(len(train)) for f in FREQ}
    out.update({f"sev_{s}": np.zeros(len(train)) for s in SEV})
    out["pp_tweedie"] = np.zeros(len(train))

    for k in range(config.N_FOLDS):
        tr, va = folds != k, folds == k
        glm = fq.fit_glm(Xg_f[tr], y[tr], e[tr])
        out["mu_glm"][va] = fq.glm_mu(glm, Xg_f[va], e[va])
        for name, (params, rounds) in f_setups.items():
            booster = xgb.train(params, fq.dmatrix(Xx_f[tr], e[tr], y[tr]), num_boost_round=rounds)
            out[f"mu_{name}"][va] = booster.predict(fq.dmatrix(Xx_f[va], e[va]))

        fit_claims = tr_claims[tr_claims["IDpol"].isin(s_ids[s_folds != k])]
        thr = sv.thresholds(fit_claims)
        tgt = sv.policy_targets(sv.transform_claims(fit_claims, SEV_VARIANT, thr)).reindex(s_ids)
        ok = (s_folds != k) & tgt["n"].notna().to_numpy()
        ys, ws = tgt["y"].to_numpy(), tgt["n"].to_numpy()
        gamma = sv.fit_gamma_glm(Xg_s[ok], ys[ok], ws[ok])
        base = float(np.average(ys[ok], weights=ws[ok]))
        booster = xgb.train(sv.xgb_params(best_s["params"], base), sv._dm(Xx_s[ok], ys[ok], ws[ok]),
                            num_boost_round=best_s["n_rounds"])
        for name, mu in (("glm", np.asarray(gamma.predict(Xg_s_all))), ("xgb", booster.predict(sv._dm(Xx_s_all)))):
            out[f"sev_{name}"][va] = mu[va] * sv.tail_scale(fit_claims, pd.Series(mu, index=ids))
        out["sev_const"][va] = fit_claims["ClaimAmount"].mean()

        # direct Tweedie GLM on capped policy loss, rescaled to raw loss on the training folds
        cap = thr[sv.EVAL_CAP_Q]
        loss_cap = raw.assign(c=np.minimum(raw["ClaimAmount"], cap)).groupby("IDpol")["c"].sum() \
            .reindex(ids).fillna(0.0).to_numpy()
        tw = sm.GLM(loss_cap[tr], Xg_f[tr], family=sm.families.Tweedie(var_power=TWEEDIE_POWER,
                    link=sm.families.links.Log()), offset=np.log(e[tr])).fit(maxiter=100)
        scale = loss_raw[tr].sum() / np.asarray(tw.predict(Xg_f[tr], offset=np.log(e[tr]))).sum()
        out["pp_tweedie"][va] = np.asarray(tw.predict(Xg_f[va], offset=np.log(e[va]))) * scale
        print(f"fold {k} done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    saved = pd.read_parquet(fq.OOF_PATH).set_index("IDpol").loc[ids, "mu_glm_oof"].to_numpy()
    if not np.allclose(out["mu_glm"], saved, rtol=1e-6):
        raise AssertionError("GLM out-of-fold frequency does not reproduce Phase 2")
    return pd.DataFrame({"IDpol": ids, "cv_fold": folds, **out})


def claims_all() -> pd.DataFrame:
    """Every recorded claim of policies in the frequency table (the same loss definition as src/premium.py)."""
    from src.sql_runner import connect
    con = connect(read_only=True)
    raw = con.execute("SELECT IDpol, ClaimAmount FROM raw_sev WHERE IDpol IN (SELECT IDpol FROM raw_freq)").df()
    con.close()
    return raw


# ------------------------------------------------------------------ evaluation
def pipelines(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {f"{f}_x_{s}": (frame[f"mu_{f}"] * frame[f"sev_{s}"]).to_numpy() for f in FREQ for s in SEV}
    out["tweedie"] = frame["pp_tweedie"].to_numpy()
    return out


def evaluate(pp: dict[str, np.ndarray], loss: np.ndarray, loss_cap: np.ndarray, e: np.ndarray) -> tuple[dict, dict]:
    """Point estimates and paired bootstrap draws (same resamples for every pipeline)."""
    gini = {p: WeightedGini(e, mu) for p, mu in pp.items()}
    dev = {p: metrics.tweedie_deviance_terms(loss, mu, TWEEDIE_POWER) for p, mu in pp.items()}
    ones = np.ones(len(e))
    point = {p: {"gini": gini[p](loss, e, ones), "gini_capped_loss": gini[p](loss_cap, e, ones),
                 "tweedie_dev": float(dev[p].mean()), "actual_over_expected": float(loss.sum() / pp[p].sum())}
             for p in pp}
    rng = np.random.default_rng(config.SEED)
    n = len(e)
    draws = {p: {"gini": np.empty(B), "gini_capped_loss": np.empty(B), "tweedie_dev": np.empty(B)} for p in pp}
    for i in range(B):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for p in pp:
            draws[p]["gini"][i] = gini[p](loss, e, cnt)
            draws[p]["gini_capped_loss"][i] = gini[p](loss_cap, e, cnt)
            draws[p]["tweedie_dev"][i] = (dev[p] * cnt).sum() / cnt.sum()
    return point, draws


def diff_columns(point: dict, draws: dict, p: str, ref: str, suffix: str) -> dict:
    out = {}
    for m, short in (("gini", "gini"), ("gini_capped_loss", "gini_capped"), ("tweedie_dev", "dev")):
        lo, hi = np.percentile(draws[p][m] - draws[ref][m], [2.5, 97.5])
        out.update({f"diff_{short}{suffix}": point[p][m] - point[ref][m],
                    f"diff_{short}{suffix}_lo": float(lo), f"diff_{short}{suffix}_hi": float(hi)})
    return out


def main() -> None:
    train_oof = oof_predictions()
    train_oof.to_parquet(OOF_PATH, index=False)
    prem = pd.read_parquet(PREMIUM_PATH)
    mono = pd.read_parquet(MONO_PRED_PATH).set_index("IDpol")

    tr = prem[prem["split"] == "train"].set_index("IDpol").loc[train_oof["IDpol"]]
    te = prem[prem["split"] == "test"].reset_index(drop=True)
    pol, claims = sv.load_data()
    const = claims.loc[claims["IDpol"].isin(pol.loc[(pol["split"] == "train") & pol["in_sev_pop"], "IDpol"]),
                       "ClaimAmount"].mean()
    test = pd.DataFrame({"mu_glm": te["mu_freq_glm"], "mu_xgb": te["mu_freq_xgb"],
                         "mu_mono": mono.loc[te["IDpol"], "mu_freq_mono_bm"].to_numpy(),
                         "sev_const": const, "sev_glm": te["sev_glm_scaled"], "sev_xgb": te["sev_xgb_scaled"],
                         "pp_tweedie": te["pp_tweedie"]})

    rows = []
    for dataset, frame, meta in (("train_cv_oof", train_oof, tr), ("test", test, te)):
        pp = pipelines(frame)
        loss = meta["loss_raw"].to_numpy()
        point, draws = evaluate(pp, loss, meta["loss_cap_p995"].to_numpy(), meta["exposure_c"].to_numpy())
        best = max(SIMPLICITY, key=lambda p: point[p]["gini"])
        block = pd.DataFrame([{"pipeline": p, **point[p], **diff_columns(point, draws, p, best, ""),
                               **diff_columns(point, draws, p, ADOPTED, "_vs_adopted"),
                               **diff_columns(point, draws, p, GLM_GLM, "_vs_glm")} for p in pp]).set_index("pipeline")
        block["is_candidate"] = block.index.isin(SIMPLICITY)
        block["simplicity_rank"] = [SIMPLICITY.index(p) + 1 if p in SIMPLICITY else np.nan for p in block.index]
        block["is_best_gini"] = block.index == best
        block["not_distinguishable_from_best"], block["rule_selected"] = False, False
        if dataset == "train_cv_oof":
            _, selected, same = choose(block)
            block.loc[same, "not_distinguishable_from_best"] = True
            block.loc[selected, "rule_selected"] = True
            e, folds = meta["exposure_c"].to_numpy(), frame["cv_fold"].to_numpy()
            for p, mu in pp.items():
                block.loc[p, "folds_above_glm_glm"] = sum(
                    metrics.gini(loss[folds == k], e[folds == k], mu[folds == k])
                    > metrics.gini(loss[folds == k], e[folds == k], pp[GLM_GLM][folds == k])
                    for k in range(config.N_FOLDS))
        block.insert(0, "dataset", dataset)
        rows.append(block.reset_index())
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(OUT, index=False)
    cols = ["dataset", "pipeline", "gini", "gini_capped_loss", "tweedie_dev", "actual_over_expected",
            "diff_gini", "diff_gini_lo", "diff_gini_hi", "diff_dev_lo", "not_distinguishable_from_best",
            "rule_selected", "folds_above_glm_glm"]
    print(res[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
