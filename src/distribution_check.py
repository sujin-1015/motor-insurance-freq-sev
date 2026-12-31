"""Why Poisson for counts and Gamma for amounts? Comparisons with the usual alternatives, on TRAIN only (5-fold CV).

    python -m src.distribution_check     # run after: src.pipeline_selection (uses its out-of-fold predictions)

CRITERIA (written before running; the test split is not read):
  Frequency. Poisson vs negative binomial (NB2) GLM, same design, alpha estimated on the training folds.
    Switch the frequency model only if NB improves out-of-fold Poisson deviance or Gini with a 95% paired
    bootstrap interval that excludes 0. The out-of-fold log-likelihood answers a different question (which
    distribution describes the counts better); if NB wins there, Poisson standard errors are too small and the
    documents must say so.
  Severity. Gamma vs lognormal vs inverse Gaussian, same design, log mean.
    Switch only if an alternative improves out-of-fold pure-premium Gini or Tweedie deviance (frequency held
    fixed) with an interval that excludes 0. Gamma deviance is reported but favours Gamma by construction.
    Distribution fit is judged by the out-of-fold log-likelihood on raw amounts.
The adopted pipeline is not changed by this script whatever the result.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, special, stats

from src import config, features, frequency as fq, metrics, severity as sv
from src.bootstrap import WeightedGini
from src.pipeline_selection import OOF_PATH, claims_all
from src.premium import SEV_VARIANT, TWEEDIE_POWER

B = 1000
T = config.TABLES_DIR
DISTS = ["gamma", "lognormal", "inverse_gaussian"]


def _ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------ frequency
def nb_loglik(y: np.ndarray, mu: np.ndarray, alpha: float) -> np.ndarray:
    r = 1.0 / alpha
    return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
            - r * np.log1p(alpha * mu) + y * np.log(alpha * mu / (1 + alpha * mu)))


def poisson_loglik(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return y * np.log(mu) - mu - special.gammaln(y + 1)


def fit_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    res = optimize.minimize_scalar(lambda a: -nb_loglik(y, mu, np.exp(a)).sum(), bounds=(-8, 4), method="bounded")
    return float(np.exp(res.x))


def fit_nb(X: pd.DataFrame, y: np.ndarray, e: np.ndarray, start_mu: np.ndarray):
    """Alternate between alpha (maximum likelihood given the mean) and the mean model, twice."""
    mu = start_mu
    for _ in range(2):
        alpha = fit_alpha(y, mu)
        res = sm.GLM(y, X, family=sm.families.NegativeBinomial(link=sm.families.links.Log(), alpha=alpha),
                     offset=np.log(e)).fit(maxiter=100)
        mu = np.asarray(res.predict(X, offset=np.log(e)))
    return res, fit_alpha(y, mu)


def frequency_part(train: pd.DataFrame, oof: pd.DataFrame) -> None:
    y = train[features.TARGET].to_numpy().astype(float)
    e = train[features.EXPOSURE].to_numpy()
    folds = train["cv_fold"].to_numpy()
    spec = features.fit_glm_design(train)
    X = features.glm_matrix(train, spec)

    mu = {k: np.zeros(len(train)) for k in ("poisson_glm", "nb_glm")}
    mu["mono_xgb"] = oof["mu_mono"].to_numpy()
    alpha = {k: np.zeros(len(train)) for k in ("nb_glm", "mono_xgb")}
    for k in range(config.N_FOLDS):
        tr, va = folds != k, folds == k
        pois = fq.fit_glm(X[tr], y[tr], e[tr])
        mu["poisson_glm"][va] = fq.glm_mu(pois, X[va], e[va])
        nb, a = fit_nb(X[tr], y[tr], e[tr], fq.glm_mu(pois, X[tr], e[tr]))
        mu["nb_glm"][va] = np.asarray(nb.predict(X[va], offset=np.log(e[va])))
        alpha["nb_glm"][va] = a
        alpha["mono_xgb"][va] = fit_alpha(y[tr], mu["mono_xgb"][tr])
        print(f"frequency fold {k}: alpha={a:.3f}", flush=True)
    saved = pd.read_parquet(fq.OOF_PATH).set_index("IDpol").loc[train["IDpol"], "mu_glm_oof"].to_numpy()
    if not np.allclose(mu["poisson_glm"], saved, rtol=1e-6):
        raise AssertionError("Poisson GLM out-of-fold predictions do not reproduce Phase 2")

    # dispersion of the Poisson assumption (1 = variance equals mean)
    full = fq.fit_glm(X, y, e)
    mu_full = fq.glm_mu(full, X, e)
    rows = [{"item": "pearson_dispersion", "model": "poisson_glm_in_sample",
             "value": float(((y - mu_full) ** 2 / mu_full).sum() / (len(y) - X.shape[1]))},
            {"item": "pearson_dispersion", "model": "mono_xgb_oof",
             "value": float(((y - mu["mono_xgb"]) ** 2 / mu["mono_xgb"]).mean())}]
    for name in ("nb_glm", "mono_xgb"):
        rows.append({"item": "nb_alpha_mean_over_folds", "model": name, "value": float(alpha[name].mean())})

    ll = {"poisson_glm": poisson_loglik(y, mu["poisson_glm"]), "nb_glm": nb_loglik_by_fold(y, mu["nb_glm"], alpha["nb_glm"]),
          "mono_xgb_poisson": poisson_loglik(y, mu["mono_xgb"]),
          "mono_xgb_nb": nb_loglik_by_fold(y, mu["mono_xgb"], alpha["mono_xgb"])}
    dev = {m: metrics.poisson_deviance_terms(y, mu[m]) for m in ("poisson_glm", "nb_glm")}
    gini = {m: WeightedGini(e, mu[m]) for m in ("poisson_glm", "nb_glm")}
    ones = np.ones(len(y))
    for m, v in ll.items():
        rows.append({"item": "oof_loglik_per_policy", "model": m, "value": float(v.mean())})
    for m in ("poisson_glm", "nb_glm"):
        rows += [{"item": "oof_poisson_deviance", "model": m, "value": float(dev[m].mean())},
                 {"item": "oof_gini", "model": m, "value": gini[m](y, e, ones)},
                 {"item": "oof_actual_over_expected", "model": m, "value": float(y.sum() / mu[m].sum())}]

    rng = np.random.default_rng(config.SEED)
    draws = {k: np.empty(B) for k in ("dev", "gini", "ll_glm", "ll_mono")}
    n = len(y)
    for i in range(B):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        draws["dev"][i] = ((dev["nb_glm"] - dev["poisson_glm"]) * cnt).sum() / n
        draws["gini"][i] = gini["nb_glm"](y, e, cnt) - gini["poisson_glm"](y, e, cnt)
        draws["ll_glm"][i] = ((ll["nb_glm"] - ll["poisson_glm"]) * cnt).sum() / n
        draws["ll_mono"][i] = ((ll["mono_xgb_nb"] - ll["mono_xgb_poisson"]) * cnt).sum() / n
    est = {"dev": float((dev["nb_glm"] - dev["poisson_glm"]).mean()),
           "gini": gini["nb_glm"](y, e, ones) - gini["poisson_glm"](y, e, ones),
           "ll_glm": float((ll["nb_glm"] - ll["poisson_glm"]).mean()),
           "ll_mono": float((ll["mono_xgb_nb"] - ll["mono_xgb_poisson"]).mean())}
    names = {"dev": "diff_oof_poisson_deviance", "gini": "diff_oof_gini",
             "ll_glm": "diff_oof_loglik_glm", "ll_mono": "diff_oof_loglik_mono_xgb"}
    for k, v in est.items():
        lo, hi = _ci(draws[k])
        rows.append({"item": names[k], "model": "nb - poisson", "value": v, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(rows).to_csv(T / "freq_distribution_check.csv", index=False)

    # observed vs implied number of policies with 0, 1, 2, ... claims (out-of-fold mean, mono XGBoost)
    m, a = mu["mono_xgb"], alpha["mono_xgb"]
    counts = [np.full(len(m), float(c)) for c in range(config.CLAIMNB_CAP)]
    pois = [np.exp(poisson_loglik(c, m)).sum() for c in counts]
    nbp = [np.exp(nb_loglik_by_fold(c, m, a)).sum() for c in counts]
    pois.append(len(m) - sum(pois))      # the target is capped: the last row means "cap or more"
    nbp.append(len(m) - sum(nbp))
    dist = [{"claims": c, "observed": int((y == c).sum()), "poisson": float(pois[c]), "nb": float(nbp[c])}
            for c in range(config.CLAIMNB_CAP + 1)]
    pd.DataFrame(dist).to_csv(T / "freq_count_distribution.csv", index=False)


def nb_loglik_by_fold(y: np.ndarray, mu: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """nb_loglik with one alpha per policy (the alpha of the folds the policy was not in)."""
    out = np.empty(len(y))
    for a in np.unique(alpha):
        sel = alpha == a
        out[sel] = nb_loglik(y[sel], mu[sel], a)
    return out


# ------------------------------------------------------------------ severity
def fit_mean(dist: str, X: np.ndarray, claim_pos: np.ndarray, amounts: np.ndarray) -> dict:
    """Fit one amount model on claims (claim_pos = row of X for each claim). Returns mean-model + density parameters."""
    Xc = X[claim_pos]
    if dist == "lognormal":
        logy = np.log(amounts)
        coef = np.linalg.lstsq(Xc, logy, rcond=None)[0]
        resid = logy - Xc @ coef
        return {"coef": coef, "sigma": float(np.sqrt(np.mean(resid ** 2))),
                "smear": float(np.mean(np.exp(resid)))}
    family = sm.families.Gamma if dist == "gamma" else sm.families.InverseGaussian
    # policy average with weight = number of claims: same likelihood equations as claim-level rows
    g = pd.DataFrame({"pos": claim_pos, "y": amounts}).groupby("pos")["y"].agg(["count", "mean"])
    rows = g.index.to_numpy()
    model = sm.GLM(g["mean"].to_numpy(), X[rows], family=family(link=sm.families.links.Log()),
                   var_weights=g["count"].to_numpy())
    start = np.zeros(X.shape[1])
    start[0] = np.log(amounts.mean())
    res = model.fit(start_params=start, maxiter=200)
    if not res.converged:
        raise RuntimeError(f"{dist} GLM did not converge")
    coef = np.asarray(res.params)
    mu = np.exp(Xc @ coef)
    if dist == "gamma":
        opt = optimize.minimize_scalar(lambda k: -stats.gamma.logpdf(amounts, a=np.exp(k), scale=mu / np.exp(k)).sum(),
                                       bounds=(-5, 5), method="bounded")
        return {"coef": coef, "shape": float(np.exp(opt.x))}
    return {"coef": coef, "lam": float(len(amounts) / np.sum((amounts - mu) ** 2 / (mu ** 2 * amounts)))}


def predict_mean(dist: str, fit: dict, X: np.ndarray) -> np.ndarray:
    eta = X @ fit["coef"]
    return np.exp(eta) * fit["smear"] if dist == "lognormal" else np.exp(eta)


def log_density(dist: str, fit: dict, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    eta = X @ fit["coef"]
    if dist == "lognormal":
        return stats.norm.logpdf(np.log(y), loc=eta, scale=fit["sigma"]) - np.log(y)
    mu = np.exp(eta)
    if dist == "gamma":
        return stats.gamma.logpdf(y, a=fit["shape"], scale=mu / fit["shape"])
    lam = fit["lam"]
    return 0.5 * np.log(lam / (2 * np.pi * y ** 3)) - lam * (y - mu) ** 2 / (2 * mu ** 2 * y)


def severity_part(train: pd.DataFrame, claims: pd.DataFrame, oof: pd.DataFrame) -> None:
    ids = train["IDpol"].to_numpy()
    folds = train["cv_fold"].to_numpy()
    sev_pop = train[train["in_sev_pop"]]
    spec = features.fit_glm_design(sev_pop.reset_index(drop=True))
    X = features.glm_matrix(train, spec, unseen_policy="ref").to_numpy()
    pos = pd.Series(np.arange(len(train)), index=ids)
    cl = claims[claims["IDpol"].isin(sev_pop["IDpol"])].reset_index(drop=True)
    cpos = pos.loc[cl["IDpol"]].to_numpy()
    cfold = folds[cpos]
    y_raw = cl["ClaimAmount"].to_numpy()

    pred = {d: np.zeros(len(train)) for d in DISTS}      # tail-scaled mean for every train policy
    mean_cap = {d: np.zeros(len(cl)) for d in DISTS}     # unscaled mean (capped training target) per held-out claim
    logd = {d: np.zeros(len(cl)) for d in DISTS}         # density of the held-out RAW amount, model fitted on raw
    y_cap = np.zeros(len(cl))
    for k in range(config.N_FOLDS):
        tr, va = cfold != k, cfold == k
        fit_claims = cl[tr]
        thr = sv.thresholds(fit_claims)
        capped = sv.transform_claims(fit_claims, SEV_VARIANT, thr)["ClaimAmount"].to_numpy()
        y_cap[va] = np.minimum(y_raw[va], thr[sv.EVAL_CAP_Q])
        for d in DISTS:
            fit_c = fit_mean(d, X, cpos[tr], capped)
            all_mu = predict_mean(d, fit_c, X)
            mean_cap[d][va] = all_mu[cpos[va]]
            pred[d][folds == k] = all_mu[folds == k] * sv.tail_scale(fit_claims, pd.Series(all_mu, index=ids))
            fit_r = fit_mean(d, X, cpos[tr], y_raw[tr])
            logd[d][va] = log_density(d, fit_r, X[cpos[va]], y_raw[va])
        print(f"severity fold {k} done", flush=True)
    if not np.allclose(pred["gamma"], oof["sev_glm"].to_numpy(), rtol=1e-4):
        raise AssertionError("Gamma GLM out-of-fold severity does not reproduce src.pipeline_selection")

    raw = claims_all()
    loss = raw.groupby("IDpol")["ClaimAmount"].sum().reindex(ids).fillna(0.0).to_numpy()
    e = train[features.EXPOSURE].to_numpy()
    freq = oof["mu_mono"].to_numpy()
    pp = {d: freq * pred[d] for d in DISTS}
    gini = {d: WeightedGini(e, pp[d]) for d in DISTS}
    tdev = {d: metrics.tweedie_deviance_terms(loss, pp[d], TWEEDIE_POWER) for d in DISTS}
    gdev = {d: metrics.gamma_deviance_terms(y_cap, mean_cap[d]) for d in DISTS}

    # claim metrics are resampled by policy (claims of one policy stay together)
    codes, pidx = np.unique(cl["IDpol"].to_numpy(), return_inverse=True)
    n_per = np.bincount(pidx).astype(float)
    csum = {d: (np.bincount(pidx, weights=gdev[d]), np.bincount(pidx, weights=logd[d])) for d in DISTS}
    rng = np.random.default_rng(config.SEED)
    n, m = len(train), len(codes)
    draws = {d: {k: np.empty(B) for k in ("gini", "tdev", "gdev", "logd")} for d in DISTS}
    for i in range(B):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        pc = np.bincount(rng.integers(0, m, m), minlength=m).astype(float)
        for d in DISTS:
            draws[d]["gini"][i] = gini[d](loss, e, cnt)
            draws[d]["tdev"][i] = (tdev[d] * cnt).sum() / n
            draws[d]["gdev"][i] = (csum[d][0] * pc).sum() / (n_per * pc).sum()
            draws[d]["logd"][i] = (csum[d][1] * pc).sum() / (n_per * pc).sum()
    ones = np.ones(n)
    rows = []
    for d in DISTS:
        point = {"gini": gini[d](loss, e, ones), "tdev": float(tdev[d].mean()),
                 "gdev": float(gdev[d].mean()), "logd": float(logd[d].mean())}
        base = {"gini": gini["gamma"](loss, e, ones), "tdev": float(tdev["gamma"].mean()),
                "gdev": float(gdev["gamma"].mean()), "logd": float(logd["gamma"].mean())}
        row = {"distribution": d, "oof_loglik_per_claim_raw": point["logd"],
               "oof_gamma_deviance_capped": point["gdev"],
               "actual_over_predicted_capped": float(y_cap.sum() / mean_cap[d].sum()),
               "pp_gini": point["gini"], "pp_tweedie_dev": point["tdev"]}
        for k, label in (("logd", "loglik"), ("gdev", "gamma_dev"), ("gini", "pp_gini"), ("tdev", "pp_dev")):
            lo, hi = _ci(draws[d][k] - draws["gamma"][k])
            row.update({f"diff_{label}_vs_gamma": point[k] - base[k],
                        f"diff_{label}_vs_gamma_lo": lo, f"diff_{label}_vs_gamma_hi": hi})
        rows.append(row)
    pd.DataFrame(rows).to_csv(T / "sev_distribution_check.csv", index=False)

    # shape of the amounts themselves (all train claims, no features): empirical vs fitted quantiles
    mean = y_raw.mean()
    shape = float(np.exp(optimize.minimize_scalar(
        lambda k: -stats.gamma.logpdf(y_raw, a=np.exp(k), scale=mean / np.exp(k)).sum(), bounds=(-5, 5),
        method="bounded").x))
    lam = float(1.0 / np.mean(1.0 / y_raw - 1.0 / mean))
    mlog, slog = np.log(y_raw).mean(), np.log(y_raw).std()
    q = [0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
    table = pd.DataFrame({"quantile": q, "empirical": np.quantile(y_raw, q),
                          "gamma": stats.gamma.ppf(q, a=shape, scale=mean / shape),
                          "lognormal": np.exp(stats.norm.ppf(q, mlog, slog)),
                          "inverse_gaussian": stats.invgauss.ppf(q, mu=mean / lam, scale=lam)})
    top = cl["ClaimAmount"].value_counts().head(4)
    table["top4_repeated_amount_share"] = float(top.sum() / len(cl))
    table["top4_repeated_amounts"] = "; ".join(f"{v:g}" for v in top.index)
    table.to_csv(T / "sev_distribution_quantiles.csv", index=False)


def main() -> None:
    t0 = time.time()
    pol, claims = sv.load_data()
    train = pol[pol["split"] == "train"].reset_index(drop=True)
    oof = pd.read_parquet(OOF_PATH).set_index("IDpol").loc[train["IDpol"]].reset_index()
    severity_part(train, claims, oof)
    print(pd.read_csv(T / "sev_distribution_check.csv").round(5).T.to_string())
    print(pd.read_csv(T / "sev_distribution_quantiles.csv").round(1).to_string(index=False))
    frequency_part(train, oof)
    print(pd.read_csv(T / "freq_distribution_check.csv").round(5).to_string(index=False))
    print(pd.read_csv(T / "freq_count_distribution.csv").round(1).to_string(index=False))
    print(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
