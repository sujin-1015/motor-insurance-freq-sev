"""Phase 4, step 6: bootstrap confidence intervals of the TEST evaluation (seed 42, B = 1000).

    python -m src.bootstrap

Resampling unit = policy (frequency, pure premium: all test policies; severity: test policies with recorded claims).
Models are NOT refit: the intervals reflect sampling variability of the test set only, not training variability.
GLM and XGBoost (and the constrained variants) are evaluated on the SAME resampled policies, so differences are paired.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, features, metrics, severity as sv
from src.eda_plots import BLUE, GRAY, INK, MUTED
from src.monotone import MONO_PRED_PATH
from src.premium import PREMIUM_PATH, TWEEDIE_POWER

ORANGE, GREEN = "#d9822b", "#3b8f6b"
T, F = config.TABLES_DIR, config.FIGURES_DIR
B = 1000


class WeightedGini:
    """Exposure-weighted Gini under integer resampling weights (ties merged once, order fixed)."""

    def __init__(self, exposure: np.ndarray, mu: np.ndarray):
        rate = np.round(mu / exposure, 12)
        _, self.inv = np.unique(rate, return_inverse=True)
        self.k = int(self.inv.max()) + 1

    def __call__(self, y: np.ndarray, e: np.ndarray, cnt: np.ndarray) -> float:
        ge = np.bincount(self.inv, weights=e * cnt, minlength=self.k)
        gy = np.bincount(self.inv, weights=y * cnt, minlength=self.k)
        x = np.concatenate([[0.0], np.cumsum(ge) / ge.sum()])
        yy = np.concatenate([[0.0], np.cumsum(gy) / gy.sum()])
        return float(1.0 - 2.0 * np.sum((x[1:] - x[:-1]) * (yy[1:] + yy[:-1]) / 2.0))


def _summ(samples: np.ndarray, estimate: float) -> dict:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"estimate": float(estimate), "ci_low": float(lo), "ci_high": float(hi), "bootstrap_se": float(samples.std(ddof=1))}


def main() -> None:
    rng = np.random.default_rng(config.SEED)
    prem = pd.read_parquet(PREMIUM_PATH)
    mono = pd.read_parquet(MONO_PRED_PATH).set_index("IDpol")
    te = prem[prem["split"] == "test"].reset_index(drop=True)
    tr = prem[prem["split"] == "train"]
    n = len(te)
    e, y_cnt, loss = te["exposure_c"].to_numpy(), te["claim_count_c"].to_numpy().astype(float), te["loss_raw"].to_numpy()
    for v in ("mono_bm", "mono_bm_age"):
        te[f"mu_freq_{v}"] = mono.loc[te["IDpol"], f"mu_freq_{v}"].to_numpy()
    te["mu_freq_unconstrained"] = te["mu_freq_xgb"]

    # ---------------- frequency components
    null_rate = tr["claim_count_c"].sum() / tr["exposure_c"].sum()
    freq_models = {"glm": "mu_freq_glm", "xgb": "mu_freq_xgb", "xgb_mono_bm": "mu_freq_mono_bm", "xgb_mono_bm_age": "mu_freq_mono_bm_age"}
    fdev = {k: metrics.poisson_deviance_terms(y_cnt, te[c].to_numpy()) for k, c in freq_models.items()}
    fdev["null"] = metrics.poisson_deviance_terms(y_cnt, null_rate * e)
    fgini = {k: WeightedGini(e, te[c].to_numpy()) for k, c in freq_models.items()}

    # ---------------- pure premium components
    pp_models = {"glm": "pp_glm", "xgb": "pp_xgb", "tweedie": "pp_tweedie"}
    te["pp_xgb_mono_bm"] = te["mu_freq_mono_bm"] * te["sev_xgb_scaled"]
    pp_models["xgb_mono_bm"] = "pp_xgb_mono_bm"
    loss_null = tr["loss_raw"].sum() / tr["exposure_c"].sum() * e
    pdev = {k: metrics.tweedie_deviance_terms(loss, te[c].to_numpy(), TWEEDIE_POWER) for k, c in pp_models.items()}
    pdev["null"] = metrics.tweedie_deviance_terms(loss, loss_null, TWEEDIE_POWER)
    pgini = {k: WeightedGini(e, te[c].to_numpy()) for k, c in pp_models.items()}
    ppred = {k: te[c].to_numpy() for k, c in pp_models.items()}
    # decile membership (fixed from the full test ranking) for decile A/E intervals
    dec = {k: metrics.equal_exposure_bins(e, ppred[k] / e, 10) for k in ("glm", "xgb")}

    # ---------------- severity components (cap_p995 variant; claims of test policies with recorded claims)
    pol, claims = sv.load_data()
    sp = pd.read_parquet(sv.PRED_PATH).set_index("IDpol")
    scales = pd.read_csv(T / "phase4_tail_scales.csv").set_index("component")["tail_scale"]
    thr = pd.read_csv(T / "sev_cap_thresholds.csv").set_index("quantile")["threshold"][0.995]
    te_ids = set(pol.loc[(pol["split"] == "test") & pol["in_sev_pop"], "IDpol"])
    tr_ids = set(pol.loc[(pol["split"] == "train") & pol["in_sev_pop"], "IDpol"])
    cl = claims[claims["IDpol"].isin(te_ids)].reset_index(drop=True)
    const = float(claims.loc[claims["IDpol"].isin(tr_ids), "ClaimAmount"].mean())
    y_raw, y_cap = cl["ClaimAmount"].to_numpy(), np.minimum(cl["ClaimAmount"].to_numpy(), thr)
    mu_u = {"glm": sp.loc[cl["IDpol"], "mu_gamma_glm_cap_p995"].to_numpy(),
            "xgb": sp.loc[cl["IDpol"], "mu_xgboost_gamma_cap_p995"].to_numpy(), "constant": np.full(len(cl), const)}
    sc = {"glm": scales["sev_glm"], "xgb": scales["sev_xgb"], "constant": 1.0}
    sterms = {}
    for k, mu in mu_u.items():
        sterms[("cap", k)] = metrics.gamma_deviance_terms(y_cap, mu)
        sterms[("raw_scaled", k)] = metrics.gamma_deviance_terms(y_raw, mu * sc[k])
    codes, pidx = np.unique(cl["IDpol"].to_numpy(), return_inverse=True)
    npol = len(codes)
    n_per = np.bincount(pidx, minlength=npol).astype(float)
    sums = {k: np.bincount(pidx, weights=v, minlength=npol) for k, v in sterms.items()}

    # ---------------- bootstrap loop
    store: dict[str, list] = {}

    def put(key, val):
        store.setdefault(key, []).append(val)

    for _ in range(B):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        w = cnt.sum()
        for k in fdev:
            put(f"freq_dev|{k}", (fdev[k] * cnt).sum() / w)
        for k, g in fgini.items():
            put(f"freq_gini|{k}", g(y_cnt, e, cnt))
        for k in pdev:
            put(f"pp_dev|{k}", (pdev[k] * cnt).sum() / w)
        for k, g in pgini.items():
            put(f"pp_gini|{k}", g(loss, e, cnt))
        for k, v in ppred.items():
            put(f"pp_ae|{k}", (loss * cnt).sum() / (v * cnt).sum())
        for k, b in dec.items():
            la = np.bincount(b, weights=loss * cnt, minlength=10)
            lp = np.bincount(b, weights=ppred[k] * cnt, minlength=10)
            ee = np.bincount(b, weights=e * cnt, minlength=10)
            for d in range(10):
                put(f"decile|{k}|{d}|ae", la[d] / lp[d])
                put(f"decile|{k}|{d}|actual_cost", la[d] / ee[d])
                put(f"decile|{k}|{d}|pred_cost", lp[d] / ee[d])
        pc = np.bincount(rng.integers(0, npol, npol), minlength=npol).astype(float)
        nn = (pc * n_per).sum()
        for (tgt, k), s in sums.items():
            put(f"sev_dev_{tgt}|{k}", (pc * s).sum() / nn)
    S = {k: np.array(v) for k, v in store.items()}

    # ---------------- point estimates on the full test sample
    ones = np.ones(n)
    est = {}
    for k in fdev:
        est[f"freq_dev|{k}"] = fdev[k].mean()
    for k, g in fgini.items():
        est[f"freq_gini|{k}"] = g(y_cnt, e, ones)
    for k in pdev:
        est[f"pp_dev|{k}"] = pdev[k].mean()
    for k, g in pgini.items():
        est[f"pp_gini|{k}"] = g(loss, e, ones)
    for k, v in ppred.items():
        est[f"pp_ae|{k}"] = loss.sum() / v.sum()
    for (tgt, k), t in sterms.items():
        est[f"sev_dev_{tgt}|{k}"] = t.mean()

    rows = []
    comp, metric_names = {}, {}
    for key, samples in S.items():
        if key.startswith("decile"):
            continue
        metric, model = key.split("|")
        rows.append({"kind": "metric", "metric": metric, "model_or_comparison": model, **_summ(samples, est[key])})
    comparisons = [("freq_dev", "xgb", "glm"), ("freq_gini", "xgb", "glm"), ("freq_dev", "xgb_mono_bm", "xgb"),
                   ("freq_gini", "xgb_mono_bm", "xgb"), ("freq_dev", "xgb_mono_bm_age", "xgb"), ("freq_gini", "xgb_mono_bm_age", "xgb"),
                   ("pp_dev", "xgb", "glm"), ("pp_gini", "xgb", "glm"), ("pp_gini", "glm", "tweedie"), ("pp_dev", "glm", "tweedie"),
                   ("pp_gini", "xgb_mono_bm", "xgb"), ("pp_dev", "xgb_mono_bm", "xgb"),
                   ("pp_gini", "xgb_mono_bm", "glm"), ("pp_dev", "xgb_mono_bm", "glm"),
                   ("sev_dev_cap", "xgb", "glm"), ("sev_dev_raw_scaled", "xgb", "glm"),
                   ("sev_dev_cap", "glm", "constant"), ("sev_dev_cap", "xgb", "constant"),
                   ("sev_dev_raw_scaled", "glm", "constant"), ("sev_dev_raw_scaled", "xgb", "constant")]
    for m, a, b in comparisons:
        diff = S[f"{m}|{a}"] - S[f"{m}|{b}"]
        r = _summ(diff, est[f"{m}|{a}"] - est[f"{m}|{b}"])
        lower_is_better = "dev" in m
        r["share_draws_first_better"] = float((diff < 0).mean() if lower_is_better else (diff > 0).mean())
        rows.append({"kind": "difference", "metric": m, "model_or_comparison": f"{a} - {b}", **r})
    for m in ("freq_dev", "pp_dev", "sev_dev_cap", "sev_dev_raw_scaled"):
        for a in ({"freq_dev": ["glm", "xgb"], "pp_dev": ["glm", "xgb", "tweedie"], "sev_dev_cap": ["glm", "xgb"],
                   "sev_dev_raw_scaled": ["glm", "xgb"]}[m]):
            ref = S[f"{m}|{'null' if m in ('freq_dev', 'pp_dev') else 'constant'}"]
            imp = 100 * (1 - S[f"{m}|{a}"] / ref)
            rows.append({"kind": "improvement_vs_null_pct", "metric": m, "model_or_comparison": a,
                         **_summ(imp, 100 * (1 - est[f"{m}|{a}"] / est[f"{m}|{'null' if m in ('freq_dev', 'pp_dev') else 'constant'}"]))})
    out = pd.DataFrame(rows)
    out["B"] = B
    out["seed"] = config.SEED
    out.to_csv(T / "bootstrap_ci.csv", index=False)

    drows = []
    for k in ("glm", "xgb"):
        for d in range(10):
            la = te.loc[dec[k] == d, "loss_raw"].sum()
            lp = ppred[k][dec[k] == d].sum()
            ee = e[dec[k] == d].sum()
            for stat, val in (("ae", la / lp), ("actual_cost", la / ee), ("pred_cost", lp / ee)):
                s = S[f"decile|{k}|{d}|{stat}"]
                drows.append({"pipeline": k, "decile": d + 1, "stat": stat, **_summ(s, val)})
    dec_df = pd.DataFrame(drows)
    dec_df.to_csv(T / "bootstrap_decile_ci.csv", index=False)
    _fig_diff(out)
    _fig_decile(dec_df)
    show = out[out.kind == "difference"][["metric", "model_or_comparison", "estimate", "ci_low", "ci_high", "share_draws_first_better"]]
    print(show.round(5).to_string(index=False))
    port = out[(out.kind == "metric") & (out.metric == "pp_ae")][["model_or_comparison", "estimate", "ci_low", "ci_high"]]
    print(port.round(3).to_string(index=False))


def _fig_diff(out: pd.DataFrame) -> None:
    panels = [("freq_dev", "xgb - glm", "빈도 Poisson deviance\n(XGBoost − GLM, 음수면 XGBoost 우수)"),
              ("freq_gini", "xgb - glm", "빈도 Gini\n(XGBoost − GLM, 양수면 XGBoost 우수)"),
              ("sev_dev_cap", "xgb - glm", "심도 Gamma deviance (cap 평가)\n(XGBoost − GLM)"),
              ("pp_gini", "xgb - glm", "순보험료 Gini\n(XGBoost − GLM)"),
              ("pp_gini", "glm - tweedie", "순보험료 Gini\n(빈도×심도 GLM − Tweedie 직접)"),
              ("freq_gini", "xgb_mono_bm - xgb", "빈도 Gini\n(BonusMalus 단조 − 제약 없음)")]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 5.6))
    for ax, (m, cmp_, title) in zip(axes.ravel(), panels):
        r = out[(out.kind == "difference") & (out.metric == m) & (out.model_or_comparison == cmp_)].iloc[0]
        ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.errorbar([r.estimate], [0], xerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]], fmt="o", color=ORANGE, ms=6,
                    mec="white", mew=0.7, elinewidth=1.6, capsize=0)
        span = max(abs(r.ci_low), abs(r.ci_high)) * 1.35
        ax.set_xlim(-span, span)
        ax.set_ylim(-1, 1)
        ax.set_yticks([])
        ax.set_title(title, fontsize=9)
        ax.annotate(f"{r.estimate:+.4f}  [{r.ci_low:+.4f}, {r.ci_high:+.4f}]", (0.5, 0.18), xycoords="axes fraction",
                    ha="center", fontsize=8, color=INK)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"모델 간 차이의 95% 부트스트랩 구간 (test, B={B}) — 0을 포함하면 차이가 유의하지 않음", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(F / "bootstrap_differences.png", bbox_inches="tight")
    plt.close(fig)


def _fig_decile(d: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (k, name, color) in zip(axes, (("glm", "GLM × GLM", BLUE), ("xgb", "XGBoost × XGBoost", ORANGE))):
        a = d[(d.pipeline == k) & (d.stat == "actual_cost")].sort_values("decile")
        p = d[(d.pipeline == k) & (d.stat == "pred_cost")].sort_values("decile")
        x = a["decile"].to_numpy()
        ax.bar(x, a["estimate"], color=GRAY, width=0.6, label="실제 (95% 구간)")
        ax.errorbar(x, a["estimate"], yerr=[a["estimate"] - a["ci_low"], a["ci_high"] - a["estimate"]], fmt="none",
                    ecolor=INK, elinewidth=0.9, capsize=2)
        ax.plot(x, p["estimate"], "o-", color=color, lw=1.5, ms=5, mec="white", mew=0.6, label="예측")
        ax.set_xticks(x)
        ax.set_xlabel("예측 순보험료 낮은 순 10분위 (노출 동일)")
        ax.set_title(name)
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("노출 1년당 손해액")
    fig.suptitle("순보험료 10분위: 실제 대비 예측 (test)", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(F / "pp_decile_test.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
