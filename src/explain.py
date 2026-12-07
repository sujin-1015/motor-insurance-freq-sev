"""Phase 4, step 4: SHAP (global + individual) and partial dependence (PDP).

    python -m src.explain

SHAP values come from XGBoost's native `pred_contribs` on the log scale with Exposure = 1 (no base margin), i.e.
contributions to log(annual claim frequency) / log(claim severity). A 20,000-policy random TEST sample (seed 42) is used.
PDP = mean prediction over that sample when one variable is set to each grid value (others unchanged).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src import config, features, frequency as fq, severity as sv
from src.eda_plots import BLUE, GRAY, INK, MUTED  # applies the shared plot style
from src.monotone import VARIANTS as MONO_VARIANTS, booster_path
from src.premium import fit_frequency, fit_severity

ORANGE, GREEN, PURPLE = "#d9822b", "#3b8f6b", "#8a5aa8"
T, F = config.TABLES_DIR, config.FIGURES_DIR
N_SAMPLE = 20000
GRIDS = {
    "DrivAge": np.arange(18, 91, 2), "VehAge": np.arange(0, 26, 1), "BonusMalus": np.arange(50, 151, 5),
    "Density": np.unique(np.round(np.logspace(1, np.log10(27000), 25))), "VehPower": np.arange(4, 16, 1),
}
LABELS = {"DrivAge": "DrivAge (세)", "VehAge": "VehAge (년)", "BonusMalus": "BonusMalus", "Density": "Density (로그축)",
          "VehPower": "VehPower"}


def _load_booster(path) -> xgb.Booster:
    b = xgb.Booster()
    b.load_model(path)
    return b


def _dm(X: pd.DataFrame, zero_margin: bool) -> xgb.DMatrix:
    """Frequency boosters were trained with base_margin = log(Exposure) (which replaces base_score), so a prediction
    for ONE exposure year needs an explicit zero margin; without it base_score would be added by mistake."""
    return xgb.DMatrix(X, base_margin=np.zeros(len(X)) if zero_margin else None, enable_categorical=True)


def contribs(booster: xgb.Booster, X: pd.DataFrame, zero_margin: bool = False) -> np.ndarray:
    return booster.predict(_dm(X, zero_margin), pred_contribs=True)


def codes_frame(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].cat.codes.astype(float)
    return out


def pdp_xgb(booster, X: pd.DataFrame, var: str, grid, scale: float = 1.0, zero_margin: bool = False) -> np.ndarray:
    out = []
    for g in grid:
        Xm = X.copy()
        Xm[var] = float(g)
        out.append(booster.predict(_dm(Xm, zero_margin)).mean() * scale)
    return np.array(out)


def pdp_glm(glm, spec, df: pd.DataFrame, var: str, grid) -> np.ndarray:
    out = []
    for g in grid:
        d = df.copy()
        d[var] = int(g)
        out.append(float(np.asarray(glm.predict(features.glm_matrix(d, spec, unseen_policy="ref"), offset=np.zeros(len(d)))).mean()))
    return np.array(out)


def main() -> None:
    pol, claims = sv.load_data()
    fq_res, fbooster = fit_frequency(pol)
    sv_res, sbooster = fit_severity(pol, claims)
    test = pol[pol["split"] == "test"].reset_index(drop=True)
    idx = np.random.default_rng(config.SEED).choice(len(test), N_SAMPLE, replace=False)
    samp = test.iloc[np.sort(idx)].reset_index(drop=True)

    # ---------------- frequency / severity design matrices for the sample
    cats_f = features.xgb_frame(fq_res["train"])[1]
    Xf, _ = features.xgb_frame(samp, cats_f)
    cats_s = features.xgb_frame(sv_res["train"])[1]
    Xs, _ = features.xgb_frame(samp, cats_s, unseen_policy="nan")
    cols_f, cols_s = Xf.columns.tolist(), Xs.columns.tolist()

    cf, cs = contribs(fbooster, Xf, True), contribs(sbooster, Xs)
    check = np.abs(np.exp(cf.sum(axis=1)) - fbooster.predict(_dm(Xf, True))).max()
    check_s = np.abs(np.exp(cs.sum(axis=1)) - sbooster.predict(_dm(Xs, False))).max()
    # a 1-year policy through the usual path (base_margin = log 1) must equal the Phase 2 rate for exposure 1
    print(f"SHAP additivity max abs error: freq {check:.2e}, sev {check_s:.2e}; "
          f"mean annual freq (sample) {np.exp(cf.sum(axis=1)).mean():.4f}")

    # ---------------- global importance (+ monotone variants)
    imp = pd.DataFrame({"feature": cols_f, "freq_mean_abs_shap": np.abs(cf[:, :-1]).mean(axis=0)})
    imp["sev_mean_abs_shap"] = np.abs(cs[:, :-1]).mean(axis=0)
    for name in MONO_VARIANTS:
        if name == "unconstrained":
            continue
        imp[f"freq_mean_abs_shap_{name}"] = np.abs(contribs(_load_booster(booster_path(name)), Xf, True)[:, :-1]).mean(axis=0)
    imp.sort_values("freq_mean_abs_shap", ascending=False).to_csv(T / "shap_global_importance.csv", index=False)
    _fig_bar(imp)

    # ---------------- beeswarm
    for tag, c, X, cols in (("freq", cf, Xf, cols_f), ("sev", cs, Xs, cols_s)):
        expl = shap.Explanation(values=c[:, :-1], base_values=np.full(len(X), c[0, -1]), data=codes_frame(X).to_numpy(),
                                feature_names=cols)
        plt.figure(figsize=(7.5, 4.6))
        shap.plots.beeswarm(expl, max_display=9, show=False, plot_size=None)
        plt.title("SHAP 요약: " + ("빈도 (log 연간 빈도 기여)" if tag == "freq" else "심도 (log 건당 금액 기여)") +
                  " — 범주형은 코드값 색상", fontsize=9, loc="left")
        plt.savefig(F / f"shap_beeswarm_{tag}.png", bbox_inches="tight")
        plt.close("all")

    # ---------------- individual (local) explanations: highest / median / lowest predicted frequency
    pred_rate = np.exp(cf.sum(axis=1))
    order = np.argsort(pred_rate)
    picks = {"high": order[-1], "median": order[len(order) // 2], "low": order[0]}
    rows = []
    for tag, i in picks.items():
        data = np.array([samp.loc[i, c] if c not in ("Area",) else samp.loc[i, "Area"] for c in cols_f], dtype=object)
        expl = shap.Explanation(values=cf[i, :-1], base_values=float(cf[i, -1]), data=data, feature_names=cols_f)
        plt.figure(figsize=(7, 4.4))
        shap.plots.waterfall(expl, max_display=9, show=False)
        plt.title(f"개별 계약 SHAP (빈도): 예측 빈도 {tag} — 연간 빈도 {pred_rate[i]:.3f}", fontsize=9, loc="left")
        plt.savefig(F / f"shap_local_freq_{tag}.png", bbox_inches="tight")
        plt.close("all")
        for j, c in enumerate(cols_f):
            rows.append({"case": tag, "IDpol": int(samp.loc[i, "IDpol"]), "feature": c, "value": str(samp.loc[i, c]),
                         "shap_log": float(cf[i, j]), "multiplicative_effect": float(np.exp(cf[i, j])),
                         "predicted_annual_frequency": float(pred_rate[i]), "base_frequency": float(np.exp(cf[i, -1]))})
    pd.DataFrame(rows).to_csv(T / "shap_local_freq.csv", index=False)

    # ---------------- PDP
    glm = fq_res["glm_model"]
    spec = fq_res["spec"]
    mono_boosters = {n: _load_booster(booster_path(n)) for n in MONO_VARIANTS}
    sev_scale = sv_res["scale"]["xgb"]
    pdp_rows = []
    for var, grid in GRIDS.items():
        curves = {"GLM": pdp_glm(glm, spec, samp, var, grid)}
        for n, b in mono_boosters.items():
            curves[f"XGB_{n}"] = pdp_xgb(b, Xf, var, grid, zero_margin=True)
        curves["SEV_XGB_scaled"] = pdp_xgb(sbooster, Xs, var, grid, sev_scale)
        for k, v in curves.items():
            pdp_rows += [{"variable": var, "model": k, "value": float(g), "pdp": float(p)} for g, p in zip(grid, v)]
    pdp = pd.DataFrame(pdp_rows)
    pdp.to_csv(T / "pdp_values.csv", index=False)
    _fig_pdp(pdp)
    _fig_pdp_monotone(pdp)


def _fig_bar(imp: pd.DataFrame) -> None:
    d = imp.sort_values("freq_mean_abs_shap")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, col, title, color in ((axes[0], "freq_mean_abs_shap", "빈도 모델 (XGBoost)", BLUE),
                                  (axes[1], "sev_mean_abs_shap", "심도 모델 (XGBoost, cap p99.5)", ORANGE)):
        ax.barh(d["feature"], d[col], color=color, height=0.6)
        ax.set_title(title)
        ax.set_xlabel("평균 |SHAP| (log 스케일)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("SHAP 전역 중요도 (test 표본 20,000건)", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(F / "shap_global_bar.png", bbox_inches="tight")
    plt.close(fig)


def _fig_pdp(pdp: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.2), sharey="row")
    for j, var in enumerate(GRIDS):
        d = pdp[pdp.variable == var]
        for row, (curves, ylab) in enumerate(((("GLM", "XGB_unconstrained"), "연간 사고 빈도"), (("SEV_XGB_scaled",), "건당 심도 (꼬리 보정)"))):
            ax = axes[row, j]
            for k in curves:
                s = d[d.model == k]
                color = {"GLM": BLUE, "XGB_unconstrained": ORANGE, "SEV_XGB_scaled": GREEN}[k]
                label = {"GLM": "GLM", "XGB_unconstrained": "XGBoost", "SEV_XGB_scaled": "XGBoost 심도"}[k]
                ax.plot(s["value"], s["pdp"], color=color, lw=1.6, label=label)
            if var == "Density":
                ax.set_xscale("log")
            if row == 0:
                ax.set_title(LABELS[var])
            if row == 1:
                ax.set_xlabel(LABELS[var])
            if j == 0:
                ax.set_ylabel(ylab)
            if row == 0 and j == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("부분의존도 (PDP): 위 빈도(GLM vs XGBoost), 아래 심도(XGBoost, 꼬리 보정 후) — test 표본 20,000건",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(F / "pdp_freq_sev.png", bbox_inches="tight")
    plt.close(fig)


def _fig_pdp_monotone(pdp: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    style = {"GLM": (BLUE, "-", "GLM"), "XGB_unconstrained": (ORANGE, "-", "XGBoost 제약 없음"),
             "XGB_mono_bm": (GREEN, "-", "XGBoost BonusMalus 단조"), "XGB_mono_bm_age": (PURPLE, "--", "XGBoost + DrivAge 감소(참고)")}
    for ax, var in zip(axes, ("BonusMalus", "DrivAge")):
        d = pdp[pdp.variable == var]
        for k, (color, ls, label) in style.items():
            s = d[d.model == k]
            ax.plot(s["value"], s["pdp"], color=color, ls=ls, lw=1.6, label=label)
        ax.set_xlabel(LABELS[var])
        ax.set_ylabel("연간 사고 빈도 (PDP)")
        ax.set_title(f"{var}: 모노토닉 제약 적용 vs 미적용")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "pdp_monotone.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
