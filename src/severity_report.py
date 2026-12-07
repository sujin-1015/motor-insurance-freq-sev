"""Tables and figures for the Phase 3 severity comparison (called from src.severity.final)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, metrics
from src.eda_plots import BLUE, GRAY, INK, MUTED  # also applies the shared plot style
from src.split import file_sha256

ORANGE = "#d9822b"
STYLE = {"gamma_glm": ("Gamma GLM (기준)", BLUE, "o"), "xgboost_gamma": ("XGBoost (reg:gamma)", ORANGE, "s")}
VARIANT_LABEL = {"none": "처리 없음", "cap_p99": "cap p99", "cap_p995": "cap p99.5", "cap_p999": "cap p99.9",
                 "excl_p999": "p99.9 초과 제외"}
VARIANTS = list(VARIANT_LABEL)
T = config.TABLES_DIR
F = config.FIGURES_DIR


def write_all(pol, train, test, tr_claims, te_claims, thr, preds, glm_models, spec) -> None:
    from src.severity import score_row, VARIANTS as V

    assert V == VARIANTS
    split_ids = pd.read_parquet(config.SPLIT_PATH).set_index("IDpol")["split"]
    assert (split_ids.loc[train["IDpol"]] == "train").all() and (split_ids.loc[test["IDpol"]] == "test").all()
    assert set(train["IDpol"]).isdisjoint(test["IDpol"])
    sha = file_sha256(config.SPLIT_PATH)

    # ---- metric summary (CV rows come from tune)
    rows = []
    for (variant, model), mu in preds.items():
        rows.append({"variant": variant, "model": model, "dataset": "train_in_sample", **score_row(tr_claims, mu, thr)})
        rows.append({"variant": variant, "model": model, "dataset": "test",
                     **score_row(te_claims, mu, thr, scale_from=(tr_claims, mu))})
    cv = pd.read_csv(T / "sev_cv_scores.csv")
    comp = pd.concat([cv, pd.DataFrame(rows)], ignore_index=True)
    comp["seed"] = config.SEED
    comp["split_file_sha256"] = sha
    order_ds = {"train_cv_oof": 0, "train_in_sample": 1, "test": 2}
    comp["_o"] = comp["dataset"].map(order_ds)
    comp["_v"] = comp["variant"].map({v: i for i, v in enumerate(VARIANTS)})
    comp = comp.sort_values(["_o", "_v", "model"]).drop(columns=["_o", "_v"])
    comp.to_csv(T / "sev_model_comparison.csv", index=False)

    # ---- no-covariate reference: constant prediction = mean raw claim of the training claims
    const = pd.Series(float(tr_claims["ClaimAmount"].mean()), index=pol["IDpol"].to_numpy())
    null_rows = [{"dataset": ds, **score_row(cl, const, thr, scale_from=(tr_claims, const))}
                 for ds, cl in (("train_in_sample", tr_claims), ("test", te_claims))]
    pd.DataFrame(null_rows).to_csv(T / "sev_null_reference.csv", index=False)

    # ---- predicted-severity deciles on TEST claims (equal number of claims per bin)
    dec = []
    cap_t = thr[0.995]
    for (variant, model), mu in preds.items():
        sc = comp[(comp.dataset == "test") & (comp.variant == variant) & (comp.model == model)]["tail_scale"].iloc[0]
        m = mu.reindex(te_claims["IDpol"]).to_numpy()
        y = te_claims["ClaimAmount"].to_numpy()
        b = metrics.equal_exposure_bins(np.ones(len(m)), m, 10)
        d = pd.DataFrame({"bin": b, "y_raw": y, "y_cap": np.minimum(y, cap_t), "mu": m}).groupby("bin").agg(
            n_claims=("y_raw", "size"), actual_mean_raw=("y_raw", "mean"), actual_mean_cap_p995=("y_cap", "mean"),
            pred_mean=("mu", "mean")).reset_index()
        d["pred_mean_tail_scaled"] = d["pred_mean"] * sc
        d.insert(0, "model", model)
        d.insert(0, "variant", variant)
        dec.append(d)
    pd.concat(dec).to_csv(T / "sev_decile_test.csv", index=False)

    # ---- GLM relativities (all variants) and predictions for ALL policies
    rel = []
    for variant, res in glm_models.items():
        ci = res.conf_int()
        rel.append(pd.DataFrame({"variant": variant, "term": res.params.index, "coef": res.params.values,
                                 "relativity": np.exp(res.params.values), "rel_ci_low": np.exp(ci[0].values),
                                 "rel_ci_high": np.exp(ci[1].values), "p_value": res.pvalues.values}))
    pd.concat(rel).to_csv(T / "sev_glm_relativities.csv", index=False)
    out = pol[["IDpol", "split", "cv_fold", "in_sev_pop"]].copy()
    for (variant, model), mu in preds.items():
        out[f"mu_{model}_{variant}"] = mu.reindex(out["IDpol"]).to_numpy()
    out.to_parquet(config.PROCESSED_DIR / "sev_predictions.parquet", index=False)

    redraw_figures()
    show = comp[comp.dataset == "test"][["variant", "model", "dev_raw", "dev_cap_p995", "ae_mean_raw",
                                         "tail_scale", "dev_raw_tail_scaled", "top10_share_of_raw_deviance"]]
    print(show.round(4).to_string(index=False))


def redraw_figures() -> None:
    comp = pd.read_csv(T / "sev_model_comparison.csv")
    dec = pd.read_csv(T / "sev_decile_test.csv")
    _fig_deciles(dec)
    _fig_sensitivity(comp[comp.dataset == "test"])


def _fig_deciles(dec: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True)
    for r, variant in enumerate(["none", "cap_p995"]):
        for c, (col, tlabel) in enumerate((("actual_mean_raw", "원본 금액 기준"), ("actual_mean_cap_p995", "p99.5 cap 금액 기준"))):
            ax = axes[r, c]
            base = dec[(dec.variant == variant) & (dec.model == "gamma_glm")]
            ax.plot(base["bin"] + 1, base[col], "o", color=INK, ms=4.5, mfc="white", mew=1.1, label="실제 평균", zorder=3)
            for m, (name, color, marker) in STYLE.items():
                d = dec[(dec.variant == variant) & (dec.model == m)]
                ax.plot(d["bin"] + 1, d["pred_mean"], marker=marker, color=color, lw=1.3, ms=4, mec="white", mew=0.5, label=name)
            ax.set_title(f"학습: {VARIANT_LABEL[variant]} / 평가: {tlabel}")
            if c == 0:
                ax.set_ylabel("건당 평균 금액")
            if r == 1:
                ax.set_xlabel("예측 심도 낮은 순 10분위 (분위당 사고 건수 동일)")
            ax.set_xticks(range(1, 11))
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("예측 심도 분위별 실제 대비 예측 (test)", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(F / "sev_decile_test.png", bbox_inches="tight")
    plt.close(fig)


def _fig_sensitivity(test: pd.DataFrame) -> None:
    panels = [("dev_raw", "Gamma deviance, 원본 금액 평가 (낮을수록 좋음)", None),
              ("dev_cap_p995", "Gamma deviance, p99.5 cap 금액 평가 (낮을수록 좋음)", None),
              ("ae_mean_raw", "실제 ÷ 예측 평균 심도, 원본 (1이 이상적)", 1.0)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    x = np.arange(len(VARIANTS))
    for ax, (col, title, ref) in zip(axes, panels):
        if ref is not None:
            ax.axhline(ref, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        for m, (name, color, marker) in STYLE.items():
            d = test[test.model == m].set_index("variant").loc[VARIANTS]
            ax.plot(x, d[col], marker=marker, color=color, lw=1.2, ms=5.5, mec="white", mew=0.6, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels([VARIANT_LABEL[v] for v in VARIANTS], rotation=25, ha="right")
        ax.set_title(title, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("극단값 처리 방식별 민감도 (test, 학습 타깃만 처리하고 평가 타깃은 고정)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(F / "sev_sensitivity_test.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    redraw_figures()
