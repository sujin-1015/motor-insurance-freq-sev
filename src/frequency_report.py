"""Tables and figures for the Phase 2 frequency comparison (called from src.frequency.final)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, features, metrics
from src.eda_plots import BLUE, GRAY, INK, MUTED  # also applies the shared plot style
from src.split import file_sha256

ORANGE = "#d9822b"
MODELS = {"poisson_glm": ("Poisson GLM (기준)", BLUE, "o"), "xgboost_poisson": ("XGBoost (count:poisson)", ORANGE, "s")}
T = config.TABLES_DIR
F = config.FIGURES_DIR


def _assert_same_split(train: pd.DataFrame, test: pd.DataFrame) -> None:
    ids = pd.read_parquet(config.SPLIT_PATH).set_index("IDpol")["split"]
    assert (ids.loc[train["IDpol"]] == "train").all() and (ids.loc[test["IDpol"]] == "test").all()
    assert len(train) + len(test) == len(ids) and set(train["IDpol"]).isdisjoint(test["IDpol"])


def write_all(train, test, preds, glm, booster, xgb_cols, spec, best) -> None:
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    _assert_same_split(train, test)
    sha = file_sha256(config.SPLIT_PATH)

    # ---- metric summary: CV (from tune), train in-sample, test
    from src.frequency import null_mu

    rows = []
    for ds, part in (("train_in_sample", train), ("test", test)):
        mu0 = null_mu(train, part)
        for m, mu in preds["train" if ds == "train_in_sample" else "test"].items():
            rows.append({"model": m, "dataset": ds, **metrics.summarize_frequency(
                part[features.TARGET], part[features.EXPOSURE], mu, mu0)})
    cv = pd.read_csv(T / "freq_cv_scores.csv")
    comp = pd.concat([cv, pd.DataFrame(rows)], ignore_index=True)
    comp["seed"] = config.SEED
    comp["split_file_sha256"] = sha
    comp = comp.sort_values(["dataset", "model"], key=lambda s: s.map(
        {"train_cv_oof": 0, "train_in_sample": 1, "test": 2, "poisson_glm": 0, "xgboost_poisson": 1}))
    comp.to_csv(T / "freq_model_comparison.csv", index=False)

    y, e = test[features.TARGET].to_numpy(), test[features.EXPOSURE].to_numpy()

    # ---- calibration / lift / lorenz on TEST
    cal, lift, lor = [], [], []
    grid = np.linspace(0, 1, 501)
    for m, mu in preds["test"].items():
        c = metrics.calibration_table(y, e, mu, 20)
        c.insert(0, "model", m)
        cal.append(c)
        l = metrics.lift_table(y, e, mu, 10)
        l.insert(0, "model", m)
        lift.append(l)
        x, yy = metrics.lorenz_curve(y, e, mu)
        lor.append(pd.DataFrame({"model": m, "cum_exposure_share": grid, "cum_claim_share": np.interp(grid, x, yy)}))
    cal, lift, lor = pd.concat(cal), pd.concat(lift), pd.concat(lor)
    cal.to_csv(T / "freq_calibration_test.csv", index=False)
    lift.to_csv(T / "freq_lift_test.csv", index=False)
    lor.to_csv(T / "freq_lorenz_test.csv", index=False)

    gini = comp[comp["dataset"] == "test"].set_index("model")["gini"]
    _fig_calibration(cal)
    _fig_lift(lift)
    _fig_lorenz(lor, gini)

    # ---- GLM relativities and XGBoost importance
    ci = glm.conf_int()
    rel = pd.DataFrame({"term": glm.params.index, "coef": glm.params.values, "relativity": np.exp(glm.params.values),
                        "rel_ci_low": np.exp(ci[0].values), "rel_ci_high": np.exp(ci[1].values),
                        "p_value": glm.pvalues.values})
    refs = {k: v["ref"] for k, v in spec.items() if isinstance(v, dict)}
    rel.to_csv(T / "freq_glm_relativities.csv", index=False)
    pd.Series(refs, name="reference_level").rename_axis("variable").to_csv(T / "freq_glm_reference_levels.csv")
    gain = pd.Series(booster.get_score(importance_type="total_gain")).rename("total_gain")
    gain = (gain / gain.sum()).rename("gain_share").sort_values(ascending=False)
    gain.rename_axis("feature").to_csv(T / "freq_xgb_gain_importance.csv")

    # ---- predictions (data/processed, git-ignored)
    oof = pd.read_parquet(config.PROCESSED_DIR / "freq_oof.parquet")
    out = []
    for ds, part in (("train", train), ("test", test)):
        d = part[["IDpol", "split", "cv_fold", features.TARGET, features.EXPOSURE]].copy()
        d["mu_glm"] = preds[ds]["poisson_glm"]
        d["mu_xgb"] = preds[ds]["xgboost_poisson"]
        out.append(d)
    out = pd.concat(out, ignore_index=True).merge(oof, on="IDpol", how="left")
    out.to_parquet(config.PROCESSED_DIR / "freq_predictions.parquet", index=False)

    show = comp[["model", "dataset", "mean_deviance_per_policy", "deviance_improvement_vs_null_pct", "gini",
                 "actual_over_expected"]]
    print(show.to_string(index=False))


def redraw_figures() -> None:
    """Redraw the three test figures from the saved tables (no refit, no new evaluation)."""
    comp = pd.read_csv(T / "freq_model_comparison.csv")
    gini = comp[comp["dataset"] == "test"].set_index("model")["gini"]
    _fig_calibration(pd.read_csv(T / "freq_calibration_test.csv"))
    _fig_lift(pd.read_csv(T / "freq_lift_test.csv"))
    _fig_lorenz(pd.read_csv(T / "freq_lorenz_test.csv"), gini)


def _legend(ax):
    ax.legend(frameon=False, fontsize=8, loc="best")


def _fig_calibration(cal: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    lo, hi = cal[["pred_freq", "actual_freq"]].min().min() * 0.85, cal[["pred_freq", "actual_freq"]].max().max() * 1.15
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=(0, (4, 3)))
    for m, d in cal.groupby("model"):
        name, color, marker = MODELS[m]
        ax.plot(d["pred_freq"], d["actual_freq"], marker=marker, color=color, lw=1.2, ms=4, mec="white", mew=0.6, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [t for t in (0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3) if lo <= t <= hi]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}" for t in ticks]))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("예측 빈도 (노출 구간별 평균, 로그)")
    ax.set_ylabel("실제 빈도 (로그)")
    ax.set_title("Calibration (test, 노출 동일 20분위)")
    _legend(ax)
    ax = axes[1]
    ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    for m, d in cal.groupby("model"):
        name, color, marker = MODELS[m]
        ax.plot(d["bin"] + 1, d["actual_over_expected"], marker=marker, color=color, lw=1.2, ms=4, mec="white", mew=0.6, label=name)
    ax.set_xticks(range(1, 21, 2))
    ax.set_xlabel("예측 빈도 낮은 순 분위 (1~20)")
    ax.set_ylabel("실제 ÷ 예측 사고 건수")
    ax.set_title("분위별 실제/예측 비율 (1에 가까울수록 좋음)")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(F / "freq_calibration_test.png", bbox_inches="tight")
    plt.close(fig)


def _fig_lift(lift: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    for m, d in lift.groupby("model"):
        name, color, marker = MODELS[m]
        ax.plot(d["bin"] + 1, d["lift_actual"], marker=marker, color=color, lw=1.4, ms=4.5, mec="white", mew=0.6, label=name)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("예측 빈도 낮은 순 10분위 (노출 동일)")
    ax.set_ylabel("실제 빈도 ÷ 전체 평균 빈도")
    ax.set_title("Lift 곡선 (test)")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(F / "freq_lift_test.png", bbox_inches="tight")
    plt.close(fig)


def _fig_lorenz(lor: pd.DataFrame, gini: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (4, 3)), label="무정보 (Gini 0)")
    for m, d in lor.groupby("model"):
        name, color, _ = MODELS[m]
        ax.plot(d["cum_exposure_share"], d["cum_claim_share"], color=color, lw=1.6, label=f"{name}, Gini {gini[m]:.3f}")
    ax.set_xlabel("누적 노출 비중 (예측 빈도 낮은 순)")
    ax.set_ylabel("누적 사고 건수 비중")
    ax.set_title("Lorenz 곡선과 Gini (test)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(F / "freq_lorenz_test.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    redraw_figures()
