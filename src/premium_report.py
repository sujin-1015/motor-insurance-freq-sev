"""Phase 4, step 2: pure-premium deciles, ranking power, calibration and the frequency x severity independence check.

    python -m src.premium_report
All numbers are on the TEST split unless the table name says train. Actual loss = raw ClaimAmount of recorded claims.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config, metrics, severity as sv
from src.eda_plots import BLUE, INK, MUTED  # applies the shared plot style
from src.premium import PREMIUM_PATH, TWEEDIE_POWER

ORANGE = "#d9822b"
GREEN = "#3b8f6b"
PIPES = {"glm": ("GLM × GLM", BLUE), "xgb": ("XGBoost × XGBoost", ORANGE), "tweedie": ("Tweedie GLM (직접)", GREEN)}
T, F = config.TABLES_DIR, config.FIGURES_DIR


def load() -> pd.DataFrame:
    return pd.read_parquet(PREMIUM_PATH)


def portfolio_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds in ("train", "test"):
        d = df[df["split"] == ds]
        for k in PIPES:
            pp = d[f"pp_{k}"]
            rows.append({"dataset": ds, "pipeline": k, "exposure": d["exposure_c"].sum(),
                         "actual_loss": d["loss_raw"].sum(), "predicted_loss": pp.sum(),
                         "actual_over_predicted": d["loss_raw"].sum() / pp.sum(),
                         "actual_loss_cost_per_year": d["loss_raw"].sum() / d["exposure_c"].sum(),
                         "predicted_loss_cost_per_year": pp.sum() / d["exposure_c"].sum()})
    return pd.DataFrame(rows)


def ranking_table(df: pd.DataFrame) -> pd.DataFrame:
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    base_rate = tr["loss_raw"].sum() / tr["exposure_c"].sum()
    mu0 = base_rate * te["exposure_c"].to_numpy()
    y, e = te["loss_raw"].to_numpy(), te["exposure_c"].to_numpy()
    dev0 = metrics.tweedie_deviance_terms(y, mu0, TWEEDIE_POWER).mean()
    rows = []
    for k in PIPES:
        mu = te[f"pp_{k}"].to_numpy()
        dev = metrics.tweedie_deviance_terms(y, mu, TWEEDIE_POWER).mean()
        rows.append({"pipeline": k, "gini_loss_cost": metrics.gini(y, e, mu),
                     "tweedie_deviance_per_policy": dev, "null_tweedie_deviance_per_policy": dev0,
                     "deviance_improvement_vs_null_pct": 100 * (1 - dev / dev0),
                     "tweedie_power": TWEEDIE_POWER})
    return pd.DataFrame(rows)


def decile_table(df: pd.DataFrame, pipe: str, n_bins: int = 10) -> pd.DataFrame:
    te = df[df["split"] == "test"].copy()
    rate = te[f"pp_{pipe}"] / te["exposure_c"]
    te["bin"] = metrics.equal_exposure_bins(te["exposure_c"].to_numpy(), rate.to_numpy(), n_bins)
    g = te.groupby("bin").agg(n_policies=("IDpol", "size"), exposure=("exposure_c", "sum"),
                              actual_claims=("claim_count_c", "sum"), pred_claims=("mu_freq_" + ("xgb" if pipe == "tweedie" else pipe), "sum"),
                              actual_loss=("loss_raw", "sum"), pred_loss=(f"pp_{pipe}", "sum")).reset_index()
    g["actual_loss_cost"] = g["actual_loss"] / g["exposure"]
    g["pred_loss_cost"] = g["pred_loss"] / g["exposure"]
    g["actual_over_predicted_loss"] = g["actual_loss"] / g["pred_loss"]
    g["actual_freq"] = g["actual_claims"] / g["exposure"]
    g["pred_freq"] = g["pred_claims"] / g["exposure"]
    g["actual_severity"] = g["actual_loss"] / g["actual_claims"].replace(0, np.nan)
    g["pred_severity"] = g["pred_loss"] / g["pred_claims"]
    g["share_of_actual_loss"] = g["actual_loss"] / g["actual_loss"].sum()
    g["lift_actual_loss_cost"] = g["actual_loss_cost"] / (g["actual_loss"].sum() / g["exposure"].sum())
    g.insert(0, "pipeline", pipe)
    return g


def independence_tables(df: pd.DataFrame):
    pol, claims = sv.load_data()
    tr_ids = set(pol.loc[(pol["split"] == "train") & pol["in_sev_pop"], "IDpol"])
    cl = claims[claims["IDpol"].isin(tr_ids)].copy()
    cap = float(np.quantile(cl["ClaimAmount"], sv.EVAL_CAP_Q))
    cl["capped"] = np.minimum(cl["ClaimAmount"], cap)
    n_by_pol = cl.groupby("IDpol")["ClaimAmount"].transform("size")
    cl["n_group"] = np.where(n_by_pol >= 3, "3+", n_by_pol.astype(str))
    by_n = cl.groupby("n_group").agg(n_claims=("ClaimAmount", "size"), n_policies=("IDpol", "nunique"),
                                     mean_amount=("ClaimAmount", "mean"), median_amount=("ClaimAmount", "median"),
                                     mean_capped_amount=("capped", "mean")).reset_index()
    avg = cl.groupby("IDpol").agg(n=("ClaimAmount", "size"), avg_capped=("capped", "mean"), avg_raw=("ClaimAmount", "mean"))
    rho_cap = spearmanr(avg["n"], avg["avg_capped"])
    rho_raw = spearmanr(avg["n"], avg["avg_raw"])

    te = df[df["split"] == "test"].copy()
    rate = te["mu_freq_xgb"] / te["exposure_c"]
    te["bin"] = metrics.equal_exposure_bins(te["exposure_c"].to_numpy(), rate.to_numpy(), 10)
    sev_pop = te[te["claim_count_c"] > 0]
    g = sev_pop.groupby("bin").agg(n_policies=("IDpol", "size"), claims=("claim_count_c", "sum"),
                                   actual_loss=("loss_raw", "sum"),
                                   pred_loss_given_claims=("sev_xgb_scaled", lambda s: 0.0)).reset_index()
    g["pred_loss_given_claims"] = sev_pop.assign(p=sev_pop["claim_count_c"] * sev_pop["sev_xgb_scaled"]).groupby("bin")["p"].sum().values
    g["actual_severity"] = g["actual_loss"] / g["claims"]
    g["pred_severity"] = g["pred_loss_given_claims"] / g["claims"]
    g["actual_over_predicted_severity"] = g["actual_severity"] / g["pred_severity"]
    rho_pred = spearmanr(te["mu_freq_xgb"] / te["exposure_c"], te["sev_xgb_scaled"])
    stats = pd.DataFrame([
        {"statistic": "spearman(claims per policy, avg capped claim) [train sev pop]", "value": rho_cap.statistic, "p_value": rho_cap.pvalue},
        {"statistic": "spearman(claims per policy, avg raw claim) [train sev pop]", "value": rho_raw.statistic, "p_value": rho_raw.pvalue},
        {"statistic": "spearman(predicted freq rate, predicted severity) [test, all policies]", "value": rho_pred.statistic, "p_value": rho_pred.pvalue},
    ])
    return by_n, g, stats


def fig_lorenz(df: pd.DataFrame) -> None:
    te = df[df["split"] == "test"]
    y, e = te["loss_raw"].to_numpy(), te["exposure_c"].to_numpy()
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (4, 3)), label="무정보 (Gini 0)")
    grid = np.linspace(0, 1, 501)
    for k, (name, color) in PIPES.items():
        x, yy = metrics.lorenz_curve(y, e, te[f"pp_{k}"].to_numpy())
        ax.plot(grid, np.interp(grid, x, yy), color=color, lw=1.6, label=f"{name}, Gini {metrics.gini(y, e, te[f'pp_{k}'].to_numpy()):.3f}")
    ax.set_xlabel("누적 노출 비중 (예측 순보험료 낮은 순)")
    ax.set_ylabel("누적 실제 손해액 비중")
    ax.set_title("순보험료 Lorenz 곡선과 Gini (test, 원본 손해액)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(F / "pp_lorenz_test.png", bbox_inches="tight")
    plt.close(fig)


def fig_independence(by_n: pd.DataFrame, g: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.bar(by_n["n_group"], by_n["mean_capped_amount"], color=BLUE, width=0.55)
    for x, v, n in zip(by_n["n_group"], by_n["mean_capped_amount"], by_n["n_claims"]):
        ax.annotate(f"{v:,.0f}\n(사고 {n:,}건)", (x, v), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_ylim(0, by_n["mean_capped_amount"].max() * 1.3)
    ax.set_xlabel("계약당 사고 건수 (train)")
    ax.set_ylabel("건당 평균 금액 (p99.5 cap)")
    ax.set_title("사고 건수별 건당 심도")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.plot(g["bin"] + 1, g["actual_over_predicted_severity"], "o-", color=ORANGE, lw=1.4, ms=5, mec="white", mew=0.6)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("예측 빈도 낮은 순 10분위 (test, 사고 있는 계약)")
    ax.set_ylabel("실제 ÷ 예측 건당 심도 (XGBoost)")
    ax.set_title("빈도 구간별 심도 예측 편향 (독립이면 평평)")
    fig.tight_layout()
    fig.savefig(F / "pp_independence_test.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = load()
    portfolio_table(df).to_csv(T / "pp_portfolio.csv", index=False)
    ranking_table(df).to_csv(T / "pp_ranking_test.csv", index=False)
    pd.concat([decile_table(df, k) for k in PIPES]).to_csv(T / "pp_decile_test.csv", index=False)
    by_n, g, stats = independence_tables(df)
    by_n.to_csv(T / "indep_severity_by_claim_count_train.csv", index=False)
    g.to_csv(T / "indep_severity_by_freq_decile_test.csv", index=False)
    stats.to_csv(T / "indep_stats.csv", index=False)
    fig_lorenz(df)
    fig_independence(by_n, g)
    print(pd.read_csv(T / "pp_portfolio.csv").round(4).to_string(index=False))
    print(pd.read_csv(T / "pp_ranking_test.csv").round(4).to_string(index=False))
    print(stats.round(4).to_string(index=False))
    print(by_n.round(1).to_string(index=False))
    print(g[["bin", "claims", "actual_severity", "pred_severity", "actual_over_predicted_severity"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
