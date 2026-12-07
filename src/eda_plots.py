"""Phase 1 EDA figures. Reads reports/tables/*.csv (made by sql/04_eda.sql) and the DuckDB file.

Usage (from project root):  python -m src.eda_plots
Style: one hue for the measure, gray for context, thin marks, no dual axes, recessive grid.
"""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.sql_runner import connect

BLUE = "#2f6db5"
GRAY = "#b5b9bf"
INK = "#2b2f36"
MUTED = "#6b7280"

plt.rcParams.update({
    "font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
    "axes.edgecolor": GRAY, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": "#e8eaed", "grid.linewidth": 0.6, "figure.dpi": 150,
    "xtick.labelsize": 7.5, "ytick.labelsize": 8, "axes.labelsize": 8,
})

ORDER = ["DrivAge", "VehAge", "BonusMalus", "Density", "VehPower", "Area", "VehBrand", "VehGas", "Region"]


def _natural(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def plot_freq_by_variable() -> None:
    df = pd.read_csv(config.TABLES_DIR / "eda_freq_by_variable.csv")
    overall = df["claims"].sum() / df["exposure"].sum() * 9  # each variable repeats all rows once
    fig = plt.figure(figsize=(13, 10.5))
    outer = fig.add_gridspec(3, 3, hspace=0.5, wspace=0.22)
    for i, var in enumerate(ORDER):
        d = df[df["variable"] == var].copy()
        d["label"] = d["level"].astype(str).str.replace(r"^\d+:", "", regex=True)
        d = d.sort_values("level", key=lambda s: s.map(_natural)).reset_index(drop=True)
        inner = outer[i // 3, i % 3].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
        ax = fig.add_subplot(inner[0])
        axb = fig.add_subplot(inner[1], sharex=ax)
        x = np.arange(len(d))
        ax.errorbar(x, d["frequency"], yerr=1.96 * d["poisson_se"], fmt="-o", color=BLUE, ecolor=BLUE,
                    elinewidth=0.8, lw=1.4, ms=3.5, capsize=0, mec="white", mew=0.6)
        ax.axhline(overall / 9, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.set_title(var, pad=4)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelbottom=False)
        if i % 3 == 0:
            ax.set_ylabel("연간 사고 빈도")
        axb.bar(x, d["exposure"] / d["exposure"].sum() * 100, color=GRAY, width=0.7)
        axb.grid(False)
        axb.set_xticks(x)
        axb.set_xticklabels(d["label"], rotation=90 if len(d) > 5 else 0)
        if i % 3 == 0:
            axb.set_ylabel("노출 %")
    fig.suptitle("변수별 사고 빈도 (train, 노출가중, 95% 포아송 구간) — 점선은 전체 평균, 아래 막대는 노출 비중",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.savefig(config.FIGURES_DIR / "eda_freq_by_variable.png", bbox_inches="tight")
    plt.close(fig)


def plot_exposure_and_claimnb() -> None:
    con = connect(read_only=True)
    exp = con.execute("SELECT Exposure FROM raw_freq WHERE IDpol IN (SELECT IDpol FROM split_ids WHERE split='train')").df()
    cn = pd.read_csv(config.TABLES_DIR / "eda_claimnb_distribution_train.csv")
    con.close()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    ax.hist(exp["Exposure"], bins=np.linspace(0, 2.02, 102), color=BLUE, edgecolor="white", linewidth=0.3)
    ax.axvline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_yscale("log")
    ax.set_title("Exposure 분포 (train, 세로축 로그)")
    ax.set_xlabel("Exposure (연)")
    ax.set_ylabel("계약 수")
    ax.annotate("1 초과는 cap 대상", xy=(1.0, ax.get_ylim()[1]), xytext=(1.04, ax.get_ylim()[1] * 0.35),
                color=MUTED, fontsize=8)
    ax = axes[1]
    ax.bar(cn["claimnb_capped"].astype(str), cn["n_policies"], color=BLUE, width=0.6)
    ax.set_yscale("log")
    ax.set_title("ClaimNb 분포 (train, cap 4 적용, 세로축 로그)")
    ax.set_xlabel("ClaimNb (4 = 4건 이상)")
    ax.grid(axis="x", visible=False)
    for xi, v in zip(cn["claimnb_capped"].astype(str), cn["n_policies"]):
        ax.annotate(f"{v:,}", (xi, v), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_ylim(top=cn["n_policies"].max() * 5)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "eda_exposure_claimnb.png", bbox_inches="tight")
    plt.close(fig)


def plot_claim_amount() -> None:
    con = connect(read_only=True)
    amt = con.execute(
        "SELECT s.ClaimAmount FROM raw_sev s JOIN policy_clean p USING (IDpol) WHERE p.split='train' AND NOT p.is_mismatch"
    ).df()["ClaimAmount"].to_numpy()
    con.close()
    q = pd.read_csv(config.TABLES_DIR / "eda_severity_quantiles_train.csv").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.hist(amt, bins=np.logspace(0, np.log10(amt.max()), 70), color=BLUE, edgecolor="white", linewidth=0.3)
    ax.set_xscale("log")
    top = ax.get_ylim()[1]
    for key, lab, ypos in (("p99", "p99", 0.97), ("p995", "p99.5", 0.80), ("p999", "p99.9", 0.63)):
        ax.axvline(q[key], color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.annotate(f"{lab}: {q[key]:,.0f}", (q[key], top * ypos), ha="left", va="top", fontsize=7.5,
                    color=MUTED, xytext=(4, 0), textcoords="offset points")
    ax.set_title("건당 ClaimAmount 분포 (train, 건수·금액 일치 계약, 가로축 로그)")
    ax.set_xlabel("ClaimAmount")
    ax.set_ylabel("사고 건수")
    ax = axes[1]
    srt = np.sort(amt)[::-1]
    share = np.cumsum(srt) / srt.sum() * 100
    n = np.arange(1, len(srt) + 1) / len(srt) * 100
    ax.plot(n, share, color=BLUE, lw=1.6)
    ax.set_title("상위 사고에 손해액이 얼마나 몰리는가 (train)")
    ax.set_xlabel("금액 큰 순서로 누적한 사고 건수 비중 (%)")
    ax.set_ylabel("누적 손해액 비중 (%)")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 1, 5, 10, 100])
    ax.set_xticklabels(["0", "1", "5", "10", "100"])
    for pct in (1, 5):
        yv = float(np.interp(pct, n, share))
        ax.plot([pct], [yv], "o", color=BLUE, ms=5, mec="white", mew=0.8)
        ax.annotate(f"상위 {pct}% 건 → 손해액 {yv:.0f}%", (pct, yv), xytext=(8, -12), textcoords="offset points",
                    fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "eda_claim_amount.png", bbox_inches="tight")
    plt.close(fig)


def plot_cleaning_variants() -> None:
    d = pd.read_csv(config.TABLES_DIR / "eda_frequency_under_cleaning_variants_train.csv")
    d["short"] = d["variant"].str.slice(0, 1)
    fig, ax = plt.subplots(figsize=(9, 3.1))
    y = np.arange(len(d))[::-1]
    colors = [BLUE if s in ("A", "B") else GRAY for s in d["short"]]
    ax.barh(y, d["frequency"], color=colors, height=0.55)
    ax.set_yticks(y)
    ax.set_yticklabels(d["variant"], fontsize=8)
    for yi, v, c in zip(y, d["frequency"], d["claims"]):
        ax.annotate(f"{v:.4f}  (사고 {c:,.0f}건)", (v, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_xlim(0, d["frequency"].max() * 1.35)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("연간 사고 빈도 (train)")
    ax.set_title("처리 규칙에 따른 전체 사고 빈도 — 불일치 계약을 모두 제외하면 빈도가 크게 낮아짐")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "eda_cleaning_variants.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_freq_by_variable()
    plot_exposure_and_claimnb()
    plot_claim_amount()
    plot_cleaning_variants()
    print("figures written to", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
