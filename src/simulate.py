"""Phase 5: underwriting / rate-action scenarios on the TEST split (assumption-based simulation).

    python -m src.simulate

The data contain NO premium, so loss ratios here are NOT observed: they follow from an assumed single flat rate
(P0 = expected loss of the portfolio / assumed baseline loss ratio). All assumptions are listed in
reports/tables/p5_assumptions.csv and varied in the sensitivity analysis.

Expected loss = Phase 4 model (XGBoost BonusMalus-monotone frequency x XGBoost severity, cap p99.5 + tail scale).
High-risk bands are cut at EXPOSURE-WEIGHTED percentiles of the TRAIN predicted loss cost and applied to TEST policies.
Every scenario is evaluated twice: on model-expected loss, and on the ACTUAL test loss (realized check, bootstrap CI).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from src import config, features
from src.eda_plots import BLUE, GRAY, INK, MUTED
from src.monotone import MONO_PRED_PATH
from src.premium import PREMIUM_PATH

ORANGE = "#d9822b"
T, F = config.TABLES_DIR, config.FIGURES_DIR
B = 1000
CUT_PCT = [0.80, 0.90, 0.95, 0.97]
BAND_LABELS = ["하위 80%", "80~90%", "90~95%", "95~97%", "상위 3%"]

# ---- baseline assumptions (illustrative; NOT estimated from the data)
BASE = {"lr0": 0.85, "expense": 0.20, "eps": 1.0, "theta": 1.0, "m": 1.0}
SENS = {"lr0": [0.75, 0.80, 0.85, 0.90], "expense": [0.15, 0.20, 0.25], "eps": [0.5, 1.0, 2.0],
        "theta": [0.8, 0.9, 1.0], "m": [0.9, 1.0, 1.1]}
SENS_LABEL = {"lr0": "현행 손해율 가정 (75~90%)", "expense": "사업비율 (15~25%)", "eps": "가격 탄력성 ε (0.5~2.0)",
              "theta": "이탈 계약의 상대 위험 θ (0.8~1.0)", "m": "손해액 수준 배수 m (0.9~1.1)"}

# band index: 0 <80%, 1 80-90%, 2 90-95%, 3 95-97%, 4 >=97% of train predicted loss cost
SCENARIOS = {
    "R10_10": ("상위 10% 요율 +10%", {2: .10, 3: .10, 4: .10}),
    "R10_20": ("상위 10% 요율 +20%", {2: .20, 3: .20, 4: .20}),
    "R10_30": ("상위 10% 요율 +30%", {2: .30, 3: .30, 4: .30}),
    "R20_10": ("상위 20% 요율 +10%", {1: .10, 2: .10, 3: .10, 4: .10}),
    "R20_20": ("상위 20% 요율 +20%", {1: .20, 2: .20, 3: .20, 4: .20}),
    "U3": ("상위 3% 인수 거절", {4: "decline"}),
    "U5": ("상위 5% 인수 거절", {3: "decline", 4: "decline"}),
    "U10": ("상위 10% 인수 거절", {2: "decline", 3: "decline", 4: "decline"}),
    "C1": ("상위 3% 거절 + 90~97% 요율 +20%", {4: "decline", 2: .20, 3: .20}),
    "C2": ("상위 5% 거절 + 90~95% +20% + 80~90% +10%", {3: "decline", 4: "decline", 2: .20, 1: .10}),
}


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: list[float]) -> np.ndarray:
    o = np.argsort(x, kind="mergesort")
    cw = np.cumsum(w[o]) / w.sum()
    return np.array([x[o][np.searchsorted(cw, qq)] for qq in q])


def load_frame() -> tuple[pd.DataFrame, np.ndarray]:
    prem = pd.read_parquet(PREMIUM_PATH)
    mono = pd.read_parquet(MONO_PRED_PATH).set_index("IDpol")
    prem["mu_freq_mono"] = mono.loc[prem["IDpol"], "mu_freq_mono_bm"].to_numpy()
    prem["exp_loss"] = prem["mu_freq_mono"] * prem["sev_xgb_scaled"]
    rate = prem["exp_loss"] / prem["exposure_c"]
    tr = prem["split"] == "train"
    cuts = weighted_quantile(rate[tr].to_numpy(), prem.loc[tr, "exposure_c"].to_numpy(), CUT_PCT)
    prem["band"] = np.searchsorted(cuts, rate.to_numpy(), side="right")
    return prem, cuts


def simulate(seg: np.ndarray, actions: dict, p0: float, lr0_unused=None, *, expense: float, eps: float, theta: float,
             m: float, basis: str) -> dict:
    """seg: array (5 bands x [exposure, expected_loss, actual_loss]). Returns totals for one scenario."""
    exposure = seg[:, 0].copy()
    loss = (seg[:, 1] * m if basis == "expected" else seg[:, 2]).copy()
    premium = p0 * exposure
    for b, a in actions.items():
        if a == "decline":
            ell, r, th = 1.0, 0.0, 1.0
        else:
            r, th = a, theta
            ell = min(1.0, eps * r)
        premium[b] = p0 * exposure[b] * (1 - ell) * (1 + r)
        loss[b] = loss[b] * (1 - ell * th)
        exposure[b] = exposure[b] * (1 - ell)
    prem, ls = premium.sum(), loss.sum()
    return {"exposure": exposure.sum(), "premium": prem, "loss": ls, "expense": expense * prem,
            "loss_ratio": ls / prem, "combined_ratio": ls / prem + expense, "profit": prem - ls - expense * prem}


def deltas(sim: dict, base: dict, base_premium: float) -> dict:
    return {"retained_exposure_pct": 100 * sim["exposure"] / base["exposure"],
            "loss_ratio": sim["loss_ratio"], "combined_ratio": sim["combined_ratio"],
            "d_loss_ratio_pp": 100 * (sim["loss_ratio"] - base["loss_ratio"]),
            "profit": sim["profit"], "d_profit": sim["profit"] - base["profit"],
            "d_profit_pct_of_base_premium": 100 * (sim["profit"] - base["profit"]) / base_premium}


def band_sums(df: pd.DataFrame, cnt: np.ndarray | None = None) -> np.ndarray:
    c = np.ones(len(df)) if cnt is None else cnt
    codes = df["band"].to_numpy()
    cols = [df["exposure_c"].to_numpy(), df["exp_loss"].to_numpy(), df["loss_raw"].to_numpy()]
    return np.column_stack([np.bincount(codes, weights=c * v, minlength=5) for v in cols])


def run_all(seg: np.ndarray, p0: float, params: dict, basis: str) -> dict[str, dict]:
    kw = {k: params[k] for k in ("eps", "theta", "m")}
    base = simulate(seg, {}, p0, expense=params["expense"], basis=basis, **kw)
    out = {"BASE": {**base, **deltas(base, base, base["premium"])}}
    for sid, (_, actions) in SCENARIOS.items():
        s = simulate(seg, actions, p0, expense=params["expense"], basis=basis, **kw)
        out[sid] = {**s, **deltas(s, base, base["premium"])}
    return out


def p0_from(seg: np.ndarray, lr0: float) -> float:
    return seg[:, 1].sum() / lr0 / seg[:, 0].sum()


def main() -> None:
    prem, cuts = load_frame()
    te = prem[prem["split"] == "test"].reset_index(drop=True)
    seg0 = band_sums(te)
    p0_base = p0_from(seg0, BASE["lr0"])

    # ---------------- assumptions table
    cutinfo = ", ".join(f"{int(p*100)}%={c:.1f}" for p, c in zip(CUT_PCT, cuts))
    pd.DataFrame([
        ["A1", "분석 대상", "test 분할 계약 전체(1년 정태 비교)", "-", "데이터", "모델 예측은 test만 사용. 동태(재계약·누적효과) 미반영"],
        ["A2", "현행 요율", "단일 요율 P0 = 포트폴리오 예상 손해액 ÷ 현행 손해율 가정 ÷ 노출", "-", "가정", "위험비례 요율을 가정하면 세그먼트 손해율이 구조적으로 같아지므로 단일 요율을 둠"],
        ["A3", "현행 손해율 가정 (LR0)", f"{BASE['lr0']:.0%}", "75%~90%", "임의 가정(예시)", "이 데이터에는 보험료가 없어 관측 불가. 문서의 모든 손해율은 가정 기반"],
        ["A4", "사업비율", f"보험료의 {BASE['expense']:.0%}", "15%~25%", "임의 가정(예시)", "사업비는 데이터에 없음. 보험료에 비례하는 변동비로만 가정(고정비 제외)"],
        ["A5", "가격 탄력성 ε", f"이탈 노출 비율 = min(1, ε × 인상률), ε = {BASE['eps']}", "0.5~2.0", "임의 가정(예시)", "인상률 10%이면 해당 세그먼트 노출 10% 이탈(ε=1). 실제 탄력성은 데이터로 알 수 없음"],
        ["A6", "이탈 계약의 상대 위험 θ", f"{BASE['theta']} (세그먼트 평균과 동일)", "0.8~1.0", "임의 가정(예시)", "θ<1이면 위험이 낮은 계약이 먼저 이탈하는 역선택(남은 손해액 비중 증가)"],
        ["A7", "손해액 수준 배수 m", f"{BASE['m']} (모델 예측 그대로)", "0.9~1.1", "데이터+가정", "test 실제/예측 손해액 비율은 약 0.91(부트스트랩 구간은 1을 포함). 예상 기준에만 적용"],
        ["A8", "인수 거절", "해당 세그먼트 노출 100% 제거, 대체 계약 없음", "-", "가정", "거절 계약의 보험료·손해액·사업비가 모두 사라짐"],
        ["A9", "고위험 세그먼트 기준", f"train 예측 순보험료율의 노출가중 분위수({cutinfo})", "-", "데이터(train)", "컷오프는 train에서만 산출해 test에 적용"],
        ["A10", "순보험료 모델", "XGBoost BonusMalus 단조 빈도 × XGBoost 심도(cap p99.5 + 꼬리 보정)", "-", "모델", "사고 = 지급 기록이 있는 사고 기준"],
        ["A11", "제외 항목", "재보험, 투자수익, 위험 마진, 고정 사업비, 담보 구분", "-", "데이터 한계", "손익은 단순화된 값이며 실제 손익이 아님"],
        ["A12", "실제 손해액 재검증", "test 실제 손해액(원본 금액)으로 같은 시나리오를 계산, 계약 단위 부트스트랩 B=1000(seed 42)", "-", "데이터", "예측 순위가 실제로도 고위험 구간을 가려내는지 확인. 보험료 P0는 모델 예상 기준으로 고정"],
        ["A13", "통화·단위", "금액 단위는 데이터 출처 문서 확인 필요", "-", "데이터 한계", "절대 금액은 '데이터 통화 단위'이며 손익은 기준 보험료 대비 %로도 표기"],
    ], columns=["id", "가정", "기본값", "민감도 범위", "근거", "비고"]).to_csv(T / "p5_assumptions.csv", index=False, encoding="utf-8")

    # ---------------- segments (test)
    rng = np.random.default_rng(config.SEED)
    n = len(te)
    seg_rows = []
    boot_seg = []
    boot_sc = {sid: [] for sid in SCENARIOS}
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        sb = band_sums(te, cnt)
        boot_seg.append(sb)
        res = run_all(sb, p0_base, BASE, "realized")
        for sid in SCENARIOS:
            boot_sc[sid].append((res[sid]["d_loss_ratio_pp"], res[sid]["d_profit_pct_of_base_premium"]))
    boot_seg = np.array(boot_seg)
    tot = seg0.sum(axis=0)
    for b in range(5):
        m = te["band"] == b
        share = boot_seg[:, b, 2] / boot_seg[:, :, 2].sum(axis=1)
        ae = boot_seg[:, b, 2] / boot_seg[:, b, 1]
        seg_rows.append({"band": b, "label": BAND_LABELS[b], "n_policies": int(m.sum()),
                         "exposure": seg0[b, 0], "exposure_share": seg0[b, 0] / tot[0],
                         "expected_loss_share": seg0[b, 1] / tot[1], "actual_loss_share": seg0[b, 2] / tot[2],
                         "actual_loss_share_ci_low": np.percentile(share, 2.5), "actual_loss_share_ci_high": np.percentile(share, 97.5),
                         "expected_loss_cost": seg0[b, 1] / seg0[b, 0], "actual_loss_cost": seg0[b, 2] / seg0[b, 0],
                         "actual_over_expected": seg0[b, 2] / seg0[b, 1],
                         "ae_ci_low": np.percentile(ae, 2.5), "ae_ci_high": np.percentile(ae, 97.5)})
    segdf = pd.DataFrame(seg_rows)
    segdf["train_cut_lower_bound"] = [np.nan] + list(cuts)
    # margin of each band under the single flat rate: net premium (after variable expense) - expected / actual loss cost
    segdf["flat_premium_rate"] = p0_base
    segdf["net_premium_rate"] = p0_base * (1 - BASE["expense"])
    segdf["expected_margin_rate"] = segdf["net_premium_rate"] - segdf["expected_loss_cost"]
    segdf["actual_margin_rate"] = segdf["net_premium_rate"] - segdf["actual_loss_cost"]
    segdf.to_csv(T / "p5_segments_test.csv", index=False)

    # ---------------- scenarios at base assumptions: expected vs realized
    exp_res = run_all(seg0, p0_base, BASE, "expected")
    real_res = run_all(seg0, p0_base, BASE, "realized")
    rows = []
    for sid in ["BASE"] + list(SCENARIOS):
        r = {"scenario": sid, "name": "현행(무조치)" if sid == "BASE" else SCENARIOS[sid][0]}
        for tag, res in (("exp", exp_res), ("real", real_res)):
            for k in ("retained_exposure_pct", "loss_ratio", "combined_ratio", "d_loss_ratio_pp", "d_profit_pct_of_base_premium", "d_profit", "profit"):
                r[f"{tag}_{k}"] = res[sid][k]
        if sid != "BASE":
            arr = np.array(boot_sc[sid])
            r["real_d_loss_ratio_pp_ci_low"], r["real_d_loss_ratio_pp_ci_high"] = np.percentile(arr[:, 0], [2.5, 97.5])
            r["real_d_profit_pct_ci_low"], r["real_d_profit_pct_ci_high"] = np.percentile(arr[:, 1], [2.5, 97.5])
        rows.append(r)
    sc = pd.DataFrame(rows)
    # pre-specified selection rule: retained exposure >= 90%, realized-basis 2.5th percentile of profit change > 0,
    # then the largest expected-basis profit change
    ok = (sc["exp_retained_exposure_pct"] >= 90) & (sc["real_d_profit_pct_ci_low"] > 0)
    sc["meets_selection_rule"] = ok & (sc["scenario"] != "BASE")
    best = sc[sc["meets_selection_rule"]].sort_values("exp_d_profit_pct_of_base_premium", ascending=False)
    sc["recommended"] = sc["scenario"] == (best.iloc[0]["scenario"] if len(best) else None)
    sc.to_csv(T / "p5_scenarios_base.csv", index=False)
    rec = best.iloc[0]["scenario"] if len(best) else None

    # ---------------- sensitivity (one at a time) for all scenarios
    srows = []
    for sid in SCENARIOS:
        for par, values in SENS.items():
            for v in values:
                prm = {**BASE, par: v}
                p0 = p0_from(seg0, prm["lr0"])
                for basis, res in (("expected", run_all(seg0, p0, prm, "expected")), ("realized", run_all(seg0, p0, prm, "realized"))):
                    srows.append({"scenario": sid, "parameter": par, "value": v, "basis": basis,
                                  "d_loss_ratio_pp": res[sid]["d_loss_ratio_pp"],
                                  "d_profit_pct_of_base_premium": res[sid]["d_profit_pct_of_base_premium"],
                                  "retained_exposure_pct": res[sid]["retained_exposure_pct"]})
    sens = pd.DataFrame(srows)
    sens.to_csv(T / "p5_sensitivity.csv", index=False)

    # ---------------- grid: top-10% rate increase x elasticity (expected basis) and breakeven elasticity
    grid_rows = []
    for r_inc in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        for eps in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            res = run_all(seg0, p0_base, {**BASE, "eps": eps}, "expected")
            s = simulate(seg0, {2: r_inc, 3: r_inc, 4: r_inc}, p0_base, expense=BASE["expense"], eps=eps, theta=BASE["theta"], m=BASE["m"], basis="expected")
            grid_rows.append({"rate_increase": r_inc, "eps": eps, "d_profit_pct_of_base_premium": 100 * (s["profit"] - res["BASE"]["profit"]) / res["BASE"]["premium"],
                              "d_loss_ratio_pp": 100 * (s["loss_ratio"] - res["BASE"]["loss_ratio"])})
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(T / "p5_grid_rate_elasticity.csv", index=False)

    # ---------------- who is affected (composition of the top-10% band) -- ties to the fairness check
    pol = features.load_policies()[["IDpol", "DrivAge", "Density", "Region"]]
    t2 = te.merge(pol, on="IDpol", how="left")
    t2["AgeGroup"] = pd.cut(t2["DrivAge"], [17, 25, 35, 50, 65, 200], labels=["18-25", "26-35", "36-50", "51-65", "66+"]).astype(str)
    t2["top10"] = t2["band"] >= 2
    comp = t2.groupby("AgeGroup").apply(lambda g: pd.Series({
        "exposure_share_portfolio": g["exposure_c"].sum() / t2["exposure_c"].sum(),
        "exposure_share_of_affected_top10": g.loc[g["top10"], "exposure_c"].sum() / t2.loc[t2["top10"], "exposure_c"].sum(),
        "share_of_group_exposure_in_top10": g.loc[g["top10"], "exposure_c"].sum() / g["exposure_c"].sum()}), include_groups=False).reset_index()
    comp.to_csv(T / "p5_affected_composition.csv", index=False)

    _fig_segments(segdf)
    _fig_scenarios(sc)
    _fig_grid(grid)
    if rec:
        _fig_tornado(sens, rec)
    print("cutoffs", dict(zip(CUT_PCT, np.round(cuts, 2))), "P0 (loss cost basis)", round(p0_base, 2))
    print(segdf[["label", "exposure_share", "expected_loss_share", "actual_loss_share", "actual_loss_share_ci_low", "actual_loss_share_ci_high", "actual_over_expected"]].round(3).to_string(index=False))
    cols = ["scenario", "exp_retained_exposure_pct", "exp_d_loss_ratio_pp", "exp_d_profit_pct_of_base_premium",
            "real_d_loss_ratio_pp", "real_d_profit_pct_of_base_premium", "real_d_profit_pct_ci_low", "real_d_profit_pct_ci_high", "meets_selection_rule"]
    print(sc[cols].round(2).to_string(index=False))
    print("recommended:", rec)
    print(segdf[["label", "expected_loss_cost", "net_premium_rate", "expected_margin_rate", "actual_margin_rate"]].round(1).to_string(index=False))
    print(comp.round(3).to_string(index=False))


def _fig_segments(d: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(d))
    w = 0.26
    ax.bar(x - w, d["exposure_share"] * 100, w, color=GRAY, label="노출 비중")
    ax.bar(x, d["expected_loss_share"] * 100, w, color=ORANGE, label="예상 손해액 비중 (모델)")
    a = d["actual_loss_share"] * 100
    ax.bar(x + w, a, w, color=BLUE, label="실제 손해액 비중 (95% 구간)")
    ax.errorbar(x + w, a, yerr=[a - d["actual_loss_share_ci_low"] * 100, d["actual_loss_share_ci_high"] * 100 - a], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(d["label"])
    ax.set_ylabel("전체 대비 비중 (%)")
    ax.set_xlabel("train 예측 순보험료율 분위수 구간 (test 계약에 적용)")
    ax.set_title("고위험 구간의 노출 비중 vs 손해액 비중 (test)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(F / "p5_segments.png", bbox_inches="tight")
    plt.close(fig)


def _fig_scenarios(sc: pd.DataFrame) -> None:
    d = sc[sc.scenario != "BASE"].copy().sort_values("exp_d_profit_pct_of_base_premium").reset_index(drop=True)
    y = np.arange(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (ek, rk, lo, hi, title, xl) in zip(axes, (
            ("exp_d_loss_ratio_pp", "real_d_loss_ratio_pp", "real_d_loss_ratio_pp_ci_low", "real_d_loss_ratio_pp_ci_high", "손해율 변화 (%p, 가정 기반)", "손해율 변화 (%p)"),
            ("exp_d_profit_pct_of_base_premium", "real_d_profit_pct_of_base_premium", "real_d_profit_pct_ci_low", "real_d_profit_pct_ci_high", "손익 변화 (기준 보험료 대비 %, 가정 기반)", "손익 변화 (% of 기준 보험료)"))):
        ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.plot(d[ek], y, "o", color=ORANGE, ms=6, mec="white", mew=0.6, label="모델 예상 손해액 기준")
        ax.errorbar(d[rk], y + 0.18, xerr=[d[rk] - d[lo], d[hi] - d[rk]], fmt="s", color=BLUE, ms=5, mec="white", mew=0.5,
                    elinewidth=1.0, capsize=0, label="실제 test 손해액 기준 (95% 구간)")
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r['name']}  (유지 노출 {r['exp_retained_exposure_pct']:.0f}%)" for _, r in d.iterrows()], fontsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("시나리오별 효과 (기본 가정: 현행 손해율 85%, 사업비율 20%, ε=1.0, θ=1.0)", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(F / "p5_scenarios.png", bbox_inches="tight")
    plt.close(fig)


def _fig_grid(g: pd.DataFrame) -> None:
    piv = g.pivot(index="rate_increase", columns="eps", values="d_profit_pct_of_base_premium").sort_index(ascending=False)
    vmax = piv.values.max()
    if piv.values.min() < 0:  # polarity matters when losses appear: diverging with a neutral midpoint
        cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#f1f2f4", BLUE])
        norm = TwoSlopeNorm(0, piv.values.min(), vmax)
    else:  # all gains: one hue, light to dark
        cmap = LinearSegmentedColormap.from_list("seq", ["#eef2f8", BLUE])
        norm = plt.Normalize(0, vmax)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    im = ax.imshow(piv.values, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([f"+{int(r*100)}%" for r in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                    color="white" if piv.values[i, j] > 0.6 * vmax else INK)
    ax.grid(False)
    ax.set_xlabel("가격 탄력성 ε")
    ax.set_ylabel("상위 10% 요율 인상률")
    ax.set_title("상위 10% 요율 인상: 손익 변화 (기준 보험료 대비 %, 가정 기반)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(F / "p5_grid.png", bbox_inches="tight")
    plt.close(fig)


def _fig_tornado(sens: pd.DataFrame, sid: str) -> None:
    d = sens[(sens.scenario == sid) & (sens.basis == "expected")]
    base = d[(d.parameter == "eps") & (d.value == BASE["eps"])]["d_profit_pct_of_base_premium"].iloc[0]
    rows = []
    for par in SENS:
        v = d[d.parameter == par]["d_profit_pct_of_base_premium"]
        rows.append((SENS_LABEL[par], v.min(), v.max()))
    rows.sort(key=lambda r: r[2] - r[1])
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    for i, (lab, lo, hi) in enumerate(rows):
        ax.barh(i, hi - lo, left=lo, color=ORANGE, height=0.5)
        ax.annotate(f"{lo:+.2f}", (lo, i), xytext=(-4, 0), textcoords="offset points", ha="right", va="center", fontsize=8, color=INK)
        ax.annotate(f"{hi:+.2f}", (hi, i), xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=8, color=INK)
    ax.axvline(base, color=INK, lw=1.0)
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlabel("손익 변화 (기준 보험료 대비 %, 가정 기반) — 검은 선은 기본 가정")
    ax.set_title(f"민감도(토네이도): {SCENARIOS[sid][0]}")
    ax.grid(axis="y", visible=False)
    lo_all = min(r[1] for r in rows)
    hi_all = max(r[2] for r in rows)
    ax.set_xlim(min(lo_all, 0) - 0.35 * (hi_all - lo_all), hi_all + 0.35 * (hi_all - lo_all))
    fig.tight_layout()
    fig.savefig(F / "p5_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
