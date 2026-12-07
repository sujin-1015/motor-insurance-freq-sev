"""Phase 4, step 5: fairness / group-bias check by age and region groups (TEST split).

    python -m src.fairness

For each group: actual vs predicted loss (A/E with bootstrap 95% CI), relative loss cost vs the portfolio, rate gap vs a
reference group, and the share of the group's exposure that falls into the top predicted-risk decile.
This is a statistical check, not a legal assessment. Sex is not in the data, so it cannot be checked.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, features, metrics
from src.eda_plots import BLUE, GRAY, INK, MUTED
from src.premium import PREMIUM_PATH

ORANGE = "#d9822b"
T, F = config.TABLES_DIR, config.FIGURES_DIR
B = 1000
AGE_EDGES, AGE_LABELS = [17, 25, 35, 50, 65, 200], ["18-25", "26-35", "36-50", "51-65", "66+"]
DENS_EDGES, DENS_LABELS = [0, 40, 400, 4000, 10**6], ["<=40", "41-400", "401-4000", ">4000"]


def build_frame() -> pd.DataFrame:
    prem = pd.read_parquet(PREMIUM_PATH)
    pol = features.load_policies()[["IDpol", "DrivAge", "Density", "Region"]]
    df = prem[prem["split"] == "test"].merge(pol, on="IDpol", how="left").reset_index(drop=True)
    df["AgeGroup"] = pd.cut(df["DrivAge"], AGE_EDGES, labels=AGE_LABELS).astype(str)
    df["DensityBand"] = pd.cut(df["Density"], DENS_EDGES, labels=DENS_LABELS).astype(str)
    rate = df["pp_xgb"] / df["exposure_c"]
    df["top_decile"] = metrics.equal_exposure_bins(df["exposure_c"].to_numpy(), rate.to_numpy(), 10) == 9
    return df


def main() -> None:
    df = build_frame()
    n = len(df)
    rng = np.random.default_rng(config.SEED)
    e, y = df["exposure_c"].to_numpy(), df["loss_raw"].to_numpy()
    pred = {"xgb": df["pp_xgb"].to_numpy(), "glm": df["pp_glm"].to_numpy()}
    tot_ae = {k: y.sum() / v.sum() for k, v in pred.items()}
    pf_cost = y.sum() / e.sum()
    rows = []
    for var in ("AgeGroup", "DensityBand", "Region"):
        levels = sorted(df[var].unique(), key=(lambda s: DENS_LABELS.index(s)) if var == "DensityBand"
                        else (lambda s: AGE_LABELS.index(s)) if var == "AgeGroup" else str)
        codes = df[var].map({lv: i for i, lv in enumerate(levels)}).to_numpy()
        k = len(levels)
        # bootstrap: policy resampling, group A/E for both pipelines
        boot = {p: np.zeros((B, k)) for p in pred}
        for b in range(B):
            cnt = np.bincount(rng.integers(0, n, n), minlength=n)
            ya = np.bincount(codes, weights=cnt * y, minlength=k)
            for p, v in pred.items():
                boot[p][b] = ya / np.bincount(codes, weights=cnt * v, minlength=k)
        ref = max(levels, key=lambda lv: e[codes == levels.index(lv)].sum())
        ref_i = levels.index(ref)
        g = df.groupby(var)
        for i, lv in enumerate(levels):
            m = codes == i
            r = {"variable": var, "group": lv, "n_policies": int(m.sum()), "exposure": float(e[m].sum()),
                 "actual_claims": float(df.loc[m, "claim_count_c"].sum()),
                 "actual_loss_cost": float(y[m].sum() / e[m].sum()),
                 "relative_actual_loss_cost": float(y[m].sum() / e[m].sum() / pf_cost),
                 "top_decile_exposure_share": float(e[m & df["top_decile"].to_numpy()].sum() / e[m].sum())}
            for p, v in pred.items():
                r[f"pred_loss_cost_{p}"] = float(v[m].sum() / e[m].sum())
                r[f"relative_pred_loss_cost_{p}"] = float(v[m].sum() / e[m].sum() / (v.sum() / e.sum()))
                r[f"ae_loss_{p}"] = float(y[m].sum() / v[m].sum())
                r[f"ae_loss_{p}_ci_low"], r[f"ae_loss_{p}_ci_high"] = np.percentile(boot[p][:, i], [2.5, 97.5])
                r[f"ae_loss_{p}_vs_portfolio"] = r[f"ae_loss_{p}"] / tot_ae[p]
            r["reference_group"] = ref
            mr = codes == ref_i
            r["rate_gap_pred_xgb_vs_ref"] = float(pred["xgb"][m].sum() / e[m].sum() / (pred["xgb"][mr].sum() / e[mr].sum()))
            r["rate_gap_actual_vs_ref"] = float(y[m].sum() / e[m].sum() / (y[mr].sum() / e[mr].sum()))
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(T / "fairness_groups_test.csv", index=False)
    _fig(out, tot_ae)
    _notes(out, tot_ae)
    show = out[out.variable == "AgeGroup"][["group", "n_policies", "relative_actual_loss_cost", "relative_pred_loss_cost_xgb",
                                           "ae_loss_xgb", "ae_loss_xgb_ci_low", "ae_loss_xgb_ci_high", "top_decile_exposure_share"]]
    print("portfolio A/E", {k: round(v, 3) for k, v in tot_ae.items()})
    print(show.round(3).to_string(index=False))
    reg = out[out.variable == "Region"]
    print("regions with xgb A/E CI excluding portfolio level:",
          int(((reg.ae_loss_xgb_ci_low > tot_ae["xgb"]) | (reg.ae_loss_xgb_ci_high < tot_ae["xgb"])).sum()), "of", len(reg))


def _fig(out: pd.DataFrame, tot_ae: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    # (a) age A/E
    for ax, var, title in ((axes[0, 0], "AgeGroup", "연령 그룹별 실제/예측 손해액 (A/E)"),
                           (axes[0, 1], "DensityBand", "인구밀도 구간별 실제/예측 손해액 (A/E)")):
        d = out[out.variable == var]
        x = np.arange(len(d))
        ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        for off, p, color, name in ((-0.12, "glm", BLUE, "GLM × GLM"), (0.12, "xgb", ORANGE, "XGBoost × XGBoost")):
            ae = d[f"ae_loss_{p}"].to_numpy()
            ax.errorbar(x + off, ae, yerr=[ae - d[f"ae_loss_{p}_ci_low"], d[f"ae_loss_{p}_ci_high"] - ae], fmt="o", color=color,
                        ms=5, mec="white", mew=0.6, elinewidth=1.0, capsize=0, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(d["group"])
        ax.set_title(title)
        ax.set_ylabel("실제 ÷ 예측 (95% 부트스트랩 구간)")
        ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 0]
    d = out[out.variable == "AgeGroup"]
    x = np.arange(len(d))
    ax.bar(x - 0.18, d["relative_actual_loss_cost"], 0.36, color=GRAY, label="실제")
    ax.bar(x + 0.18, d["relative_pred_loss_cost_xgb"], 0.36, color=ORANGE, label="예측 (XGBoost)")
    ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_xticks(x)
    ax.set_xticklabels(d["group"])
    ax.set_title("연령 그룹별 손해액 지수 (전체 평균 = 1)")
    ax.set_ylabel("노출당 손해액 ÷ 전체 평균")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", visible=False)
    ax = axes[1, 1]
    d = out[out.variable == "Region"].sort_values("ae_loss_xgb").reset_index(drop=True)
    y = np.arange(len(d))
    ax.axvline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ae = d["ae_loss_xgb"].to_numpy()
    ax.errorbar(ae, y, xerr=[ae - d["ae_loss_xgb_ci_low"], d["ae_loss_xgb_ci_high"] - ae], fmt="o", color=ORANGE, ms=4,
                mec="white", mew=0.5, elinewidth=0.9, capsize=0)
    ax.set_yticks(y)
    ax.set_yticklabels(d["group"], fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4])
    ax.set_xticklabels(["0.5", "1", "2", "4"])
    ax.set_title("지역(Region)별 실제/예측 손해액 (XGBoost, 로그축)")
    ax.set_xlabel("실제 ÷ 예측")
    fig.suptitle(f"그룹별 예측 편향 점검 (test) — 전체 A/E: GLM {tot_ae['glm']:.2f}, XGBoost {tot_ae['xgb']:.2f}",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(F / "fairness_age_region.png", bbox_inches="tight")
    plt.close(fig)


def _notes(out: pd.DataFrame, tot_ae: dict) -> None:
    age = out[out.variable == "AgeGroup"].set_index("group")
    dens = out[out.variable == "DensityBand"].set_index("group")
    reg = out[out.variable == "Region"]
    below = int((reg.ae_loss_xgb_ci_high < tot_ae["xgb"]).sum())
    above = int((reg.ae_loss_xgb_ci_low > tot_ae["xgb"]).sum())
    lines = [
        "# 공정성 점검 메모 (Phase 4, test 분할)",
        "",
        "> 이 문서는 `python -m src.fairness`로 `reports/tables/fairness_groups_test.csv`에서 생성됩니다. 통계적 점검이며 법률 검토가 아닙니다.",
        "> 데이터는 프랑스 자동차 배상책임 보험 공개 데이터입니다. 성별 컬럼이 없어 성별 공정성은 점검할 수 없습니다.",
        "",
        "## 점검 방법",
        "- 그룹(연령, 인구밀도 구간, 지역)별로 실제 손해액 ÷ 예측 손해액(A/E)을 계산하고, 계약 단위 부트스트랩(B=1000, seed 42)으로 95% 구간을 냅니다.",
        f"- 전체 A/E는 GLM {tot_ae['glm']:.3f}, XGBoost {tot_ae['xgb']:.3f}입니다(test 손해액이 예측보다 낮음). 그룹 비교는 이 전체 수준을 기준으로 봐야 합니다.",
        "- 요율 격차는 기준 그룹(노출이 가장 큰 그룹) 대비 노출당 예측 손해액의 비율입니다.",
        "",
        "## 연령 그룹 결과",
        "",
        "| 그룹 | 계약 수 | 실제 지수 | 예측 지수 (XGBoost) | A/E (XGBoost) | 95% 구간 | 최상위 위험 10분위 노출 비중 |",
        "|---|---|---|---|---|---|---|",
    ]
    for g, r in age.iterrows():
        lines.append(f"| {g} | {int(r.n_policies):,} | {r.relative_actual_loss_cost:.2f} | {r.relative_pred_loss_cost_xgb:.2f} | "
                     f"{r.ae_loss_xgb:.2f} | {r.ae_loss_xgb_ci_low:.2f}~{r.ae_loss_xgb_ci_high:.2f} | {r.top_decile_exposure_share*100:.1f}% |")
    lines += [
        "",
        "## 인구밀도 구간 결과",
        "",
        "| 구간 | 계약 수 | 실제 지수 | 예측 지수 (XGBoost) | A/E (XGBoost) | 95% 구간 |",
        "|---|---|---|---|---|---|",
    ]
    for g, r in dens.iterrows():
        lines.append(f"| {g} | {int(r.n_policies):,} | {r.relative_actual_loss_cost:.2f} | {r.relative_pred_loss_cost_xgb:.2f} | "
                     f"{r.ae_loss_xgb:.2f} | {r.ae_loss_xgb_ci_low:.2f}~{r.ae_loss_xgb_ci_high:.2f} |")
    lines += [
        "",
        f"## 지역(Region) 결과\n- {len(reg)}개 지역 중 XGBoost A/E의 95% 구간이 전체 A/E보다 전부 낮은 지역 {below}개, 전부 높은 지역 {above}개입니다. 표본이 작은 지역은 구간이 넓어 해석에 주의가 필요합니다(`fairness_groups_test.csv`).",
        "",
        "## 사용이 논란될 수 있는 변수",
        "| 변수 | 논란 가능성 | 비고 |",
        "|---|---|---|",
        "| DrivAge | 연령에 따른 요율 차이가 큼. 연령 차별 논란 가능 | 통계적 근거는 있으나 그룹 간 요율 격차(위 표)를 설명할 수 있어야 함 |",
        "| Region, Density, Area | 거주 지역은 소득·인종 등 사회경제적 특성의 대리변수가 될 수 있음 | 지역 간 격차와 표본 크기를 함께 보고해야 함 |",
        "| VehBrand | 소득·연령 등 개인 특성의 대리변수가 될 수 있음 | 이 데이터로는 원인을 알 수 없음 |",
        "| BonusMalus | 과거 사고 이력이 반영된 값이라 업무적 정당성은 높으나, 신계약 시점 사용 가능 여부와 제도 의존성이 있음 | 모노토닉 제약 적용 대상 |",
        "| VehPower, VehAge, VehGas | 비교적 위험과 직접 연관된 차량 특성 | 상대적으로 논란이 적음 |",
        "",
        "한국 계약에 적용하려면 한국의 요율 산정 관련 규정과 사용 가능한 변수 제한을 별도로 확인해야 합니다. 이 문서는 그 검토를 대신하지 않습니다.",
    ]
    (T / "fairness_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
