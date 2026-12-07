"""Generate reports/proposal.md (1-page proposal) from reports/tables/*.csv. No number is typed by hand.

    python -m src.proposal        # run after: python -m src.simulate
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.scenario import BASE, SCENARIOS

T = config.TABLES_DIR
OUT = config.ROOT / "reports" / "proposal.md"
PLACEHOLDER = "[직접 입력: 수치, 출처 링크]"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def sgn(x: float, d: int = 1) -> str:
    return f"{x:+.{d}f}"


def main() -> None:
    sc = pd.read_csv(T / "p5_scenarios_base.csv").set_index("scenario")
    seg = pd.read_csv(T / "p5_segments_test.csv")
    sens = pd.read_csv(T / "p5_sensitivity.csv")
    comp = pd.read_csv(T / "p5_affected_composition.csv").set_index("AgeGroup")
    ci = pd.read_csv(T / "bootstrap_ci.csv")

    def metric(name: str, model: str) -> pd.Series:
        return ci[(ci.kind == "metric") & (ci.metric == name) & (ci.model_or_comparison == model)].iloc[0]

    rec = sc.index[sc["recommended"]][0]
    r = sc.loc[rec]
    alt_rate, alt_dec = "R10_20", "U5"
    ae = metric("pp_ae", "xgb_mono_bm")
    fg = metric("freq_gini", "xgb_mono_bm")
    fg0 = metric("freq_gini", "glm")
    sd_c = metric("sev_dev_cap", "xgb")["estimate"] / metric("sev_dev_cap", "constant")["estimate"]
    sd_r = metric("sev_dev_raw_scaled", "xgb")["estimate"] / metric("sev_dev_raw_scaled", "constant")["estimate"]
    s_rec = sens[sens.scenario == rec]
    rng = {b: (s_rec[s_rec.basis == b]["d_profit_pct_of_base_premium"].min(), s_rec[s_rec.basis == b]["d_profit_pct_of_base_premium"].max()) for b in ("expected", "realized")}
    eps_rng = s_rec[(s_rec.parameter == "eps") & (s_rec.basis == "expected")]["d_profit_pct_of_base_premium"]
    theta_rng = s_rec[(s_rec.parameter == "theta") & (s_rec.basis == "expected")]["d_profit_pct_of_base_premium"]
    base_row = sc.loc["BASE"]
    grid_max = pd.read_csv(T / "p5_grid_rate_elasticity.csv")["d_profit_pct_of_base_premium"].max()
    sign_note = "이 범위에서 부호는 뒤집히지 않는다." if min(rng["expected"][0], rng["realized"][0]) > 0 else "이 범위에서 부호가 뒤집히는 경우가 있다."
    top10 = seg[seg.band >= 2]
    top10_exp = top10["exposure_share"].sum()
    top10_exp_loss = top10["expected_loss_share"].sum()
    top10_act_loss = top10["actual_loss_share"].sum()
    y = comp.loc["18-25"]
    failed = sc[(sc.index != "BASE") & (~sc["meets_selection_rule"].astype(bool))]
    ref_str = ", ".join(f"{SCENARIOS[i][0]}(유지 노출 {sc.loc[i, 'exp_retained_exposure_pct']:.1f}%)" for i in failed.index)

    def scen_row(i: str, label: str) -> str:
        s = sc.loc[i]
        return (f"| {label} | {SCENARIOS[i][0]} | {s.exp_retained_exposure_pct:.1f}% | {sgn(s.exp_d_loss_ratio_pp)}%p | {sgn(s.exp_d_profit_pct_of_base_premium)}% "
                f"| {sgn(s.real_d_loss_ratio_pp)}%p | {sgn(s.real_d_profit_pct_of_base_premium)}% [{s.real_d_profit_pct_ci_low:.1f}, {s.real_d_profit_pct_ci_high:.1f}] |")

    seg_lines = "\n".join(
        f"| {s.label} | {pct(s.exposure_share)} | {pct(s.expected_loss_share)} | {pct(s.actual_loss_share)} | {s.actual_over_expected:.2f} | {s.expected_loss_cost:.0f} | {s.net_premium_rate:.0f} |"
        for s in seg.itertuples())

    md = f"""# 개선 제안서: 예상 손해액 기반 인수·요율 조정 (1쪽)

> **읽기 전 주의**: 이 문서의 손해율·손익 수치는 모두 **가정 기반 시뮬레이션 값**이며 예측이 아니다. 데이터(프랑스 자동차 배상책임 보험 공개 데이터 freMTPL2)에는 보험료가 없어 손해율을 관측할 수 없다. 기본 가정은 현행 단일 요율 · 현행 손해율 {pct(BASE['lr0'], 0)} · 사업비율 {pct(BASE['expense'], 0)} · 가격 탄력성 ε={BASE['eps']} · 이탈 계약 위험 θ={BASE['theta']}이며 전체 가정은 `reports/tables/p5_assumptions.csv`에 있다. 이 문서의 모든 수치는 `python -m src.proposal`이 `reports/tables/`의 CSV에서 생성한다.

## 1. 문제
- 위험이 다른 계약이 같은 요율을 내면 위험이 낮은 계약이 높은 계약의 손해를 메운다(교차보조). 단일 요율을 가정하면 예상 손해액이 높은 구간은 구조적으로 적자 구간이 된다.
- 배경: 국내 자동차보험 손해율·합산비율·건당 보험금 등 {PLACEHOLDER}
- 질문: 사고 빈도와 심도를 분리해 구한 예상 손해액으로 고위험 구간을 찾고, 어떤 인수·요율 조치가 (가정하에) 손익을 얼마나 개선하는가?

## 2. 근거 (test 분할 {int(seg.n_policies.sum()):,}건, 모델은 train에서만 학습)
- 순보험료 = 빈도(XGBoost, BonusMalus 단조) × 심도(XGBoost, 상위 0.5% 절단 + 꼬리 보정). 빈도 순위 능력(Gini)은 기준 GLM {fg0['estimate']:.3f}, 채택 모델 {fg['estimate']:.3f}. 심도는 신호가 약하다: 상수 예측 대비 test deviance 감소는 원본 금액 기준 {pct(1 - sd_r)}, 절단 금액 기준 {pct(1 - sd_c)}.
- 구간은 train 예측 순보험료율의 노출가중 분위수(80/90/95/97%)로 나누고 test에 적용했다. 상위 10%(노출 {pct(top10_exp)})가 예상 손해액의 {pct(top10_exp_loss)}, **실제** test 손해액의 {pct(top10_act_loss)}를 차지한다.

| 구간 | 노출 비중 | 예상 손해액 비중 | 실제 손해액 비중 | 실제/예상 | 예상 손해액(노출당) | 보험료−사업비(노출당, 가정) |
|---|---|---|---|---|---|---|
{seg_lines}

- 단일 요율 가정에서는 80% 이상 구간의 노출당 예상 손해액이 사업비를 뺀 보험료보다 크다. 이 구간에서는 이탈이 생길수록 손익이 개선되므로 아래 효과는 이 가정에 크게 의존한다(5절).

## 3. 제안
1. **상위 5% 인수 거절**, 90~95% 구간 요율 +20%, 80~90% 구간 요율 +10% (`{rec}`).
2. 선정 규칙(결과를 보기 전에 정함): 유지 노출 ≥ 90% **그리고** 실제 test 손해액 기준 부트스트랩 하위 2.5% 값의 손익 변화 > 0인 시나리오 중 모델 예상 기준 손익 개선이 가장 큰 것. 탈락: {ref_str}.
3. 거절이 어려우면 요율만 올리는 `{alt_rate}`(상위 10% +20%)를 차선으로 둔다. 효과는 작지만 유지 노출이 {sc.loc[alt_rate, 'exp_retained_exposure_pct']:.1f}%다.

## 4. 기대효과 (가정 기반, 손익은 현행 보험료 대비 %)
| | 시나리오 | 유지 노출 | 손해율 변화(예상 기준) | 손익 변화(예상 기준) | 손해율 변화(실제 손해액 기준) | 손익 변화(실제 손해액 기준, 95% 구간) |
|---|---|---|---|---|---|---|
{scen_row(rec, '**제안**')}
{scen_row(alt_rate, '차선(요율만)')}
{scen_row(alt_dec, '거절만')}

- 현행 기준선: 예상 기준 손해율 {pct(base_row.exp_loss_ratio)}, 합산비율 {pct(base_row.exp_combined_ratio)}(가정). 실제 test 손해액 기준 현행 손해율은 {pct(base_row.real_loss_ratio)}로 낮다(실제 손해액이 모델 예상보다 작기 때문, 5절). 변화량은 두 기준 모두 같은 보험료를 쓴 차이다.
- 민감도(한 번에 한 가정만 변경: 현행 손해율 75~90%, 사업비 15~25%, ε 0.5~2, θ 0.8~1, 손해액 배수 0.9~1.1): 제안의 손익 변화는 예상 기준 {sgn(rng['expected'][0])}~{sgn(rng['expected'][1])}%, 실제 손해액 기준 {sgn(rng['realized'][0])}~{sgn(rng['realized'][1])}%. {sign_note} ε만 바꾸면 {sgn(eps_rng.min())}~{sgn(eps_rng.max())}%, θ만 바꾸면 {sgn(theta_rng.min())}~{sgn(theta_rng.max())}%.

## 5. 리스크와 한계
- **단일 요율 가정 의존**: 현행 요율이 이미 위험을 일부 반영한다면 실제 개선폭은 위 값보다 작다. 이 분석은 그 정도를 알 수 없다. 이탈이 늘수록 손익이 좋아지는 것도 적자 구간을 가정했기 때문이다. 격자(`p5_grid.png`)에서 요율 인상 효과가 상위 10% 전체가 이탈한 값({grid_max:+.1f}%)에서 더 커지지 않는 것이 이를 보여준다.
- **모델 위험**: test 전체 실제/예상 손해액 비율은 {ae['estimate']:.2f}(95% 구간 {ae['ci_low']:.2f}~{ae['ci_high']:.2f}). 구간별로는 {seg.actual_over_expected.min():.2f}~{seg.actual_over_expected.max():.2f}로, {'모든 구간에서 모델이 손해액을 다소 크게 본다' if seg.actual_over_expected.max() < 1 else '일부 구간은 모델이 손해액을 작게 본다'}. 효과는 모델 예상 기준이 실제 기준보다 {sc.loc[rec, 'exp_d_profit_pct_of_base_premium'] - sc.loc[rec, 'real_d_profit_pct_of_base_premium']:.1f}%p 크다.
- **심도·꼬리**: 심도 신호가 약하고 고액 사고가 손해액을 좌우한다. 구간별 실제 손해액 비중의 95% 신뢰구간이 넓다(`p5_segments.png`).
- **가격 탄력성·역선택**: 데이터로 추정할 수 없다. 임의 가정이며 실제 이탈 행동, 경쟁사 반응, 재계약 효과는 반영하지 않았다.
- **공정성·규제**: 상위 10% 구간에 18~25세가 포함된 비중이 높다. 이 연령대는 포트폴리오 노출의 {pct(y.exposure_share_portfolio)}지만 조치 대상 노출의 {pct(y.exposure_share_of_affected_top10)}이고, 연령대 노출의 {pct(y.share_of_group_exposure_in_top10)}가 상위 10%에 속한다. 연령이 직접 요율·인수 기준이 되는 것은 규제와 공정성 검토가 필요하다. 한국 규제는 이 분석으로 확인하지 않았다.
- **BonusMalus**: 과거 사고 이력이 반영된 값이다. 신계약 시점에 같은 방식으로 쓸 수 있는지 확인이 필요하다.
- **데이터**: 프랑스 자료이며 한국 계약·제도와 직접 비교할 수 없다. 날짜가 없어 시계열 검증을 못 했고 무작위 분할 성능이 미래 성능을 보장하지 않는다. 사업비 고정비, 재보험, 투자수익, 위험 마진, 담보 구분은 제외했고, 사고는 "지급 기록이 있는 사고"로 정의했다. 빈도·심도 독립은 가정이다.
"""
    OUT.write_text(md, encoding="utf-8", newline="\n")
    print("wrote", OUT, len(md.splitlines()), "lines")


if __name__ == "__main__":
    main()
