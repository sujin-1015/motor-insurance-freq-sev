"""Generate reports/proposal.md (1-page proposal) from reports/tables/*.csv. No number is typed by hand.

    python -m src.proposal        # run after: python -m src.simulate
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.scenario import BASE, SCENARIOS

T = config.TABLES_DIR
OUT = config.ROOT / "reports" / "proposal.md"

# Korean market background: external published figures, not results of this project (checked 2026-12-08).
SRC_FSS_2025 = "https://eiec.kdi.re.kr/policy/materialView.do?num=278412"
SRC_FSS_2026H1 = "https://www.fss.or.kr/fss/bbs/B0000188/view.do?nttId=228597&menuNo=200218"  # incl. attached PDF


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def sgn(x: float, d: int = 1) -> str:
    return f"{x:+.{d}f}"


def background(polite: bool) -> str:
    """Background bullet shared by the proposal (plain style) and the README (polite style)."""
    assumed = f"손해율 {pct(BASE['lr0'], 0)}, 사업비율 {pct(BASE['expense'], 0)}"
    motive = "건수와 손해액이 반대로 움직였다는 점은 빈도와 심도를 나눠 볼 이유가 " + ("됩니다." if polite else "된다.")
    note = f"시뮬레이션의 가정({assumed})은 이 통계에서 산출한 값이 " + ("아닙니다." if polite else "아니다.")
    return f"""- 배경: 국내 자동차보험 시장 통계(잠정치)이며 이 분석의 데이터와는 별개{"입니다" if polite else "다"}. {note}
  - 2025년: 손해율 87.5%, 사업비율 16.2%, 합산비율 103.7%, 보험손익 −7,080억원 ([금융감독원 발표, KDI 게재]({SRC_FSS_2025}))
  - 2026년 상반기: 손해율 84.9%, 사업비율 17.0%, 합산비율 101.9%, 보험손익 −1,848억원 ([금융감독원 보도자료]({SRC_FSS_2026H1}))
  - 2026년 상반기 사고 건수는 전년 동기보다 4.5% 줄었고 발생손해액은 2.8% 늘었{"습니다" if polite else "다"}. 금융감독원은 치료비 등 인적 보상과 정비공임 등 물적 보상이 모두 늘었다고 설명{"합니다" if polite else "한다"} ([같은 보도자료의 첨부 PDF]({SRC_FSS_2026H1})). {motive}"""


def cap_check(polite: bool) -> str:
    """Sentence on p5_cap_sensitivity.csv (severity cap changed after the fact); shared with src/docs.py."""
    c = pd.read_csv(T / "p5_cap_sensitivity.csv")
    x = c[c.model == "xgboost_gamma"]

    def span(col: str) -> str:
        return f"{sgn(x[col].min())}~{sgn(x[col].max())}%"

    names = {"gamma_glm": "Gamma GLM", "xgboost_gamma": "XGBoost"}
    caps = {"none": "절단 없음", "cap_p99": "상위 1% 절단", "cap_p995": "상위 0.5% 절단",
            "cap_p999": "상위 0.1% 절단", "excl_p999": "상위 0.1% 제외"}
    k = c[c.model == "constant"].iloc[0]
    neg = c[c.R10_20_worst_profit_pct < 0]
    require(x.R10_20_worst_profit_pct.min() > 0 and k.R10_20_worst_profit_pct > 0, "R10_20 no longer positive")
    end = (lambda p, f: p if polite else f)
    text = (f"심도 처리를 바꿔도 제안이 유지되는지 사후에 확인했{end('습니다', '다')}(손익은 가정 기반). XGBoost 심도의 절단 방식 5가지 모두에서 `R10_20`의 손익 변화는 "
            f"예상 기준(k=0) {span('R10_20_exp_profit_pct')}, 가정을 바꾼 최악값 {span('R10_20_worst_profit_pct')}였고, "
            f"`C2`의 최악값은 {span('C2_worst_profit_pct')}였{end('습니다', '다')}. 심도 모델 없이 상수 심도를 써도 `R10_20`은 "
            f"{sgn(k.R10_20_exp_profit_pct)}%(최악값 {sgn(k.R10_20_worst_profit_pct)}%)였고, 시나리오 선정 규칙이 고르는 안은 "
            f"{SCENARIOS[k.rule_selected][0]}(`{k.rule_selected}`)로 달라졌{end('습니다', '다')}(`p5_cap_sensitivity.csv`).")
    if len(neg):
        exc = ", ".join(f"{names[r.model]} 심도 + {caps[r.variant]}({sgn(r.R10_20_worst_profit_pct)}%)" for r in neg.itertuples())
        text += f" `R10_20`의 최악값이 음수인 경우는 {exc}{end('입니다', '이다')}."
    return text


def require(condition: bool, message: str) -> None:
    """The generated sentences state directions; stop instead of printing a sentence the numbers no longer support."""
    if not condition:
        raise ValueError(f"document wording is out of date: {message}")


def pipeline_stats() -> dict:
    """pipeline_selection.csv (train CV and test) plus the test bootstrap; shared with src/docs.py."""
    t = pd.read_csv(T / "pipeline_selection.csv").set_index(["dataset", "pipeline"])
    ci = pd.read_csv(T / "bootstrap_ci.csv")
    d = ci[(ci.kind == "difference") & (ci.model_or_comparison == "xgb_mono_bm - glm")].set_index("metric")
    return {"cv": t.loc["train_cv_oof"], "test": t.loc["test"], "boot": d,
            "sev_vs_const": ci[(ci.kind == "difference") & (ci.metric == "sev_dev_cap")
                               & (ci.model_or_comparison == "xgb - constant")].iloc[0]}


def interval(row: pd.Series, col: str, d: int = 3) -> str:
    return f"{row[col]:+.{d}f} [{row[col + '_lo']:+.{d}f}, {row[col + '_hi']:+.{d}f}]"


def ranking_note(polite: bool) -> str:
    """The adopted pipeline ranks test raw loss below GLM x GLM; say so, and say where the sign flips."""
    s = pipeline_stats()
    cv, te, b = s["cv"], s["test"], s["boot"].loc["pp_gini"]
    a_cv, a_te = cv.loc["mono_x_xgb"], te.loc["mono_x_xgb"]
    require(a_te.gini < te.loc["glm_x_glm"].gini and b.ci_low < 0 < b.ci_high, "test raw-loss ranking vs GLM")
    require(a_te.diff_gini_capped_vs_glm > 0 and a_cv.diff_gini_capped_vs_glm_lo > 0 and a_cv.diff_gini_vs_glm > 0,
            "capped-loss / CV ranking vs GLM")
    end = (lambda p, f: p if polite else f)
    return (f"순보험료 순위 능력(Gini)은 test 원본 손해액 기준으로 채택 모델 {a_te.gini:.3f}, 기준 GLM×GLM {te.loc['glm_x_glm'].gini:.3f}로 **채택 모델이 낮{end('습니다', '다')}** "
            f"(차이 {b.estimate:+.3f} [{b.ci_low:+.3f}, {b.ci_high:+.3f}], 구분되지 않음). 상위 0.5%에서 절단한 손해액으로는 채택 모델이 앞서고"
            f"(test {interval(a_te, 'diff_gini_capped_vs_glm')}, train CV {interval(a_cv, 'diff_gini_capped_vs_glm')}), "
            f"train CV 원본 손해액으로도 {interval(a_cv, 'diff_gini_vs_glm')}{end('입니다', '이다')}. 원본 손해액 Gini는 고액 사고에 민감{end('합니다', '하다')}"
            f"(채택 모델 train CV {a_cv.gini:.3f}, test {a_te.gini:.3f}; 절단 손해액으로는 {a_cv.gini_capped_loss:.3f}, {a_te.gini_capped_loss:.3f}).")


def selection_note(polite: bool) -> str:
    """What the written train-CV rule picks, and how that differs from the adopted pipeline."""
    s = pipeline_stats()
    cv = s["cv"]
    k, g = cv.loc["mono_x_const"], cv.loc["mono_x_glm"]
    selected = cv.index[cv.rule_selected][0]
    require(selected == "mono_x_const" and bool(g.not_distinguishable_from_best) and bool(cv.loc["mono_x_xgb"].is_best_gini),
            "rule result changed")
    end = (lambda p, f: p if polite else f)
    return (f"train 5-fold CV만으로 순보험료 조합을 고르는 규칙(`src/pipeline_selection.py`, test 결과를 안 뒤이지만 CV 순보험료 수치를 계산하기 전에 작성)은 "
            f"**단조 빈도 × 상수 심도**를 고{end('릅니다', '른다')}. 채택 모델과 구분되지 않기 때문{end('입니다', '이다')}"
            f"(상수−채택: Gini {interval(k, 'diff_gini')}, Tweedie deviance {interval(k, 'diff_dev', 2)}). "
            f"즉 순위는 빈도 모델에서 나오고, 심도 모델이 순위를 높였다는 근거는 없{end('습니다', '다')}. XGBoost 심도가 Gamma GLM 심도보다 낫다는 근거도 없{end('습니다', '다')}"
            f"(GLM−XGBoost: Gini {interval(g, 'diff_gini')}).")


def kept_note(polite: bool) -> str:
    s = pipeline_stats()
    cv, sv = s["cv"], s["sev_vs_const"]
    cand = cv[cv.is_candidate]
    require(cand.tweedie_dev.idxmin() == "mono_x_xgb" and sv.ci_high < 0, "reasons for keeping XGBoost severity")
    end = (lambda p, f: p if polite else f)
    return (f"채택 모델은 규칙과 다르게 XGBoost 심도를 유지했{end('습니다', '다')}. 이유는 계약별 사고당 금액 차이를 보는 것이 분석 목적의 하나이고, "
            f"심도 모델이 test 절단 청구액 deviance에서는 상수보다 낮으며(차이 {sv.estimate:+.3f} [{sv.ci_low:+.3f}, {sv.ci_high:+.3f}]), "
            f"후보 중 CV Tweedie deviance 점추정이 가장 낮다는 것{end('입니다', '이다')}. 상수 심도가 더 단순하고 성능이 구분되지 않는다는 반론은 유효{end('합니다', '하다')}.")


def proposal_notes() -> tuple[str, str]:
    """Short forms (the proposal is one page) of ranking_note/selection_note and of cap_check."""
    s = pipeline_stats()
    te, b = s["test"], s["boot"].loc["pp_gini"]
    ranking_note(polite=False), selection_note(polite=False), cap_check(polite=False)  # run their wording guards
    a, g = te.loc["mono_x_xgb"], te.loc["glm_x_glm"]
    c = pd.read_csv(T / "p5_cap_sensitivity.csv")
    pos = c[~((c.model == "gamma_glm") & (c.variant == "none"))]
    exc = c[(c.model == "gamma_glm") & (c.variant == "none")].iloc[0]
    require(pos.R10_20_worst_profit_pct.min() > 0 > exc.R10_20_worst_profit_pct, "exception list changed")
    rank = (f"순보험료 순위 능력(test Gini)은 채택 모델 {a.gini:.3f}, GLM×GLM {g.gini:.3f}로 **채택 모델이 낮다**(차이 {b.estimate:+.3f} "
            f"[{b.ci_low:+.3f}, {b.ci_high:+.3f}], 구분되지 않음). 고액 사고를 상위 0.5%에서 절단한 손해액으로는 순서가 바뀐다"
            f"({a.gini_capped_loss:.3f} 대 {g.gini_capped_loss:.3f}). train CV에서는 심도 모델 없이 상수 심도를 써도 순위가 구분되지 않아, 순위는 빈도 모델에서 나온다(모델 카드 4절).")
    cap = (f"심도 처리를 바꿔도(XGBoost·Gamma GLM의 절단 방식 각 5가지와 상수 심도) `R10_20`의 가정 기반 손익 최악값은 {sgn(pos.R10_20_worst_profit_pct.min())}~"
           f"{sgn(pos.R10_20_worst_profit_pct.max())}%로 양수였다. 예외는 Gamma GLM 심도 + 절단 없음({sgn(exc.R10_20_worst_profit_pct)}%)이다.")
    return rank, cap


def reflection_stats() -> dict:
    """Summaries of p5_rate_reflection.csv (current rate already reflecting risk, k); shared with src/docs.py."""
    r = pd.read_csv(T / "p5_rate_reflection.csv")
    within = r[r.eps <= 2]

    def at(sid: str, lr0: float, k: float, eps: float = BASE["eps"]) -> float:
        m = (r.scenario == sid) & (r.lr0 == lr0) & (r.k == k) & (r.eps == eps) & (r.basis == "expected")
        return float(r[m]["d_profit_pct_of_base_premium"].iloc[0])

    return {"at": at, "k_values": sorted(r.k.unique()),
            "min_within": within.groupby("scenario")["d_profit_pct_of_base_premium"].min(),
            "min_high_eps": r.groupby("scenario")["d_profit_pct_of_base_premium"].min()}


def reflection_table(stats: dict, rows: list[tuple[str, str]]) -> str:
    head = "| 시나리오 | " + " | ".join(f"k={k:g}" for k in stats["k_values"]) + " |"
    sep = "|---" * (len(stats["k_values"]) + 1) + "|"
    body = "\n".join(
        f"| {label} | " + " | ".join(f"{sgn(stats['at'](sid, BASE['lr0'], k))} / {sgn(stats['at'](sid, 0.75, k))}" for k in stats["k_values"]) + " |"
        for sid, label in rows)
    return "\n".join([head, sep, body])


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
    ref_str = ", ".join(f"{SCENARIOS[i][0]}(유지 노출 {sc.loc[i, 'exp_retained_exposure_pct']:.2f}%)" for i in failed.index)
    ci_note = ("부트스트랩 조건은 모든 시나리오가 통과해 거르는 역할을 하지 못했다."
               if (sc.drop("BASE")["real_d_profit_pct_ci_low"] > 0).all() else "부트스트랩 조건에서 탈락한 시나리오가 있다.")
    st = reflection_stats()
    off = seg[(seg.ae_ci_high < 1) | (seg.ae_ci_low > 1)]
    off_str = ", ".join(f"{s.label} 구간 {s.actual_over_expected:.2f}(95% 구간 {s.ae_ci_low:.2f}~{s.ae_ci_high:.2f})" for s in off.itertuples())
    off_note = f"특히 {off_str}은 1을 벗어나 표본 잡음으로 보기 어렵다. 거절+인상 안(`{rec}`)은 80~90% 구간의 요율도 올리지만, 요율만 올리는 안(`{alt_rate}`)은 이 구간을 건드리지 않는다." if len(off) else ""

    def scen_row(i: str, label: str) -> str:
        s = sc.loc[i]
        return (f"| {label} | {SCENARIOS[i][0]} | {s.exp_retained_exposure_pct:.1f}% | {sgn(s.exp_d_loss_ratio_pp)}%p | {sgn(s.exp_d_profit_pct_of_base_premium)}% "
                f"| {sgn(s.real_d_loss_ratio_pp)}%p | {sgn(s.real_d_profit_pct_of_base_premium)}% [{s.real_d_profit_pct_ci_low:.1f}, {s.real_d_profit_pct_ci_high:.1f}] |")

    seg_lines = "\n".join(
        f"| {s.label} | {pct(s.exposure_share)} | {pct(s.expected_loss_share)} | {pct(s.actual_loss_share)} | {s.actual_over_expected:.2f} | {s.expected_loss_cost:.0f} | {s.net_premium_rate:.0f} |"
        for s in seg.itertuples())

    rank_short, cap_short = proposal_notes()
    md = f"""# 개선 제안서: 예상 손해액 기반 인수·요율 조정 (1쪽)

> **읽기 전 주의**: 이 문서의 손해율·손익 수치는 모두 **가정 기반 시뮬레이션 값**이며 예측이 아니다. 데이터(프랑스 자동차 배상책임 보험 공개 데이터 freMTPL2)에는 보험료가 없어 손해율을 관측할 수 없다. 기본 가정은 현행 단일 요율(위험 반영 정도 k=0) · 현행 손해율 {pct(BASE['lr0'], 0)} · 사업비율 {pct(BASE['expense'], 0)} · 가격 탄력성 ε={BASE['eps']} · 이탈 계약 위험 θ={BASE['theta']}이며 전체 가정은 `reports/tables/p5_assumptions.csv`에 있다. 배경의 국내 시장 통계(출처 링크 표기)를 제외한 모든 수치는 `python -m src.proposal`이 `reports/tables/`의 CSV에서 생성한다.

## 1. 문제
- 위험이 다른 계약이 같은 요율을 내면 위험이 낮은 계약이 높은 계약의 손해를 메운다(교차보조). 단일 요율을 가정하면 예상 손해액이 높은 구간은 구조적으로 적자 구간이 된다.
{background(polite=False)}
- 질문: 사고 빈도와 심도를 분리해 구한 예상 손해액으로 고위험 구간을 찾고, 어떤 인수·요율 조치가 (가정하에) 손익을 얼마나 개선하는가?

## 2. 근거 (test 분할 {int(seg.n_policies.sum()):,}건, 모델은 train에서만 학습)
- 순보험료 = 빈도(XGBoost, BonusMalus 단조) × 심도(XGBoost, 상위 0.5% 절단 + 꼬리 보정). 빈도 순위 능력(Gini)은 기준 GLM {fg0['estimate']:.3f}, 채택 모델 {fg['estimate']:.3f}. 심도는 신호가 약하다: 상수 예측 대비 test deviance 감소는 원본 금액 기준 {pct(1 - sd_r)}, 절단 금액 기준 {pct(1 - sd_c)}.
- {rank_short}
- 구간은 train 예측 순보험료율의 노출가중 분위수(80/90/95/97%)로 나누고 test에 적용했다. 상위 10%(노출 {pct(top10_exp)})가 예상 손해액의 {pct(top10_exp_loss)}, **실제** test 손해액의 {pct(top10_act_loss)}를 차지한다.

| 구간 | 노출 비중 | 예상 손해액 비중 | 실제 손해액 비중 | 실제/예상 | 예상 손해액(노출당) | 보험료−사업비(노출당, 가정) |
|---|---|---|---|---|---|---|
{seg_lines}

- 단일 요율 가정에서는 80% 이상 구간의 노출당 예상 손해액이 사업비를 뺀 보험료보다 크다. 이 구간에서는 이탈이 생길수록 손익이 개선되므로 아래 효과는 이 가정에 크게 의존한다(5절).

## 3. 제안
1. **먼저 확인**: 현행 요율이 위험을 이미 얼마나 반영하는지. 보험료 데이터가 있어야 알 수 있고, 답에 따라 효과의 크기와 순위가 달라진다.
2. **확인 전에는 요율만 조정**: 상위 10% 요율 +20% (`{alt_rate}`). 위험 반영 정도 k 0~1, 현행 합산비율 95·105%, ε ≤ 2 범위에서 손익 변화가 가장 낮아도 {sgn(st['min_within'][alt_rate])}%다(ε를 4까지 늘리면 {sgn(st['min_high_eps'][alt_rate])}%). 유지 노출 {sc.loc[alt_rate, 'exp_retained_exposure_pct']:.1f}%.
3. **현행 요율이 단일 요율에 가깝다고 확인되면**: 상위 5% 인수 거절 + 90~95% 요율 +20% + 80~90% 요율 +10% (`{rec}`). 단일 요율이면 효과가 크지만, 같은 범위에서 {sgn(st['min_within'][rec])}%까지 내려갈 수 있다.

`{rec}`는 단일 요율 가정에서 선정 규칙(유지 노출 ≥ 90%, 실제 test 손해액 기준 부트스트랩 하위 2.5% 값의 손익 변화 > 0, 그중 예상 기준 개선 최대)으로 고른 안이다. 규칙의 약점: 시나리오 실행 전에 정했지만 test의 구간별 결과를 이미 본 뒤였고, 90%는 임의값이며, {ci_note} 사실상 유지 노출 90% 안에서 가장 공격적인 안이다. 탈락: {ref_str}.

## 4. 기대효과 (가정 기반, 손익은 현행 보험료 대비 %)
**단일 요율(k=0)일 때**

| | 시나리오 | 유지 노출 | 손해율 변화(예상 기준) | 손익 변화(예상 기준) | 손해율 변화(실제 손해액 기준) | 손익 변화(실제 손해액 기준, 95% 구간) |
|---|---|---|---|---|---|---|
{scen_row(alt_rate, '**요율만**')}
{scen_row(rec, '거절+인상(조건부)')}
{scen_row(alt_dec, '거절만')}

**현행 요율이 위험을 반영할수록** (예상 기준 손익 변화 %, 각 칸은 현행 합산비율 105% / 95%, ε=1, `p5_rate_reflection.png`)

{reflection_table(st, [(alt_rate, '요율만'), (rec, '거절+인상'), (alt_dec, '거절만')])}

- 현행 기준선: 예상 기준 손해율 {pct(base_row.exp_loss_ratio)}, 합산비율 {pct(base_row.exp_combined_ratio)}(가정). 실제 test 손해액 기준 현행 손해율은 {pct(base_row.real_loss_ratio)}로 낮다(5절). 실제 손해액 기준은 구간 순위를 점검할 뿐, 보험료·이탈 가정을 검증하지 않는다.
- 단일 요율을 고정한 민감도(한 번에 한 가정만 변경: 현행 손해율 75~90%, 사업비 15~25%, ε 0.5~2, θ 0.8~1, 손해액 배수 0.9~1.1): `{rec}`의 손익 변화는 예상 기준 {sgn(rng['expected'][0])}~{sgn(rng['expected'][1])}%, 실제 손해액 기준 {sgn(rng['realized'][0])}~{sgn(rng['realized'][1])}%. {sign_note} ε만 바꾸면 {sgn(eps_rng.min())}~{sgn(eps_rng.max())}%, θ만 바꾸면 {sgn(theta_rng.min())}~{sgn(theta_rng.max())}%.

## 5. 리스크와 한계
- **현행 요율 가정 의존**: 단일 요율에서는 고위험 구간이 적자라 이탈이 늘수록 손익이 좋아진다(격자 `p5_grid.png`의 최댓값 {grid_max:+.1f}%는 상위 10% 전체 이탈과 같다). 현행 요율이 위험을 반영할수록 거절 효과는 줄고, 현행이 적자인 가정에서는 계약 축소만으로도 손익이 개선된 것처럼 보인다. k는 데이터로 알 수 없다.
- **test가 완전히 독립적이지 않음**: 심도 극단값 처리(상위 0.5% 절단)는 test 성적을 함께 본 뒤 확정했다. train CV의 원본 금액 기준으로는 절단하지 않는 편이 낫다(모델 카드 3절). 부트스트랩 구간은 test 표본 변동만 담고, 모델 학습과 가정의 불확실성은 포함하지 않는다.
- **모델 위험**: test 전체 실제/예상 손해액 비율은 {ae['estimate']:.2f}(95% 구간 {ae['ci_low']:.2f}~{ae['ci_high']:.2f}). 구간별로는 {seg.actual_over_expected.min():.2f}~{seg.actual_over_expected.max():.2f}로, {'모든 구간에서 모델이 손해액을 다소 크게 본다' if seg.actual_over_expected.max() < 1 else '일부 구간은 모델이 손해액을 작게 본다'}. {off_note}`{rec}`의 효과는 모델 예상 기준이 실제 기준보다 {sc.loc[rec, 'exp_d_profit_pct_of_base_premium'] - sc.loc[rec, 'real_d_profit_pct_of_base_premium']:.1f}%p 크다.
- **심도·꼬리**: 심도 신호가 약하고 고액 사고가 손해액을 좌우한다. 구간별 실제 손해액 비중의 95% 신뢰구간이 넓다(`p5_segments.png`). {cap_short}
- **가격 탄력성·역선택**: 데이터로 추정할 수 없다. 임의 가정이며 실제 이탈 행동, 경쟁사 반응, 재계약 효과는 반영하지 않았다.
- **공정성·규제**: 상위 10% 구간에 18~25세가 포함된 비중이 높다. 이 연령대는 포트폴리오 노출의 {pct(y.exposure_share_portfolio)}지만 조치 대상 노출의 {pct(y.exposure_share_of_affected_top10)}이고, 연령대 노출의 {pct(y.share_of_group_exposure_in_top10)}가 상위 10%에 속한다. 연령이 직접 요율·인수 기준이 되는 것은 규제와 공정성 검토가 필요하다. 한국 규제는 이 분석으로 확인하지 않았다.
- **BonusMalus**: 과거 사고 이력이 반영된 값이다. 신계약 시점에 같은 방식으로 쓸 수 있는지 확인이 필요하다.
- **데이터**: 프랑스 자료이며 한국 계약·제도와 직접 비교할 수 없다. 날짜가 없어 시계열 검증을 못 했고 무작위 분할 성능이 미래 성능을 보장하지 않는다. 사업비 고정비, 재보험, 투자수익, 위험 마진, 담보 구분은 제외했고, 사고는 "지급 기록이 있는 사고"로 정의했다. 빈도·심도 독립은 가정이다.
"""
    OUT.write_text(md, encoding="utf-8", newline="\n")
    print("wrote", OUT, len(md.splitlines()), "lines")


if __name__ == "__main__":
    main()
