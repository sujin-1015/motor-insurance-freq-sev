"""Streamlit app: expected-loss (frequency x severity) results and assumption-based scenario simulation.

    streamlit run app/streamlit_app.py

Reads only the committed tables/figures in reports/ (no raw data, no model files), so it also runs in Docker.
Every loss-ratio / profit figure shown is an ASSUMPTION-BASED simulation value, never an observation.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.scenario import BAND_LABELS, BASE, SCENARIOS, evaluate, premium_rates

T = ROOT / "reports" / "tables"
F = ROOT / "reports" / "figures"
BLUE, ORANGE, GRAY = "#2f6db5", "#d9822b", "#b5b9bf"

st.set_page_config(page_title="자동차보험 빈도·심도 분석", layout="wide")


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(T / name, encoding="utf-8")


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


# ------------------------------------------------------------------ header
st.title("자동차보험 사고 빈도·심도 분석")
st.caption("예상 손해액(순보험료 = 빈도 × 심도) 모델링 + 가정 기반 시뮬레이션 · 프랑스 자동차 배상책임 보험 공개 데이터(freMTPL2)")
st.warning(
    "이 데이터에는 **보험료가 없어** 손해율을 관측할 수 없습니다. 화면의 손해율·손익은 모두 **가정 기반 시뮬레이션 값**이며 예측이 아닙니다. "
    "프랑스 데이터이므로 한국 계약·제도와 직접 비교할 수 없습니다.")

seg = table("p5_segments_test.csv")
scen = table("p5_scenarios_base.csv").set_index("scenario")
rec_id = scen.index[scen["recommended"]][0]  # picked by the selection rule under a single flat rate (conditional)
RATE_ONLY = "R10_20"  # proposed first: stays positive however far the current rate already reflects risk (eps <= 2)

tab_over, tab_seg, tab_model, tab_shap, tab_sim, tab_assume = st.tabs(
    ["개요", "세그먼트별 손해액", "모델 비교", "SHAP 요약", "시나리오 시뮬레이션", "가정·한계"])

# ------------------------------------------------------------------ overview
with tab_over:
    pp = table("pp_portfolio.csv")
    te = pp[(pp.dataset == "test") & (pp.pipeline == "xgb")].iloc[0]
    fm = table("freq_model_comparison.csv")
    fm = fm[fm.dataset == "test"].set_index("model")
    c = st.columns(4)
    c[0].metric("test 계약 수", f"{int(fm.loc['poisson_glm', 'n_policies']):,}")
    c[1].metric("빈도 Gini (GLM → XGBoost)", f"{fm.loc['poisson_glm', 'gini']:.3f} → {fm.loc['xgboost_poisson', 'gini']:.3f}")
    c[2].metric("포트폴리오 실제/예상 손해액", f"{te.actual_over_predicted:.2f}")
    top10 = seg[seg.band >= 2]
    c[3].metric("상위 10% 구간: 노출 → 실제 손해액 비중", f"{pct(top10.exposure_share.sum())} → {pct(top10.actual_loss_share.sum())}")
    st.markdown(
        """
**방법**: 사고 빈도(Poisson GLM / XGBoost)와 사고당 심도(Gamma GLM / XGBoost)를 따로 모델링해 곱한 값을 예상 손해액(순보험료)으로 씁니다.
train/test는 계약 단위 80/20 무작위 분할(seed 42)이며 모든 모델이 같은 분할과 같은 지표를 씁니다.
**시뮬레이션**: 단일 요율을 가정하고, train 예측으로 나눈 고위험 구간에 인수 거절·요율 인상을 적용했을 때 손익이 어떻게 달라지는지 봅니다.
        """)
    st.image(str(F / "p5_scenarios.png"), caption="시나리오별 효과 (가정 기반). 주황: 모델 예상 손해액 기준, 파랑: 실제 test 손해액 기준(95% 구간)")

# ------------------------------------------------------------------ segments
with tab_seg:
    st.subheader("예상 순보험료율 구간별 노출·손해액 비중 (test)")
    st.caption("구간은 train 예측 순보험료율의 노출가중 분위수(80/90/95/97%)로 나누고 test 계약에 적용했습니다.")
    long = pd.concat([
        pd.DataFrame({"구간": seg.label, "항목": "노출 비중", "값": seg.exposure_share * 100}),
        pd.DataFrame({"구간": seg.label, "항목": "예상 손해액 비중", "값": seg.expected_loss_share * 100}),
        pd.DataFrame({"구간": seg.label, "항목": "실제 손해액 비중", "값": seg.actual_loss_share * 100}),
    ])
    st.altair_chart(
        alt.Chart(long).mark_bar().encode(
            x=alt.X("구간:N", sort=list(seg.label), axis=alt.Axis(labelAngle=0), title=None),
            xOffset="항목:N", y=alt.Y("값:Q", title="전체 대비 비중 (%)"),
            color=alt.Color("항목:N", scale=alt.Scale(domain=["노출 비중", "예상 손해액 비중", "실제 손해액 비중"], range=[GRAY, ORANGE, BLUE])),
            tooltip=["구간", "항목", alt.Tooltip("값:Q", format=".1f")]).properties(height=340),
        width="stretch")
    show = pd.DataFrame({
        "구간": seg.label, "계약 수": seg.n_policies, "노출 비중": seg.exposure_share.map(pct),
        "예상 손해액 비중": seg.expected_loss_share.map(pct),
        "실제 손해액 비중 (95% 구간)": [f"{pct(a)} ({pct(l)}~{pct(h)})" for a, l, h in zip(seg.actual_loss_share, seg.actual_loss_share_ci_low, seg.actual_loss_share_ci_high)],
        "실제/예상": seg.actual_over_expected.round(2),
        "예상 손해액(노출당)": seg.expected_loss_cost.round(0), "실제 손해액(노출당)": seg.actual_loss_cost.round(0),
        "단일요율 보험료−사업비(가정)": seg.net_premium_rate.round(0)})
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption("마지막 열은 기본 가정(현행 손해율 85%, 사업비율 20%)에서 단일 요율로 받는 보험료에서 사업비를 뺀 값입니다. 80% 이상 구간은 예상 손해액이 이 값을 넘습니다.")

    st.subheader("예상 손해액 10분위: 실제 vs 예측 (test)")
    dec = table("pp_decile_test.csv")
    pipes = {"xgb": "XGBoost", "glm": "GLM × GLM", "tweedie": "Tweedie GLM"}
    sel = st.radio("모델", [p for p in pipes if p in set(dec.pipeline)], format_func=pipes.get, horizontal=True)
    d = dec[dec.pipeline == sel]
    dl = pd.concat([pd.DataFrame({"분위": d.bin + 1, "항목": "예측", "노출당 손해액": d.pred_loss_cost}),
                    pd.DataFrame({"분위": d.bin + 1, "항목": "실제", "노출당 손해액": d.actual_loss_cost})])
    st.altair_chart(alt.Chart(dl).mark_line(point=True).encode(
        x=alt.X("분위:O", title="예측 순보험료율 분위 (낮음 → 높음)"), y="노출당 손해액:Q",
        color=alt.Color("항목:N", scale=alt.Scale(domain=["예측", "실제"], range=[ORANGE, BLUE])),
        tooltip=["분위", "항목", alt.Tooltip("노출당 손해액:Q", format=".0f")]).properties(height=300), width="stretch")

# ------------------------------------------------------------------ model comparison
with tab_model:
    st.subheader("빈도 모델 (test, 같은 분할·같은 지표)")
    fm_t = table("freq_model_comparison.csv")
    fm_t = fm_t[fm_t.dataset == "test"]
    mono = table("monotone_comparison.csv")
    mono = mono[mono.dataset == "test"].set_index("variant")
    rows = [("Poisson GLM (기준)", fm_t.set_index("model").loc["poisson_glm"]),
            ("XGBoost (제약 없음)", mono.loc["unconstrained"]),
            ("XGBoost BonusMalus 단조 (채택)", mono.loc["mono_bm"]),
            ("XGBoost BonusMalus+DrivAge 단조 (미채택)", mono.loc["mono_bm_age"])]
    st.dataframe(pd.DataFrame({
        "모델": [r[0] for r in rows], "평균 Poisson deviance": [round(r[1]["mean_deviance_per_policy"], 4) for r in rows],
        "Gini": [round(r[1]["gini"], 3) for r in rows], "실제/예상 건수": [round(r[1]["actual_over_expected"], 3) for r in rows]}),
        hide_index=True, width="stretch")
    st.subheader("심도 모델 (test, 학습: 상위 0.5% 절단 + 꼬리 보정)")
    sv = table("sev_model_comparison.csv")
    sv = sv[(sv.dataset == "test") & (sv.variant == "cap_p995")]
    nul = table("sev_null_reference.csv")
    st.dataframe(pd.DataFrame({
        "모델": sv.model.map({"gamma_glm": "Gamma GLM (기준)", "xgboost_gamma": "XGBoost Gamma"}),
        "deviance (절단 금액 기준)": sv.dev_cap_p995.round(4), "deviance (원본 금액, 보정 후)": sv.dev_raw_tail_scaled.round(4),
        "꼬리 보정 계수": sv.tail_scale.round(3), "실제/예상 (보정 후)": sv.ae_mean_raw_tail_scaled.round(3)}),
        hide_index=True, width="stretch")
    st.caption("심도는 신호가 약합니다. 상수 예측 대비 개선은 작고, GLM과 XGBoost의 차이는 통계적으로 구분되지 않습니다(아래 구간).")
    st.subheader("차이의 95% 부트스트랩 구간 (계약 단위 재표본 1,000회, seed 42)")
    ci = table("bootstrap_ci.csv")
    ci = ci[ci.kind == "difference"].copy()
    names = {"freq_dev": "빈도 deviance", "freq_gini": "빈도 Gini", "pp_dev": "순보험료 Tweedie deviance", "pp_gini": "순보험료 Gini",
             "sev_dev_cap": "심도 deviance(절단)", "sev_dev_raw_scaled": "심도 deviance(원본, 보정)"}
    ci["지표"] = ci.metric.map(names)
    ci["구간에 0 포함"] = np.where((ci.ci_low <= 0) & (ci.ci_high >= 0), "예 (구분 불가)", "아니오")
    st.dataframe(ci.rename(columns={"model_or_comparison": "비교", "estimate": "추정", "ci_low": "하한", "ci_high": "상한"})[["지표", "비교", "추정", "하한", "상한", "구간에 0 포함"]].round(4),
                 hide_index=True, width="stretch")
    st.image(str(F / "bootstrap_differences.png"))

# ------------------------------------------------------------------ SHAP
with tab_shap:
    st.subheader("변수 중요도: 평균 |SHAP|")
    st.caption("빈도는 로그 스케일(곱셈 효과), 심도는 로그 스케일의 평균 금액 효과입니다. 두 모델의 단위가 달라 크기를 직접 비교하지 마세요.")
    sh = table("shap_global_importance.csv")
    which = st.radio("모델", ["빈도 (XGBoost, 제약 없음)", "빈도 (XGBoost, BonusMalus 단조 · 채택)", "심도 (XGBoost)"], horizontal=True)
    col = {"빈도 (XGBoost, 제약 없음)": "freq_mean_abs_shap", "빈도 (XGBoost, BonusMalus 단조 · 채택)": "freq_mean_abs_shap_mono_bm", "심도 (XGBoost)": "sev_mean_abs_shap"}[which]
    s2 = sh[["feature", col]].sort_values(col, ascending=False)
    st.altair_chart(alt.Chart(s2).mark_bar(color=BLUE).encode(
        y=alt.Y("feature:N", sort="-x", title=None), x=alt.X(f"{col}:Q", title="평균 |SHAP|"),
        tooltip=["feature", alt.Tooltip(f"{col}:Q", format=".3f")]).properties(height=300), width="stretch")
    c1, c2 = st.columns(2)
    c1.image(str(F / "shap_beeswarm_freq.png"), caption="빈도 SHAP beeswarm")
    c2.image(str(F / "shap_beeswarm_sev.png"), caption="심도 SHAP beeswarm")
    st.image(str(F / "pdp_freq_sev.png"), caption="부분의존(PDP): 빈도·심도")
    st.caption("BonusMalus는 과거 사고 이력이 반영된 값입니다. 신계약 시점에 같은 방식으로 쓸 수 있는지 확인이 필요합니다.")

# ------------------------------------------------------------------ simulation
with tab_sim:
    st.subheader("시나리오 시뮬레이션 (가정 기반)")
    st.caption("test 구간별 노출·예상 손해액·실제 손해액에 조치를 적용합니다. 총보험료 = 포트폴리오 예상 손해액 ÷ 현행 손해율 가정. "
               "k=0이면 단일 요율, k가 커질수록 현행 보험료가 위험을 이미 반영합니다.")
    arr = np.column_stack([seg.exposure, seg.expected_loss_cost * seg.exposure, seg.actual_loss_cost * seg.exposure])

    def apply_preset() -> None:
        sid = st.session_state["preset"]
        acts = SCENARIOS[sid][1] if sid in SCENARIOS else {}
        for b in range(5):
            a = acts.get(b, 0.0)
            st.session_state[f"decl{b}"] = a == "decline"
            st.session_state[f"rate{b}"] = 0 if a == "decline" else int(round(float(a) * 100))

    if "preset" not in st.session_state:
        st.session_state["preset"] = RATE_ONLY
        apply_preset()
    left, right = st.columns([1, 1.25])
    with left:
        st.selectbox("프리셋", ["직접 설정", *SCENARIOS], key="preset", on_change=apply_preset,
                     format_func=lambda s: s if s == "직접 설정" else f"{s}: {SCENARIOS[s][0]}"
                     + {RATE_ONLY: " (우선 제안)", rec_id: " (단일 요율일 때만)"}.get(s, ""))
        st.markdown("**구간별 조치**")
        actions: dict = {}
        for b in range(5):
            c1, c2 = st.columns([1.1, 1])
            c1.markdown(f"{BAND_LABELS[b]}")
            decl = c2.checkbox("인수 거절", key=f"decl{b}")
            rate = st.slider(f"{BAND_LABELS[b]} 요율 인상률 (%)", 0, 50, key=f"rate{b}", disabled=decl, label_visibility="collapsed")
            if decl:
                actions[b] = "decline"
            elif rate > 0:
                actions[b] = rate / 100
        st.markdown("**가정**")
        k = st.slider("현행 요율의 위험 반영 정도 k (0 = 단일 요율, 1 = 위험비례)", 0.0, 1.0, 0.0, 0.05, key="k")
        lr0 = st.slider("현행 손해율 가정", 0.70, 0.95, BASE["lr0"], 0.01, format="%.2f")
        expense = st.slider("사업비율 (보험료 대비)", 0.10, 0.30, BASE["expense"], 0.01, format="%.2f")
        eps = st.slider("가격 탄력성 ε (이탈 비율 = ε × 인상률)", 0.0, 3.0, BASE["eps"], 0.1)
        theta = st.slider("이탈 계약의 상대 위험 θ (1 = 평균과 동일)", 0.7, 1.0, BASE["theta"], 0.05)
        m = st.slider("손해액 수준 배수 m (예상 기준에만 적용)", 0.8, 1.2, BASE["m"], 0.05)
    params = {"lr0": lr0, "expense": expense, "eps": eps, "theta": theta, "m": m}
    p0 = premium_rates(arr, lr0, k)
    ex = evaluate(arr, actions, p0, params, "expected")
    rl = evaluate(arr, actions, p0, params, "realized")
    with right:
        c = st.columns(3)
        c[0].metric("유지 노출", f"{ex['retained_exposure_pct']:.1f}%")
        c[1].metric("손해율 변화 (예상 기준)", f"{ex['d_loss_ratio_pp']:+.1f}%p", help=f"조치 후 손해율 {pct(ex['loss_ratio'])} (가정 기반)")
        c[2].metric("손익 변화 (예상 기준)", f"{ex['d_profit_pct_of_base_premium']:+.1f}%", help="현행 보험료 대비 %, 가정 기반")
        st.dataframe(pd.DataFrame({
            "기준": ["모델 예상 손해액", "실제 test 손해액"],
            "조치 후 손해율": [pct(ex["loss_ratio"]), pct(rl["loss_ratio"])],
            "합산비율": [pct(ex["combined_ratio"]), pct(rl["combined_ratio"])],
            "손해율 변화(%p)": [round(ex["d_loss_ratio_pp"], 2), round(rl["d_loss_ratio_pp"], 2)],
            "손익 변화(현행 보험료 대비 %)": [round(ex["d_profit_pct_of_base_premium"], 2), round(rl["d_profit_pct_of_base_premium"], 2)]}),
            hide_index=True, width="stretch")
        sid = st.session_state["preset"]
        same_params = k == 0 and all(abs(params[name] - BASE[name]) < 1e-9 for name in BASE)
        is_base = same_params and sid in SCENARIOS and actions == SCENARIOS[sid][1]
        if is_base:
            s = scen.loc[sid]
            st.success(f"기본 가정의 프리셋 `{sid}`: 실제 손해액 기준 손익 변화 {s.real_d_profit_pct_of_base_premium:+.1f}% "
                       f"(부트스트랩 95% 구간 {s.real_d_profit_pct_ci_low:.1f}~{s.real_d_profit_pct_ci_high:.1f}).")
        else:
            st.info("가정이나 조치를 바꾸면 부트스트랩 구간은 다시 계산하지 않습니다(기본 가정 프리셋에서만 표시).")
        mg = pd.DataFrame({"구간": seg.label, "노출당 예상 손해액": seg.expected_loss_cost.round(0),
                           "현행 보험료−사업비": (p0 * (1 - expense)).round(0),
                           "조치": [("거절" if actions.get(b) == "decline" else (f"+{actions[b] * 100:.0f}%" if b in actions else "-")) for b in range(5)]})
        mg["노출당 마진(예상 기준)"] = (mg["현행 보험료−사업비"] - mg["노출당 예상 손해액"]).round(0)
        st.dataframe(mg, hide_index=True, width="stretch")
        st.caption("k=0에서는 고위험 구간이 적자라 거절·이탈이 늘수록 손익이 좋아집니다. k를 올려 보면 거절 효과가 사라집니다. "
                   "실제 k는 이 데이터로 알 수 없습니다.")
    st.image(str(F / "p5_rate_reflection.png"), caption="현행 요율의 위험 반영 정도에 따른 손익 변화 (가정 기반)")
    st.image(str(F / "p5_grid.png"), caption="상위 10% 요율 인상률 × 탄력성: 손익 변화(k=0, 가정 기반)", width=520)

# ------------------------------------------------------------------ assumptions
with tab_assume:
    st.subheader("가정 목록")
    st.dataframe(table("p5_assumptions.csv"), hide_index=True, width="stretch")
    st.subheader("이 데이터로 알 수 없는 것")
    st.markdown("""
- 현행 보험료와 손해율, 사업비: 데이터에 없습니다. 모든 손해율·손익은 가정입니다.
- 가격 탄력성, 역선택, 경쟁사 반응, 재계약 효과.
- 시간에 따른 변화: 날짜가 없어 시계열 검증을 못 했고 무작위 분할 성능은 미래 성능을 보장하지 않습니다.
- 지급 기록이 없는 사고, 담보별 손해, 재보험·투자수익·위험 마진.
- 한국 계약·제도에서의 성능: 프랑스 데이터입니다.
""")
    st.subheader("한계")
    st.markdown("""
- 심도 극단값 처리는 test 성적을 함께 본 뒤 확정해, test가 완전히 독립적인 평가는 아닙니다(`reports/model_card.md` 3절).
- 시뮬레이션 효과의 크기와 시나리오 순위는 현행 요율이 위험을 얼마나 반영하는지(k)에 좌우됩니다.
- 부트스트랩 구간은 test 표본 변동만 담습니다. 모델 학습과 가정의 불확실성은 포함하지 않습니다.
- 사고는 "지급 기록이 있는 사고"로 정의했습니다. 빈도·심도 독립(곱셈 구조)은 가정입니다.
- 연령 등 속성으로 구간을 나누면 공정성·규제 검토가 필요합니다(`reports/tables/fairness_notes.md`).
- BonusMalus는 과거 사고 이력이 반영된 값이라 신계약 시점 사용 가능 여부를 확인해야 합니다.
""")
