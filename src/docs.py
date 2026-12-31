"""Generate README.md and reports/model_card.md from reports/tables/*.csv|json. No result number is typed by hand.

    python -m src.docs        # run after: python -m src.simulate

The only manual inputs are background statistics (loss ratio, combined ratio, ...), left as the placeholder below.
"""
from __future__ import annotations

import json

import pandas as pd

from src import config
from src.check_notes import frequency_distribution_note, seed_note, seed_table, severity_distribution_note
from src.proposal import (background, cap_check, kept_note, pipeline_stats, ranking_note, reflection_stats,
                          reflection_table, selection_note)
from src.scenario import BASE, SCENARIOS

T = config.TABLES_DIR


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def sgn(x: float, d: int = 1) -> str:
    return f"{x:+.{d}f}"


def selection_caveat(r: "R") -> str:
    """How the test split was involved in model choices, with the train-CV numbers behind each choice."""
    cv = r.sv_cv
    return (f"모델 선택은 test와 완전히 분리되지 않았다. 심도 극단값 처리(상위 0.5% 절단)는 5가지 방식의 test 성적을 함께 본 상태에서 확정했다. "
            f"train CV에서 이 방식이 앞서는 것은 같은 금액으로 절단해 평가할 때뿐이고(XGBoost deviance {cv.loc[('cap_p995', 'xgboost_gamma'), 'dev_cap_p995']:.3f}, 절단 없음 {cv.loc[('none', 'xgboost_gamma'), 'dev_cap_p995']:.3f}), "
            f"원본 금액(꼬리 보정 후)으로는 절단하지 않는 편이 낫다(XGBoost {cv.loc[('none', 'xgboost_gamma'), 'dev_raw_tail_scaled']:.3f} 대 {cv.loc[('cap_p995', 'xgboost_gamma'), 'dev_raw_tail_scaled']:.3f}, "
            f"Gamma GLM {cv.loc[('none', 'gamma_glm'), 'dev_raw_tail_scaled']:.3f} 대 {cv.loc[('cap_p995', 'gamma_glm'), 'dev_raw_tail_scaled']:.3f}). "
            f"BonusMalus 단조 제약의 채택 근거도 test 수치로 정리했으나 train CV에서도 같은 방향이다(빈도 Gini {r.mono_cv.loc['unconstrained', 'gini']:.3f} → {r.mono_cv.loc['mono_bm', 'gini']:.3f}). "
            f"따라서 test 성능은 완전히 독립적인 최종 평가가 아니다.")


def pipeline_table() -> str:
    """Every pure-premium pipeline: train CV (what the rule uses) and test (descriptive)."""
    s = pipeline_stats()
    cv, te = s["cv"], s["test"]
    names = {"glm_x_const": "GLM × 상수", "tweedie": "Tweedie GLM", "glm_x_glm": "GLM × GLM", "mono_x_const": "단조 × 상수",
             "mono_x_glm": "단조 × GLM", "glm_x_xgb": "GLM × XGBoost", "mono_x_xgb": "단조 × XGBoost",
             "xgb_x_const": "XGBoost × 상수", "xgb_x_glm": "XGBoost × GLM", "xgb_x_xgb": "XGBoost × XGBoost"}

    def verdict(p: str) -> str:
        r = cv.loc[p]
        tags = [t for flag, t in ((not r.is_candidate, "점검용"), (r.rule_selected, "**규칙 선택**"),
                                  (r.is_best_gini, "후보 중 최고"),
                                  (r.not_distinguishable_from_best and not r.is_best_gini and not r.rule_selected, "최고와 구분 안 됨"))
                if flag]
        if p == "mono_x_xgb":
            tags.append("**채택**")
        return ", ".join(tags)

    rows = "\n".join(
        f"| {label} | {cv.loc[p].gini:.3f} | {cv.loc[p].gini_capped_loss:.3f} | {cv.loc[p].tweedie_dev:.2f} | {te.loc[p].gini:.3f} | {te.loc[p].gini_capped_loss:.3f} | {verdict(p)} |"
        for p, label in names.items())
    return ("| 조합 (빈도 × 심도, 위에서부터 단순한 순) | CV Gini | CV Gini(절단 손해) | CV Tweedie deviance | test Gini | test Gini(절단 손해) | 판정 |\n"
            "|---|---|---|---|---|---|---|\n" + rows)


class R:
    """Lookups into the result tables."""

    def __init__(self) -> None:
        self.fm = pd.read_csv(T / "freq_model_comparison.csv")
        self.fm = self.fm[self.fm.dataset == "test"].set_index("model")
        mono = pd.read_csv(T / "monotone_comparison.csv")
        self.mono = mono[mono.dataset == "test"].set_index("variant")
        sv = pd.read_csv(T / "sev_model_comparison.csv")
        self.sv = sv[(sv.dataset == "test") & (sv.variant == "cap_p995")].set_index("model")
        self.sv_cv = sv[sv.dataset == "train_cv_oof"].set_index(["variant", "model"])
        mono_all = mono
        self.mono_cv = mono_all[mono_all.dataset == "train_cv_oof"].set_index("variant")
        self.reflect = reflection_stats()
        self.null = pd.read_csv(T / "sev_null_reference.csv").set_index("dataset").loc["test"]
        self.ci = pd.read_csv(T / "bootstrap_ci.csv")
        self.rank = pd.read_csv(T / "pp_ranking_test.csv").set_index("pipeline")
        self.split = pd.read_csv(T / "split_summary.csv").set_index("split")
        self.rows = pd.read_csv(T / "dq_row_counts.csv").set_index("tbl")
        self.recon = pd.read_csv(T / "dq_freq_vs_sev_reconciliation.csv").set_index("status")
        self.caps = pd.read_csv(T / "sev_cap_thresholds.csv").set_index("quantile")["threshold"]
        self.indep = pd.read_csv(T / "indep_stats.csv").set_index("statistic")["value"]
        self.shap = pd.read_csv(T / "shap_global_importance.csv")
        self.scen = pd.read_csv(T / "p5_scenarios_base.csv").set_index("scenario")
        self.seg = pd.read_csv(T / "p5_segments_test.csv")
        self.comp = pd.read_csv(T / "p5_affected_composition.csv").set_index("AgeGroup")
        self.fparams = json.loads((T / "freq_xgb_best_params.json").read_text(encoding="utf-8"))
        self.sparams = json.loads((T / "sev_xgb_best_params.json").read_text(encoding="utf-8"))["variants"]["cap_p995"]
        self.rec = self.scen.index[self.scen["recommended"]][0]

    def metric(self, name: str, model: str) -> pd.Series:
        c = self.ci
        return c[(c.kind == "metric") & (c.metric == name) & (c.model_or_comparison == model)].iloc[0]

    def diff(self, name: str, comparison: str) -> pd.Series:
        c = self.ci
        return c[(c.kind == "difference") & (c.metric == name) & (c.model_or_comparison == comparison)].iloc[0]

    def interval(self, s: pd.Series, d: int = 3) -> str:
        return f"{s.estimate:+.{d}f} [{s.ci_low:+.{d}f}, {s.ci_high:+.{d}f}]"

    def scen_row(self, sid: str, label: str) -> str:
        s = self.scen.loc[sid]
        return (f"| {label} | {SCENARIOS[sid][0]} | {s.exp_retained_exposure_pct:.1f}% | {sgn(s.exp_d_loss_ratio_pp)}%p | {sgn(s.exp_d_profit_pct_of_base_premium)}% "
                f"| {sgn(s.real_d_profit_pct_of_base_premium)}% [{s.real_d_profit_pct_ci_low:.1f}, {s.real_d_profit_pct_ci_high:.1f}] |")


def model_card(r: R) -> str:
    fp, sp = r.fparams["params"], r.sparams["params"]
    glm, unc, mono = r.fm.loc["poisson_glm"], r.mono.loc["unconstrained"], r.mono.loc["mono_bm"]
    ae = r.metric("pp_ae", "xgb_mono_bm")
    ppg = r.metric("pp_gini", "xgb_mono_bm")
    ppg_glm = r.metric("pp_gini", "glm")
    top = r.shap.sort_values("freq_mean_abs_shap_mono_bm", ascending=False).iloc[0]
    sev_x = r.sv.loc["xgboost_gamma"]
    sev_g = r.sv.loc["gamma_glm"]
    y = r.comp.loc["18-25"]
    cc = pd.read_csv(T / "indep_severity_by_claim_count_train.csv")
    return f"""# 모델 카드: 순보험료 모델 (XGBoost BonusMalus 단조 빈도 × XGBoost 심도)

> 프랑스 자동차 배상책임 보험 공개 데이터(freMTPL2)로 만든 **학습·분석용 모델**이다. 한국 계약에 쓸 수 없고, 손해율·손익 수치는 모두 가정 기반 시뮬레이션 값이다. 이 문서의 수치는 `python -m src.docs`가 `reports/tables/`에서 생성한다.

## 1. 모델 개요
| 항목 | 내용 |
|---|---|
| 목적 | 계약별 예상 손해액(순보험료 = 연간 사고 빈도 × 사고당 심도)을 구해 예상 손해액이 높은 구간을 찾는다 |
| 빈도 | XGBoost `count:poisson`, 오프셋 log(노출), BonusMalus 단조 증가 제약(DrivAge는 제약하지 않음). max_depth {fp['max_depth']}, eta {fp['eta']}, min_child_weight {fp['min_child_weight']}, subsample {fp['subsample']}, colsample {fp['colsample_bytree']}, lambda {fp['reg_lambda']}, {r.fparams['n_rounds']}라운드 |
| 심도 | XGBoost `reg:gamma`(건당 평균 금액, 가중치 = 사고 건수). 학습 타깃은 train 상위 0.5%({r.caps[0.995]:,.0f}) 절단 후 꼬리 보정 계수 {sev_x.tail_scale:.3f}를 곱한다. max_depth {sp['max_depth']}, eta {sp['eta']}, min_child_weight {sp['min_child_weight']}, {r.sparams['n_rounds']}라운드 |
| 기준 모델 | Poisson GLM × Gamma GLM(같은 분할·같은 지표로 비교), Tweedie GLM은 점검용 |
| 사고의 정의 | sev에 지급 기록이 있는 사고. 지급 기록이 없는 사고({int(r.recon.loc['freq_claims_but_no_sev', 'n_policies']):,}개 계약)는 사고로 세지 않는다 |

## 2. 의도된 용도와 용도 아님
- 용도: 구간별 예상 손해액 비교, 가정 기반 인수·요율 시나리오 시뮬레이션, 모델링 방법의 학습·포트폴리오 시연.
- **용도 아님**: 실제 요율 산정·인수 결정, 한국 보험 데이터에 대한 예측, 개인에 대한 의사결정, 관측 손해율의 추정.

## 3. 데이터와 평가 설계
- 계약 {int(r.rows.loc['freq', 'n_rows']):,}건, 사고 {int(r.rows.loc['sev', 'n_rows']):,}건. 계약 단위 무작위 80/20 분할(seed {int(r.split['seed'].iloc[0])}): train {int(r.split.loc['train', 'n_policies']):,} / test {int(r.split.loc['test', 'n_policies']):,}. 빈도·심도·부트스트랩이 같은 분할 파일을 쓴다.
- 전처리: Exposure 상한 1, ClaimNb 상한 4. 빈도는 전체 계약, 심도는 ClaimNb = sev 행 수인 계약만 사용. cap 임계값·구간 경계는 train에서만 산출했다.
- 튜닝·early stopping은 train 내부 5-fold CV로 했다.
- **주의**: {selection_caveat(r)}
- {cap_check(polite=False)}

## 4. 성능 (test, 같은 지표·같은 분할)
| 모델 | 빈도 deviance | 빈도 Gini | 순보험료 Gini (95% 구간) |
|---|---|---|---|
| Poisson GLM (기준) | {glm.mean_deviance_per_policy:.4f} | {glm.gini:.3f} | {ppg_glm.estimate:.3f} [{ppg_glm.ci_low:.3f}, {ppg_glm.ci_high:.3f}] |
| XGBoost (제약 없음) | {unc.mean_deviance_per_policy:.4f} | {unc.gini:.3f} | {r.metric('pp_gini', 'xgb').estimate:.3f} [{r.metric('pp_gini', 'xgb').ci_low:.3f}, {r.metric('pp_gini', 'xgb').ci_high:.3f}] |
| **XGBoost BonusMalus 단조 (채택)** | {mono.mean_deviance_per_policy:.4f} | {mono.gini:.3f} | {ppg.estimate:.3f} [{ppg.ci_low:.3f}, {ppg.ci_high:.3f}] |

- 순보험료 Gini 열은 각 행의 빈도 모델에 같은 계열의 심도 모델(GLM 행은 Gamma GLM, XGBoost 행은 XGBoost 심도)을 곱한 값이다.
- 빈도: 제약 없는 XGBoost는 GLM보다 Gini가 높다(차이 {r.interval(r.diff('freq_gini', 'xgb - glm'))}). BonusMalus 단조 제약으로 줄어드는 정확도는 빈도 Gini {r.interval(r.diff('freq_gini', 'xgb_mono_bm - xgb'))}, 순보험료 Gini {r.interval(r.diff('pp_gini', 'xgb_mono_bm - xgb'))}이다(순보험료 Gini의 구간은 0에 가깝다).
- 심도: 신호가 약하다. 상수 예측 대비 test deviance 감소는 원본 금액 기준 {pct(1 - sev_x.dev_raw_tail_scaled / r.null.dev_raw)}, 절단 금액 기준 {pct(1 - sev_x.dev_cap_p995 / r.null.dev_cap_p995)}. Gamma GLM과의 차이는 통계적으로 구분되지 않는다(절단 기준 {r.interval(r.diff('sev_dev_cap', 'xgb - glm'))}). GLM {sev_g.dev_cap_p995:.3f} / XGBoost {sev_x.dev_cap_p995:.3f}.
- 순보험료 XGBoost와 GLM의 순위 능력 차이는 구분되지 않는다(Gini 차이 {r.interval(r.diff('pp_gini', 'xgb - glm'))}).
- 포트폴리오 실제/예상 손해액 {ae.estimate:.2f}(95% 구간 {ae.ci_low:.2f}~{ae.ci_high:.2f}). test의 실제 손해액이 예측보다 낮다.
- 가장 큰 영향 변수(빈도, 평균 |SHAP|): {top.feature} {top.freq_mean_abs_shap_mono_bm:.2f}.

### 채택 모델과 GLM×GLM의 순위
- {ranking_note(polite=False)}
- test에서 같은 Gamma GLM 심도를 곱하면 단조 빈도({pipeline_stats()['test'].loc['mono_x_glm'].gini:.3f})와 GLM 빈도({pipeline_stats()['test'].loc['glm_x_glm'].gini:.3f})는 거의 같다. test 원본 손해액의 격차는 심도 항에서 나온다(단조 빈도에 XGBoost 심도 대신 GLM 심도를 곱하면 {pipeline_stats()['test'].loc['mono_x_xgb'].gini:.3f} → {pipeline_stats()['test'].loc['mono_x_glm'].gini:.3f}). train CV에서는 반대로 XGBoost 심도 쪽이 약간 높다({pipeline_stats()['cv'].loc['mono_x_xgb'].gini:.3f} 대 {pipeline_stats()['cv'].loc['mono_x_glm'].gini:.3f}).

### 순보험료 조합 선택 규칙 (train 5-fold CV)
규칙: ① 후보는 빈도 {{Poisson GLM, 단조 XGBoost}} × 심도 {{상수, Gamma GLM, XGBoost}}와 Tweedie GLM(제약 없는 XGBoost 빈도는 BonusMalus 설명 가능성 때문에 점검용) ② 1차 지표는 out-of-fold 순보험료 Gini, 2차는 Tweedie deviance ③ 최고와의 Gini 차이 95% 구간이 0을 포함하고 deviance가 유의하게 높지 않으면 "구분 안 됨" ④ 그중 가장 단순한 조합.

{pipeline_table()}

- {selection_note(polite=False)}
- {kept_note(polite=False)}
- 주의: XGBoost의 설정값과 라운드 수는 같은 fold에서 골랐으므로 CV 비교는 XGBoost에 약간 유리하다. 구간은 계약 재표집만 반영하며 재학습 변동은 없다.

### 분포 선택 점검 (train 5-fold CV)
- {frequency_distribution_note(polite=False)}
- {severity_distribution_note(polite=False)}
- 비교한 수치는 `reports/tables/freq_distribution_check.csv`, `freq_count_distribution.csv`, `sev_distribution_check.csv`, `sev_distribution_quantiles.csv`에 있다(`python -m src.distribution_check`). 음이항·로그정규 비교는 GLM에서만 했다.

### 분할 seed 점검
- {seed_note(polite=False)}
- 설정값은 seed 42의 train에서 고른 것을 그대로 썼는데, 그 train에는 다른 seed의 test 계약이 섞여 있어 XGBoost에 약간 유리하다. 무작위 분할끼리는 계약이 겹치므로 11번이 독립된 반복은 아니다. 손익 값은 가정 기반이다.

{seed_table()}

## 5. 한계와 위험
- **프랑스 데이터**: 한국의 계약·담보·제도·사고 처리와 직접 비교할 수 없다.
- **날짜 없음**: 시계열 백테스트가 불가능하다. 무작위 분할 성능은 미래 성능을 보장하지 않는다.
- **심도 꼬리**: 고액 사고가 손해액을 좌우하며 심도 모델의 설명력이 낮다. 꼬리 보정 계수는 train 합계 기준이다.
- **독립 가정**: 빈도와 심도의 곱셈 구조는 가정이다. 계약당 사고 건수가 많을수록 평균 심도가 높고(train, 절단 금액 기준 1건 {cc.iloc[0].mean_capped_amount:,.0f} → 3건 이상 {cc.iloc[2].mean_capped_amount:,.0f}), 예측 빈도와 예측 심도의 순위상관은 {r.indep.iloc[2]:.2f}이다.
- **BonusMalus**: 과거 사고 이력이 반영된 값이라 신계약 시점에 같은 방식으로 쓸 수 있는지 확인이 필요하다.
- 사고는 지급 기록이 있는 사고로 정의했다. 제외 항목: 사업비, 재보험, 이자수익, 위험 마진, 보험료, 담보 구분.

## 6. 공정성 점검
- 성별 컬럼이 없어 성별은 점검할 수 없다. 연령·인구밀도·지역 그룹별 실제/예상 손해액을 부트스트랩 구간과 함께 `reports/tables/fairness_notes.md`에 정리했다.
- 18~25세는 포트폴리오 노출의 {pct(y.exposure_share_portfolio)}지만 예상 손해액 상위 10% 구간 노출의 {pct(y.exposure_share_of_affected_top10)}를 차지한다. 연령 등 속성을 인수·요율 기준에 직접 쓰는 것은 규제·공정성 검토가 필요하다.

## 7. 재현
`python -m src.run_phase1` → `python -m src.frequency final` → `python -m src.severity final` → `python -m src.run_phase4` → `python -m src.simulate` → `python -m src.pipeline_selection` → `python -m src.cap_sensitivity` → `python -m src.distribution_check` → `python -m src.seed_check` → `python -m src.docs` (seed {config.SEED}). 단계별 안내는 README 참조.
"""


def readme(r: R) -> str:
    rec = r.scen.loc[r.rec]
    glm, unc, mono = r.fm.loc["poisson_glm"], r.mono.loc["unconstrained"], r.mono.loc["mono_bm"]
    ae = r.metric("pp_ae", "xgb_mono_bm")
    sev_x, sev_g = r.sv.loc["xgboost_gamma"], r.sv.loc["gamma_glm"]
    top10 = r.seg[r.seg.band >= 2]
    y = r.comp.loc["18-25"]
    cc = pd.read_csv(T / "indep_severity_by_claim_count_train.csv")
    return f"""# 자동차보험 사고 빈도·심도 분석

**사고 빈도와 심도를 분리해 예상 손해액(순보험료)을 모델링하고, 가정 기반 시뮬레이션으로 인수·요율 개선 방향을 제안한 프로젝트**입니다.

> **읽기 전 주의** 데이터는 프랑스 자동차 배상책임 보험 공개 데이터(freMTPL2)이며 한국 보험사 데이터가 아닙니다. 이 데이터에는 보험료가 없어 손해율을 관측할 수 없습니다. 이 문서의 손해율·손익 수치는 모두 **가정 기반 시뮬레이션 값**이며 예측이 아닙니다. 결과 수치는 코드 실행 결과(`reports/tables/`)에서 생성했습니다(`python -m src.docs`).

## 1. 문제 정의
{background(polite=True)}
- 질문: 사고 빈도와 사고당 심도를 따로 모델링하면 예상 손해액이 높은 구간을 어디까지 가려낼 수 있는가? 그 구간에 인수 거절·요율 인상을 적용하면 (가정하에) 손익이 얼마나 달라지는가?
- 현행 요율은 **단일 요율 + 민감도**로 둡니다. 위험비례 요율을 가정하면 세그먼트 손해율이 구조적으로 같아져 개선 여지를 볼 수 없으므로 단일 요율이어야 하고, 대신 현행 손해율·사업비·가격 탄력성·역선택·손해액 수준을 바꿔 가며 민감도를 봅니다.

## 2. 데이터
- freMTPL2freq(계약 {int(r.rows.loc['freq', 'n_rows']):,}건), freMTPL2sev(사고 {int(r.rows.loc['sev', 'n_rows']):,}행). OpenML에서 내려받습니다(`src/data_loader.py`).
- 처리: Exposure 상한 1, ClaimNb 상한 4. 빈도 모델은 전체 계약, 심도 모델은 ClaimNb = sev 행 수인 계약만 사용합니다. 사고의 정의는 **sev에 지급 기록이 있는 사고**이며, 기록이 없는 사고가 있는 계약 {int(r.recon.loc['freq_claims_but_no_sev', 'n_policies']):,}개는 모델의 사고로 세지 않습니다(`reports/tables/data_issues.md`).
- 분할: 계약 단위 무작위 80/20(seed {config.SEED}), train 내부 5-fold CV. train {int(r.split.loc['train', 'n_policies']):,} / test {int(r.split.loc['test', 'n_policies']):,}. 빈도·심도·부트스트랩이 같은 분할 파일을 씁니다. cap 임계값은 train에서만 산출합니다.

## 3. 방법
1. **빈도**: Poisson GLM(기준)과 XGBoost `count:poisson`(오프셋 log 노출). BonusMalus 단조 제약 모델을 채택했습니다.
2. **심도**: Gamma GLM(기준)과 XGBoost `reg:gamma`. 극단값 5가지 처리 방식을 같은 평가 타깃으로 비교한 뒤 train 상위 0.5%({r.caps[0.995]:,.0f}) 절단 + 꼬리 보정을 확정했습니다. 이 선택은 근거가 약합니다(5절).
3. **순보험료** = 빈도 × 심도. 같은 평가 지표(exposure 가중 deviance, 보정, lift, Lorenz/Gini)로 GLM과 비교하고 계약 단위 부트스트랩 1,000회로 95% 구간을 냅니다. 조합 전체는 선택 규칙을 먼저 적은 뒤 train 5-fold CV로 다시 비교했습니다(`src/pipeline_selection.py`, test 결과를 안 뒤에 작성한 규칙).
4. **해석·점검**: SHAP·PDP, 연령/밀도/지역 그룹 점검(`reports/tables/fairness_notes.md`), 빈도·심도 독립성 점검.
5. **시뮬레이션**: 단일 요율 P0를 두고, train 예측 순보험료율의 분위수로 나눈 구간에 인수 거절·요율 인상을 적용합니다. 모델 예상 손해액 기준과 실제 test 손해액 기준(부트스트랩 구간)을 모두 계산합니다. 모든 가정은 `reports/tables/p5_assumptions.csv`에 있습니다.

## 4. 결과 (test)
| 빈도 모델 | 평균 Poisson deviance | Gini | 실제/예상 건수 |
|---|---|---|---|
| Poisson GLM (기준) | {glm.mean_deviance_per_policy:.4f} | {glm.gini:.3f} | {glm.actual_over_expected:.3f} |
| XGBoost (제약 없음) | {unc.mean_deviance_per_policy:.4f} | {unc.gini:.3f} | {unc.actual_over_expected:.3f} |
| **XGBoost BonusMalus 단조 (채택)** | {mono.mean_deviance_per_policy:.4f} | {mono.gini:.3f} | {mono.actual_over_expected:.3f} |

- 제약 없는 XGBoost는 GLM보다 deviance가 낮고 Gini가 높습니다(차이 {r.interval(r.diff('freq_gini', 'xgb - glm'))}). BonusMalus 단조 제약으로 줄어드는 정확도는 작습니다(Gini {r.interval(r.diff('freq_gini', 'xgb_mono_bm - xgb'))}).
- **심도는 신호가 약합니다.** 상수 예측 대비 test deviance 감소는 원본 금액 기준 {pct(1 - sev_x.dev_raw_tail_scaled / r.null.dev_raw)}, 절단 금액 기준 {pct(1 - sev_x.dev_cap_p995 / r.null.dev_cap_p995)}이고, GLM({sev_g.dev_cap_p995:.3f})과 XGBoost({sev_x.dev_cap_p995:.3f})의 차이는 통계적으로 구분되지 않습니다.
- 순보험료 단계의 GLM과 XGBoost 순위 능력 차이도 구분되지 않습니다(Gini 차이 {r.interval(r.diff('pp_gini', 'xgb - glm'))}). 포트폴리오 실제/예상 손해액은 {ae.estimate:.2f}(95% 구간 {ae.ci_low:.2f}~{ae.ci_high:.2f})입니다.
- {ranking_note(polite=True)}
- {selection_note(polite=True)}
- {kept_note(polite=True)} 비교표는 [모델 카드](reports/model_card.md) 4절.
- 예상 순보험료율 상위 10% 구간은 노출의 {pct(top10.exposure_share.sum())}인데 **실제** 손해액의 {pct(top10.actual_loss_share.sum())}를 차지합니다.

![구간별 노출·손해액 비중](reports/figures/p5_segments.png)

### 가정 기반 시뮬레이션 (단일 요율, 현행 손해율 {pct(BASE['lr0'], 0)}, 사업비율 {pct(BASE['expense'], 0)}, 탄력성 {BASE['eps']}, 손익은 현행 보험료 대비 %)
| | 시나리오 | 유지 노출 | 손해율 변화(예상 기준) | 손익 변화(예상 기준) | 손익 변화(실제 손해액 기준, 95% 구간) |
|---|---|---|---|---|---|
{r.scen_row('R10_20', '**요율만**')}
{r.scen_row(r.rec, '거절+인상(조건부)')}
{r.scen_row('U5', '거절만')}

![시나리오별 효과](reports/figures/p5_scenarios.png)

### 효과는 현행 요율 가정에 크게 의존합니다
위 표는 현행 요율이 위험을 전혀 반영하지 않는다고(k=0) 가정한 값입니다. 총보험료를 같게 두고 현행 보험료가 (예상 손해액)^k에 비례한다고 바꾸면 다음과 같습니다(예상 기준 손익 변화 %, 각 칸은 현행 합산비율 105% / 95%, ε=1).

{reflection_table(r.reflect, [('R10_20', '요율만'), (r.rec, '거절+인상'), ('U5', '거절만')])}

![현행 요율의 위험 반영 정도에 따른 효과](reports/figures/p5_rate_reflection.png)

**제안**
- 먼저 현행 요율이 위험을 얼마나 반영하는지 확인해야 합니다(보험료 데이터 필요).
- 확인 전에는 **상위 10% 요율 +20%만** 적용하는 안을 권합니다. k 0~1, 합산비율 95·105%, ε ≤ 2 범위에서 손익 변화가 가장 낮아도 {sgn(r.reflect['min_within']['R10_20'])}%입니다(ε=4까지 늘리면 {sgn(r.reflect['min_high_eps']['R10_20'])}%).
- 현행 요율이 단일 요율에 가깝다고 확인되면 거절+인상 안을 검토합니다. 같은 범위에서 {sgn(r.reflect['min_within'][r.rec])}%까지 내려갈 수 있습니다.
- 거절+인상 안은 선정 규칙(유지 노출 90% 이상 등)으로 골랐지만, 90%는 임의값이고 부트스트랩 조건은 거르는 역할을 하지 못했습니다. 1쪽 제안서: [`reports/proposal.md`](reports/proposal.md).

## 5. 한계
- **test가 완전히 독립적이지 않습니다**: 심도 극단값 처리(상위 0.5% 절단)는 test 성적을 함께 본 뒤 확정했습니다. train CV의 원본 금액 기준으로는 절단하지 않는 편이 낫습니다(XGBoost deviance {r.sv_cv.loc[('none', 'xgboost_gamma'), 'dev_raw_tail_scaled']:.3f} 대 {r.sv_cv.loc[('cap_p995', 'xgboost_gamma'), 'dev_raw_tail_scaled']:.3f}). 상세는 [모델 카드](reports/model_card.md) 3절.
- {cap_check(polite=True)}
- {seed_note(polite=True)} 표는 [모델 카드](reports/model_card.md) 4절.
- {frequency_distribution_note(polite=True)}
- {severity_distribution_note(polite=True)}
- **현행 요율을 모릅니다**: 시뮬레이션 효과의 크기와 시나리오 순위가 이 가정에 좌우됩니다.
- **신뢰구간의 범위**: 부트스트랩 구간은 test 표본 변동만 담고, 모델 학습과 가정의 불확실성은 포함하지 않습니다.
- **프랑스 데이터**: 한국 계약·제도와 직접 비교할 수 없습니다.
- **날짜 컬럼이 없습니다**: 시계열 백테스트가 불가능하고, 무작위 분할 성능은 미래 성능을 보장하지 않습니다.
- **빈도·심도 독립(곱셈 구조)은 가정**입니다. 계약당 사고 건수가 많을수록 평균 심도가 높습니다(train, 절단 금액 기준 1건 {cc.iloc[0].mean_capped_amount:,.0f} → 3건 이상 {cc.iloc[2].mean_capped_amount:,.0f}).
- 사고는 "지급 기록이 있는 사고"로 정의했습니다. 제외 항목: 사업비(고정비), 재보험, 이자수익, 위험 마진, 보험료, 담보 구분.
- BonusMalus는 과거 사고 이력이 반영된 값이라 신계약 시점 사용 가능 여부를 확인해야 합니다.
- **공정성**: 18~25세는 포트폴리오 노출의 {pct(y.exposure_share_portfolio)}지만 조치 대상(상위 10%) 노출의 {pct(y.exposure_share_of_affected_top10)}입니다. 연령 등 속성을 직접 기준으로 쓰려면 규제·공정성 검토가 필요합니다.
- 시뮬레이션 결과는 가정에서 나온 값이며 예측이 아닙니다.

## 6. 이 데이터로 알 수 없는 것
- 현행 보험료, 손해율, 사업비.
- 가격 탄력성, 역선택, 경쟁사 반응, 재계약(동태) 효과.
- 시간에 따른 변화와 미래 성능.
- 지급 기록이 없는 사고의 종결 사유(무지급·미종결 등), 담보별 손해, 사고 정의와 통화 단위(출처 문서 확인 필요).
- 한국 계약에서의 성능.

## 7. 한국 계약에 적용하려면 필요한 데이터
- 계약·사고 단위의 **날짜**(계약일, 사고일, 지급일)와 보험료(경과보험료·미경과 포함): 시계열 검증과 관측 손해율 산출.
- 담보별(대인·대물·자차·자손 등) 사고 건수·지급액, 미결 추정액(case reserve), 사고 종결 상태.
- 한국의 요율 변수(운전자 연령 범위, 차종·차량가액, 할인할증 등급, 운행 특성 등)와 사용 가능 변수에 대한 규제 확인.
- 해지·갱신 이력과 요율 변경 이력: 가격 탄력성·역선택 추정.
- 사업비, 재보험, 투자수익 정보: 손익 시뮬레이션의 가정 대체.

## 8. 실행 방법
Python 3.11. 모든 명령은 프로젝트 루트에서 실행합니다.

```powershell
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
pytest -q                                  # 데이터가 없으면 DB가 필요한 테스트는 건너뜁니다
streamlit run app/streamlit_app.py         # reports/의 결과 파일만 읽으므로 데이터 없이도 실행됩니다
```

전체 재현 순서(원본 데이터 다운로드와 학습 포함, 시드 {config.SEED}):

```powershell
python -m src.run_phase1          # 적재, 검증, 분할, EDA
python -m src.frequency tune      # 빈도 모델 튜닝(오래 걸림)
python -m src.frequency final
python -m src.frequency_report
python -m src.severity tune       # 심도 모델 튜닝
python -m src.severity final
python -m src.severity_report
python -m src.run_phase4          # 순보험료, 단조 제약, SHAP/PDP, 공정성, 부트스트랩
python -m src.simulate            # 시나리오 시뮬레이션
python -m src.pipeline_selection  # train CV로 순보험료 조합 비교(약 10분)
python -m src.cap_sensitivity     # 심도 처리를 바꿨을 때 제안이 유지되는지
python -m src.distribution_check  # 빈도·심도 분포를 다른 분포와 비교
python -m src.seed_check          # 다른 분할 seed에서도 결론이 같은지
python -m src.proposal            # reports/proposal.md
python -m src.docs                # README.md, reports/model_card.md
```

Docker: `docker build -t motor-insurance-freq-sev .` 후 `docker run -p 8501:8501 motor-insurance-freq-sev`.

## 9. 폴더 구조
`data/raw`, `data/processed`(둘 다 git 제외), `sql/`(DuckDB 분석 쿼리), `src/`(재사용 모듈), `notebooks/`(탐색용), `app/`(Streamlit), `tests/`, `reports/{{figures,tables}}`.
주요 산출물: [제안서](reports/proposal.md) · [모델 카드](reports/model_card.md) · [데이터 이슈](reports/tables/data_issues.md) · [공정성 점검](reports/tables/fairness_notes.md).
"""


def main() -> None:
    r = R()
    (config.ROOT / "README.md").write_text(readme(r), encoding="utf-8", newline="\n")
    (config.ROOT / "reports" / "model_card.md").write_text(model_card(r), encoding="utf-8", newline="\n")
    print("wrote README.md and reports/model_card.md")


if __name__ == "__main__":
    main()
