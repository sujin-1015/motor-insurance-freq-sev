# 자동차보험 사고 빈도·심도 분석 (motor-insurance-freq-sev)

## 프로젝트 정의
- 중심: **예상 손해액(순보험료) 모델링 + 가정 기반 시뮬레이션**. "관측 손해율"을 분석하는 프로젝트가 아니다.
- 주제: 사고 빈도와 심도를 분리해 순보험료(빈도 × 심도)를 산출하고, 예상 손해액이 높은 리스크 구간을 찾아 인수·요율 개선 방향을 시뮬레이션으로 제안한다.
- 이 데이터에는 보험료가 없으므로 손해율은 관측할 수 없다. 손해율·손익 수치는 모두 "가정 기반 시뮬레이션 값"이라고 표기한다.
- README·제안서의 국내 배경 수치(손해율·합산비율 등)는 `src/proposal.py`의 `background()`에 있다(2026-12-07 사용자 요청으로 금융감독원 발표를 확인해 입력). 출처 링크 없는 숫자는 넣지 않고, 임의로 채우지 않는다.

## 작업 원칙
1. 데이터는 **프랑스 자동차 배상책임 보험 공개 데이터**(freMTPL2freq, freMTPL2sev)다. 한국 보험사 실제 데이터처럼 표현하지 않는다.
2. 결과 수치는 **코드를 실행해서 얻은 값만** 쓴다. 추정하거나 지어내지 않는다. 문서의 수치는 `reports/tables/`의 파일에서 생성한다(손으로 옮겨 적지 않는다). 제안서·README·모델 카드는 `python -m src.proposal`, `python -m src.docs`가 생성하므로 문서를 고치려면 스크립트를 고친다.
3. 랜덤 시드는 **42**. 빈도·심도 모델은 **같은 train/test 분할**(`data/processed/split_ids.parquet`)을 쓴다.
4. 분석 쿼리는 **DuckDB + SQL**(`sql/`)로 작성한다.
5. 노트북은 탐색용으로만 쓰고, 재사용 로직은 `src/`의 `.py` 모듈로 둔다.
6. 산출물은 `reports/`(figures, tables, 최종 제안서, 모델 카드)에 저장한다.
7. **각 Phase가 끝나면 3줄 이내로 요약하고, 다음 Phase 전에 멈춘다.**
8. 모델 비교는 항상 기준 모델(GLM)과 **같은 평가 지표·같은 분할**로 한다.
9. test set은 모델과 변수 선택이 끝난 뒤 최종 평가에만 쓴다. 전처리 기준(cap 임계값, 구간 경계, 인코딩)은 train에서만 산출한다.
10. 보험료·손해율 관련 수치는 항상 "가정 기반"이라고 표기한다.
11. Phase마다 의미 단위로 커밋하고, 끝나면 `phase-N-done` 태그를 붙인다.
12. 문서는 한국어, 코드와 변수명은 영어.

## 확정된 의사결정
| 항목 | 결정 |
|---|---|
| 현행 보험료 | **단일 요율 + 민감도**. 위험비례 요율을 가정하면 세그먼트 손해율이 구조적으로 같아지므로 단일 요율이어야 한다는 점을 README에 한 줄 적는다. |
| 데이터 처리(확정, Phase 1 검토 후) | Exposure cap 1, ClaimNb cap 4. **빈도 모델은 전체 계약 사용**(불일치 계약을 제외하지 않음: 제외 시 사고 계약만 빠져 빈도가 편향됨). **심도 모델은 ClaimNb = sev 행 수인 계약만** 사용. sev에만 있는 IDpol 6개는 심도에서도 제외. |
| 사고 정의(확정 b) | **사고 = sev에 지급 기록이 있는 사고.** 빈도 타깃은 `LEAST(sev_n, 4)`(뷰 `policy_clean.claim_count_c`), 심도 타깃은 건당 ClaimAmount. 빈도와 심도의 정의가 일치하므로 순보험료는 "지급 기록이 있는 사고 기준"이다. sev 기록이 없는 사고(ClaimNb>0인데 sev 없음, 9,116개 계약)는 모델의 사고로 세지 않으며, 이 점을 README 한계에 쓴다. ClaimNb는 모델 타깃에 쓰지 않는다(점검용). |
| 심도 설정(확정, Phase 3 검토 후) | **학습 타깃은 train p99.5 cap + 꼬리 보정 계수**(train에서 `Σ원본 사고금액 / Σ예측`으로 산출, `reports/tables/sev_model_comparison.csv`의 `tail_scale` 열). 순보험료(Phase 4)에는 보정 후 심도를 쓴다. 기준 모델(Gamma GLM)과 XGBoost를 모두 유지하며 같은 평가 지표·같은 분할로 비교한다. 예측값은 `data/processed/sev_predictions.parquet`의 `mu_*_cap_p995` 열. |
| 순보험료 모델(확정, Phase 4 검토 후) | **Phase 5 시뮬레이션은 XGBoost BonusMalus 단조 모델**을 쓴다: 빈도 = `mu_freq_mono_bm`(`data/processed/monotone_predictions.parquet`) × 심도 = `sev_xgb_scaled`(cap p99.5 + 꼬리 보정, `premium_predictions.parquet`). 이유: BonusMalus 효과를 업무적으로 설명할 수 있고 정확도 손실이 작다(빈도 Gini −0.013, 순보험료 Gini −0.018, 신뢰구간은 `reports/tables/bootstrap_ci.csv`). GLM×GLM과 제약 없는 XGBoost는 벤치마크로 유지한다. DrivAge 단조 제약은 채택하지 않는다. |
| 심도 모델 유지(2026-12-31 확정) | **XGBoost 심도를 유지한다.** train CV 선택 규칙(`src/pipeline_selection.py`, `reports/tables/pipeline_selection.csv`)은 단조 빈도 × 상수 심도를 고르지만 따르지 않는다. 이유: 빈도·심도를 나눠 사고당 금액을 보는 것이 분석 목적이고, 상수 심도로 바꿔도 순위 성능이 나아지지 않으며, 절단 청구액 예측에서는 심도 모델이 상수보다 낫다. **XGBoost가 Gamma GLM이나 상수보다 순위 성능이 좋아서 골랐다고 쓰지 않는다**(근거 없음). GLM 심도로의 교체는 test 점수를 보고 갈아타는 것이 되므로 하지 않는다. |
| 시뮬레이션 제안(근거 점검 후 수정) | **우선 제안은 요율만 조정(R10_20)**, 거절+인상(C2)은 현행 요율이 단일 요율에 가까울 때만. 현행 요율의 위험 반영 정도 k를 민감도에 반드시 포함한다(`reports/tables/p5_rate_reflection.csv`). |
| 알려진 약점 | 심도 cap p99.5는 test 성적을 본 뒤 확정했고, train CV 원본 금액 기준으로는 cap 없음이 낫다. 문서에 "test는 최종 평가에만 사용"이라고 쓰지 않는다. |
| 분할 | 무작위 80/20 + train 내부 5-fold CV (seed 42) |
| 모노토닉 | BonusMalus만 적용. DrivAge는 EDA 후 결정(U자형이면 제약하지 않는다). |
| GitHub | private으로 시작, 마감 때 공개 여부 결정. 저장소 이름 `motor-insurance-freq-sev` |
| 제안서 | Markdown 우선, 시간이 남으면 PDF 내보내기 |
| Streamlit | 로컬 + Docker 먼저, 마감 때 Community Cloud 배포는 시간이 되면 시도 |
| 선택 Phase | A(PSI)만, 필수 Phase 완료 후 시간이 남으면. **B(생성형 AI)는 하지 않는다.** |
| 환경 | Python 3.11, venv(`.venv/`), 초기 requirements는 느슨하게, Phase 6에서 고정 |

## 일정 (하루 12시간 기준)
필수 Phase 합계 약 61시간 → 약 5일, 검토·멈춤 대기와 재작업 버퍼를 포함해 6~7일 목표.

| Phase | 예상 |
|---|---|
| 0 환경 | 2h |
| 1 적재·검증·EDA | 8h |
| 2 빈도 모델 | 10h |
| 3 심도 모델 | 8h |
| 4 순보험료·검증 패키지 | 14h |
| 5 시뮬레이션·제안서 | 7h |
| 6 마감 | 12h |
| 선택 A (PSI) | 3~4h |

**일정이 밀릴 때 줄이는 순서**: ① Dockerfile·GitHub Actions → ② Tweedie 비교 → ③ 부트스트랩 반복 수 → ④ PDP 변수 수.
**Phase 2~5(모델·해석·제안서)는 줄이지 않는다.**

## 데이터 누수·평가 설계 규칙
- 분할은 계약(IDpol) 단위로 한 번만 하고 빈도·심도·부트스트랩이 같은 파일을 쓴다.
- 튜닝과 early stopping은 train 내부 CV로 한다. test는 모델 확정 후 최종 1회.
- 심도 모델에 ClaimNb를 변수로 넣지 않는다. Exposure는 빈도의 오프셋일 뿐 변수로 쓰지 않는다.
- 극단값 cap은 훈련 타깃에만 적용하고, 평가 타깃은 고정해서 처리 방식끼리 같은 잣대로 비교한다.
- 시뮬레이션은 test 예측으로만 한다(학습 데이터 예측은 과대 평가).
- BonusMalus는 과거 사고 이력이 반영된 값이다. 신계약 시점 사용 가능 여부를 한계에 적는다.

## 한계로 반드시 명시할 것
- 프랑스 데이터: 한국 계약·제도와 직접 비교 불가.
- **날짜 컬럼이 없다**: 시계열 백테스트 불가. 무작위 분할 평가는 미래 성능을 보장하지 않는다.
- 빈도·심도 독립 가정(곱셈 구조)은 가정이며 점검한다.
- 제외 항목: 사업비, 재보험, 이자수익, 위험 마진, 보험료, 담보 구분.
- 시뮬레이션 결과는 가정에서 나온 값이며 예측이 아니다.

## 폴더 구조
`data/raw`, `data/processed`(둘 다 git 제외), `sql/`, `src/`, `notebooks/`, `app/`, `tests/`, `reports/{figures,tables}`
