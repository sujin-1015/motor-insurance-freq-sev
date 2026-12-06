"""Generate reports/tables/data_issues.md from the Phase 1 CSV tables (no hand-typed numbers).

    python -m src.make_data_issues
"""
from __future__ import annotations

import pandas as pd

from src import config

T = config.TABLES_DIR


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(T / f"{name}.csv")


def n(x, d=0) -> str:
    return f"{x:,.{d}f}"


def main() -> None:
    rows = rd("dq_row_counts").set_index("tbl")
    ex = rd("dq_exposure_summary").iloc[0]
    tot = rd("dq_totals_reconciliation").iloc[0]
    rec = rd("dq_freq_vs_sev_reconciliation").set_index("status")
    imp = rd("eda_cleaning_impact").set_index("rule")
    var = rd("eda_frequency_under_cleaning_variants_train")
    sevonly = rd("eda_sev_only_idpol").iloc[0]
    amt = rd("dq_claim_amount_summary").iloc[0]
    top = rd("dq_claim_amount_top_share").set_index("top_n_claims")
    ext = rd("dq_extreme_values_counts").iloc[0]
    q = rd("eda_severity_quantiles_train").iloc[0]
    band = rd("eda_claims_without_sev_by_exposure_band").set_index("exposure_band")
    rep = rd("dq_claim_amount_repeated_values").iloc[0]
    numsum = rd("dq_numeric_summary").set_index("variable")
    cn = rd("dq_claimnb_distribution")

    def rc(s, col):
        return rec.loc[s, col] if s in rec.index else 0

    fa, fb, fc, fd = (var.iloc[i]["frequency"] for i in range(4))
    out = f"""# 데이터 이슈 점검과 처리 기준 (Phase 1)

> 이 문서는 `python -m src.make_data_issues`로 `reports/tables/*.csv`에서 생성됩니다. 모든 수치는 코드 실행 결과입니다.
> 불일치 계약 처리는 확정되었고(3절), 나머지 항목은 제안입니다. 임계값(cap 분위수, 구간 경계)은 train 데이터로만 산출합니다.
> 데이터는 프랑스 자동차 배상책임 보험 공개 데이터(freMTPL2)입니다.

## 1. 기본 현황
- 계약(freq): {n(rows.loc['freq','n_rows'])}행, 고유 IDpol {n(rows.loc['freq','n_distinct_idpol'])}. 결측값 없음(`dq_null_counts`).
- 사고(sev): {n(rows.loc['sev','n_rows'])}행, 고유 IDpol {n(rows.loc['sev','n_distinct_idpol'])} (한 계약에 여러 사고 가능).
- 총 노출 {n(ex['total_exposure'], 1)}년, freq의 ClaimNb 합계 {n(tot['total_claimnb_freq'])}건, sev 행 수 {n(tot['total_sev_rows'])}건.

## 2. 이슈별 점검 결과와 처리 기준(제안)

| # | 이슈 | 점검 결과 | 처리 기준(제안) | 이유 |
|---|---|---|---|---|
| 1 | Exposure > 1 | {n(ex['n_exposure_gt_1'])}개 계약(최대 {ex['max_exposure']:.2f}), 이 중 사고 있는 계약 {n(ex['n_exposure_gt_1_with_claims'])}개. 초과분 합계 {n(ex['excess_exposure_over_1'], 1)}년 | Exposure를 1로 cap (계약 유지) | 1년을 넘는 노출은 이상값으로 간주(원인은 데이터로 알 수 없음). 계약을 지우면 사고 정보가 사라지므로 cap |
| 2 | ClaimNb 극단 | ClaimNb > 4인 계약 {n(tot['n_policies_claimnb_gt_4'])}개(최대 {n(cn['ClaimNb'].max())}건). cap 시 사고 {n(imp.loc['claimnb_cap_4','claims_removed'])}건 감소(전체 {n(tot['total_claimnb_freq'])}건 중) | ClaimNb를 4로 cap | 소수 계약이 Poisson 적합을 왜곡하는 것을 방지 |
| 3 | 사고 건수 불일치 | 아래 3절 참조 | 빈도: 전체 계약 사용 / 심도: 건수 일치 계약만 (확정) | 단순 제외 시 빈도 편향 발생 |
| 4 | sev에만 있는 IDpol | {n(sevonly['n_idpol'])}개 IDpol, {n(sevonly['n_sev_rows'])}행, 금액 합계 {n(sevonly['total_amount'])} | 심도 모델에서 제외 | 계약 변수와 연결 불가 |
| 5 | ClaimAmount 극단값 | 최대 {n(amt['max_amount'], 2)}. 상위 1건이 전체 금액의 {top.loc[1,'share_of_total']*100:.1f}%, 상위 {n(1000)}건({1000/amt['n_claims']*100:.1f}% 건)이 {top.loc[1000,'share_of_total']*100:.1f}% | Phase 1에서는 처리하지 않음. Phase 3에서 처리 방식별 민감도 비교 | cap 기준은 train 분위수로만 정함. train(건수·금액 일치 계약) p99 {n(q['p99'])}, p99.5 {n(q['p995'])}, p99.9 {n(q['p999'])} |
| 6 | 짧은 노출 | 노출 구간별 빈도 편차 큼(`dq_short_exposure_with_claims`) | 유지 | Poisson offset(log Exposure)이 노출 차이를 반영. 매우 짧은 노출의 빈도는 불안정함을 한계로 기록 |
| 7 | 변수 꼬리값 | VehAge > 30: {n(ext['n_vehage_gt_30'])}개(최대 {n(numsum.loc['VehAge','max'])}), DrivAge > 90: {n(ext['n_drivage_gt_90'])}개, BonusMalus > 150: {n(ext['n_bonusmalus_gt_150'])}개, Density 최대 {n(numsum.loc['Density','max'])} | Phase 2에서 train 기준으로 구간화·top-coding 결정 | 모델 입력 설계 단계의 결정 사항 |
| 8 | 문자열 표기 | OpenML 원본의 VehGas 값에 따옴표가 포함됨 | 적재 시 따옴표 제거 | 표기 정리일 뿐 값은 동일 |

## 3. ClaimNb와 sev 건수 불일치

| 상태 | 계약 수 | ClaimNb 합 | sev 행 수 |
|---|---|---|---|
""" + "\n".join(
        f"| {s} | {n(r['n_policies'])} | {n(r['sum_claimnb']) if pd.notna(r['sum_claimnb']) else '-'} | {n(r['sum_sev_rows'])} |"
        for s, r in rec.iterrows()
    ) + f"""

- 사고가 있는 계약 {n(tot['n_policies_with_claims'])}개 중 **sev 기록이 없는 계약이 {n(rc('freq_claims_but_no_sev','n_policies'))}개**({n(rc('freq_claims_but_no_sev','sum_claimnb'))}건)입니다. 이 데이터만으로는 원인(무지급 종결, 미종결 등)을 알 수 없습니다.
- 이 계약들은 짧은 노출에 몰려 있습니다: sev 기록이 없는 비율은 노출 <0.25 구간 {band.loc['<0.25','pct_without_sev']:.1f}%, 0.25-0.75 구간 {band.loc['0.25-0.75','pct_without_sev']:.1f}%, ≥0.75 구간 {band.loc['>=0.75','pct_without_sev']:.1f}%.
- **"불일치 계약을 모두 제외"를 빈도 데이터에 적용하면** 사고 있는 계약만 빠지고 무사고 계약은 남는 선택 편향이 생겨 train 전체 빈도가 {fb:.4f} → {fc:.4f}로 낮아집니다.

train 기준 전체 사고 빈도(연간):

| 규칙 | 계약 수 | 노출 | 사고 | 빈도 |
|---|---|---|---|---|
""" + "\n".join(
        f"| {r['variant']} | {n(r['n_policies'])} | {n(r['exposure'], 1)} | {n(r['claims'])} | {r['frequency']:.4f} |"
        for _, r in var.iterrows()
    ) + f"""

### 확정된 처리 기준
- **빈도 모델**: 불일치 계약을 제외하지 않고 모든 계약을 사용(Exposure·ClaimNb cap만 적용).
- **심도 모델**: ClaimNb = sev 행 수인 계약만 사용.
- **사고의 정의(확정 b)**: 사고 = sev에 지급 기록이 있는 사고. 빈도 타깃은 `LEAST(sev_n, 4)`(train 빈도 {fd:.4f}), 심도는 건당 ClaimAmount. 빈도와 심도의 정의가 일치합니다. 대신 sev 기록이 없는 사고({n(rc('freq_claims_but_no_sev','sum_claimnb'))}건)는 모델의 사고로 세지 않으므로 순보험료는 "지급 기록이 있는 사고 기준"입니다.

## 4. 한계
- 날짜 컬럼이 없어 시계열 백테스트가 불가능합니다.
- 보험료가 없어 관측 손해율을 계산할 수 없습니다.
- 통화 단위와 사고 정의(무지급·미종결 포함 여부)는 데이터 출처 문서로 확인이 필요합니다.
- ClaimAmount에는 같은 금액이 반복되는 구간이 있습니다(최빈 금액 {n(rep['ClaimAmount'], 2)}이 {n(rep['n_claims'])}건). 원인은 이 데이터만으로 알 수 없습니다.
"""
    (T / "data_issues.md").write_text(out, encoding="utf-8")
    print("written", T / "data_issues.md")


if __name__ == "__main__":
    main()
