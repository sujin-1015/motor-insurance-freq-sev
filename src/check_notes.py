"""Sentences and tables about the distribution and split-seed checks, generated from reports/tables/*.csv.

Used by src/proposal.py and src/docs.py. Directions stated in a sentence are guarded with `require`.
"""
from __future__ import annotations

import pandas as pd

from src import config

T = config.TABLES_DIR


def require(condition: bool, message: str) -> None:
    """The generated sentences state directions; stop instead of printing a sentence the numbers no longer support."""
    if not condition:
        raise ValueError(f"document wording is out of date: {message}")


def _end(polite: bool):
    return lambda p, f: p if polite else f


def frequency_distribution_note(polite: bool) -> str:
    f = pd.read_csv(T / "freq_distribution_check.csv").set_index(["item", "model"])
    disp = f.loc[("pearson_dispersion", "poisson_glm_in_sample")].value
    ll = f.loc[("diff_oof_loglik_glm", "nb - poisson")]
    gini = f.loc[("diff_oof_gini", "nb - poisson")]
    dev = f.loc[("diff_oof_poisson_deviance", "nb - poisson")]
    require(disp > 1 and ll.ci_low > 0 and gini.ci_low > 0 and abs(gini.value) < 0.001 and dev.ci_low <= 0 <= dev.ci_high,
            "negative binomial comparison")
    end = _end(polite)
    return (f"**빈도 분포(Poisson)**: 분산이 평균보다 {end('큽니다', '크다')}(Pearson 산포 {disp:.2f}, 1이면 Poisson). "
            f"음이항(NB2)은 train CV 로그우도가 더 높{end('습니다', '다')}(계약당 {ll.value:+.5f} [{ll.ci_low:+.5f}, {ll.ci_high:+.5f}]). "
            f"따라서 Poisson GLM 계수의 신뢰구간은 실제보다 좁{end('습니다', '다')}(표준오차 약 {disp ** 0.5:.1f}배). "
            f"평균 예측은 거의 같{end('습니다', '다')}(Poisson deviance 차이 {dev.value:+.5f}, Gini {gini.value:+.4f} [{gini.ci_low:+.4f}, {gini.ci_high:+.4f}]). "
            f"미리 적은 교체 기준(Gini 차이 구간이 0을 제외)은 형식상 충족하지만, 기준에 최소 효과 크기를 두지 않은 탓이고 크기가 작아 기준 GLM을 바꾸지 않았{end('습니다', '다')}. "
            f"이 프로젝트의 부트스트랩 구간은 Poisson 분산 가정을 쓰지 않{end('습니다', '는다')}.")


def severity_distribution_note(polite: bool) -> str:
    s = pd.read_csv(T / "sev_distribution_check.csv").set_index("distribution")
    q = pd.read_csv(T / "sev_distribution_quantiles.csv").iloc[0]
    ln, ig = s.loc["lognormal"], s.loc["inverse_gaussian"]
    require(ln.diff_loglik_vs_gamma_lo > 0 and ig.diff_loglik_vs_gamma_lo <= 0 <= ig.diff_loglik_vs_gamma_hi,
            "log-likelihood ranking")
    require(ln.diff_pp_dev_vs_gamma_lo > 0 and ln.diff_pp_gini_vs_gamma_lo <= 0 <= ln.diff_pp_gini_vs_gamma_hi
            and ig.diff_pp_dev_vs_gamma_lo <= 0 <= ig.diff_pp_dev_vs_gamma_hi, "pure-premium comparison")
    end = _end(polite)
    return (f"**심도 분포(Gamma)**: train 청구의 {100 * q.top4_repeated_amount_share:.1f}%가 네 개의 고정 금액({q.top4_repeated_amounts.replace(';', ',')})이라 "
            f"연속분포 하나로는 모양이 잘 맞지 않{end('습니다', '는다')}. 분포 적합(원본 금액 CV 로그우도)은 로그정규가 Gamma보다 낫{end('습니다', '다')}"
            f"(청구당 {ln.diff_loglik_vs_gamma:+.3f} [{ln.diff_loglik_vs_gamma_lo:+.3f}, {ln.diff_loglik_vs_gamma_hi:+.3f}]). "
            f"그러나 순보험료 예측에서는 로그정규가 더 나쁘고(Tweedie deviance {ln.diff_pp_dev_vs_gamma:+.2f} [{ln.diff_pp_dev_vs_gamma_lo:+.2f}, {ln.diff_pp_dev_vs_gamma_hi:+.2f}], "
            f"Gini는 구분 안 됨), 역가우스는 Gamma와 구분되지 않아 Gamma를 유지했{end('습니다', '다')}.")


def seed_stats() -> dict:
    s = pd.read_csv(T / "seed_check.csv").set_index("seed")
    n = len(s)
    freq = int((s.freq_gini_mono > s.freq_gini_glm).sum())
    r_pos = int((s.R10_20_worst_profit_pct > 0).sum())
    d = s.pp_gini_mono_x_xgb - s.pp_gini_glm_x_glm
    c = s.pp_gini_mono_x_xgb - s.pp_gini_mono_x_const
    return {"table": s, "n": n, "freq": freq, "r_pos": r_pos, "pp_up": int((d > 0).sum()), "pp_mean": float(d.mean()),
            "sev_up": int((c > 0).sum()), "sev_mean": float(c.mean()),
            "c2_neg": int((s.C2_worst_profit_pct < 0).sum()), "picked": s.rule_selected.value_counts(),
            "rank42": int(s.pp_gini_mono_x_xgb.rank().loc[config.SEED])}


def _verdict(up: int, n: int, polite: bool) -> str:
    need = n - 2       # "at least 9 of 11"
    if up >= need:
        return "앞선다고 할 수 있" + ("습니다" if polite else "다")
    if n - up >= need:
        return "뒤진다고 할 수 있" + ("습니다" if polite else "다")
    return "어느 쪽이 낫다고 할 수 없" + ("습니다" if polite else "다")


def seed_note(polite: bool) -> str:
    x = seed_stats()
    s, n = x["table"], x["n"]
    require(x["freq"] == n and x["r_pos"] == n, "conclusions that held in every seed")
    picked = ", ".join(f"`{k}` {v}회" for k, v in x["picked"].items())
    end = _end(polite)
    rank = f"{n}개 중 가장 낮은 값" if x["rank42"] == 1 else f"낮은 쪽에서 {x['rank42']}번째"
    return (f"**분할 seed {n}개**(42 포함, 설정값은 고정하고 재학습): 단조 XGBoost 빈도는 {n}번 모두 GLM보다 Gini가 높았고, "
            f"`R10_20`의 가정 기반 손익 최악값은 {n}번 모두 양수였{end('습니다', '다')}({s.R10_20_worst_profit_pct.min():+.1f}~{s.R10_20_worst_profit_pct.max():+.1f}%). "
            f"순보험료 Gini는 분할에 따라 크게 달라{end('집니다', '진다')}(채택 모델 {s.pp_gini_mono_x_xgb.min():.3f}~{s.pp_gini_mono_x_xgb.max():.3f}; "
            f"seed 42는 {rank}). 채택 모델이 GLM×GLM보다 높은 경우는 {x['pp_up']}번(평균 차이 {x['pp_mean']:+.3f})으로 "
            f"{_verdict(x['pp_up'], n, polite)}. XGBoost 심도가 상수 심도보다 높은 경우는 {x['sev_up']}번(평균 {x['sev_mean']:+.3f})으로 "
            f"{_verdict(x['sev_up'], n, polite)}. `C2`의 최악값은 {x['c2_neg']}번 음수였고, 시나리오 선정 규칙이 고른 안은 {picked}였{end('습니다', '다')}. 다만 `C2`를 권하는 조건인 단일 요율(k=0)에서는 `C2`의 손익 변화(예상 기준)가 "
            f"{n}번 모두 {s.C2_exp_profit_pct.min():+.1f}~{s.C2_exp_profit_pct.max():+.1f}%였{end('습니다', '다')}.")


def seed_note_short() -> str:
    x = seed_stats()
    s, n = x["table"], x["n"]
    seed_note(polite=False)      # run its guards
    return (f"분할 seed {n}개로 다시 학습해도 `R10_20`의 손익 최악값은 모두 양수였다({s.R10_20_worst_profit_pct.min():+.1f}~"
            f"{s.R10_20_worst_profit_pct.max():+.1f}%). `C2`는 단일 요율(k=0)에서는 {s.C2_exp_profit_pct.min():+.1f}~{s.C2_exp_profit_pct.max():+.1f}%지만 {x['c2_neg']}번에서 최악값이 음수였고 규칙이 고르는 안도 바뀌었다. "
            f"순보험료 Gini는 분할에 따라 {s.pp_gini_mono_x_xgb.min():.2f}~{s.pp_gini_mono_x_xgb.max():.2f}로 달라, 이 문서의 test(seed 42) 값 하나를 크게 믿으면 안 된다.")


def seed_table() -> str:
    s = seed_stats()["table"]
    head = ("| seed | 빈도 Gini GLM | 빈도 Gini 단조 | 순보험료 Gini GLM×GLM | 채택 | 단조×상수 | 상위 10% 실제 손해액 비중 | R10_20 최악 | C2 최악 | 규칙이 고른 안 |\n"
            "|---|---|---|---|---|---|---|---|---|---|")
    rows = "\n".join(
        f"| {i} | {r.freq_gini_glm:.3f} | {r.freq_gini_mono:.3f} | {r.pp_gini_glm_x_glm:.3f} | {r.pp_gini_mono_x_xgb:.3f} | "
        f"{r.pp_gini_mono_x_const:.3f} | {100 * r.top10_actual_loss_share:.1f}% | {r.R10_20_worst_profit_pct:+.1f}% | {r.C2_worst_profit_pct:+.1f}% | {r.rule_selected} |"
        for i, r in s.iterrows())
    return head + "\n" + rows
