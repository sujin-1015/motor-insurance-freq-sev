"""Headless smoke test of the Streamlit app (uses only committed reports/ files)."""
from __future__ import annotations

import pandas as pd
import pytest

from src import config

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(config.ROOT / "app" / "streamlit_app.py")


def _run():
    at = st_testing.AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def test_app_renders_without_exceptions():
    at = _run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 6
    assert any("가정 기반" in w.value for w in at.warning)


def test_default_scenario_is_rate_only_and_matches_committed_table():
    at = _run()
    sc = pd.read_csv(config.TABLES_DIR / "p5_scenarios_base.csv").set_index("scenario")
    assert at.session_state["preset"] == "R10_20"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["손익 변화 (예상 기준)"] == f"{sc.loc['R10_20', 'exp_d_profit_pct_of_base_premium']:+.1f}%"
    assert any("부트스트랩" in s.value for s in at.success)


def test_rate_reflection_slider_reproduces_committed_value():
    at = _run()
    at.selectbox(key="preset").select("C2").run()
    at.slider(key="k").set_value(1.0).run()
    assert not at.exception
    r = pd.read_csv(config.TABLES_DIR / "p5_rate_reflection.csv")
    row = r[(r.scenario == "C2") & (r.lr0 == 0.85) & (r.k == 1.0) & (r.eps == 1.0) & (r.basis == "expected")].iloc[0]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["손익 변화 (예상 기준)"] == f"{row.d_profit_pct_of_base_premium:+.1f}%"
    assert not at.success, "bootstrap interval only applies to k = 0"


def test_changing_preset_updates_sliders_and_results():
    at = _run()
    at.selectbox(key="preset").select("U3").run()
    assert not at.exception
    assert at.session_state["decl4"] is True and at.session_state["decl0"] is False
    sc = pd.read_csv(config.TABLES_DIR / "p5_scenarios_base.csv").set_index("scenario")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["손익 변화 (예상 기준)"] == f"{sc.loc['U3', 'exp_d_profit_pct_of_base_premium']:+.1f}%"


def test_changing_an_assumption_hides_bootstrap_interval():
    at = _run()
    at.slider(key="rate1").set_value(30).run()
    assert not at.exception
    assert not at.success and any("다시 계산하지 않습니다" in i.value for i in at.info)
