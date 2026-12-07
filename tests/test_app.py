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


def test_default_scenario_is_the_recommended_one_and_matches_committed_table():
    at = _run()
    sc = pd.read_csv(config.TABLES_DIR / "p5_scenarios_base.csv").set_index("scenario")
    rec = sc.index[sc["recommended"]][0]
    assert at.session_state["preset"] == rec
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["손익 변화 (예상 기준)"] == f"{sc.loc[rec, 'exp_d_profit_pct_of_base_premium']:+.1f}%"
    assert any("부트스트랩" in s.value for s in at.success)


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
