import pandas as pd

from src.pipeline_selection import choose


def _table(rows):
    return pd.DataFrame(rows, columns=["pipeline", "gini", "diff_gini_lo", "diff_gini_hi", "diff_dev_lo"]) \
        .set_index("pipeline")


def test_simplest_indistinguishable_pipeline_wins():
    t = _table([("mono_x_xgb", 0.30, 0.0, 0.0, 0.0),
                ("glm_x_glm", 0.29, -0.03, 0.01, -0.5),
                ("glm_x_const", 0.20, -0.15, -0.05, -0.5)])
    best, selected, same = choose(t)
    assert (best, selected) == ("mono_x_xgb", "glm_x_glm")
    assert same == ["glm_x_glm", "mono_x_xgb"]


def test_significantly_worse_deviance_is_not_treated_as_equal():
    t = _table([("mono_x_xgb", 0.30, 0.0, 0.0, 0.0),
                ("glm_x_glm", 0.29, -0.03, 0.01, 0.2)])
    assert choose(t)[1] == "mono_x_xgb"


def test_benchmarks_are_ignored():
    t = _table([("xgb_x_xgb", 0.40, 0.0, 0.0, 0.0), ("glm_x_glm", 0.29, 0.0, 0.0, 0.0)])
    assert choose(t)[:2] == ("glm_x_glm", "glm_x_glm")
