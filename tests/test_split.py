"""Split reproducibility: seed 42, 80/20 stratified on ClaimNb > 0, 5 CV folds inside train; one file shared by all models."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.split import file_sha256, make_split


def _synthetic(n: int = 5000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"IDpol": rng.permutation(np.arange(1, n + 1)), "ClaimNb": rng.poisson(0.07, n)})


def test_same_input_same_split_independent_of_row_order():
    a = _synthetic()
    s1 = make_split(a)
    s2 = make_split(a.sample(frac=1.0, random_state=1))
    pd.testing.assert_frame_equal(s1, s2)


def test_different_seed_changes_split():
    a = _synthetic()
    assert not make_split(a, seed=42)["split"].equals(make_split(a, seed=7)["split"])


def test_split_structure_and_stratification():
    a = _synthetic(20000)
    s = make_split(a).merge(a, on="IDpol")
    assert s["IDpol"].is_unique and len(s) == len(a)
    assert abs((s["split"] == "test").mean() - config.TEST_SIZE) < 0.001
    assert (s.loc[s.split == "test", "cv_fold"] == -1).all()
    assert set(s.loc[s.split == "train", "cv_fold"]) == set(range(config.N_FOLDS))
    inc = s.assign(c=s.ClaimNb > 0).groupby("split")["c"].mean()
    assert abs(inc["train"] - inc["test"]) < 0.002, "claim incidence must be stable across splits"
    fold_sizes = s[s.split == "train"].groupby("cv_fold").size()
    assert fold_sizes.max() - fold_sizes.min() <= 1


def test_split_file_hash_matches_every_reported_table():
    """All model tables must cite the same split file (same train/test for frequency, severity, bootstrap)."""
    if not config.SPLIT_PATH.exists():
        pytest.skip("split file not found")
    sha = file_sha256(config.SPLIT_PATH)
    seen = {}
    for path in config.TABLES_DIR.glob("*.csv"):
        header = pd.read_csv(path, nrows=1)
        if "split_file_sha256" in header.columns:
            seen[path.name] = set(pd.read_csv(path, usecols=["split_file_sha256"])["split_file_sha256"].dropna())
    assert seen, "no table records the split hash"
    for name, hashes in seen.items():
        assert hashes == {sha}, f"{name} was produced with a different split"


def test_split_file_reproduces_from_raw_data(db):
    if not config.SPLIT_PATH.exists():
        pytest.skip("split file not found")
    base = db.execute("SELECT IDpol, ClaimNb FROM raw_freq").df()
    fresh = make_split(base).set_index("IDpol").sort_index()
    saved = pd.read_parquet(config.SPLIT_PATH).set_index("IDpol").sort_index()
    pd.testing.assert_frame_equal(fresh, saved)
    assert saved.index.is_unique and len(saved) == 678_013


def test_committed_split_summary():
    s = pd.read_csv(config.TABLES_DIR / "split_summary.csv").set_index("split")
    assert (s["seed"] == config.SEED).all()
    assert s["n_policies"].sum() == 678_013
    assert abs(s.loc["test", "n_policies"] / s["n_policies"].sum() - config.TEST_SIZE) < 0.001
