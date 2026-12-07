"""Data validation: raw tables, cleaning rules (Exposure cap 1, ClaimNb cap 4) and the claim definition (b).

DB-dependent tests skip when data/processed/insurance.duckdb is absent; the CSV tests use committed tables.
"""
from __future__ import annotations

import pandas as pd

from src import config

N_FREQ, N_SEV, N_SEV_ONLY_IDPOL = 678_013, 26_639, 6


def test_committed_row_counts_match_openml_sizes():
    rc = pd.read_csv(config.TABLES_DIR / "dq_row_counts.csv").set_index("tbl")
    assert rc.loc["freq", "n_rows"] == N_FREQ
    assert rc.loc["freq", "n_distinct_idpol"] == N_FREQ, "IDpol must be unique in freq"
    assert rc.loc["sev", "n_rows"] == N_SEV


def test_raw_tables_basic_integrity(db):
    f = db.execute(
        "SELECT COUNT(*) n, COUNT(DISTINCT IDpol) u, MIN(Exposure) emin, MIN(ClaimNb) cmin, "
        "SUM((Exposure IS NULL)::INT + (ClaimNb IS NULL)::INT + (DrivAge IS NULL)::INT + (BonusMalus IS NULL)::INT) nulls "
        "FROM raw_freq"
    ).fetchone()
    assert f[0] == N_FREQ and f[1] == N_FREQ
    assert f[2] > 0, "Exposure must be positive"
    assert f[3] >= 0, "ClaimNb must be non-negative"
    assert f[4] == 0, "no nulls expected in key columns"
    s = db.execute("SELECT COUNT(*), MIN(ClaimAmount), SUM((ClaimAmount IS NULL)::INT) FROM raw_sev").fetchone()
    assert s[0] == N_SEV and s[1] > 0 and s[2] == 0


def test_sev_only_idpol_count(db):
    n = db.execute("SELECT COUNT(DISTINCT IDpol) FROM raw_sev WHERE IDpol NOT IN (SELECT IDpol FROM raw_freq)").fetchone()[0]
    assert n == N_SEV_ONLY_IDPOL


def test_cleaning_caps_are_applied(db):
    r = db.execute(
        "SELECT COUNT(*), MAX(exposure_c), MAX(claimnb_c), MAX(claim_count_c), MIN(exposure_c), "
        "SUM((claim_count_c <> LEAST(sev_n, 4))::INT), SUM((split NOT IN ('train','test'))::INT) FROM policy_clean"
    ).fetchone()
    assert r[0] == N_FREQ, "frequency model uses ALL policies"
    assert r[1] <= config.EXPOSURE_CAP
    assert r[2] <= config.CLAIMNB_CAP and r[3] <= config.CLAIMNB_CAP
    assert r[4] > 0
    assert r[5] == 0, "claim definition (b): frequency target = LEAST(sev rows, 4)"
    assert r[6] == 0


def test_claim_count_equals_sev_rows_for_matched_policies(db):
    n = db.execute("SELECT COUNT(*) FROM policy_clean WHERE NOT is_mismatch AND sev_n <> ClaimNb").fetchone()[0]
    assert n == 0
    # claim amounts reconcile: policy_clean carries every sev row of policies present in freq
    total = db.execute("SELECT SUM(sev_amount) FROM policy_clean").fetchone()[0]
    expected = db.execute("SELECT SUM(ClaimAmount) FROM raw_sev WHERE IDpol IN (SELECT IDpol FROM raw_freq)").fetchone()[0]
    assert abs(total - expected) < 1e-3
