"""Shared fixtures. Tests that need the local DuckDB database are SKIPPED when it is missing (e.g. in CI),
because data/raw and data/processed are not tracked in git. Everything else runs on committed files or synthetic data."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


@pytest.fixture(scope="session")
def db():
    if not config.DB_PATH.exists():
        pytest.skip("data/processed/insurance.duckdb not found (run Phase 1 to build it)")
    import duckdb

    con = duckdb.connect(str(config.DB_PATH), read_only=True)
    yield con
    con.close()
