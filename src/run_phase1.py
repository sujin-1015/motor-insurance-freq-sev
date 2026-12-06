"""Reproduce all Phase 1 outputs from scratch (run from the project root).

    python -m src.run_phase1
"""
from __future__ import annotations

import sys

from src import config, data_loader, eda_plots, split
from src.sql_runner import connect, run_file


def main() -> int:
    if data_loader.main() != 0:
        return 1
    # Always start from a fresh database file so no stale table survives a re-run.
    if config.DB_PATH.exists():
        config.DB_PATH.unlink()
    with connect() as con:
        run_file(config.SQL_DIR / "01_load.sql", con)
        run_file(config.SQL_DIR / "02_quality_checks.sql", con)
    split.main()
    with connect() as con:
        run_file(config.SQL_DIR / "03_views.sql", con)
        run_file(config.SQL_DIR / "04_eda.sql", con)
    eda_plots.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
