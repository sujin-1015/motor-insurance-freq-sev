"""Project-wide constants. Always run scripts from the project root."""
from pathlib import Path

SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 5

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"
TABLES_DIR = ROOT / "reports" / "tables"
FIGURES_DIR = ROOT / "reports" / "figures"

DB_PATH = PROCESSED_DIR / "insurance.duckdb"
SPLIT_PATH = PROCESSED_DIR / "split_ids.parquet"

FREQ_RAW = RAW_DIR / "freMTPL2freq.parquet"
SEV_RAW = RAW_DIR / "freMTPL2sev.parquet"

# OpenML dataset ids (verified at download time by checking dataset names).
OPENML_FREQ = {"data_id": 41214, "expected_name": "freMTPL2freq"}
OPENML_SEV = {"data_id": 41215, "expected_name": "freMTPL2sev"}

# Phase 1 default cleaning rules (to be confirmed by the user after reviewing Phase 1 results).
EXPOSURE_CAP = 1.0
CLAIMNB_CAP = 4
