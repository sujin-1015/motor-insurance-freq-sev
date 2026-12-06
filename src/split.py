"""Reproducible policy-level train/test split + train-internal CV folds (seed 42).

The split is made on ALL policies in raw_freq, independent of any cleaning rule, so changing
a cleaning rule later never changes which policies are in train or test. It is stratified on
(ClaimNb > 0) so that the claim incidence is stable across the splits.
Frequency and severity models must both read this file.

Usage (from project root):
    python -m src.split
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import config
from src.sql_runner import connect


def make_split(idpol_claimnb: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Return a DataFrame [IDpol, split, cv_fold]; cv_fold is -1 for test rows."""
    df = idpol_claimnb.sort_values("IDpol").reset_index(drop=True)
    has_claim = (df["ClaimNb"] > 0).astype(int)
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=config.TEST_SIZE, random_state=seed, stratify=has_claim
    )
    out = pd.DataFrame({"IDpol": df["IDpol"], "split": "test", "cv_fold": -1})
    out.loc[train_idx, "split"] = "train"
    skf = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=seed)
    folds = np.full(len(train_idx), -1)
    for k, (_, val_pos) in enumerate(skf.split(train_idx, has_claim.iloc[train_idx])):
        folds[val_pos] = k
    out.loc[train_idx, "cv_fold"] = folds
    return out


def file_sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> None:
    con = connect()
    base = con.execute("SELECT IDpol, ClaimNb FROM raw_freq").df()
    split = make_split(base)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    split.to_parquet(config.SPLIT_PATH, index=False)
    con.execute("CREATE OR REPLACE TABLE split_ids AS SELECT * FROM read_parquet('data/processed/split_ids.parquet')")
    summary = con.execute(
        """
        SELECT s.split, COUNT(*) AS n_policies, SUM(f.Exposure) AS exposure, SUM(f.ClaimNb) AS claims,
               AVG((f.ClaimNb > 0)::INT) AS share_policies_with_claim,
               SUM(f.ClaimNb) / SUM(f.Exposure) AS claims_per_exposure_year
        FROM split_ids s JOIN raw_freq f USING (IDpol) GROUP BY s.split ORDER BY s.split DESC
        """
    ).df()
    summary["seed"] = config.SEED
    summary["split_file_sha256"] = file_sha256(config.SPLIT_PATH)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.TABLES_DIR / "split_summary.csv", index=False)
    folds = con.execute(
        "SELECT cv_fold, COUNT(*) AS n_policies FROM split_ids WHERE split='train' GROUP BY 1 ORDER BY 1"
    ).df()
    folds.to_csv(config.TABLES_DIR / "split_cv_fold_sizes.csv", index=False)
    print(summary.to_string(index=False))
    print(folds.to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
