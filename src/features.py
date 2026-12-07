"""Feature construction shared by the frequency (and later severity) models.

Frequency data definition (confirmed): all policies, claim count = LEAST(sev_n, 4) (view column
`claim_count_c`), Exposure capped at 1 (`exposure_c`). Split comes from data/processed/split_ids.parquet.

GLM design is FROZEN before any model comparison:
  * continuous variables are binned (edges chosen from the train-only EDA in reports/figures),
  * Density enters as log(Density) (Area is a coarse discretization of density and is left out of the GLM),
  * reference level of every categorical = the level with the largest train exposure.
XGBoost sees raw numeric variables, Area as an ordinal integer and the other categoricals natively.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.sql_runner import connect

NUMERIC = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region"]
TARGET = "claim_count_c"
EXPOSURE = "exposure_c"

_DRIVAGE_EDGES = [17, 20, 25, 30, 40, 50, 60, 70, 200]          # (17,20], (20,25], ...
_VEHAGE_EDGES = [-1, 0, 4, 9, 14, 200]                          # 0 | 1-4 | 5-9 | 10-14 | 15+
_BONUS_EDGES = [49, 50, 59, 79, 99, 100, 119, 1000]             # 50 | 51-59 | 60-79 | 80-99 | 100 | 101-119 | 120+
_VEHPOWER_EDGES = [0, 5, 7, 8, 10, 100]                         # 4-5 | 6-7 | 8 | 9-10 | 11+


def load_policies() -> pd.DataFrame:
    """All policies with split info, ordered by IDpol (deterministic)."""
    con = connect(read_only=True)
    cols = ", ".join(["IDpol", "split", "cv_fold", TARGET, EXPOSURE] + NUMERIC + CATEGORICAL)
    df = con.execute(f"SELECT {cols} FROM policy_clean ORDER BY IDpol").df()
    con.close()
    return df


def _cut(s: pd.Series, edges: list[int], prefix: str) -> pd.Series:
    return pd.cut(s, bins=edges, labels=[f"{prefix}_{i}" for i in range(len(edges) - 1)]).astype(str)


def glm_binned(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["DrivAge"] = _cut(df["DrivAge"], _DRIVAGE_EDGES, "da")
    out["VehAge"] = _cut(df["VehAge"], _VEHAGE_EDGES, "va")
    out["BonusMalus"] = _cut(df["BonusMalus"], _BONUS_EDGES, "bm")
    out["VehPower"] = _cut(df["VehPower"], _VEHPOWER_EDGES, "vp")
    out["VehBrand"] = df["VehBrand"].astype(str)
    out["VehGas"] = df["VehGas"].astype(str)
    out["Region"] = df["Region"].astype(str)
    return out


def fit_glm_design(train: pd.DataFrame) -> dict:
    """Learn levels and reference levels from TRAIN only."""
    binned = glm_binned(train)
    w = train[EXPOSURE]
    spec = {}
    for col in binned.columns:
        exposure_by_level = w.groupby(binned[col]).sum().sort_values(ascending=False)
        ref = exposure_by_level.index[0]
        levels = sorted(exposure_by_level.index)
        spec[col] = {"ref": ref, "levels": levels}
    spec["_logdensity_center"] = float(np.log(train["Density"]).mean())
    return spec


def glm_matrix(df: pd.DataFrame, spec: dict, unseen_policy: str = "raise") -> pd.DataFrame:
    """unseen_policy='ref': a level absent from the fitting data gets all dummies 0 (= reference level)."""
    binned = glm_binned(df)
    parts = [pd.Series(1.0, index=df.index, name="const")]
    for col in binned.columns:
        levels = [lv for lv in spec[col]["levels"] if lv != spec[col]["ref"]]
        unseen = set(binned[col].unique()) - set(spec[col]["levels"])
        if unseen and unseen_policy == "raise":
            raise ValueError(f"{col}: levels not seen in train: {sorted(unseen)}")
        for lv in levels:
            parts.append((binned[col] == lv).astype(float).rename(f"{col}[{lv}]"))
    parts.append((np.log(df["Density"]) - spec["_logdensity_center"]).rename("logDensity_centered"))
    return pd.concat(parts, axis=1)


def xgb_frame(df: pd.DataFrame, categories: dict[str, list[str]] | None = None,
              unseen_policy: str = "raise") -> tuple[pd.DataFrame, dict]:
    """Raw features for XGBoost. `categories` (from train) fixes the category order for any split.
    unseen_policy='nan': a level absent from the fitting data becomes missing (NaN)."""
    X = df[["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]].astype(float).copy()
    X["Area"] = df["Area"].map({k: i + 1 for i, k in enumerate("ABCDEF")}).astype(float)
    if categories is None:
        categories = {c: sorted(df[c].astype(str).unique()) for c in ["VehBrand", "VehGas", "Region"]}
    for c, cats in categories.items():
        unseen = set(df[c].astype(str).unique()) - set(cats)
        if unseen and unseen_policy == "raise":
            raise ValueError(f"{c}: levels not seen in train: {sorted(unseen)}")
        X[c] = pd.Categorical(df[c].astype(str), categories=cats)
    return X, categories
