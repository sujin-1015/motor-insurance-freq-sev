"""Download freMTPL2freq / freMTPL2sev from OpenML and store them as parquet in data/raw.

Usage (from project root):
    python -m src.data_loader

If the network blocks OpenML, download the two datasets manually and place them as
    data/raw/freMTPL2freq.csv
    data/raw/freMTPL2sev.csv
then run this module again; the CSV files are converted to parquet.
"""
from __future__ import annotations

import sys

import pandas as pd

from src import config

FREQ_COLUMNS = [
    "IDpol", "ClaimNb", "Exposure", "Area", "VehPower", "VehAge",
    "DrivAge", "BonusMalus", "VehBrand", "VehGas", "Density", "Region",
]
SEV_COLUMNS = ["IDpol", "ClaimAmount"]

MANUAL_HELP = """
[수동 다운로드 안내]
OpenML에서 자동으로 받을 수 없었습니다. 아래 두 파일을 직접 받아 data/raw/ 에 넣고
`python -m src.data_loader` 를 다시 실행하세요.
  - freMTPL2freq.csv  (OpenML data_id 41214, 계약별 노출·사고 건수)
  - freMTPL2sev.csv   (OpenML data_id 41215, 사고별 보험금)
  OpenML 데이터셋 페이지에서 CSV(또는 ARFF를 CSV로 변환)로 받으면 됩니다.
"""


def _normalize(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = df[columns].copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            # OpenML stores some string levels with literal quotes (e.g. VehGas = 'Diesel'); strip them.
            df[col] = df[col].astype(str).str.strip().str.strip("'\"")
    df["IDpol"] = df["IDpol"].astype("int64")
    return df


def fetch_from_openml() -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.datasets import fetch_openml

    cache = config.RAW_DIR / "_openml_cache"
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for spec, columns in ((config.OPENML_FREQ, FREQ_COLUMNS), (config.OPENML_SEV, SEV_COLUMNS)):
        bunch = fetch_openml(data_id=spec["data_id"], as_frame=True, parser="auto", data_home=str(cache))
        if bunch.details.get("name") != spec["expected_name"]:
            raise RuntimeError(
                f"data_id {spec['data_id']} is '{bunch.details.get('name')}', expected '{spec['expected_name']}'"
            )
        out.append(_normalize(bunch.frame, columns))
    return out[0], out[1]


def load_from_csv() -> tuple[pd.DataFrame, pd.DataFrame]:
    freq_csv = config.RAW_DIR / "freMTPL2freq.csv"
    sev_csv = config.RAW_DIR / "freMTPL2sev.csv"
    if not (freq_csv.exists() and sev_csv.exists()):
        raise FileNotFoundError("manual CSV files not found in data/raw")
    return (
        _normalize(pd.read_csv(freq_csv), FREQ_COLUMNS),
        _normalize(pd.read_csv(sev_csv), SEV_COLUMNS),
    )


def main() -> int:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        freq, sev = fetch_from_openml()
        source = "OpenML"
    except Exception as exc:  # network, parser or schema problem
        print(f"OpenML fetch failed: {type(exc).__name__}: {exc}")
        try:
            freq, sev = load_from_csv()
            source = "manual CSV"
        except FileNotFoundError:
            print(MANUAL_HELP)
            return 1
    freq.to_parquet(config.FREQ_RAW, index=False)
    sev.to_parquet(config.SEV_RAW, index=False)
    print(f"source={source} freq_rows={len(freq)} sev_rows={len(sev)}")
    print(freq.dtypes.to_string())
    print(sev.dtypes.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
