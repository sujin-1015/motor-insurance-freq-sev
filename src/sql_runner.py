"""Run a .sql file against the project DuckDB database.

SQL files may contain
  * setup statements before the first marker (executed, no output), and
  * named queries introduced by a line `-- name: <query_name>`; each result is written to
    reports/tables/<query_name>.csv.

Usage (from project root):
    python -m src.sql_runner sql/01_load.sql
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import duckdb

from src import config

_MARKER = re.compile(r"^--\s*name:\s*(\w+)\s*$", re.MULTILINE)


def split_blocks(text: str) -> tuple[str, list[tuple[str, str]]]:
    parts = _MARKER.split(text)
    setup = parts[0].strip()
    named = [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts), 2)]
    return setup, named


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(config.DB_PATH), read_only=read_only)


def run_file(path: Path, con: duckdb.DuckDBPyConnection | None = None) -> dict[str, "object"]:
    own = con is None
    con = con or connect()
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    setup, named = split_blocks(Path(path).read_text(encoding="utf-8"))
    results = {}
    if setup:
        con.execute(setup)
    for name, query in named:
        df = con.execute(query).df()
        df.to_csv(config.TABLES_DIR / f"{name}.csv", index=False, encoding="utf-8")
        results[name] = df
        print(f"[{name}] rows={len(df)}")
    if own:
        con.close()
    return results


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run_file(Path(arg))
