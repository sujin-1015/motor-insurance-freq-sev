-- Load raw parquet files (written by src/data_loader.py) into DuckDB. Run from the project root.
CREATE OR REPLACE TABLE raw_freq AS SELECT * FROM read_parquet('data/raw/freMTPL2freq.parquet');
CREATE OR REPLACE TABLE raw_sev  AS SELECT * FROM read_parquet('data/raw/freMTPL2sev.parquet');
