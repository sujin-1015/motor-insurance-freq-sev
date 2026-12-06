-- Data quality checks on the FULL raw data (descriptive only; no modeling decision is made from these).
-- Each named query is saved to reports/tables/<name>.csv by src/sql_runner.py.

-- name: dq_row_counts
SELECT 'freq' AS tbl, COUNT(*) AS n_rows, COUNT(DISTINCT IDpol) AS n_distinct_idpol FROM raw_freq
UNION ALL
SELECT 'sev', COUNT(*), COUNT(DISTINCT IDpol) FROM raw_sev;

-- name: dq_null_counts
SELECT
  COUNT(*) - COUNT(IDpol)      AS idpol_null,
  COUNT(*) - COUNT(ClaimNb)    AS claimnb_null,
  COUNT(*) - COUNT(Exposure)   AS exposure_null,
  COUNT(*) - COUNT(Area)       AS area_null,
  COUNT(*) - COUNT(VehPower)   AS vehpower_null,
  COUNT(*) - COUNT(VehAge)     AS vehage_null,
  COUNT(*) - COUNT(DrivAge)    AS drivage_null,
  COUNT(*) - COUNT(BonusMalus) AS bonusmalus_null,
  COUNT(*) - COUNT(VehBrand)   AS vehbrand_null,
  COUNT(*) - COUNT(VehGas)     AS vehgas_null,
  COUNT(*) - COUNT(Density)    AS density_null,
  COUNT(*) - COUNT(Region)     AS region_null
FROM raw_freq;

-- name: dq_sev_null_counts
SELECT COUNT(*) - COUNT(IDpol) AS idpol_null, COUNT(*) - COUNT(ClaimAmount) AS claimamount_null FROM raw_sev;

-- name: dq_exposure_summary
SELECT
  COUNT(*)                                          AS n_policies,
  MIN(Exposure)                                     AS min_exposure,
  MAX(Exposure)                                     AS max_exposure,
  SUM(Exposure)                                     AS total_exposure,
  COUNT(*) FILTER (WHERE Exposure <= 0)             AS n_exposure_le_0,
  COUNT(*) FILTER (WHERE Exposure > 1)              AS n_exposure_gt_1,
  SUM(Exposure - 1) FILTER (WHERE Exposure > 1)     AS excess_exposure_over_1,
  COUNT(*) FILTER (WHERE Exposure > 1 AND ClaimNb > 0) AS n_exposure_gt_1_with_claims,
  quantile_cont(Exposure, 0.01) AS p01,
  quantile_cont(Exposure, 0.50) AS p50,
  quantile_cont(Exposure, 0.99) AS p99
FROM raw_freq;

-- name: dq_exposure_gt1_by_value
SELECT ROUND(Exposure, 2) AS exposure_rounded, COUNT(*) AS n_policies, SUM(ClaimNb) AS claims
FROM raw_freq WHERE Exposure > 1 GROUP BY 1 ORDER BY 1;

-- name: dq_short_exposure_with_claims
SELECT
  CASE WHEN Exposure < 0.02 THEN '<0.02' WHEN Exposure < 0.05 THEN '0.02-0.05'
       WHEN Exposure < 0.10 THEN '0.05-0.10' WHEN Exposure < 0.25 THEN '0.10-0.25' ELSE '>=0.25' END AS exposure_band,
  COUNT(*) AS n_policies, SUM(Exposure) AS exposure, SUM(ClaimNb) AS claims,
  SUM(ClaimNb) / SUM(Exposure) AS claims_per_exposure_year
FROM raw_freq GROUP BY 1 ORDER BY MIN(Exposure);

-- name: dq_claimnb_distribution
SELECT ClaimNb, COUNT(*) AS n_policies, SUM(Exposure) AS exposure,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 4) AS pct_policies
FROM raw_freq GROUP BY ClaimNb ORDER BY ClaimNb;

-- name: dq_freq_vs_sev_reconciliation
WITH s AS (SELECT IDpol, COUNT(*) AS sev_n, SUM(ClaimAmount) AS sev_amount FROM raw_sev GROUP BY IDpol),
j AS (
  SELECT COALESCE(f.IDpol, s.IDpol) AS IDpol, f.IDpol IS NOT NULL AS in_freq,
         f.ClaimNb, COALESCE(s.sev_n, 0) AS sev_n
  FROM raw_freq f FULL OUTER JOIN s ON f.IDpol = s.IDpol
)
SELECT
  CASE
    WHEN NOT in_freq THEN 'sev_only_no_freq_row'
    WHEN ClaimNb = 0 AND sev_n = 0 THEN 'ok_no_claim'
    WHEN ClaimNb = sev_n THEN 'ok_claims_match'
    WHEN ClaimNb > 0 AND sev_n = 0 THEN 'freq_claims_but_no_sev'
    WHEN ClaimNb = 0 AND sev_n > 0 THEN 'sev_rows_but_claimnb_zero'
    WHEN sev_n > ClaimNb THEN 'sev_count_gt_claimnb'
    ELSE 'sev_count_lt_claimnb'
  END AS status,
  COUNT(*) AS n_policies,
  SUM(ClaimNb) AS sum_claimnb,
  SUM(sev_n) AS sum_sev_rows
FROM j GROUP BY 1 ORDER BY n_policies DESC;

-- name: dq_totals_reconciliation
SELECT
  (SELECT SUM(ClaimNb) FROM raw_freq) AS total_claimnb_freq,
  (SELECT COUNT(*) FROM raw_sev)      AS total_sev_rows,
  (SELECT SUM(ClaimAmount) FROM raw_sev) AS total_claim_amount,
  (SELECT COUNT(*) FROM raw_freq WHERE ClaimNb > 4) AS n_policies_claimnb_gt_4,
  (SELECT COUNT(*) FROM raw_freq WHERE ClaimNb > 0) AS n_policies_with_claims;

-- name: dq_claim_amount_summary
SELECT
  COUNT(*) AS n_claims, MIN(ClaimAmount) AS min_amount, MAX(ClaimAmount) AS max_amount,
  AVG(ClaimAmount) AS mean_amount, MEDIAN(ClaimAmount) AS median_amount,
  quantile_cont(ClaimAmount, 0.90) AS p90, quantile_cont(ClaimAmount, 0.95) AS p95,
  quantile_cont(ClaimAmount, 0.99) AS p99, quantile_cont(ClaimAmount, 0.995) AS p995,
  quantile_cont(ClaimAmount, 0.999) AS p999,
  COUNT(*) FILTER (WHERE ClaimAmount <= 0) AS n_le_0,
  COUNT(*) FILTER (WHERE ClaimAmount < 100) AS n_lt_100
FROM raw_sev;

-- name: dq_claim_amount_top_share
WITH r AS (SELECT ClaimAmount, ROW_NUMBER() OVER (ORDER BY ClaimAmount DESC) AS rk FROM raw_sev),
t AS (SELECT SUM(ClaimAmount) AS total FROM raw_sev)
SELECT n AS top_n_claims,
       (SELECT SUM(ClaimAmount) FROM r WHERE rk <= n) AS amount_in_top_n,
       (SELECT SUM(ClaimAmount) FROM r WHERE rk <= n) / (SELECT total FROM t) AS share_of_total
FROM (VALUES (1), (5), (10), (50), (100), (500), (1000)) AS v(n) ORDER BY n;

-- name: dq_claim_amount_top20
SELECT s.IDpol, s.ClaimAmount, f.ClaimNb, f.Exposure
FROM raw_sev s LEFT JOIN raw_freq f USING (IDpol) ORDER BY s.ClaimAmount DESC LIMIT 20;

-- name: dq_claim_amount_repeated_values
SELECT ClaimAmount, COUNT(*) AS n_claims FROM raw_sev GROUP BY 1 HAVING COUNT(*) >= 10 ORDER BY n_claims DESC LIMIT 15;

-- name: dq_categorical_levels
SELECT 'Area' AS variable, Area AS level, COUNT(*) AS n FROM raw_freq GROUP BY 2
UNION ALL SELECT 'VehGas', VehGas, COUNT(*) FROM raw_freq GROUP BY 2
UNION ALL SELECT 'VehBrand', VehBrand, COUNT(*) FROM raw_freq GROUP BY 2
UNION ALL SELECT 'Region', Region, COUNT(*) FROM raw_freq GROUP BY 2
ORDER BY variable, level;

-- name: dq_numeric_summary
SELECT 'VehPower' AS variable, MIN(VehPower) AS min, quantile_cont(VehPower, 0.01) AS p01, MEDIAN(VehPower) AS median, quantile_cont(VehPower, 0.99) AS p99, MAX(VehPower) AS max FROM raw_freq
UNION ALL SELECT 'VehAge', MIN(VehAge), quantile_cont(VehAge, 0.01), MEDIAN(VehAge), quantile_cont(VehAge, 0.99), MAX(VehAge) FROM raw_freq
UNION ALL SELECT 'DrivAge', MIN(DrivAge), quantile_cont(DrivAge, 0.01), MEDIAN(DrivAge), quantile_cont(DrivAge, 0.99), MAX(DrivAge) FROM raw_freq
UNION ALL SELECT 'BonusMalus', MIN(BonusMalus), quantile_cont(BonusMalus, 0.01), MEDIAN(BonusMalus), quantile_cont(BonusMalus, 0.99), MAX(BonusMalus) FROM raw_freq
UNION ALL SELECT 'Density', MIN(Density), quantile_cont(Density, 0.01), MEDIAN(Density), quantile_cont(Density, 0.99), MAX(Density) FROM raw_freq;

-- name: dq_extreme_values_counts
SELECT
  COUNT(*) FILTER (WHERE VehAge > 30)     AS n_vehage_gt_30,
  COUNT(*) FILTER (WHERE DrivAge < 18)    AS n_drivage_lt_18,
  COUNT(*) FILTER (WHERE DrivAge > 90)    AS n_drivage_gt_90,
  COUNT(*) FILTER (WHERE BonusMalus > 150) AS n_bonusmalus_gt_150,
  COUNT(*) FILTER (WHERE BonusMalus < 50)  AS n_bonusmalus_lt_50
FROM raw_freq;
