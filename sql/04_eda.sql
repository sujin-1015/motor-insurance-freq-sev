-- EDA tables. Everything used to PICK thresholds or bins is computed on the TRAIN split only.
-- (eda_cleaning_impact is descriptive and covers all policies.)
-- Frequency tables use exposure_c / claimnb_c (caps only; no policy exclusion) unless stated otherwise.

-- name: eda_cleaning_impact
SELECT 'exposure_cap_1' AS rule,
       COUNT(*) FILTER (WHERE Exposure > 1) AS n_policies_affected,
       SUM(Exposure - 1) FILTER (WHERE Exposure > 1) AS exposure_removed,
       0.0 AS claims_removed,
       SUM(Exposure) AS exposure_total, SUM(ClaimNb) AS claims_total
FROM policy_clean
UNION ALL
SELECT 'claimnb_cap_4',
       COUNT(*) FILTER (WHERE ClaimNb > 4), 0.0,
       SUM(ClaimNb - 4) FILTER (WHERE ClaimNb > 4),
       SUM(Exposure), SUM(ClaimNb)
FROM policy_clean
UNION ALL
SELECT 'exclude_mismatch_all',
       COUNT(*) FILTER (WHERE is_mismatch),
       SUM(Exposure) FILTER (WHERE is_mismatch),
       SUM(ClaimNb) FILTER (WHERE is_mismatch),
       SUM(Exposure), SUM(ClaimNb)
FROM policy_clean
UNION ALL
SELECT '  of which: claims_but_no_sev_rows',
       COUNT(*) FILTER (WHERE is_claim_without_sev),
       SUM(Exposure) FILTER (WHERE is_claim_without_sev),
       SUM(ClaimNb) FILTER (WHERE is_claim_without_sev),
       SUM(Exposure), SUM(ClaimNb)
FROM policy_clean;

-- name: eda_frequency_under_cleaning_variants_train
-- Overall claim frequency (claims per exposure year) in TRAIN under alternative cleaning rules.
SELECT 'A_raw (no cleaning)' AS variant, COUNT(*) AS n_policies, SUM(Exposure) AS exposure, SUM(ClaimNb) AS claims,
       SUM(ClaimNb) / SUM(Exposure) AS frequency
FROM policy_clean WHERE split = 'train'
UNION ALL
SELECT 'B_caps_only (Exposure<=1, ClaimNb<=4)', COUNT(*), SUM(exposure_c), SUM(claimnb_c), SUM(claimnb_c) / SUM(exposure_c)
FROM policy_clean WHERE split = 'train'
UNION ALL
SELECT 'C_caps + exclude all mismatch policies', COUNT(*), SUM(exposure_c), SUM(claimnb_c), SUM(claimnb_c) / SUM(exposure_c)
FROM policy_clean WHERE split = 'train' AND NOT is_mismatch
UNION ALL
SELECT 'D_caps, claims defined as recorded sev rows (sev_n)', COUNT(*), SUM(exposure_c), SUM(LEAST(sev_n, 4)), SUM(LEAST(sev_n, 4)) / SUM(exposure_c)
FROM policy_clean WHERE split = 'train';

-- name: eda_claimnb_distribution_train
SELECT claimnb_c AS claimnb_capped, COUNT(*) AS n_policies, SUM(exposure_c) AS exposure
FROM policy_clean WHERE split = 'train' GROUP BY 1 ORDER BY 1;

-- name: eda_freq_by_variable
WITH t AS (
  SELECT exposure_c, claimnb_c,
    CASE WHEN DrivAge <= 20 THEN '01:18-20' WHEN DrivAge <= 25 THEN '02:21-25' WHEN DrivAge <= 30 THEN '03:26-30'
         WHEN DrivAge <= 35 THEN '04:31-35' WHEN DrivAge <= 40 THEN '05:36-40' WHEN DrivAge <= 45 THEN '06:41-45'
         WHEN DrivAge <= 50 THEN '07:46-50' WHEN DrivAge <= 55 THEN '08:51-55' WHEN DrivAge <= 60 THEN '09:56-60'
         WHEN DrivAge <= 65 THEN '10:61-65' WHEN DrivAge <= 70 THEN '11:66-70' WHEN DrivAge <= 80 THEN '12:71-80'
         ELSE '13:81+' END AS drivage_bin,
    CASE WHEN VehAge = 0 THEN '01:0' WHEN VehAge = 1 THEN '02:1' WHEN VehAge = 2 THEN '03:2'
         WHEN VehAge <= 4 THEN '04:3-4' WHEN VehAge <= 6 THEN '05:5-6' WHEN VehAge <= 9 THEN '06:7-9'
         WHEN VehAge <= 12 THEN '07:10-12' WHEN VehAge <= 15 THEN '08:13-15' WHEN VehAge <= 20 THEN '09:16-20'
         ELSE '10:21+' END AS vehage_bin,
    CASE WHEN BonusMalus = 50 THEN '01:50' WHEN BonusMalus <= 59 THEN '02:51-59' WHEN BonusMalus <= 79 THEN '03:60-79'
         WHEN BonusMalus <= 99 THEN '04:80-99' WHEN BonusMalus = 100 THEN '05:100' WHEN BonusMalus <= 119 THEN '06:101-119'
         WHEN BonusMalus <= 139 THEN '07:120-139' ELSE '08:140+' END AS bonusmalus_bin,
    CASE WHEN Density <= 10 THEN '01:<=10' WHEN Density <= 50 THEN '02:11-50' WHEN Density <= 200 THEN '03:51-200'
         WHEN Density <= 500 THEN '04:201-500' WHEN Density <= 2000 THEN '05:501-2000'
         WHEN Density <= 10000 THEN '06:2001-10000' ELSE '07:>10000' END AS density_bin,
    LPAD(CAST(VehPower AS VARCHAR), 2, '0') AS vehpower_lvl,
    Area, VehBrand, VehGas, Region
  FROM policy_clean WHERE split = 'train'
),
long AS (
  SELECT 'DrivAge' AS variable, drivage_bin AS level, exposure_c, claimnb_c FROM t
  UNION ALL SELECT 'VehAge', vehage_bin, exposure_c, claimnb_c FROM t
  UNION ALL SELECT 'BonusMalus', bonusmalus_bin, exposure_c, claimnb_c FROM t
  UNION ALL SELECT 'Density', density_bin, exposure_c, claimnb_c FROM t
  UNION ALL SELECT 'VehPower', vehpower_lvl, exposure_c, claimnb_c FROM t
  UNION ALL SELECT 'Area', Area, exposure_c, claimnb_c FROM t
  UNION ALL SELECT 'VehBrand', VehBrand, exposure_c, claimnb_c FROM t
  UNION ALL SELECT 'VehGas', VehGas, exposure_c, claimnb_c FROM t
  UNION ALL SELECT 'Region', Region, exposure_c, claimnb_c FROM t
)
SELECT variable, level, COUNT(*) AS n_policies, SUM(exposure_c) AS exposure, SUM(claimnb_c) AS claims,
       SUM(claimnb_c) / SUM(exposure_c) AS frequency,
       SQRT(SUM(claimnb_c)) / SUM(exposure_c) AS poisson_se
FROM long GROUP BY variable, level ORDER BY variable, level;

-- name: eda_severity_quantiles_train
-- Per-claim amounts of TRAIN policies whose ClaimNb equals their number of sev rows.
WITH c AS (
  SELECT s.ClaimAmount FROM raw_sev s JOIN policy_clean p USING (IDpol)
  WHERE p.split = 'train' AND NOT p.is_mismatch
)
SELECT COUNT(*) AS n_claims, AVG(ClaimAmount) AS mean_amount, MEDIAN(ClaimAmount) AS median_amount,
       quantile_cont(ClaimAmount, 0.90) AS p90, quantile_cont(ClaimAmount, 0.95) AS p95,
       quantile_cont(ClaimAmount, 0.99) AS p99, quantile_cont(ClaimAmount, 0.995) AS p995,
       quantile_cont(ClaimAmount, 0.999) AS p999, MAX(ClaimAmount) AS max_amount
FROM c;

-- name: eda_sev_only_idpol
-- IDs that appear in the severity file but not in the frequency file (cannot be joined to any policy).
SELECT COUNT(DISTINCT IDpol) AS n_idpol, COUNT(*) AS n_sev_rows, SUM(ClaimAmount) AS total_amount,
       MAX(ClaimAmount) AS max_amount
FROM raw_sev WHERE IDpol NOT IN (SELECT IDpol FROM raw_freq);

-- name: eda_mismatch_breakdown_by_split
SELECT split,
       COUNT(*) FILTER (WHERE ClaimNb > 0) AS policies_with_claims,
       COUNT(*) FILTER (WHERE is_claim_without_sev) AS claims_without_sev_policies,
       COUNT(*) FILTER (WHERE is_mismatch AND NOT is_claim_without_sev) AS other_mismatch_policies,
       COUNT(*) FILTER (WHERE ClaimNb > 0 AND NOT is_mismatch) AS matched_claim_policies
FROM policy_clean GROUP BY split ORDER BY split DESC;

-- name: eda_claims_without_sev_by_exposure_band
-- Are "claim but no severity record" policies concentrated in short exposure? (all splits; descriptive)
SELECT CASE WHEN Exposure < 0.25 THEN '<0.25' WHEN Exposure < 0.75 THEN '0.25-0.75' ELSE '>=0.75' END AS exposure_band,
       COUNT(*) FILTER (WHERE ClaimNb > 0) AS policies_with_claims,
       COUNT(*) FILTER (WHERE is_claim_without_sev) AS without_sev,
       ROUND(100.0 * COUNT(*) FILTER (WHERE is_claim_without_sev) / NULLIF(COUNT(*) FILTER (WHERE ClaimNb > 0), 0), 2) AS pct_without_sev
FROM policy_clean GROUP BY 1 ORDER BY 1;
