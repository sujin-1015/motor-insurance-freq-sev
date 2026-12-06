-- Helper views. Run after sql/01_load.sql and src/split.py (needs table split_ids).
-- Cleaning constants below are the Phase 1 DEFAULTS (Exposure cap 1, ClaimNb cap 4) and must match src/config.py.
-- is_mismatch only FLAGS policies; whether/where to exclude them is decided after the user reviews Phase 1 results.

CREATE OR REPLACE VIEW policy_sev AS
SELECT IDpol, COUNT(*) AS sev_n, SUM(ClaimAmount) AS sev_amount, MAX(ClaimAmount) AS sev_max
FROM raw_sev GROUP BY IDpol;

CREATE OR REPLACE VIEW policy_clean AS
SELECT
  f.*,
  s.split,
  s.cv_fold,
  LEAST(f.Exposure, 1.0)            AS exposure_c,
  LEAST(f.ClaimNb, 4)               AS claimnb_c,
  -- Frequency target (claim definition b): number of claims with a recorded payment, capped at 4.
  LEAST(COALESCE(p.sev_n, 0), 4)    AS claim_count_c,
  COALESCE(p.sev_n, 0)              AS sev_n,
  COALESCE(p.sev_amount, 0.0)       AS sev_amount,
  (f.ClaimNb <> COALESCE(p.sev_n, 0)) AS is_mismatch,
  (f.ClaimNb > 0 AND COALESCE(p.sev_n, 0) = 0) AS is_claim_without_sev
FROM raw_freq f
JOIN split_ids s USING (IDpol)
LEFT JOIN policy_sev p USING (IDpol);
