-- ============================================================
-- FIX SCRIPT — PART 2 (Steps 6–11)
-- Requires: capstone.db with canonical_prices from Part 1
-- Also requires: payer_lookup.ndjson in the same folder
--
-- Run: .\duckdb.exe capstone.db -c ".read fix_part2.sql" > fix_part2_results.txt
-- ============================================================

-- ── STEP 6: Apply payer canonical map from JSON file ─────────
SELECT '=== STEP 6: Applying payer canonical map ===' AS step;

CREATE OR REPLACE TEMP TABLE payer_lookup AS
SELECT raw_name, canonical_name
FROM read_json('payer_lookup.ndjson',
               columns = {raw_name: 'VARCHAR', canonical_name: 'VARCHAR'},
               format = 'newline_delimited');

SELECT COUNT(*) AS entries_loaded FROM payer_lookup;

UPDATE canonical_prices
SET payer_name = lookup.canonical_name
FROM payer_lookup AS lookup
WHERE canonical_prices.payer_name = lookup.raw_name;

SELECT COUNT(DISTINCT payer_name) AS unique_payers_after, COUNT(*) AS total_rows
FROM canonical_prices WHERE payer_name IS NOT NULL;

SELECT payer_name, COUNT(*) AS rows
FROM canonical_prices WHERE payer_name IS NOT NULL
GROUP BY payer_name ORDER BY rows DESC LIMIT 20;

DROP TABLE payer_lookup;


-- ── STEP 7: Recompute neg_exceeds_gross flag ──────────────────
SELECT '=== STEP 7: Recomputing neg_exceeds_gross ===' AS step;

UPDATE canonical_prices
SET neg_exceeds_gross = CASE
    WHEN gross_charge IS NULL OR negotiated_dollar IS NULL THEN NULL
    WHEN negotiated_dollar > gross_charge THEN TRUE
    ELSE FALSE
END;

SELECT COUNT(*) AS wrong_flags FROM canonical_prices
WHERE (neg_exceeds_gross = TRUE  AND negotiated_dollar <= gross_charge)
   OR (neg_exceeds_gross = FALSE AND negotiated_dollar >  gross_charge);


-- ── STEP 8: Full validation ───────────────────────────────────
SELECT '=== STEP 8: VALIDATION ===' AS step;

SELECT 'sentinel_rows'        AS check_name, COUNT(*) AS result FROM canonical_prices
WHERE gross_charge >= 999999990 OR cash_price >= 999999990 OR negotiated_dollar >= 999999990;

SELECT 'cash_exceeds_gross'   AS check_name, COUNT(*) AS result FROM canonical_prices
WHERE cash_price > gross_charge AND cash_price IS NOT NULL AND gross_charge IS NOT NULL;

SELECT 'ghost_rows'           AS check_name, COUNT(*) AS result FROM canonical_prices
WHERE gross_charge IS NULL AND cash_price IS NULL
  AND negotiated_dollar IS NULL AND estimated_amount IS NULL;

SELECT 'hospital_count'       AS check_name, COUNT(DISTINCT hospital_name) AS result FROM canonical_prices;
SELECT 'null_hospital'        AS check_name, COUNT(*) AS result FROM canonical_prices WHERE hospital_name IS NULL;
SELECT 'null_code'            AS check_name, COUNT(*) AS result FROM canonical_prices WHERE code IS NULL;
SELECT 'node_artifacts'       AS check_name, COUNT(*) AS result FROM canonical_prices WHERE payer_name LIKE 'NODE %';
SELECT 'underscore_artifacts' AS check_name, COUNT(*) AS result FROM canonical_prices WHERE regexp_matches(payer_name, '^[A-Z]+_[A-Z]');
SELECT 'final_row_count'      AS check_name, COUNT(*) AS result FROM canonical_prices;

SELECT methodology, COUNT(*) AS row_count FROM canonical_prices GROUP BY methodology ORDER BY row_count DESC;
SELECT setting,     COUNT(*) AS row_count FROM canonical_prices GROUP BY setting     ORDER BY row_count DESC;


-- ── STEP 9: Build hospital_metadata ──────────────────────────
SELECT '=== STEP 9: Building hospital_metadata ===' AS step;

CREATE OR REPLACE TABLE hospital_metadata AS
SELECT
    hospital_name,
    COUNT(*)                                                      AS total_rows,
    COUNT(DISTINCT code)                                          AS unique_codes,
    COUNT(DISTINCT payer_name)                                    AS payer_count,
    BOOL_OR(cash_price IS NOT NULL)                               AS has_cash_price,
    ROUND(100.0 * COUNT(cash_price)        / COUNT(*), 1)         AS cash_fill_pct,
    BOOL_OR(gross_charge IS NOT NULL)                             AS has_gross_charge,
    ROUND(100.0 * COUNT(gross_charge)      / COUNT(*), 1)         AS gross_fill_pct,
    BOOL_OR(negotiated_dollar IS NOT NULL)                        AS has_negotiated,
    ROUND(100.0 * COUNT(negotiated_dollar) / COUNT(*), 1)         AS negotiated_fill_pct,
    STRING_AGG(DISTINCT setting, ', ' ORDER BY setting)           AS settings_available,
    ROUND(100.0 * COUNT(CASE WHEN neg_exceeds_gross THEN 1 END) /
          NULLIF(COUNT(CASE WHEN neg_exceeds_gross IS NOT NULL THEN 1 END), 0), 1)
                                                                  AS neg_exceeds_gross_pct
FROM canonical_prices
GROUP BY hospital_name
ORDER BY hospital_name;

SELECT COUNT(*) AS hospital_metadata_rows FROM hospital_metadata;
SELECT hospital_name, total_rows, unique_codes, payer_count, has_negotiated, negotiated_fill_pct
FROM hospital_metadata ORDER BY total_rows DESC LIMIT 10;


-- ── STEP 10: Build payer_directory ───────────────────────────
SELECT '=== STEP 10: Building payer_directory ===' AS step;

CREATE OR REPLACE TABLE payer_directory AS
SELECT
    hospital_name,
    payer_name,
    COUNT(*)                               AS row_count,
    BOOL_OR(negotiated_dollar IS NOT NULL) AS has_negotiated
FROM canonical_prices
WHERE payer_name IS NOT NULL
GROUP BY hospital_name, payer_name
ORDER BY hospital_name, payer_name;

SELECT COUNT(*) AS total_hospital_payer_pairs FROM payer_directory;
SELECT * FROM payer_directory ORDER BY row_count DESC LIMIT 10;


-- ── STEP 11: Export final parquet files ──────────────────────
SELECT '=== STEP 11: Exporting parquet files ===' AS step;

COPY (
    SELECT hospital_name, code, code_type, description, setting,
           payer_name, plan_name, gross_charge, cash_price,
           negotiated_dollar, methodology, billing_class,
           estimated_amount, neg_exceeds_gross, source_file, source_row_id
    FROM canonical_prices
) TO 'canonical_prices.parquet' (FORMAT PARQUET);

COPY hospital_metadata TO 'hospital_metadata.parquet' (FORMAT PARQUET);
COPY payer_directory   TO 'payer_directory.parquet'   (FORMAT PARQUET);

SELECT 'canonical_prices.parquet'  AS file, COUNT(*) AS rows FROM canonical_prices
UNION ALL
SELECT 'hospital_metadata.parquet', COUNT(*) FROM hospital_metadata
UNION ALL
SELECT 'payer_directory.parquet',   COUNT(*) FROM payer_directory;

SELECT '=== ALL DONE ===' AS status;
