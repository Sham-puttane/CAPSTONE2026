-- ============================================================
-- FIX SCRIPT — PART 1 (Steps 0–5)
-- Run: .\duckdb.exe -c ".read fix_part1.sql" > fix_part1_results.txt
-- ============================================================

-- ── STEP 0: Load parquet into editable table ──────────────────
SELECT '=== STEP 0: Loading parquet ===' AS step;

CREATE TABLE canonical_prices AS
SELECT * FROM read_parquet('all_hospitals.parquet');

SELECT COUNT(*) AS total_rows_before FROM canonical_prices;
-- Expected: ~36M


-- ── STEP 1: Delete ghost rows ─────────────────────────────────
SELECT '=== STEP 1: Deleting ghost rows ===' AS step;

DELETE FROM canonical_prices
WHERE gross_charge      IS NULL
  AND cash_price        IS NULL
  AND negotiated_dollar IS NULL
  AND estimated_amount  IS NULL;

SELECT COUNT(*) AS ghost_rows_remaining FROM canonical_prices
WHERE gross_charge IS NULL AND cash_price IS NULL
  AND negotiated_dollar IS NULL AND estimated_amount IS NULL;
-- Expected: 0

SELECT COUNT(*) AS total_after_step1 FROM canonical_prices;
-- Expected: ~31.7M


-- ── STEP 2: Lowercase methodology ────────────────────────────
SELECT '=== STEP 2: Normalising methodology ===' AS step;

UPDATE canonical_prices
SET methodology = CASE
    WHEN methodology IS NULL THEN NULL
    WHEN LOWER(TRIM(methodology)) = 'fee schedule'
        THEN 'fee schedule'
    WHEN LOWER(TRIM(methodology)) = 'case rate'
        THEN 'case rate'
    WHEN LOWER(TRIM(methodology)) = 'per diem'
        THEN 'per diem'
    WHEN LOWER(TRIM(methodology)) = 'percent of total billed charges'
        THEN 'percent of total billed charges'
    ELSE 'other'
END;

SELECT methodology, COUNT(*) AS row_count
FROM canonical_prices
GROUP BY methodology
ORDER BY row_count DESC;
-- Expected: only 5 canonical values + NULL


-- ── STEP 3: Null cash > gross (HonorHealth 1,125 rows) ───────
SELECT '=== STEP 3: Nulling cash > gross ===' AS step;

UPDATE canonical_prices
SET cash_price = NULL
WHERE cash_price  > gross_charge
  AND cash_price  IS NOT NULL
  AND gross_charge IS NOT NULL;

SELECT COUNT(*) AS cash_exceeds_gross_remaining FROM canonical_prices
WHERE cash_price > gross_charge
  AND cash_price IS NOT NULL AND gross_charge IS NOT NULL;
-- Expected: 0


-- ── STEP 4: NULL-aware dedup ──────────────────────────────────
SELECT '=== STEP 4: Deduplication ===' AS step;

CREATE TABLE deduped AS
SELECT * FROM (
    SELECT *,
        ROW_NUMBER() OVER (
            PARTITION BY
                hospital_name, code, payer_name, plan_name, setting,
                COALESCE(CAST(gross_charge       AS VARCHAR), '__NULL__'),
                COALESCE(CAST(cash_price         AS VARCHAR), '__NULL__'),
                COALESCE(CAST(negotiated_dollar  AS VARCHAR), '__NULL__'),
                COALESCE(CAST(estimated_amount   AS VARCHAR), '__NULL__')
            ORDER BY source_row_id
        ) AS rn
    FROM canonical_prices
)
WHERE rn = 1;

DROP TABLE canonical_prices;
ALTER TABLE deduped RENAME TO canonical_prices;

SELECT COUNT(*) AS total_after_dedup FROM canonical_prices;

SELECT COUNT(*) AS exact_dupes_remaining FROM (
    SELECT hospital_name, code, payer_name, plan_name, setting,
           gross_charge, cash_price, negotiated_dollar
    FROM canonical_prices
    GROUP BY ALL
    HAVING COUNT(*) > 1
);
-- Expected: 0


-- ── STEP 5: Strip NODE prefix ─────────────────────────────────
SELECT '=== STEP 5: Stripping NODE prefix ===' AS step;

UPDATE canonical_prices
SET payer_name = TRIM(SUBSTR(payer_name, 6))
WHERE payer_name LIKE 'NODE %';

SELECT COUNT(*) AS node_remaining FROM canonical_prices
WHERE payer_name LIKE 'NODE %';
-- Expected: 0


-- ── STEP 5 OUTPUT: All payer names for canonical map ─────────
SELECT '=== PAYER NAMES AFTER STEP 5 (paste back to Claude) ===' AS step;

SELECT payer_name, COUNT(*) AS rows
FROM canonical_prices
WHERE payer_name IS NOT NULL
GROUP BY payer_name
ORDER BY rows DESC;
