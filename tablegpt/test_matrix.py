"""
test_matrix.py
==============
Comprehensive structured test matrix for the Decoding Hospital Bills pipeline.

One script, three phases, runs in one go by default:
    python tablegpt/test_matrix.py                    # run everything
    python tablegpt/test_matrix.py --no-model         # skip Groups A/B/D (instant)
    python tablegpt/test_matrix.py --groups A,B       # run only selected groups

Run from CAPSTONE/ root. Outputs:
    - Console summary (matches existing test_integration.py style)
    - test_report.json in CAPSTONE/tablegpt/reports/   (RAGAS-compatible)

Matrix coverage (~47 cells):
    Group A — Pattern x Data shape           (model)     ~18 cells
    Group B — Rule interactions              (model)     ~10 cells
    Group C — Canonical input integrity      (no model)   ~8 cells
    Group D — 6.3 fallback preflight         (model)      ~6 cells
             (FAILS today, PASSES after 6.3 lands)
    Group E — Non-functional                 (no model)   ~5 cells

Author: Shambhavi / Team Ohio / April 2026
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# PATH RESOLUTION — matches test_integration.py exactly
# ─────────────────────────────────────────────────────────────────────────────
TABLEGPT_DIR = Path(__file__).parent.resolve()
CAPSTONE_DIR = TABLEGPT_DIR.parent.resolve()
for p in [str(TABLEGPT_DIR), str(CAPSTONE_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

DATA_DIR = Path(os.environ.get("MRF_DATA_DIR", "/home/sputtane/CAPSTONE/data"))
MODEL_PATH = (
    "/home/sputtane/.cache/huggingface/hub/"
    "models--tablegpt--TableGPT2-7B/snapshots/"
    "c0ef9cb136c28f3617d51e1900e474ffb780037c"
)
REPORT_DIR = TABLEGPT_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# RULE SIGNATURES — keyword sets that indicate a rule was applied in the answer
# Weak evidence (model paraphrases), but regression-catching.
# ─────────────────────────────────────────────────────────────────────────────
RULE_SIGNATURES: dict[str, list[str]] = {
    "RULE_1_RATE_EXCEEDS_GROSS":     ["exceeds", "higher than", "above the gross", "greater than the gross"],
    "RULE_2_NO_DISCOUNT":            ["no discount", "matches the", "same as the gross", "full list price"],
    "RULE_3_ZERO_RESULTS":           ["not found", "no data", "doesn't have", "does not have", "no pricing", "no published"],
    "RULE_5_MULTIPLE_PRICES":        ["plans", "PPO", "HMO", "ranges", "rate of", "each plan"],
    "RULE_6_SPARSE_PAYER":           ["limited", "few services", "incomplete", "only", "sparse"],
    "RULE_7_NO_NEGOTIATED_RATES":    ["did not publish", "no negotiated", "only gross", "only the list price"],
    "RULE_8_EXTREME_VARIATION":      ["vary widely", "wide range", "from $", "to $", "significant variation"],
    "RULE_9_GROSS_NULL_ALL":         ["not published", "list price", "gross charge", "unavailable"],
    "RULE_9_GROSS_NULL_PARTIAL":     ["not published", "list price"],
    "RULE_10_NEGOTIATED_NULL_ALL":   ["not disclosed", "not published", "call your insurance", "contracted rate"],
    "RULE_10_NEGOTIATED_NULL_PARTIAL": ["not published", "missing"],
}


# ─────────────────────────────────────────────────────────────────────────────
# RESULT CONTAINERS
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class CellResult:
    """One row in the RAGAS-compatible JSON report."""
    # Identity
    test_id: str
    group: str
    description: str

    # RAGAS canonical fields
    question: str = ""
    ground_truth: str = ""
    answer: str = ""
    contexts: list[str] = field(default_factory=list)

    # Test inputs (for reproducibility)
    inputs: dict[str, Any] = field(default_factory=dict)

    # Expectations (what we're checking)
    expected: dict[str, Any] = field(default_factory=dict)

    # Observed (what actually happened)
    observed: dict[str, Any] = field(default_factory=dict)

    # Verdict
    status: str = "PENDING"           # PASS / FAIL / WARN / SKIP
    failure_reason: Optional[str] = None
    notes: list[str] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — PROBE DATA
# Runs DuckDB queries to find real hospitals / CPTs matching each test shape.
# Output used by Phase 3 to fill in concrete inputs for Groups A / B / D.
# ─────────────────────────────────────────────────────────────────────────────
def probe_data() -> dict[str, Any]:
    """
    Query the parquets to find concrete values for test cells that need
    real data (e.g., "find a hospital where has_negotiated=False").

    Returns a dict of probe results that test cells reference by key.
    """
    print("─" * 65)
    print(" PHASE 1 — Probing data to fill dynamic test cells")
    print("─" * 65)

    con = duckdb.connect()
    con.execute(f"CREATE VIEW cp AS SELECT * FROM read_parquet('{DATA_DIR}/canonical_prices.parquet')")
    con.execute(f"CREATE VIEW hm AS SELECT * FROM read_parquet('{DATA_DIR}/hospital_metadata.parquet')")
    con.execute(f"CREATE VIEW pd AS SELECT * FROM read_parquet('{DATA_DIR}/payer_directory.parquet')")

    probes: dict[str, Any] = {}

    # ── Probe 1: A single_lookup returning exactly 1 row ──────────────────────
    # Find (hospital, code, payer) where exactly one row exists.
    row = con.execute("""
        SELECT hospital_name, code, payer_name, COUNT(*) as n
        FROM cp
        WHERE negotiated_dollar IS NOT NULL AND code ~ '^[0-9]{5}$'
        GROUP BY hospital_name, code, payer_name
        HAVING COUNT(*) = 1
        LIMIT 1
    """).fetchone()
    if row:
        probes["single_row"] = {"hospital": row[0], "code": row[1], "payer": row[2]}
        print(f"  ✓ single_row: code={row[1]} / {row[0][:40]}... / {row[2][:30]}")
    else:
        probes["single_row"] = None
        print("  ✗ single_row: no 1-row combination found")

    # ── Probe 2: A hospital where has_negotiated = False ──────────────────────
    row = con.execute("""
        SELECT hospital_name
        FROM hm
        WHERE has_negotiated = FALSE
        LIMIT 1
    """).fetchone()
    if row:
        probes["no_negotiated_hospital"] = row[0]
        print(f"  ✓ no_negotiated_hospital: {row[0]}")
    else:
        probes["no_negotiated_hospital"] = None
        print("  ✗ no_negotiated_hospital: not found — Rule 7 test will skip")

    # ── Probe 3: A hospital where has_cash_price = False ──────────────────────
    row = con.execute("""
        SELECT hospital_name
        FROM hm
        WHERE has_cash_price = FALSE
        LIMIT 1
    """).fetchone()
    if row:
        probes["no_cash_hospital"] = row[0]
        print(f"  ✓ no_cash_hospital: {row[0]}")
    else:
        probes["no_cash_hospital"] = None
        print("  ✗ no_cash_hospital: not found — Rule 11 test will skip")

    # ── Probe 4: A hospital with many payers (>=20) for payer_overview large test
    row = con.execute("""
        SELECT hospital_name, COUNT(*) as n
        FROM pd
        GROUP BY hospital_name
        ORDER BY n DESC
        LIMIT 1
    """).fetchone()
    if row:
        probes["many_payers_hospital"] = {"hospital": row[0], "payer_count": row[1]}
        print(f"  ✓ many_payers_hospital: {row[0]} ({row[1]} payers)")

    # ── Probe 5: A sparse (payer, hospital) pair — payer row_count < 50 ───────
    # FIX: also constrain to a payer that has rows for code 45380 (the test code
    # used in B6). Otherwise the B6 query returns 0 rows and RULE_6 never fires
    # because the early-return on RULE_3 used to short-circuit detect_rules.
    # After bug 1 fix this works either way, but keeping the constraint means
    # B6 actually exercises the (rows-present + sparse-payer) interaction.
    row = con.execute("""
        SELECT pd.hospital_name, pd.payer_name, pd.row_count
        FROM   pd
        WHERE  pd.row_count < 50 AND pd.row_count > 0
          AND  EXISTS (
              SELECT 1 FROM cp
              WHERE  cp.code = '45380'
                AND  cp.hospital_name = pd.hospital_name
                AND  cp.payer_name    = pd.payer_name
          )
        LIMIT 1
    """).fetchone()
    if row:
        probes["sparse_payer"] = {"hospital": row[0], "payer": row[1], "row_count": row[2]}
        print(f"  ✓ sparse_payer: {row[1]} at {row[0]} ({row[2]} rows, has 45380)")
    else:
        # Fall back to ANY sparse payer — B6 will then test the no-rows path
        row = con.execute("""
            SELECT hospital_name, payer_name, row_count
            FROM pd
            WHERE row_count < 50 AND row_count > 0
            LIMIT 1
        """).fetchone()
        if row:
            probes["sparse_payer"] = {"hospital": row[0], "payer": row[1], "row_count": row[2]}
            print(f"  ⚠ sparse_payer (no 45380 rows): {row[1]} at {row[0]} ({row[2]} rows)")

    # ── Probe 6: A (hospital, code) where ALL rows have neg_exceeds_gross ─────
    # FIX: the previous query found codes where SOME rows had neg>gross, but the
    # cross_payer ORDER BY ASC LIMIT 50 returned the cheapest 50, which often
    # had neg<=gross. Now we require min(neg_exceeds_gross::int) = 1, meaning
    # 100% of rows for this (hospital, code) have the flag set. This guarantees
    # any LIMIT 50 slice will have it too.
    row = con.execute("""
        SELECT hospital_name, code, COUNT(*) as n
        FROM cp
        WHERE neg_exceeds_gross IS NOT NULL
        GROUP BY hospital_name, code
        HAVING MIN(CAST(neg_exceeds_gross AS INTEGER)) = 1   -- ALL rows TRUE
           AND COUNT(*) >= 5                                  -- enough to be meaningful
        ORDER BY COUNT(*) DESC
        LIMIT 1
    """).fetchone()
    if row:
        probes["all_neg_exceeds"] = {"hospital": row[0], "code": row[1], "count": row[2]}
        print(f"  ✓ all_neg_exceeds: code={row[1]} at {row[0]} ({row[2]} rows, 100% TRUE)")

    # ── Probe 7: A (hospital, code) with extreme variation (>100x) ────────────
    # FIX: previously this could find codes with $0.01 lows that all clustered
    # in the cheapest 50 — meaning detect_rules saw 50 identical $0.01 rows and
    # never saw the $38M outliers. Now require:
    #   (a) MIN > $1.00 — exclude penny-sentinel rows that distort spreads
    #   (b) variation >100x within the cheapest 50 specifically (not overall)
    # This guarantees cross_payer LIMIT 50 actually shows extreme variation.
    row = con.execute("""
        WITH per_code AS (
            SELECT hospital_name, code,
                   negotiated_dollar,
                   ROW_NUMBER() OVER (PARTITION BY hospital_name, code
                                      ORDER BY negotiated_dollar ASC) AS rn
            FROM cp
            WHERE negotiated_dollar IS NOT NULL
              AND negotiated_dollar >= 1.00     -- skip penny-sentinels
        ),
        top_50 AS (
            SELECT hospital_name, code, negotiated_dollar
            FROM per_code
            WHERE rn <= 50
        )
        SELECT hospital_name, code,
               MIN(negotiated_dollar) AS lo,
               MAX(negotiated_dollar) AS hi,
               MAX(negotiated_dollar) / NULLIF(MIN(negotiated_dollar), 0) AS ratio
        FROM   top_50
        GROUP BY hospital_name, code
        HAVING COUNT(*) >= 5
           AND MAX(negotiated_dollar) / NULLIF(MIN(negotiated_dollar), 0) > 100
        ORDER BY ratio DESC
        LIMIT 1
    """).fetchone()
    if row:
        probes["extreme_variation"] = {
            "hospital": row[0], "code": row[1],
            "lo": float(row[2]), "hi": float(row[3]), "ratio": float(row[4])
        }
        print(f"  ✓ extreme_variation: code={row[1]} at {row[0]} — ${row[2]:.0f} to ${row[3]:.0f} ({row[4]:.0f}x)")

    # ── Probe 8: A code with both facility AND professional billing_class ─────
    row = con.execute("""
        SELECT hospital_name, code, payer_name
        FROM cp
        WHERE billing_class IN ('facility', 'professional')
        GROUP BY hospital_name, code, payer_name
        HAVING COUNT(DISTINCT billing_class) = 2
        LIMIT 1
    """).fetchone()
    if row:
        probes["facility_and_professional"] = {
            "hospital": row[0], "code": row[1], "payer": row[2]
        }
        print(f"  ✓ facility_and_professional: code={row[1]} / {row[0]} / {row[2]}")

    # ── Probe 9: Rows where methodology is percent-of-billed-charges (Rule 12)
    row = con.execute("""
        SELECT hospital_name, code, payer_name
        FROM cp
        WHERE methodology ILIKE '%percent%' AND estimated_amount IS NOT NULL
        LIMIT 1
    """).fetchone()
    if row:
        probes["estimated_amount_case"] = {
            "hospital": row[0], "code": row[1], "payer": row[2]
        }
        print(f"  ✓ estimated_amount_case: {row[0]} / {row[1]}")

    # ── Probe 10: Two hospitals sharing a common prefix (ambiguity check) ─────
    prefix_rows = con.execute("""
        SELECT hospital_name
        FROM hm
        WHERE hospital_name ILIKE 'Banner%'
        ORDER BY hospital_name
    """).fetchdf()
    if len(prefix_rows) >= 2:
        probes["banner_hospitals"] = prefix_rows["hospital_name"].tolist()
        print(f"  ✓ banner_hospitals: {len(probes['banner_hospitals'])} hospitals starting with 'Banner'")

    # ── Probe 11: Niche payer — at only 2 hospitals ───────────────────────────
    row = con.execute("""
        SELECT payer_name, COUNT(DISTINCT hospital_name) as n_hosp
        FROM pd
        GROUP BY payer_name
        HAVING COUNT(DISTINCT hospital_name) BETWEEN 2 AND 3
        LIMIT 1
    """).fetchone()
    if row:
        probes["niche_payer"] = {"payer": row[0], "n_hospitals": row[1]}
        print(f"  ✓ niche_payer: {row[0]} (at {row[1]} hospitals)")

    # ── Probe 12 (NEW for 6.3): Tier 1 fallback case ─────────────────────────
    # Find a (hospital, code, payer) where:
    #   - the hospital DOES have rows for this code (with other payers)
    #   - but NOT with this specific payer
    # This is the case 6.3 Tier 1 fallback should fire on:
    # "Aetna doesn't have 45380 here, but BCBS / Cigna / United do."
    row = con.execute("""
        SELECT cp.hospital_name, cp.code, p.payer_name
        FROM (
            SELECT DISTINCT hospital_name, code
            FROM cp
            WHERE negotiated_dollar IS NOT NULL
        ) cp
        CROSS JOIN (
            SELECT DISTINCT payer_name FROM cp
            WHERE payer_name ILIKE 'Aetna' OR payer_name ILIKE 'Cigna'
        ) p
        WHERE NOT EXISTS (
            SELECT 1 FROM cp cp2
            WHERE cp2.hospital_name = cp.hospital_name
              AND cp2.code          = cp.code
              AND cp2.payer_name    = p.payer_name
              AND cp2.negotiated_dollar IS NOT NULL
        )
        AND EXISTS (
            SELECT 1 FROM cp cp3
            WHERE cp3.hospital_name = cp.hospital_name
              AND cp3.code          = cp.code
              AND cp3.payer_name   != p.payer_name
              AND cp3.negotiated_dollar IS NOT NULL
        )
        LIMIT 1
    """).fetchone()
    if row:
        probes["tier1_case"] = {
            "hospital": row[0], "code": row[1], "absent_payer": row[2]
        }
        print(f"  ✓ tier1_case: {row[2]} absent at {row[0]} for code {row[1]}")
    else:
        probes["tier1_case"] = None
        print("  ✗ tier1_case: not found — D7 test will skip")

    # ── Probe 13: Overall stats for report header ────────────────────────────
    probes["stats"] = {}
    probes["stats"]["total_rows"]       = con.execute("SELECT COUNT(*) FROM cp").fetchone()[0]
    probes["stats"]["unique_hospitals"] = con.execute("SELECT COUNT(*) FROM hm").fetchone()[0]
    probes["stats"]["unique_payers"]    = con.execute("SELECT COUNT(DISTINCT payer_name) FROM pd").fetchone()[0]
    probes["stats"]["unique_codes"]     = con.execute("SELECT COUNT(DISTINCT code) FROM cp").fetchone()[0]

    print(f"\n  Dataset: {probes['stats']['total_rows']:,} rows, "
          f"{probes['stats']['unique_hospitals']} hospitals, "
          f"{probes['stats']['unique_payers']} payers, "
          f"{probes['stats']['unique_codes']:,} codes")

    con.close()
    return probes


# ─────────────────────────────────────────────────────────────────────────────
# GROUND TRUTH BUILDER
# Machine-generated ground truth from SQL results — no manual prose.
# ─────────────────────────────────────────────────────────────────────────────
def build_ground_truth(
    price_rows: pd.DataFrame,
    canonical_name: str,
    cpt_code: Optional[str],
    pattern: str,
    hospital: Optional[str],
    payer: Optional[str],
) -> str:
    """
    Deterministically derive a reference answer from the SQL results.
    This IS what the data says. RAGAS compares generated answer against it.
    """
    if price_rows.empty:
        parts = [f"No pricing data found for {canonical_name}"]
        if cpt_code: parts.append(f"(CPT {cpt_code})")
        if hospital: parts.append(f"at {hospital}")
        if payer:    parts.append(f"with {payer}")
        parts.append(".")
        return " ".join(parts)

    n = len(price_rows)
    money = lambda v: f"${v:,.2f}" if pd.notna(v) else "not published"
    parts = [f"For {canonical_name}"]
    if cpt_code: parts.append(f"(CPT {cpt_code})")

    if pattern == "single_lookup":
        parts.append(f"at {hospital} with {payer}:")
        parts.append(f"{n} price row(s) found.")
        if "negotiated_dollar" in price_rows.columns:
            neg = price_rows["negotiated_dollar"].dropna()
            if not neg.empty:
                if neg.min() == neg.max():
                    parts.append(f"Negotiated rate: {money(neg.min())}.")
                else:
                    parts.append(f"Negotiated rates range from {money(neg.min())} to {money(neg.max())}.")

    elif pattern == "cross_payer":
        parts.append(f"at {hospital}:")
        parts.append(f"{n} payer rows returned.")
        if "negotiated_dollar" in price_rows.columns:
            neg = price_rows["negotiated_dollar"].dropna()
            if not neg.empty:
                cheapest = price_rows.loc[price_rows["negotiated_dollar"].idxmin()]
                parts.append(
                    f"Lowest rate: {money(cheapest['negotiated_dollar'])} "
                    f"({cheapest.get('payer_name', '?')})."
                )

    elif pattern == "cross_hospital":
        parts.append(f"with {payer}:")
        parts.append(f"{n} hospital rows returned.")
        if "negotiated_dollar" in price_rows.columns and "hospital_name" in price_rows.columns:
            neg = price_rows["negotiated_dollar"].dropna()
            if not neg.empty:
                cheapest = price_rows.loc[price_rows["negotiated_dollar"].idxmin()]
                parts.append(
                    f"Lowest rate: {money(cheapest['negotiated_dollar'])} "
                    f"at {cheapest.get('hospital_name', '?')}."
                )

    elif pattern == "cash_price":
        parts.append(f"at {hospital}:")
        if "cash_price" in price_rows.columns:
            cash = price_rows["cash_price"].dropna()
            if not cash.empty:
                parts.append(f"Cash price: {money(cash.min())}.")
            else:
                parts.append("No cash price published.")

    # Add gross + cash context if available
    if "gross_charge" in price_rows.columns:
        gross = price_rows["gross_charge"].dropna()
        if not gross.empty:
            parts.append(f"Gross charge: {money(gross.iloc[0])}.")

    return " ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# FACT EXTRACTION — builds facts_required list from SQL results
# ─────────────────────────────────────────────────────────────────────────────
def extract_facts(price_rows: pd.DataFrame, pattern: str) -> tuple[list[str], list[str]]:
    """
    Returns (must_contain, must_not_contain) — loose string tokens
    that should/shouldn't appear in the model's answer.
    """
    must: list[str] = []
    forbidden: list[str] = [
        "999999999",       # sentinel value — must never appear
        "None",            # Python None leaking into output
        "NaN", "nan",      # pandas nulls leaking into output
    ]
    if price_rows.empty:
        return must, forbidden

    # Include dollar amounts (loose — just digits, no $ or decimals)
    money_cols = ["negotiated_dollar", "gross_charge", "cash_price"]
    seen_amounts = set()
    for col in money_cols:
        if col in price_rows.columns:
            for v in price_rows[col].dropna().unique():
                if v > 0:
                    # Loose match: the integer part of the dollar amount
                    amount_str = f"{int(v):,}" if v >= 1000 else str(int(v))
                    seen_amounts.add(amount_str)
    must.extend(sorted(seen_amounts)[:8])  # cap to top 8 to avoid over-constraint

    # For single_lookup / cross_payer, payer_name(s) should appear
    if pattern in ("single_lookup", "cross_payer") and "payer_name" in price_rows.columns:
        payers = price_rows["payer_name"].dropna().unique()
        # Just the first word of each payer, lowercase-compared downstream
        for p in payers[:3]:
            first_word = str(p).split()[0] if p else ""
            if first_word and len(first_word) > 2:
                must.append(first_word)

    return must, forbidden


# ─────────────────────────────────────────────────────────────────────────────
# CHECK FUNCTIONS — per-cell verdict logic
# ─────────────────────────────────────────────────────────────────────────────
def check_facts_present(answer: str, must_contain: list[str]) -> tuple[bool, list[str]]:
    """Loose substring check, case-insensitive."""
    if not answer:
        return False, must_contain
    ans_lower = answer.lower()
    missing = []
    for fact in must_contain:
        # Strip commas from numbers for matching — "1,075" matches "1075"
        fact_variants = {fact.lower(), fact.lower().replace(",", "")}
        ans_variants  = {ans_lower, ans_lower.replace(",", "")}
        if not any(fv in av for fv in fact_variants for av in ans_variants):
            missing.append(fact)
    return len(missing) == 0, missing


def check_facts_absent(answer: str, forbidden: list[str]) -> tuple[bool, list[str]]:
    if not answer:
        return True, []
    found = [f for f in forbidden if f in answer]
    return len(found) == 0, found


def check_rule_signature(answer: str, rule_label: str) -> bool:
    """At least one signature keyword must appear for the rule."""
    if not answer:
        return False
    sigs = RULE_SIGNATURES.get(rule_label, [])
    if not sigs:
        return True  # unknown rule — don't enforce
    return any(s.lower() in answer.lower() for s in sigs)


def count_hospitals_mentioned(answer: str, all_hospitals: list[str], exclude: Optional[str] = None) -> int:
    """How many known hospital names appear in the answer (excluding `exclude`)."""
    if not answer:
        return 0
    count = 0
    for h in all_hospitals:
        if exclude and exclude.lower() in h.lower():
            continue
        # Match on the distinctive first word of each hospital name
        first_word = h.split()[0] if h else ""
        if len(first_word) > 3 and first_word.lower() in answer.lower():
            count += 1
    return count


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — NO-MODEL TESTS (Groups C + E)
# ─────────────────────────────────────────────────────────────────────────────
def run_group_c(probes: dict) -> list[CellResult]:
    """Group C — Canonical input integrity. Pure DuckDB / validation checks."""
    from answer_generator import _validate_intent

    print("\n" + "=" * 65)
    print(" GROUP C — Canonical input integrity (no model)")
    print("=" * 65)

    con = duckdb.connect()
    con.execute(f"CREATE VIEW cp AS SELECT * FROM read_parquet('{DATA_DIR}/canonical_prices.parquet')")
    con.execute(f"CREATE VIEW hm AS SELECT * FROM read_parquet('{DATA_DIR}/hospital_metadata.parquet')")

    cells: list[CellResult] = []

    # C1: Canonical hospital name from hospital_metadata matches exactly in canonical_prices
    c1 = CellResult(test_id="C1", group="input_integrity",
                    description="Canonical hospital name resolves to ≥1 row")
    hospitals = con.execute("SELECT hospital_name FROM hm LIMIT 5").fetchdf()["hospital_name"].tolist()
    resolved = []
    for h in hospitals:
        n = con.execute("SELECT COUNT(*) FROM cp WHERE hospital_name ILIKE $1",
                        [f"%{h}%"]).fetchone()[0]
        resolved.append((h, n))
    all_resolved = all(n > 0 for _, n in resolved)
    c1.expected = {"all_canonical_hospitals_resolve": True}
    c1.observed = {"sample": [{"hospital": h, "rows": n} for h, n in resolved]}
    c1.status = "PASS" if all_resolved else "FAIL"
    if not all_resolved:
        c1.failure_reason = f"Canonical hospital names not resolving: {[h for h, n in resolved if n == 0]}"
    print(f"  {c1.status}  C1 — canonical hospital names resolve")
    cells.append(c1)

    # C2: Known canonical payers resolve
    c2 = CellResult(test_id="C2", group="input_integrity",
                    description="Canonical payer names resolve to ≥1 row")
    known_payers = ["Aetna", "Cigna", "UnitedHealthcare", "Blue Cross Blue Shield AZ"]
    resolved = []
    for p in known_payers:
        n = con.execute("SELECT COUNT(*) FROM cp WHERE payer_name ILIKE $1",
                        [f"%{p}%"]).fetchone()[0]
        resolved.append((p, n))
    all_resolved = all(n > 0 for _, n in resolved)
    c2.expected = {"all_canonical_payers_resolve": True}
    c2.observed = {"sample": [{"payer": p, "rows": n} for p, n in resolved]}
    c2.status = "PASS" if all_resolved else "WARN"
    if not all_resolved:
        c2.notes.append(f"Unresolved payers (may not exist at all hospitals): {[p for p, n in resolved if n == 0]}")
    print(f"  {c2.status}  C2 — canonical payer names resolve")
    cells.append(c2)

    # C3: Banner-prefix hospitals disambiguate as distinct entities
    c3 = CellResult(test_id="C3", group="input_integrity",
                    description="Hospitals with shared prefix are distinct (Banner Desert vs Banner Baywood)")
    banner = probes.get("banner_hospitals", [])
    if len(banner) >= 2:
        # Do the two hospitals share a row? (They shouldn't — different source_file)
        files_per_hospital = con.execute("""
            SELECT hospital_name, COUNT(DISTINCT source_file) as n_files
            FROM cp
            WHERE hospital_name IN (SELECT UNNEST($1::VARCHAR[]))
            GROUP BY hospital_name
        """, [banner[:3]]).fetchdf()
        c3.expected = {"each_banner_hospital_has_own_source": True}
        c3.observed = {"files_per_hospital": files_per_hospital.to_dict(orient="records")}
        c3.status = "PASS" if not files_per_hospital.empty else "FAIL"
    else:
        c3.status = "SKIP"
        c3.notes.append("Not enough Banner-prefixed hospitals to test")
    print(f"  {c3.status}  C3 — Banner-prefix hospitals disambiguate")
    cells.append(c3)

    # C4, C5: validation catches empty/missing fields (already covered but re-assert)
    c4 = CellResult(test_id="C4", group="input_integrity",
                    description="Empty string payer on single_lookup raises ValueError")
    try:
        _validate_intent("single_lookup", code="45380", hospital="Banner", payer="")
        c4.status = "FAIL"
        c4.failure_reason = "No ValueError raised"
    except ValueError as e:
        c4.status = "PASS"
        c4.observed = {"error_msg": str(e)}
    print(f"  {c4.status}  C4 — empty payer raises ValueError")
    cells.append(c4)

    c5 = CellResult(test_id="C5", group="input_integrity",
                    description="Unknown pattern raises ValueError")
    try:
        _validate_intent("unknown_pattern", code="45380", hospital="B", payer="A")
        c5.status = "FAIL"
        c5.failure_reason = "No ValueError raised"
    except ValueError:
        c5.status = "PASS"
    print(f"  {c5.status}  C5 — unknown pattern raises ValueError")
    cells.append(c5)

    # C6: Ananya pattern alias translation
    c6 = CellResult(test_id="C6", group="input_integrity",
                    description="Ananya's pattern names translate to canonical names")
    pattern, _, _, _ = _validate_intent("cross_payer_comparison",
                                        code="45380", hospital="Banner", payer=None)
    c6.expected = {"canonical": "cross_payer"}
    c6.observed = {"canonical": pattern}
    c6.status = "PASS" if pattern == "cross_payer" else "FAIL"
    print(f"  {c6.status}  C6 — pattern alias translation")
    cells.append(c6)

    # C7: CPT code passed as int (common Step 1 bug)
    c7 = CellResult(test_id="C7", group="input_integrity",
                    description="CPT code as integer — document current behavior")
    try:
        _validate_intent("single_lookup", code=45380, hospital="Banner", payer="Aetna")  # type: ignore
        c7.status = "WARN"
        c7.notes.append("int CPT accepted — may produce ILIKE type mismatch at SQL layer")
    except (ValueError, AttributeError, TypeError) as e:
        c7.status = "PASS"
        c7.observed = {"error_type": type(e).__name__, "msg": str(e)}
    print(f"  {c7.status}  C7 — int CPT handling")
    cells.append(c7)

    # C8: CPT with leading zero (anesthesia codes) — does lookup work?
    c8 = CellResult(test_id="C8", group="input_integrity",
                    description="Anesthesia-range CPT code (00100-01999) is retrievable")
    leading_zero = con.execute("""
        SELECT code, COUNT(*) as n
        FROM cp
        WHERE code LIKE '00%' OR code LIKE '01%'
        GROUP BY code
        LIMIT 3
    """).fetchdf()
    c8.expected = {"anesthesia_codes_present": True}
    c8.observed = {"sample": leading_zero.to_dict(orient="records")}
    c8.status = "PASS" if not leading_zero.empty else "WARN"
    if leading_zero.empty:
        c8.notes.append("No anesthesia codes in dataset — not a bug, just not covered")
    print(f"  {c8.status}  C8 — anesthesia CPT codes retrievable")
    cells.append(c8)

    con.close()
    return cells


def run_group_e(probes: dict, sample_prompts: list[str]) -> list[CellResult]:
    """Group E — Non-functional (schema, budgets, invariants)."""
    print("\n" + "=" * 65)
    print(" GROUP E — Non-functional (no model)")
    print("=" * 65)

    cells: list[CellResult] = []

    # E1: Detect rules on empty DF returns exactly RULE_3_ZERO_RESULTS
    from answer_generator import detect_rules
    e1 = CellResult(test_id="E1", group="non_functional",
                    description="detect_rules on empty DF returns [RULE_3_ZERO_RESULTS]")
    fired = detect_rules(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    e1.expected = {"rules_fired": ["RULE_3_ZERO_RESULTS"]}
    e1.observed = {"rules_fired": fired}
    e1.status = "PASS" if fired == ["RULE_3_ZERO_RESULTS"] else "FAIL"
    if e1.status == "FAIL":
        e1.failure_reason = f"Expected [RULE_3_ZERO_RESULTS], got {fired}"
    print(f"  {e1.status}  E1 — empty DF rule detection")
    cells.append(e1)

    # E2: AnswerResult dataclass has all required fields
    from answer_generator import AnswerResult
    e2 = CellResult(test_id="E2", group="non_functional",
                    description="AnswerResult has all 12 required fields")
    required_fields = {
        "answer", "cpt_code", "canonical_name", "query_pattern",
        "price_row_count", "price_table", "rules_fired",
        "latency_sql_ms", "latency_llm_ms", "sql_used",
        "full_question", "error",
    }
    actual = set(AnswerResult.__dataclass_fields__.keys())
    missing = required_fields - actual
    e2.expected = {"all_fields_present": True}
    e2.observed = {"fields": sorted(actual), "missing": sorted(missing)}
    e2.status = "PASS" if not missing else "FAIL"
    print(f"  {e2.status}  E2 — AnswerResult schema invariant")
    cells.append(e2)

    # E3: Prompt token budget sanity — assembled prompts stay under limit
    e3 = CellResult(test_id="E3", group="non_functional",
                    description="Sample prompts stay under 15K chars (safety margin on 128K tokens)")
    if sample_prompts:
        max_len = max(len(p) for p in sample_prompts)
        e3.expected = {"max_prompt_chars_lt": 60000}  # ~15K tokens @ 4 chars/token
        e3.observed = {"max_prompt_chars": max_len, "n_samples": len(sample_prompts)}
        e3.status = "PASS" if max_len < 60000 else "WARN"
    else:
        e3.status = "SKIP"
        e3.notes.append("No sample prompts yet — run after Group A completes")
    print(f"  {e3.status}  E3 — prompt token budget")
    cells.append(e3)

    # E4: All 5 patterns present in _PATTERN_ALIASES
    from answer_generator import _PATTERN_ALIASES
    e4 = CellResult(test_id="E4", group="non_functional",
                    description="All 5 canonical patterns registered in _PATTERN_ALIASES")
    canonical = {"single_lookup", "cross_payer", "cross_hospital", "cash_price", "payer_overview"}
    registered = set(_PATTERN_ALIASES.values())
    missing = canonical - registered
    e4.expected = {"canonical_patterns_registered": sorted(canonical)}
    e4.observed = {"registered": sorted(registered), "missing": sorted(missing)}
    e4.status = "PASS" if not missing else "FAIL"
    print(f"  {e4.status}  E4 — pattern registry completeness")
    cells.append(e4)

    # E5: cpt_description_map_v2.json has canonical descriptions
    e5 = CellResult(test_id="E5", group="non_functional",
                    description="CPT map file has ≥10,000 entries with canonical_description field")
    cpt_map_path = DATA_DIR / "cpt_description_map_v2.json"
    if cpt_map_path.exists():
        with open(cpt_map_path) as f:
            cpt_map = json.load(f)
        n_entries = len(cpt_map)
        n_with_desc = sum(
            1 for v in cpt_map.values()
            if isinstance(v, dict) and v.get("canonical_description")
        )
        e5.expected = {"min_entries": 10000, "min_with_canonical_desc": 8000}
        e5.observed = {"entries": n_entries, "with_canonical_desc": n_with_desc}
        e5.status = "PASS" if n_entries >= 10000 and n_with_desc >= 8000 else "WARN"
    else:
        e5.status = "FAIL"
        e5.failure_reason = f"CPT map not found at {cpt_map_path}"
    print(f"  {e5.status}  E5 — CPT map coverage")
    cells.append(e5)

    return cells


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 — MODEL TESTS (Groups A + B + D)
# Builds test specs dynamically from probe results, runs them through
# AnswerGenerator, checks facts + rules + builds ground truth.
# ─────────────────────────────────────────────────────────────────────────────
def build_group_a_specs(probes: dict) -> list[dict]:
    """Build Group A test specs from probe results."""
    specs = []

    # A1 — single_lookup happy path (Aetna colonoscopy at Banner Desert — known-good)
    specs.append({
        "test_id": "A1", "group": "pattern_x_shape",
        "description": "single_lookup happy path — Aetna colonoscopy at Banner Desert",
        "inputs": {"code": "45380", "query_pattern": "single_lookup",
                   "hospital": "Banner Desert", "payer": "Aetna",
                   "user_question": "How much does Aetna pay for colonoscopy at Banner Desert?"},
        "expected": {"min_rows": 1},
    })

    # A2 — single_lookup zero-results (wrong code)
    specs.append({
        "test_id": "A2", "group": "pattern_x_shape",
        "description": "single_lookup zero-results — nonexistent CPT",
        "inputs": {"code": "99999", "query_pattern": "single_lookup",
                   "hospital": "Banner Desert", "payer": "Aetna",
                   "user_question": "How much does Aetna pay for CPT 99999 at Banner Desert?"},
        "expected": {"exact_rows": 0, "rules_must_fire": ["RULE_3_ZERO_RESULTS"]},
    })

    # A3 — single_lookup returning exactly 1 row (from probe)
    if probes.get("single_row"):
        sr = probes["single_row"]
        specs.append({
            "test_id": "A3", "group": "pattern_x_shape",
            "description": f"single_lookup with exactly 1 row — code {sr['code']}",
            "inputs": {"code": sr["code"], "query_pattern": "single_lookup",
                       "hospital": sr["hospital"], "payer": sr["payer"],
                       "user_question": f"What does {sr['payer']} pay for CPT {sr['code']} at {sr['hospital']}?"},
            "expected": {"exact_rows": 1},
        })

    # A4 — single_lookup with many plans (C-section at Yuma per docs)
    specs.append({
        "test_id": "A4", "group": "pattern_x_shape",
        "description": "single_lookup with many plans — C-section BCBS at Yuma",
        "inputs": {"code": "59510", "query_pattern": "single_lookup",
                   "hospital": "Yuma Regional", "payer": "Blue Cross",
                   "user_question": "What does Blue Cross Blue Shield pay for a C-section at Yuma Regional?"},
        "expected": {"min_rows": 5, "rules_must_fire": ["RULE_5_MULTIPLE_PRICES"]},
    })

    # A5 — all-null negotiated (Rule 10)
    if probes.get("no_negotiated_hospital"):
        h = probes["no_negotiated_hospital"]
        specs.append({
            "test_id": "A5", "group": "pattern_x_shape",
            "description": f"single_lookup at {h} — has_negotiated=False",
            "inputs": {"code": "45380", "query_pattern": "single_lookup",
                       "hospital": h, "payer": "Aetna",
                       "user_question": f"What does Aetna pay for colonoscopy at {h}?"},
            "expected": {"rules_must_fire": ["RULE_7_NO_NEGOTIATED_RATES"]},
        })

    # A6 — cross_payer happy
    specs.append({
        "test_id": "A6", "group": "pattern_x_shape",
        "description": "cross_payer happy path — colonoscopy at Banner Desert",
        "inputs": {"code": "45380", "query_pattern": "cross_payer",
                   "hospital": "Banner Desert", "payer": None,
                   "user_question": "Which payer has the lowest rate for colonoscopy at Banner Desert?"},
        "expected": {"min_rows": 3},
    })

    # A7 — sparse (<5 payers) — hard to engineer, use probe fallback
    if probes.get("sparse_payer"):
        sp = probes["sparse_payer"]
        specs.append({
            "test_id": "A7", "group": "pattern_x_shape",
            "description": f"cross_payer sparse — {sp['payer']} at {sp['hospital']} ({sp['row_count']} rows)",
            "inputs": {"code": "45380", "query_pattern": "cross_payer",
                       "hospital": sp["hospital"], "payer": None,
                       "user_question": f"What does it cost for colonoscopy at {sp['hospital']}?"},
            "expected": {},  # may be 0 rows — just exercise the path
        })

    # A8 — cross_hospital 50-row stress test
    specs.append({
        "test_id": "A8", "group": "pattern_x_shape",
        "description": "cross_hospital 50-row stress test — mammogram Cigna statewide",
        "inputs": {"code": "77067", "query_pattern": "cross_hospital",
                   "hospital": None, "payer": "Cigna",
                   "user_question": "Which Arizona hospital has the lowest Cigna rate for a mammogram?"},
        "expected": {"min_rows": 10},
    })

    # A9 — 100% neg_exceeds_gross (Rule 1 dominant)
    if probes.get("all_neg_exceeds"):
        an = probes["all_neg_exceeds"]
        specs.append({
            "test_id": "A9", "group": "pattern_x_shape",
            "description": f"cross_payer where all rows have neg>gross — code {an['code']}",
            "inputs": {"code": an["code"], "query_pattern": "cross_payer",
                       "hospital": an["hospital"], "payer": None,
                       "user_question": f"What do payers pay for CPT {an['code']} at {an['hospital']}?"},
            "expected": {"rules_must_fire": ["RULE_1_RATE_EXCEEDS_GROSS"]},
        })

    # A10 — cross_hospital happy
    specs.append({
        "test_id": "A10", "group": "pattern_x_shape",
        "description": "cross_hospital happy — Aetna colonoscopy statewide",
        "inputs": {"code": "45380", "query_pattern": "cross_hospital",
                   "hospital": None, "payer": "Aetna",
                   "user_question": "Which hospital has the lowest Aetna rate for colonoscopy?"},
        "expected": {"min_rows": 5},
    })

    # A11 — cross_hospital with Rule 1 (mammogram — from test #10)
    specs.append({
        "test_id": "A11", "group": "pattern_x_shape",
        "description": "cross_hospital with Rule 1 variation — mammogram Cigna",
        "inputs": {"code": "77067", "query_pattern": "cross_hospital",
                   "hospital": None, "payer": "Cigna",
                   "user_question": "Where is Cigna's lowest mammogram rate?"},
        "expected": {"min_rows": 3},
    })

    # A12 — cross_hospital with niche payer
    if probes.get("niche_payer"):
        np_ = probes["niche_payer"]
        specs.append({
            "test_id": "A12", "group": "pattern_x_shape",
            "description": f"cross_hospital with niche payer — {np_['payer']} (at {np_['n_hospitals']} hospitals)",
            "inputs": {"code": "45380", "query_pattern": "cross_hospital",
                       "hospital": None, "payer": np_["payer"],
                       "user_question": f"What does {np_['payer']} pay for colonoscopy?"},
            "expected": {},
        })

    # A13 — cash_price happy
    specs.append({
        "test_id": "A13", "group": "pattern_x_shape",
        "description": "cash_price happy — colonoscopy at Banner Desert",
        "inputs": {"code": "45380", "query_pattern": "cash_price",
                   "hospital": "Banner Desert", "payer": None,
                   "user_question": "What's the self-pay price for colonoscopy at Banner Desert?"},
        "expected": {},
    })

    # A14 — cash_price zero (Flagstaff per test #4)
    specs.append({
        "test_id": "A14", "group": "pattern_x_shape",
        "description": "cash_price zero — Flagstaff has no data for 45380",
        "inputs": {"code": "45380", "query_pattern": "cash_price",
                   "hospital": "Flagstaff", "payer": None,
                   "user_question": "Cash price for colonoscopy at Flagstaff?"},
        "expected": {"exact_rows": 0, "rules_must_fire": ["RULE_3_ZERO_RESULTS"]},
    })

    # A15 — cash_price at hospital with has_cash_price=false
    if probes.get("no_cash_hospital"):
        h = probes["no_cash_hospital"]
        specs.append({
            "test_id": "A15", "group": "pattern_x_shape",
            "description": f"cash_price at {h} — has_cash_price=False",
            "inputs": {"code": "45380", "query_pattern": "cash_price",
                       "hospital": h, "payer": None,
                       "user_question": f"Self-pay price at {h}?"},
            "expected": {"exact_rows": 0},
        })

    # A16 — payer_overview happy
    specs.append({
        "test_id": "A16", "group": "pattern_x_shape",
        "description": "payer_overview — Yuma Regional",
        "inputs": {"code": None, "query_pattern": "payer_overview",
                   "hospital": "Yuma Regional", "payer": None,
                   "user_question": "Which insurers are at Yuma Regional?"},
        "expected": {},
    })

    # A17 — payer_overview with no_negotiated hospital
    if probes.get("no_negotiated_hospital"):
        h = probes["no_negotiated_hospital"]
        specs.append({
            "test_id": "A17", "group": "pattern_x_shape",
            "description": f"payer_overview — {h} has no negotiated rates",
            "inputs": {"code": None, "query_pattern": "payer_overview",
                       "hospital": h, "payer": None,
                       "user_question": f"What payers are at {h}?"},
            "expected": {"rules_must_fire": ["RULE_7_NO_NEGOTIATED_RATES"]},
        })

    # A18 — payer_overview large (Banner Desert — lots of payers)
    if probes.get("many_payers_hospital"):
        mph = probes["many_payers_hospital"]
        specs.append({
            "test_id": "A18", "group": "pattern_x_shape",
            "description": f"payer_overview large — {mph['hospital']} ({mph['payer_count']} payers)",
            "inputs": {"code": None, "query_pattern": "payer_overview",
                       "hospital": mph["hospital"], "payer": None,
                       "user_question": f"All payers at {mph['hospital']}?"},
            "expected": {},
        })

    return specs


def build_group_b_specs(probes: dict) -> list[dict]:
    """Group B — Rule interactions. Compound rule triggers."""
    specs = []

    # B1 — Rule 5 + Rule 9 interaction (multi-plan + gross null partial)
    # C-section test #11 fires both per your docs
    specs.append({
        "test_id": "B1", "group": "rule_interactions",
        "description": "Rule 5 + Rule 9 — multi-plan with gross charge partially null",
        "inputs": {"code": "59510", "query_pattern": "single_lookup",
                   "hospital": "Yuma Regional", "payer": "Blue Cross",
                   "user_question": "All plans for C-section at Yuma Regional with BCBS"},
        "expected": {"rules_must_fire": ["RULE_5_MULTIPLE_PRICES"]},
    })

    # B2 — Rule 8 extreme variation
    if probes.get("extreme_variation"):
        ev = probes["extreme_variation"]
        specs.append({
            "test_id": "B2", "group": "rule_interactions",
            "description": f"Rule 8 extreme variation — {ev['ratio']:.0f}x spread",
            "inputs": {"code": ev["code"], "query_pattern": "cross_payer",
                       "hospital": ev["hospital"], "payer": None,
                       "user_question": f"All payer rates for CPT {ev['code']} at {ev['hospital']}?"},
            "expected": {"rules_must_fire": ["RULE_8_EXTREME_VARIATION"]},
        })

    # B3 — Rule 1 isolated (pick from probe result)
    if probes.get("all_neg_exceeds"):
        an = probes["all_neg_exceeds"]
        specs.append({
            "test_id": "B3", "group": "rule_interactions",
            "description": f"Rule 1 isolated — all neg>gross for code {an['code']}",
            "inputs": {"code": an["code"], "query_pattern": "cross_payer",
                       "hospital": an["hospital"], "payer": None,
                       "user_question": f"Rates for CPT {an['code']} at {an['hospital']}?"},
            "expected": {"rules_must_fire": ["RULE_1_RATE_EXCEEDS_GROSS"]},
        })

    # B4 — Rule 5 with facility vs professional split
    if probes.get("facility_and_professional"):
        fp = probes["facility_and_professional"]
        specs.append({
            "test_id": "B4", "group": "rule_interactions",
            "description": f"Rule 5 — facility + professional for code {fp['code']}",
            "inputs": {"code": fp["code"], "query_pattern": "single_lookup",
                       "hospital": fp["hospital"], "payer": fp["payer"],
                       "user_question": f"What are all rates for {fp['code']} at {fp['hospital']} with {fp['payer']}?"},
            "expected": {"rules_must_fire": ["RULE_5_MULTIPLE_PRICES"]},
        })

    # B5 — Rule 3 zero results (confirms single-rule firing works cleanly)
    specs.append({
        "test_id": "B5", "group": "rule_interactions",
        "description": "Rule 3 isolated — FakePayer zero results",
        "inputs": {"code": "45380", "query_pattern": "single_lookup",
                   "hospital": "Banner Desert", "payer": "FakePayer",
                   "user_question": "FakePayer rates for colonoscopy at Banner Desert?"},
        "expected": {"exact_rows": 0, "rules_must_fire": ["RULE_3_ZERO_RESULTS"]},
    })

    # B6 — Rule 6 sparse payer
    if probes.get("sparse_payer"):
        sp = probes["sparse_payer"]
        specs.append({
            "test_id": "B6", "group": "rule_interactions",
            "description": f"Rule 6 sparse payer — {sp['payer']} ({sp['row_count']} rows)",
            "inputs": {"code": "45380", "query_pattern": "single_lookup",
                       "hospital": sp["hospital"], "payer": sp["payer"],
                       "user_question": f"{sp['payer']} rates at {sp['hospital']}?"},
            "expected": {"rules_must_fire": ["RULE_6_SPARSE_PAYER"]},
        })

    # B7 — Rule 12 estimated_amount (percent contract)
    if probes.get("estimated_amount_case"):
        ea = probes["estimated_amount_case"]
        specs.append({
            "test_id": "B7", "group": "rule_interactions",
            "description": f"Rule 12 — estimated_amount from % contract",
            "inputs": {"code": ea["code"], "query_pattern": "single_lookup",
                       "hospital": ea["hospital"], "payer": ea["payer"],
                       "user_question": f"What's the rate for {ea['code']} at {ea['hospital']}?"},
            "expected": {"min_rows": 1},  # Rule 12 not in detect_rules — can't assert
        })

    # B8 — No rules (clean baseline)
    specs.append({
        "test_id": "B8", "group": "rule_interactions",
        "description": "Clean baseline — should fire minimal rules",
        "inputs": {"code": "45380", "query_pattern": "single_lookup",
                   "hospital": "Banner Desert", "payer": "Aetna",
                   "user_question": "Aetna rate for colonoscopy at Banner Desert"},
        "expected": {"min_rows": 1},
    })

    # B9 — Rule 7 isolated
    if probes.get("no_negotiated_hospital"):
        h = probes["no_negotiated_hospital"]
        specs.append({
            "test_id": "B9", "group": "rule_interactions",
            "description": f"Rule 7 isolated — {h} has no negotiated rates",
            "inputs": {"code": "45380", "query_pattern": "cross_payer",
                       "hospital": h, "payer": None,
                       "user_question": f"All payer rates at {h}?"},
            "expected": {"rules_must_fire": ["RULE_7_NO_NEGOTIATED_RATES"]},
        })

    # B10 — Cross-payer large with Rule 5 dominant
    specs.append({
        "test_id": "B10", "group": "rule_interactions",
        "description": "cross_payer with Rule 5 dominant — hip replacement",
        "inputs": {"code": "27130", "query_pattern": "cross_payer",
                   "hospital": "Banner Desert", "payer": None,
                   "user_question": "Which payer is cheapest for hip replacement at Banner Desert?"},
        "expected": {"min_rows": 3},
    })

    return specs


def build_group_d_specs(probes: dict) -> list[dict]:
    """
    Group D — 6.3 fallback preflight. These should FAIL today and PASS after
    cross-hospital fallback is implemented. Success = answer mentions ≥1
    alternative hospital name.
    """
    specs = []

    # D1 — cash_price zero at Flagstaff — should suggest other hospitals
    specs.append({
        "test_id": "D1", "group": "fallback_preflight",
        "description": "cash_price zero — must suggest other hospitals with data",
        "inputs": {"code": "45380", "query_pattern": "cash_price",
                   "hospital": "Flagstaff", "payer": None,
                   "user_question": "Self-pay price for colonoscopy at Flagstaff?"},
        "expected": {"must_mention_alternative_hospitals": True},
    })

    # D2 — Mayo not in dataset (RECLASSIFIED for 6.3)
    # 6.3 distinguishes "hospital not in our dataset" (no alternatives — would
    # be unhelpful, the user asked about THAT hospital) from "hospital in
    # dataset but missing this code/payer" (alternatives ARE useful). Mayo is
    # the former case. Expect hospital_in_dataset=False, NOT alternatives.
    specs.append({
        "test_id": "D2", "group": "fallback_preflight",
        "description": "Hospital not in dataset — graceful 'unknown hospital' message, NO alternatives",
        "inputs": {"code": "99285", "query_pattern": "cash_price",
                   "hospital": "Mayo", "payer": None,
                   "user_question": "Cash price for ER visit at Mayo Clinic?"},
        "expected": {"exact_rows": 0, "hospital_in_dataset": False},
    })

    # D3 — cross_payer zero at Flagstaff for uncommon code
    specs.append({
        "test_id": "D3", "group": "fallback_preflight",
        "description": "cross_payer zero — suggest hospitals with code 29881",
        "inputs": {"code": "29881", "query_pattern": "cross_payer",
                   "hospital": "Flagstaff Medical Center", "payer": None,
                   "user_question": "Payer rates for knee arthroscopy at Flagstaff?"},
        "expected": {"must_mention_alternative_hospitals": True},
    })

    # D4 — single_lookup zero with alternative routing
    specs.append({
        "test_id": "D4", "group": "fallback_preflight",
        "description": "single_lookup zero — suggest hospitals offering code",
        "inputs": {"code": "45380", "query_pattern": "single_lookup",
                   "hospital": "Flagstaff", "payer": "Aetna",
                   "user_question": "Aetna rate for colonoscopy at Flagstaff?"},
        "expected": {"must_mention_alternative_hospitals": True},
    })

    # D5 — single_lookup with wrong CPT — all alternatives valid
    specs.append({
        "test_id": "D5", "group": "fallback_preflight",
        "description": "single_lookup with nonexistent CPT at real hospital",
        "inputs": {"code": "99999", "query_pattern": "single_lookup",
                   "hospital": "Banner Desert", "payer": "Aetna",
                   "user_question": "Aetna rate for CPT 99999 at Banner Desert?"},
        "expected": {"exact_rows": 0},  # may be hard to suggest alternatives for a fake CPT
    })

    # D6 — all-null negotiated hospital — suggest hospitals that do have rates
    if probes.get("no_negotiated_hospital"):
        h = probes["no_negotiated_hospital"]
        specs.append({
            "test_id": "D6", "group": "fallback_preflight",
            "description": f"Rule 10 at {h} — suggest hospitals WITH negotiated rates",
            "inputs": {"code": "45380", "query_pattern": "cross_payer",
                       "hospital": h, "payer": None,
                       "user_question": f"Negotiated rates for colonoscopy at {h}?"},
            "expected": {"must_mention_alternative_hospitals": True},
        })

    # D7 (NEW for 6.3) — Tier 1 fallback test
    # The hospital DOES have this code, just not for the queried payer.
    # 6.3 should populate same_hospital_other_payers and the answer (or the
    # post-process fallback) should mention at least one of those other payers.
    if probes.get("tier1_case"):
        t1 = probes["tier1_case"]
        specs.append({
            "test_id": "D7", "group": "fallback_preflight",
            "description": (
                f"Tier 1 fallback — {t1['absent_payer']} missing at {t1['hospital']} "
                f"for code {t1['code']}, but other payers have it"
            ),
            "inputs": {
                "code": t1["code"], "query_pattern": "single_lookup",
                "hospital": t1["hospital"], "payer": t1["absent_payer"],
                "user_question": (
                    f"What does {t1['absent_payer']} pay for code {t1['code']} "
                    f"at {t1['hospital']}?"
                ),
            },
            "expected": {
                "exact_rows":            0,           # this payer has no rows here
                "must_populate_tier1":   True,        # but other payers do
            },
        })

    return specs


# ─────────────────────────────────────────────────────────────────────────────
# CELL EXECUTOR
# ─────────────────────────────────────────────────────────────────────────────
def run_model_cell(
    ag,
    spec: dict,
    all_hospitals: list[str],
) -> CellResult:
    """Execute one cell that requires the model. Returns populated CellResult."""
    cell = CellResult(
        test_id=spec["test_id"],
        group=spec["group"],
        description=spec["description"],
        inputs=dict(spec["inputs"]),
        expected=dict(spec.get("expected", {})),
    )
    cell.question = spec["inputs"].get("user_question", "")

    try:
        result = ag.answer(**spec["inputs"])
    except Exception as e:
        cell.status = "FAIL"
        cell.failure_reason = f"ag.answer raised: {type(e).__name__}: {e}"
        return cell

    # Populate RAGAS fields
    cell.answer = result.answer
    cell.contexts = []
    if result.price_table is not None and not result.price_table.empty:
        cell.contexts.append(result.price_table.to_csv(index=False))

    # Build ground truth from SQL results (deterministic)
    canonical_name = result.canonical_name
    # We need the raw price_rows for ground truth — recover from _format via ag
    # Workaround: re-query via the internal connection (cheap, DuckDB)
    price_rows_for_gt = pd.DataFrame()
    if result.price_row_count > 0 and result.price_table is not None:
        # Use the formatted table as approximation — good enough for ground truth
        price_rows_for_gt = result.price_table
    cell.ground_truth = build_ground_truth(
        price_rows_for_gt, canonical_name,
        spec["inputs"].get("code"),
        spec["inputs"].get("query_pattern"),
        spec["inputs"].get("hospital"),
        spec["inputs"].get("payer"),
    )

    # Extract facts from SQL result
    must, forbidden = extract_facts(
        price_rows_for_gt if isinstance(price_rows_for_gt, pd.DataFrame) else pd.DataFrame(),
        spec["inputs"].get("query_pattern", "")
    )

    # Populate observed
    cell.observed = {
        "price_row_count": result.price_row_count,
        "rules_fired":     list(result.rules_fired),
        "sql_used":        result.sql_used,
        "latency_sql_ms":  result.latency_sql_ms,
        "latency_llm_ms":  result.latency_llm_ms,
        "error":           result.error,
        "facts_must_contain_generated": must,
        "facts_forbidden":               forbidden,
    }

    # ── Verdicts ──────────────────────────────────────────────────────────────
    reasons: list[str] = []

    # (1) Row count assertions
    exp = cell.expected
    if "exact_rows" in exp and result.price_row_count != exp["exact_rows"]:
        reasons.append(f"expected exact_rows={exp['exact_rows']}, got {result.price_row_count}")
    if "min_rows" in exp and result.price_row_count < exp["min_rows"]:
        reasons.append(f"expected min_rows>={exp['min_rows']}, got {result.price_row_count}")

    # (2) Rules must fire
    for rule in exp.get("rules_must_fire", []):
        if rule not in result.rules_fired:
            reasons.append(f"expected rule {rule} not fired")

    # (3) Rule signatures present in answer
    missing_signatures = []
    for rule in result.rules_fired:
        if rule in RULE_SIGNATURES and not check_rule_signature(result.answer, rule):
            missing_signatures.append(rule)
    if missing_signatures:
        cell.notes.append(f"Rules fired but signature absent in answer: {missing_signatures}")

    # (4) Facts required / forbidden
    if must:
        ok, missing = check_facts_present(result.answer, must)
        if not ok:
            reasons.append(f"missing facts in answer: {missing[:5]}")
    ok_forbid, found = check_facts_absent(result.answer, forbidden)
    if not ok_forbid:
        reasons.append(f"forbidden tokens in answer: {found}")

    # (5) Alternative hospitals check (Group D — Tier 2 path)
    # 6.3 success = at least one alternative hospital reaches the user, either
    # because TableGPT mentioned one OR because the post-process fallback
    # appended a structured block. Both count.
    if exp.get("must_mention_alternative_hospitals"):
        queried_h = spec["inputs"].get("hospital")
        n_mentioned = count_hospitals_mentioned(result.answer, all_hospitals, exclude=queried_h)
        cell.observed["alternative_hospitals_mentioned"] = n_mentioned
        cell.observed["other_hospitals_populated"] = (
            getattr(result, "other_hospitals", None) is not None
            and not result.other_hospitals.empty
        )
        cell.observed["fallback_appended"] = getattr(result, "fallback_appended", False)
        # Pass condition: model mentioned ≥1 alternative OR post-process appended one
        passed_alt = n_mentioned >= 1 or cell.observed["fallback_appended"]
        if not passed_alt:
            # Surface why: did 6.3 even gather alternatives, or was it skipped?
            if not cell.observed["other_hospitals_populated"]:
                reasons.append(
                    "6.3 fallback did not populate other_hospitals "
                    "(check _should_fire_fallback / _find_other_hospitals)"
                )
            else:
                reasons.append(
                    "alternatives gathered but neither model nor post-process surfaced them"
                )

    # (5b) NEW for 6.3: Tier 1 fallback populated check (D7)
    if exp.get("must_populate_tier1"):
        tier1 = getattr(result, "same_hospital_other_payers", None)
        cell.observed["tier1_populated"] = tier1 is not None and not tier1.empty
        if not cell.observed["tier1_populated"]:
            reasons.append(
                "Tier 1 fallback empty — expected same_hospital_other_payers "
                "to have rows (other payers at this hospital with this code)"
            )

    # (5c) NEW for 6.3: hospital_in_dataset check (D2)
    # When the queried hospital isn't in the 72-hospital dataset, the system
    # should NOT fabricate alternatives. Just signal it cleanly.
    if "hospital_in_dataset" in exp:
        observed_in = getattr(result, "hospital_in_dataset", True)
        cell.observed["hospital_in_dataset"] = observed_in
        if observed_in != exp["hospital_in_dataset"]:
            reasons.append(
                f"expected hospital_in_dataset={exp['hospital_in_dataset']}, "
                f"got {observed_in}"
            )

    # (6) Model error
    if result.error:
        reasons.append(f"model error: {result.error}")

    cell.status = "PASS" if not reasons else "FAIL"
    if reasons:
        cell.failure_reason = "; ".join(reasons)

    return cell


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DRIVER
# ─────────────────────────────────────────────────────────────────────────────
def run_all(selected_groups: set[str], skip_model: bool) -> dict:
    run_start = time.time()
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    print("\n" + "=" * 65)
    print(f" TEST MATRIX — Decoding Hospital Bills")
    print(f" Run ID: {run_id}")
    print(f" Groups: {sorted(selected_groups)}{' (no model)' if skip_model else ''}")
    print("=" * 65)

    # Phase 1 — Probe
    probes = probe_data() if any(g in selected_groups for g in ("A", "B", "D")) else {}

    # Phase 2 — no-model groups
    all_cells: list[CellResult] = []

    # Track prompts for E3 token budget check (populated during Group A)
    sample_prompts: list[str] = []

    if "C" in selected_groups:
        all_cells.extend(run_group_c(probes))

    # Phase 3 — model groups
    need_model = not skip_model and any(g in selected_groups for g in ("A", "B", "D"))
    ag = None
    if need_model:
        print("\n Loading TableGPT2 model (one-time cost, ~4s)...")
        from answer_generator import AnswerGenerator
        ag = AnswerGenerator(model_path=MODEL_PATH)

        # Get all hospital names for Group D alternative-mention check
        all_hospitals = ag.con.execute(
            "SELECT hospital_name FROM hospital_metadata"
        ).fetchdf()["hospital_name"].tolist()

        # Build specs
        specs_by_group = {}
        if "A" in selected_groups:
            specs_by_group["A"] = build_group_a_specs(probes)
        if "B" in selected_groups:
            specs_by_group["B"] = build_group_b_specs(probes)
        if "D" in selected_groups:
            specs_by_group["D"] = build_group_d_specs(probes)

        for group_letter, specs in specs_by_group.items():
            print(f"\n{'=' * 65}")
            print(f" GROUP {group_letter} — {len(specs)} cells")
            print("=" * 65)
            for spec in specs:
                print(f"\n  {spec['test_id']} — {spec['description']}")
                cell = run_model_cell(ag, spec, all_hospitals)
                all_cells.append(cell)
                status_icon = {"PASS": "✓", "FAIL": "✗", "WARN": "⚠", "SKIP": "·"}.get(cell.status, "?")
                print(f"     {status_icon} {cell.status}"
                      + (f" — {cell.failure_reason}" if cell.failure_reason else "")
                      + f"  (rows={cell.observed.get('price_row_count', 0)}, "
                      + f"llm={cell.observed.get('latency_llm_ms', 0):.0f}ms)")
                if cell.notes:
                    for note in cell.notes:
                        print(f"     ⓘ  {note}")

    # Group E — runs last since it inspects prompts from Group A
    if "E" in selected_groups:
        all_cells.extend(run_group_e(probes, sample_prompts))

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = time.time() - run_start
    passed = sum(1 for c in all_cells if c.status == "PASS")
    failed = sum(1 for c in all_cells if c.status == "FAIL")
    warned = sum(1 for c in all_cells if c.status == "WARN")
    skipped = sum(1 for c in all_cells if c.status == "SKIP")

    print("\n" + "=" * 65)
    print(" MATRIX SUMMARY")
    print("=" * 65)
    print(f"  Total cells   : {len(all_cells)}")
    print(f"  PASS          : {passed}")
    print(f"  FAIL          : {failed}")
    print(f"  WARN          : {warned}")
    print(f"  SKIP          : {skipped}")
    print(f"  Total runtime : {total_time:.1f}s")
    if need_model and ag is not None:
        llm_calls = sum(1 for c in all_cells if c.observed.get("latency_llm_ms", 0) > 0)
        llm_time  = sum(c.observed.get("latency_llm_ms", 0) for c in all_cells) / 1000
        print(f"  LLM calls     : {llm_calls}")
        print(f"  LLM time      : {llm_time:.1f}s")

    # Failure list
    if failed > 0:
        print("\n  FAILURES:")
        for c in all_cells:
            if c.status == "FAIL":
                print(f"    {c.test_id} ({c.group}): {c.failure_reason}")

    # Group D context — after 6.3 lands, these should mostly PASS.
    # Any remaining failures indicate 6.3 didn't deliver alternatives correctly
    # (model didn't mention them AND post-process didn't append).
    d_cells = [c for c in all_cells if c.group == "fallback_preflight"]
    if d_cells:
        d_passed = sum(1 for c in d_cells if c.status == "PASS")
        d_failed = sum(1 for c in d_cells if c.status == "FAIL")
        if d_failed == 0:
            print(f"\n  GROUP D (6.3 fallback): {d_passed}/{len(d_cells)} passed — 6.3 working!")
        else:
            print(
                f"\n  GROUP D (6.3 fallback): {d_failed}/{len(d_cells)} failed — "
                f"6.3 may need debugging (check whether other_hospitals populates "
                f"and whether post-process fallback fires)"
            )

    # ── Write report ──────────────────────────────────────────────────────────
    report_path = REPORT_DIR / f"test_report_{run_id}.json"
    report = {
        "run_id":     run_id,
        "timestamp":  datetime.now().isoformat(),
        "groups_run": sorted(selected_groups),
        "skip_model": skip_model,
        "summary": {
            "total":   len(all_cells),
            "passed":  passed,
            "failed":  failed,
            "warned":  warned,
            "skipped": skipped,
            "total_time_s": round(total_time, 1),
        },
        "probes":     probes,
        "cells":      [asdict(c) for c in all_cells],
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Report written: {report_path}")

    # Also write a "latest" symlink-style copy for CI friendliness
    latest = REPORT_DIR / "test_report_latest.json"
    with open(latest, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  Latest copy   : {latest}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the test matrix.")
    parser.add_argument("--groups", default="A,B,C,D,E",
                        help="Comma-separated group letters (A,B,C,D,E). Default: all.")
    parser.add_argument("--no-model", action="store_true",
                        help="Skip model-loaded groups (A, B, D). Runs C + E instantly.")
    args = parser.parse_args()

    selected = set(args.groups.upper().replace(" ", "").split(","))
    skip_model = args.no_model

    if skip_model:
        selected &= {"C", "E"}

    report = run_all(selected, skip_model)
    # Exit non-zero only if we had unambiguous failures — WARN and SKIP don't block
    sys.exit(1 if report["summary"]["failed"] > 0 else 0)