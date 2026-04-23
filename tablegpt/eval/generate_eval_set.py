"""
generate_eval_set.py
====================
Phase 1 of the eval pipeline.

Reads the three parquet files and samples 95 stratified evaluation queries.
Output is a deterministic JSONL file — fixed seed → same 95 queries every run,
which makes scores comparable across eval runs.

Stratification (per eval_plan.md section 3):
    20 single_payer happy path
    15 cross_payer
    15 cross_hospital
    10 cash_price
     5 payer_overview
    10 adversarial_wrong_payer  (triggers Tier 1 fallback)
    10 adversarial_wrong_code   (triggers Tier 2 fallback)
     5 adversarial_rule1_or_8   (Phoenix Children's J3471, Little Colorado A9270)
     5 adversarial_no_negotiated_hospital
   ───
   95 total

Usage:
    python tablegpt/eval/generate_eval_set.py
    python tablegpt/eval/generate_eval_set.py --seed 42 --out tablegpt/eval/eval_queries.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

DATA_DIR = Path(os.environ.get("MRF_DATA_DIR", "/home/sputtane/CAPSTONE/data"))


# ─────────────────────────────────────────────────────────────────────────────
# DUCKDB SETUP
# ─────────────────────────────────────────────────────────────────────────────
def setup_duckdb() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"CREATE VIEW cp AS SELECT * FROM read_parquet('{DATA_DIR}/canonical_prices.parquet')")
    con.execute(f"CREATE VIEW hm AS SELECT * FROM read_parquet('{DATA_DIR}/hospital_metadata.parquet')")
    con.execute(f"CREATE VIEW pd AS SELECT * FROM read_parquet('{DATA_DIR}/payer_directory.parquet')")
    return con


# ─────────────────────────────────────────────────────────────────────────────
# STRATUM GENERATORS
# Each function returns a list of query specs. A spec is a dict with the
# fields needed for AnswerGenerator.answer():
#   { "code", "user_question", "query_pattern", "hospital", "payer" }
# Plus our own metadata fields:
#   { "stratum", "test_id", "expected_row_count_min" (optional) }
# ─────────────────────────────────────────────────────────────────────────────

def gen_single_payer_happy_path(con, n: int, rng: random.Random) -> list[dict]:
    """
    Pick (hospital, payer, code) tuples that are KNOWN to return at least 1 row.
    Sample directly from canonical_prices to guarantee non-empty results.
    """
    sql = """
        SELECT DISTINCT hospital_name, payer_name, code, description
        FROM cp
        WHERE negotiated_dollar IS NOT NULL
          AND code IS NOT NULL
        USING SAMPLE 200
    """
    candidates = con.execute(sql).fetchdf()
    # Sample n rows from the candidate pool (deterministic via rng)
    picks = rng.sample(range(len(candidates)), min(n, len(candidates)))
    out = []
    for i, idx in enumerate(picks, 1):
        row = candidates.iloc[idx]
        out.append({
            "test_id": f"E1_{i:02d}",
            "stratum": "single_payer_happy",
            "code": row["code"],
            "query_pattern": "single_lookup",
            "hospital": row["hospital_name"],
            "payer": row["payer_name"],
            "user_question": (
                f"What does {row['payer_name']} pay for "
                f"{(row['description'] or 'this procedure').lower()} "
                f"at {row['hospital_name']}?"
            ),
            "expected_row_count_min": 1,
        })
    return out


def gen_cross_payer(con, n: int, rng: random.Random) -> list[dict]:
    """
    Pick (hospital, code) tuples where 5+ payers have data — guarantees
    cross_payer returns something interesting.

    Note: sampling is wrapped in a subquery so we sample the AGGREGATED
    result (hospital+code combos with 5+ payers), not the raw 25M-row
    table. DuckDB's USING SAMPLE without a subquery samples pre-aggregation.
    """
    sql = """
        SELECT * FROM (
            SELECT hospital_name, code, COUNT(DISTINCT payer_name) AS n_payers,
                   ANY_VALUE(description) AS description
            FROM cp
            WHERE negotiated_dollar IS NOT NULL
            GROUP BY hospital_name, code
            HAVING COUNT(DISTINCT payer_name) >= 5
        ) USING SAMPLE 200
    """
    candidates = con.execute(sql).fetchdf()
    if len(candidates) == 0:
        print("  ⚠ no cross_payer candidates found (no hospital+code with 5+ payers) — skipping")
        return []
    picks = rng.sample(range(len(candidates)), min(n, len(candidates)))
    out = []
    for i, idx in enumerate(picks, 1):
        row = candidates.iloc[idx]
        out.append({
            "test_id": f"E2_{i:02d}",
            "stratum": "cross_payer",
            "code": row["code"],
            "query_pattern": "cross_payer",
            "hospital": row["hospital_name"],
            "payer": None,
            "user_question": (
                f"Which payer has the lowest rate for "
                f"{(row['description'] or 'this procedure').lower()} "
                f"at {row['hospital_name']}?"
            ),
            "expected_row_count_min": 3,
        })
    return out


def gen_cross_hospital(con, n: int, rng: random.Random) -> list[dict]:
    """
    Pick (payer, code) tuples available at 5+ hospitals.

    Same USING SAMPLE subquery fix as gen_cross_payer.
    """
    sql = """
        SELECT * FROM (
            SELECT payer_name, code, COUNT(DISTINCT hospital_name) AS n_hospitals,
                   ANY_VALUE(description) AS description
            FROM cp
            WHERE negotiated_dollar IS NOT NULL
            GROUP BY payer_name, code
            HAVING COUNT(DISTINCT hospital_name) >= 5
        ) USING SAMPLE 200
    """
    candidates = con.execute(sql).fetchdf()
    if len(candidates) == 0:
        print("  ⚠ no cross_hospital candidates found (no payer+code at 5+ hospitals) — skipping")
        return []
    picks = rng.sample(range(len(candidates)), min(n, len(candidates)))
    out = []
    for i, idx in enumerate(picks, 1):
        row = candidates.iloc[idx]
        out.append({
            "test_id": f"E3_{i:02d}",
            "stratum": "cross_hospital",
            "code": row["code"],
            "query_pattern": "cross_hospital",
            "hospital": None,
            "payer": row["payer_name"],
            "user_question": (
                f"Which hospital has the lowest {row['payer_name']} rate for "
                f"{(row['description'] or 'this procedure').lower()}?"
            ),
            "expected_row_count_min": 3,
        })
    return out


def gen_cash_price(con, n: int, rng: random.Random) -> list[dict]:
    """
    Random (hospital, code) pairs. Most will return zero rows because
    hospitals rarely publish cash prices. That's the point — exercise the
    empty-state + Tier 2 fallback path.
    """
    sql = """
        SELECT DISTINCT hospital_name, code, ANY_VALUE(description) AS description
        FROM cp
        WHERE code IS NOT NULL
        GROUP BY hospital_name, code
        USING SAMPLE 100
    """
    candidates = con.execute(sql).fetchdf()
    picks = rng.sample(range(len(candidates)), min(n, len(candidates)))
    out = []
    for i, idx in enumerate(picks, 1):
        row = candidates.iloc[idx]
        out.append({
            "test_id": f"E4_{i:02d}",
            "stratum": "cash_price",
            "code": row["code"],
            "query_pattern": "cash_price",
            "hospital": row["hospital_name"],
            "payer": None,
            "user_question": (
                f"What's the self-pay price for "
                f"{(row['description'] or 'this procedure').lower()} "
                f"at {row['hospital_name']}?"
            ),
        })
    return out


def gen_payer_overview(con, n: int, rng: random.Random) -> list[dict]:
    """Random hospital — payer_overview just lists all payers there."""
    rows = con.execute("SELECT hospital_name FROM hm").fetchdf()
    picks = rng.sample(range(len(rows)), min(n, len(rows)))
    out = []
    for i, idx in enumerate(picks, 1):
        h = rows.iloc[idx]["hospital_name"]
        out.append({
            "test_id": f"E5_{i:02d}",
            "stratum": "payer_overview",
            "code": None,
            "query_pattern": "payer_overview",
            "hospital": h,
            "payer": None,
            "user_question": f"Which insurers are at {h}?",
        })
    return out


def gen_adversarial_wrong_payer(con, n: int, rng: random.Random) -> list[dict]:
    """
    Pick (hospital, code) where a SPECIFIC payer is missing but others have rates.
    This is the Tier 1 fallback case (D7-style in test_matrix).
    """
    sql = """
        SELECT cp1.hospital_name, cp1.code, p.payer_name AS missing_payer,
               ANY_VALUE(cp1.description) AS description
        FROM (
            SELECT DISTINCT hospital_name, code, description
            FROM cp
            WHERE negotiated_dollar IS NOT NULL
        ) cp1
        CROSS JOIN (
            SELECT DISTINCT payer_name FROM cp
            WHERE payer_name ILIKE 'Aetna' OR payer_name ILIKE 'Cigna'
               OR payer_name ILIKE 'UnitedHealthcare'
               OR payer_name ILIKE 'Blue Cross Blue Shield AZ'
        ) p
        WHERE NOT EXISTS (
            SELECT 1 FROM cp cp2
            WHERE cp2.hospital_name = cp1.hospital_name
              AND cp2.code          = cp1.code
              AND cp2.payer_name    = p.payer_name
              AND cp2.negotiated_dollar IS NOT NULL
        )
        AND EXISTS (
            SELECT 1 FROM cp cp3
            WHERE cp3.hospital_name = cp1.hospital_name
              AND cp3.code          = cp1.code
              AND cp3.payer_name   != p.payer_name
              AND cp3.negotiated_dollar IS NOT NULL
        )
        GROUP BY cp1.hospital_name, cp1.code, p.payer_name
        USING SAMPLE 100
    """
    candidates = con.execute(sql).fetchdf()
    if len(candidates) == 0:
        print("  ⚠ no adversarial_wrong_payer candidates found — skipping")
        return []
    picks = rng.sample(range(len(candidates)), min(n, len(candidates)))
    out = []
    for i, idx in enumerate(picks, 1):
        row = candidates.iloc[idx]
        out.append({
            "test_id": f"E6_{i:02d}",
            "stratum": "adversarial_wrong_payer",
            "code": row["code"],
            "query_pattern": "single_lookup",
            "hospital": row["hospital_name"],
            "payer": row["missing_payer"],
            "user_question": (
                f"What does {row['missing_payer']} pay for code {row['code']} "
                f"at {row['hospital_name']}?"
            ),
            "expected_row_count_min": 0,
            "expected_tier1": True,
        })
    return out


def gen_adversarial_wrong_code(con, n: int, rng: random.Random) -> list[dict]:
    """
    (hospital, payer, code-not-at-hospital) — triggers Tier 2 fallback.
    Pick known codes that DO exist somewhere but NOT at the chosen hospital.

    Same USING SAMPLE subquery fix.
    """
    # Get codes that are well-published (>=20 hospitals have them)
    common_codes = con.execute("""
        SELECT * FROM (
            SELECT code, ANY_VALUE(description) AS description
            FROM cp
            WHERE negotiated_dollar IS NOT NULL
            GROUP BY code
            HAVING COUNT(DISTINCT hospital_name) >= 20
        ) USING SAMPLE 100
    """).fetchdf()

    if len(common_codes) == 0:
        # Fallback: loosen to 10+ hospitals
        common_codes = con.execute("""
            SELECT * FROM (
                SELECT code, ANY_VALUE(description) AS description
                FROM cp
                WHERE negotiated_dollar IS NOT NULL
                GROUP BY code
                HAVING COUNT(DISTINCT hospital_name) >= 10
            ) USING SAMPLE 100
        """).fetchdf()

    if len(common_codes) == 0:
        print("  ⚠ no common codes found — skipping adversarial_wrong_code")
        return []

    # For each, find a hospital that DOESN'T have it
    out = []
    attempts = 0
    while len(out) < n and attempts < n * 5:
        attempts += 1
        code_row = common_codes.iloc[rng.randint(0, len(common_codes) - 1)]
        code = code_row["code"]
        # Find a hospital that doesn't publish this code
        missing = con.execute("""
            SELECT hm.hospital_name
            FROM hm
            WHERE NOT EXISTS (
                SELECT 1 FROM cp
                WHERE cp.hospital_name = hm.hospital_name
                  AND cp.code = $1
            )
            LIMIT 1
        """, [code]).fetchone()
        if not missing:
            continue
        hospital = missing[0]
        out.append({
            "test_id": f"E7_{len(out)+1:02d}",
            "stratum": "adversarial_wrong_code",
            "code": code,
            "query_pattern": "cross_payer",
            "hospital": hospital,
            "payer": None,
            "user_question": (
                f"Payer rates for "
                f"{(code_row['description'] or f'CPT {code}').lower()} "
                f"at {hospital}?"
            ),
            "expected_row_count_min": 0,
            "expected_tier2": True,
        })
    return out


def gen_adversarial_rule1_or_8(con, n: int, rng: random.Random) -> list[dict]:
    """
    Hand-crafted to trigger Rule 1 (neg > gross) or Rule 8 (extreme variation).
    These probe the most surprising data anomalies.
    """
    # Find (hospital, code) where neg_exceeds_gross is dominant
    sql = """
        SELECT hospital_name, code, ANY_VALUE(description) AS description
        FROM cp
        WHERE neg_exceeds_gross = TRUE
        GROUP BY hospital_name, code
        HAVING COUNT(*) >= 5
        ORDER BY COUNT(*) DESC
        LIMIT 50
    """
    candidates = con.execute(sql).fetchdf()
    picks = rng.sample(range(len(candidates)), min(n, len(candidates)))
    out = []
    for i, idx in enumerate(picks, 1):
        row = candidates.iloc[idx]
        out.append({
            "test_id": f"E8_{i:02d}",
            "stratum": "adversarial_rule1_or_8",
            "code": row["code"],
            "query_pattern": "cross_payer",
            "hospital": row["hospital_name"],
            "payer": None,
            "user_question": (
                f"Rates for code {row['code']} at {row['hospital_name']}?"
            ),
            "expected_rules": ["RULE_1_RATE_EXCEEDS_GROSS"],
        })
    return out


def gen_adversarial_no_negotiated_hospital(con, n: int, rng: random.Random) -> list[dict]:
    """
    Hospitals where has_negotiated=False — should fire RULE_7 banner.
    If few hospitals qualify, cycle different codes against the same hospital(s)
    so we still hit N queries.
    """
    sql = "SELECT hospital_name FROM hm WHERE has_negotiated = FALSE"
    rows = con.execute(sql).fetchdf()
    if len(rows) == 0:
        print("  ⚠ no hospitals with has_negotiated=False — skipping")
        return []

    # Pick a pool of common codes (needs the subquery fix)
    common_codes_df = con.execute("""
        SELECT * FROM (
            SELECT code FROM cp GROUP BY code
            HAVING COUNT(DISTINCT hospital_name) >= 20
        ) USING SAMPLE 50
    """).fetchdf()
    if len(common_codes_df) == 0:
        common_codes_df = con.execute("""
            SELECT code FROM cp GROUP BY code
            HAVING COUNT(DISTINCT hospital_name) >= 5
            LIMIT 50
        """).fetchdf()

    if len(common_codes_df) == 0:
        print("  ⚠ no common codes for no_negotiated queries — skipping")
        return []

    out = []
    # Generate n queries, cycling hospitals and picking distinct codes
    used_codes_per_hospital: dict[str, set[str]] = {}
    for i in range(n):
        h = rows.iloc[i % len(rows)]["hospital_name"]
        used = used_codes_per_hospital.setdefault(h, set())

        # Find a code not yet used for this hospital
        available = [c for c in common_codes_df["code"].tolist() if c not in used]
        if not available:
            # Ran out of distinct codes for this hospital; allow reuse
            available = common_codes_df["code"].tolist()
        c = rng.choice(available)
        used.add(c)

        out.append({
            "test_id": f"E9_{i+1:02d}",
            "stratum": "adversarial_no_negotiated",
            "code": c,
            "query_pattern": "cross_payer",
            "hospital": h,
            "payer": None,
            "user_question": f"Negotiated rates for code {c} at {h}?",
            "expected_rules": ["RULE_7_NO_NEGOTIATED_RATES"],
        })
    return out


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
STRATA_CONFIG = [
    ("single_payer_happy",          gen_single_payer_happy_path,           20),
    ("cross_payer",                 gen_cross_payer,                       15),
    ("cross_hospital",              gen_cross_hospital,                    15),
    ("cash_price",                  gen_cash_price,                        10),
    ("payer_overview",              gen_payer_overview,                     5),
    ("adversarial_wrong_payer",     gen_adversarial_wrong_payer,           10),
    ("adversarial_wrong_code",      gen_adversarial_wrong_code,            10),
    ("adversarial_rule1_or_8",      gen_adversarial_rule1_or_8,             5),
    ("adversarial_no_negotiated",   gen_adversarial_no_negotiated_hospital, 5),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--out", type=str,
                        default="tablegpt/eval/eval_queries.jsonl",
                        help="Output path for eval queries JSONL")
    args = parser.parse_args()

    print("=" * 65)
    print(" PHASE 1 — EVAL SET GENERATION")
    print("=" * 65)
    print(f"  Seed     : {args.seed}")
    print(f"  Output   : {args.out}")
    print(f"  Data dir : {DATA_DIR}")
    print()

    rng = random.Random(args.seed)
    con = setup_duckdb()

    all_queries: list[dict] = []
    for stratum_name, gen_fn, n in STRATA_CONFIG:
        print(f"  [{stratum_name:<32}] generating {n}...")
        queries = gen_fn(con, n, rng)
        print(f"    → got {len(queries)} (target {n}{'  ⚠' if len(queries) < n else ''})")
        all_queries.extend(queries)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for q in all_queries:
            f.write(json.dumps(q) + "\n")

    # Also write a metadata header
    meta_path = out_path.parent / "eval_queries_meta.json"
    with open(meta_path, "w") as f:
        json.dump({
            "seed": args.seed,
            "generated_at": datetime.now().isoformat(),
            "data_dir": str(DATA_DIR),
            "total_queries": len(all_queries),
            "by_stratum": {
                name: sum(1 for q in all_queries if q["stratum"] == name)
                for name, _, _ in STRATA_CONFIG
            },
        }, f, indent=2)

    print()
    print("=" * 65)
    print(f"  ✓ Generated {len(all_queries)} queries")
    print(f"  ✓ Written to {out_path}")
    print(f"  ✓ Metadata at {meta_path}")
    print()
    print("  Distribution:")
    for name, _, target in STRATA_CONFIG:
        actual = sum(1 for q in all_queries if q["stratum"] == name)
        marker = "✓" if actual == target else "⚠"
        print(f"    {marker} {name:<32} {actual:>3} / {target}")


if __name__ == "__main__":
    main()