"""
steps2_and_3.py
---------------
Step 2: SQL Generation  — converts Step 1's JSON into a DuckDB SQL query
Step 3: Execute + Context — runs the query and gathers all context for Step 4

Usage:
    python steps2_and_3.py

    Edit TEST_INPUTS at the bottom to try different query patterns.
    Point PARQUET_DIR at the folder containing your three parquet files.
"""
from __future__ import annotations

import duckdb
import pandas as pd
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Change this to the folder where your three parquet files live
PARQUET_DIR = Path("/Users/ananya/Documents/Capstone")

PRICES_FILE   = PARQUET_DIR / "canonical_prices.parquet"
METADATA_FILE = PARQUET_DIR / "hospital_metadata.parquet"
PAYER_DIR_FILE = PARQUET_DIR / "payer_directory.parquet"


# ─────────────────────────────────────────────────────────────────────────────
# DATABASE SETUP  (runs once at import time)
# ─────────────────────────────────────────────────────────────────────────────

def setup_duckdb() -> duckdb.DuckDBPyConnection:
    """
    Create an in-process DuckDB connection and register the three parquet
    files as views.  No server, no config — just three lines per file.
    """
    con = duckdb.connect()

    con.execute(f"""
        CREATE VIEW canonical_prices AS
        SELECT * FROM read_parquet('{PRICES_FILE}')
    """)
    con.execute(f"""
        CREATE VIEW hospital_metadata AS
        SELECT * FROM read_parquet('{METADATA_FILE}')
    """)
    con.execute(f"""
        CREATE VIEW payer_directory AS
        SELECT * FROM read_parquet('{PAYER_DIR_FILE}')
    """)

    print("✓ DuckDB connected — views registered for all three parquet files.\n")
    return con


# Module-level connection (shared across all calls in this process)
con = setup_duckdb()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — SQL GENERATION
# Five patterns, each a pre-written template.  Entities are injected via
# DuckDB's native parameterized query syntax ($1, $2 …) so there is zero
# risk of injection and no manual escaping.
# ─────────────────────────────────────────────────────────────────────────────

def build_query(pattern: str, hospital: str | None, payer: str | None, code: str | None) -> tuple[str, list]:
    """
    Convert the Step 1 JSON fields into a (sql_string, params) tuple.

    The SQL string uses $1, $2 … placeholders.
    The params list contains the values in the same order.

    Returns:
        (sql, params)  — pass both directly to con.execute(sql, params)
    """

    # ── COLUMNS we always want from canonical_prices ──────────────────────
    PRICE_COLS = """
        hospital_name,
        code,
        code_type,
        description,
        setting,
        payer_name,
        plan_name,
        gross_charge,
        cash_price,
        negotiated_dollar,
        methodology,
        billing_class,
        estimated_amount,
        neg_exceeds_gross,
        source_file,
        source_row_id
    """

    # ── Pattern 1: Single lookup — hospital + payer + code ────────────────
    if pattern == "single_lookup":
        sql = f"""
            SELECT {PRICE_COLS}
            FROM   canonical_prices
            WHERE  code            = $1
              AND  hospital_name   ILIKE $2
              AND  payer_name      ILIKE $3
            LIMIT 50
        """
        params = [code, f"%{hospital}%", f"%{payer}%"]

    # ── Pattern 2: Cross-payer — hospital + code, no payer ────────────────
    elif pattern == "cross_payer_comparison":
        sql = f"""
            SELECT {PRICE_COLS}
            FROM   canonical_prices
            WHERE  code          = $1
              AND  hospital_name ILIKE $2
            ORDER BY negotiated_dollar ASC NULLS LAST
            LIMIT 50
        """
        params = [code, f"%{hospital}%"]

    # ── Pattern 3: Cross-hospital — payer + code, no hospital ─────────────
    elif pattern == "cross_hospital_comparison":
        sql = f"""
            SELECT {PRICE_COLS}
            FROM   canonical_prices
            WHERE  code       = $1
              AND  payer_name ILIKE $2
            ORDER BY negotiated_dollar ASC NULLS LAST
            LIMIT 50
        """
        params = [code, f"%{payer}%"]

    # ── Pattern 4: Cash price lookup — hospital + code ────────────────────
    elif pattern == "cash_price_lookup":
        sql = f"""
            SELECT {PRICE_COLS}
            FROM   canonical_prices
            WHERE  code          = $1
              AND  hospital_name ILIKE $2
              AND  cash_price    IS NOT NULL
            ORDER BY cash_price ASC
            LIMIT 50
        """
        params = [code, f"%{hospital}%"]

    # ── Pattern 5: Payer overview — hospital only ─────────────────────────
    elif pattern == "payer_overview":
        # This pattern queries payer_directory, not canonical_prices
        sql = """
            SELECT hospital_name,
                   payer_name,
                   row_count,
                   has_negotiated
            FROM   payer_directory
            WHERE  hospital_name ILIKE $1
            ORDER BY row_count DESC
        """
        params = [f"%{hospital}%"]

    else:
        raise ValueError(f"Unknown pattern: '{pattern}'. "
                         f"Expected one of: single_lookup, cross_payer_comparison, "
                         f"cross_hospital_comparison, cash_price_lookup, payer_overview")

    return sql, params


# ─────────────────────────────────────────────────────────────────────────────
# PYTHON TEMPLATES (matches the same five patterns as SQL generation)
# Useful when you want a ready-to-run Python call block for each pattern.
# ─────────────────────────────────────────────────────────────────────────────

def build_python_template(
    pattern: str,
    hospital: str | None,
    payer: str | None,
    code: str | None,
) -> str:
    """
    Build a runnable Python snippet for one of the five Step 1 patterns.

    Returns:
        A formatted Python code block string that calls execute_and_gather().
    """
    allowed = {
        "single_lookup",
        "cross_payer_comparison",
        "cross_hospital_comparison",
        "cash_price_lookup",
        "payer_overview",
    }
    if pattern not in allowed:
        raise ValueError(
            f"Unknown pattern: '{pattern}'. Expected one of: {', '.join(sorted(allowed))}"
        )

    return f"""result = execute_and_gather(
    pattern={pattern!r},
    hospital={hospital!r},
    payer={payer!r},
    code={code!r},
)
print_result(result)"""


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — EXECUTE + GATHER CONTEXT
# Runs the price query AND pulls the two context tables the answer model needs.
# Returns three DataFrames ready to hand to Step 4.
# ─────────────────────────────────────────────────────────────────────────────

def execute_and_gather(
    pattern:  str,
    hospital: str | None = None,
    payer:    str | None = None,
    code:     str | None = None,
) -> dict:
    """
    Steps 2 + 3 combined.

    Args:
        pattern:  One of the five query pattern strings from Step 1.
        hospital: Hospital name fragment (or None if not in query).
        payer:    Payer name fragment (or None if not in query).
        code:     CPT/HCPCS code string (or None if not in query).

    Returns a dict with:
        {
            "pattern":      str,
            "sql":          str,               # the SQL that was run
            "price_rows":   pd.DataFrame,      # 0–50 rows from canonical_prices
            "metadata":     pd.DataFrame,      # 0–1 rows from hospital_metadata
            "payer_dir":    pd.DataFrame,      # fallback payer options
        }
    """

    # ── Step 2: Build SQL ─────────────────────────────────────────────────
    sql, params = build_query(pattern, hospital, payer, code)

    # ── Step 3A: Execute main price query ─────────────────────────────────
    price_rows = con.execute(sql, params).fetchdf()

    # ── Step 3B: Hospital metadata (context for Step 4) ───────────────────
    if hospital:
        metadata = con.execute(
            "SELECT * FROM hospital_metadata WHERE hospital_name ILIKE $1",
            [f"%{hospital}%"]
        ).fetchdf()
    else:
        metadata = pd.DataFrame()   # cross-hospital queries have no single hospital

    # ── Step 3C: Payer directory (fallback suggestions for Step 4) ────────
    if hospital:
        payer_dir = con.execute(
            "SELECT * FROM payer_directory WHERE hospital_name ILIKE $1 ORDER BY row_count DESC",
            [f"%{hospital}%"]
        ).fetchdf()
    else:
        payer_dir = pd.DataFrame()

    return {
        "pattern":    pattern,
        "sql":        sql,
        "price_rows": price_rows,
        "metadata":   metadata,
        "payer_dir":  payer_dir,
    }


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — pretty-print the result so you can inspect it
# ─────────────────────────────────────────────────────────────────────────────

def print_result(result: dict) -> None:
    print("=" * 70)
    print(f"Pattern : {result['pattern']}")
    print(f"SQL run :\n{result['sql'].strip()}\n")

    print(f"── Price rows ({len(result['price_rows'])} returned) ──────────────")
    if result["price_rows"].empty:
        print("  (no results)")
    else:
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 120)
        print(result["price_rows"].to_string(index=False))

    print(f"\n── Hospital metadata ──────────────────────────────────────────")
    if result["metadata"].empty:
        print("  (none — cross-hospital query or hospital not found)")
    else:
        print(result["metadata"].to_string(index=False))

    print(f"\n── Payer directory (top 10) ───────────────────────────────────")
    if result["payer_dir"].empty:
        print("  (none)")
    else:
        print(result["payer_dir"].head(10).to_string(index=False))

    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# TEST INPUTS — edit these to try different patterns
# This is what Step 1 will eventually pass in at runtime.
# ─────────────────────────────────────────────────────────────────────────────

TEST_INPUTS = [
    # Pattern 1: "How much does Aetna pay for a colonoscopy at Banner Desert?"
    {
        "pattern":  "single_lookup",
        "hospital": "Banner Desert",
        "payer":    "Aetna",
        "code":     "45380",
    },

    # Pattern 2: "What do all payers pay for a colonoscopy at Banner Desert?"
    {
        "pattern":  "cross_payer_comparison",
        "hospital": "Banner Desert",
        "payer":    None,
        "code":     "45380",
    },

    # Pattern 3: "What does Aetna pay for a colonoscopy across all hospitals?"
    {
        "pattern":  "cross_hospital_comparison",
        "hospital": None,
        "payer":    "Aetna",
        "code":     "45380",
    },

    # Pattern 4: "What's the cash price for a colonoscopy at Banner Desert?"
    {
        "pattern":  "cash_price_lookup",
        "hospital": "Banner Desert",
        "payer":    None,
        "code":     "45380",
    },

    # Pattern 5: "What payers are at Banner Desert?"
    {
        "pattern":  "payer_overview",
        "hospital": "Banner Desert",
        "payer":    None,
        "code":     None,
    },
]


if __name__ == "__main__":
    for test in TEST_INPUTS:
        result = execute_and_gather(**test)
        print_result(result)
        print()

    print("Python templates for the same 5 patterns:\n")
    for test in TEST_INPUTS:
        print("-" * 70)
        print(build_python_template(**test))
        print()
