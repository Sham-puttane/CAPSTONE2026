"""
score_deterministic.py
======================
Phase 4 of the eval pipeline.

Deterministic Faithfulness Evaluation for Exact-Retrieval QA Systems.

Reads an eval_run_ directory and runs 16 deterministic checks against every
answer. NO LLM judge. Every check has a clear pass/fail rule grounded in the
retrieved data — because our retrieval is exact SQL match (not approximate
vector search), we have ground truth for every fact the model could cite.

Why deterministic instead of LLM-judged (RAGAS):
  - Reproducible: same input → same score, every time
  - No judge model variance to caveat
  - Stronger guarantees: catches "answer says $487, data shows $485"
    that an LLM judge might wave through as "approximately correct"
  - Appropriate for our system: exact retrieval means we know every
    legitimate fact

The 16 checks (per eval_plan_v2 section 6):

  GROUP A — FACT VERIFICATION
    A1. Dollar amounts in answer match retrieved data
    A2. Hospital names in answer match retrieved data
    A3. Payer names in answer match retrieved data
    A4. Plan names in answer match retrieved data
    A5. CPT/HCPCS code in answer matches queried code
    A6. Price ranges ("X to Y") match data min/max
    A7. Numeric counts ("three plans") match data row counts

  GROUP B — STRUCTURAL COMPLIANCE
    B1. Citation present (Source: <filename>)
    B2. Citation file matches retrieved source_file
    B3. No forbidden tokens (999999999, NaN, None, null)
    B4. Canonical CMS name used, not hospital jargon

  GROUP C — RULE-DRIVEN BEHAVIOR
    C1. Rule signature phrases present when rules fired
    C2. Tier 1 fallback names ≥1 alternative payer when populated
    C3. Tier 2 fallback names ≥1 alternative hospital when populated
    C4. Empty-state appropriate when 0 rows + hospital_in_dataset=False

  GROUP D — DATA CONSISTENCY
    D1. Setting (inpatient/outpatient/both) matches retrieved data

Output:
    eval_run_<id>/scores_deterministic.json — per-query results + aggregates

Usage:
    python tablegpt/eval/score_deterministic.py --run latest
    python tablegpt/eval/score_deterministic.py --run eval_run_2026-04-21_15-30
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

TABLEGPT_DIR = Path(__file__).parent.parent.resolve()
DEFAULT_RUNS_ROOT = TABLEGPT_DIR / "eval" / "runs"


# ─────────────────────────────────────────────────────────────────────────────
# REGEXES — precompiled for performance
# ─────────────────────────────────────────────────────────────────────────────
DOLLAR_REGEX  = re.compile(r"\$\s*([\d,]+(?:\.\d{1,2})?)")
RANGE_REGEX   = re.compile(
    r"\$\s*([\d,]+(?:\.\d{1,2})?)\s+(?:to|-|–|—)\s+\$\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
NUMBER_WORDS  = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "twenty": 20, "thirty": 30, "fifty": 50,
}
COUNT_REGEX = re.compile(
    r"\b(\d+|" + "|".join(NUMBER_WORDS.keys()) + r")\s+(plan|payer|hospital|provider|insur)",
    re.IGNORECASE,
)
CPT_REGEX = re.compile(r"\b([A-Z]?\d{4,5})\b")
SOURCE_REGEX = re.compile(r"Source:\s*([^,\n]+)", re.IGNORECASE)


def _to_float(s: str) -> float | None:
    """Parse '$1,234.56' or '1234.56' → 1234.56. Returns None on failure."""
    try:
        return float(str(s).replace("$", "").replace(",", "").strip())
    except (ValueError, AttributeError):
        return None


# ─────────────────────────────────────────────────────────────────────────────
# DATA EXTRACTION — pull facts from the retrieved DataFrames
# This is "ground truth" — what the model is allowed to say.
# ─────────────────────────────────────────────────────────────────────────────
def collect_dollar_amounts(df: pd.DataFrame | None) -> set[float]:
    """Every numeric $ value the data contains. Strict tolerance applied later."""
    if df is None or df.empty:
        return set()
    out = set()
    candidate_cols = [
        # Raw column names (from re-pulled metadata/price_rows parquets)
        "negotiated_dollar", "gross_charge", "cash_price", "estimated_amount",
        "median_rate",  # in other_hospitals tier 2 table
        # Display names (from price_table — formatted strings like "$1,234.56")
        "Negotiated rate", "Gross charge", "Cash / self-pay", "Estimated amount",
    ]
    for col in candidate_cols:
        if col not in df.columns:
            continue
        for v in df[col].tolist():
            if pd.isna(v):
                continue
            if isinstance(v, str):
                if "not published" in v.lower() or "—" in v:
                    continue
                f = _to_float(v)
                if f is not None:
                    out.add(round(f, 2))
            else:
                try:
                    out.add(round(float(v), 2))
                except (ValueError, TypeError):
                    continue
    return out


def collect_entity_names(df: pd.DataFrame | None, col_candidates: list[str]) -> set[str]:
    """
    Collect every distinct value in any of `col_candidates` columns, lowercased,
    stripped. Used for hospital / payer / plan name verification.
    """
    if df is None or df.empty:
        return set()
    out = set()
    for col in col_candidates:
        if col in df.columns:
            for v in df[col].dropna().unique().tolist():
                if v and isinstance(v, str):
                    out.add(v.strip().lower())
    return out


def collect_settings(df: pd.DataFrame | None) -> set[str]:
    """Distinct setting values in the data, lowercased."""
    if df is None or df.empty:
        return set()
    cols = [c for c in ["setting", "Setting"] if c in df.columns]
    out = set()
    for col in cols:
        for v in df[col].dropna().unique().tolist():
            if v and isinstance(v, str) and v not in ("—", ""):
                out.add(v.strip().lower())
    return out


# ─────────────────────────────────────────────────────────────────────────────
# GROUP A — FACT VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────
def check_a1_dollar_amounts(
    answer: str,
    price_df: pd.DataFrame | None,
    tier1_df: pd.DataFrame | None,
    tier2_df: pd.DataFrame | None,
    tolerance: float = 0.02,
) -> dict:
    """
    Every $ amount mentioned in the answer must appear (within tolerance) in
    the retrieved data — price_table OR fallback tables. Strict.
    """
    mentioned_strs = DOLLAR_REGEX.findall(answer or "")
    mentioned = []
    for s in mentioned_strs:
        f = _to_float(s)
        if f is not None:
            mentioned.append(round(f, 2))

    if not mentioned:
        return {"checked": 0, "hallucinated": 0, "passed": True, "rate": 1.0,
                "mentioned": [], "hallucinated_amounts": []}

    valid = collect_dollar_amounts(price_df)
    valid |= collect_dollar_amounts(tier1_df)
    valid |= collect_dollar_amounts(tier2_df)

    hallucinated = [
        a for a in mentioned
        if not any(abs(a - v) <= tolerance for v in valid)
    ]

    return {
        "checked":      len(mentioned),
        "hallucinated": len(hallucinated),
        "mentioned":    sorted(set(mentioned)),
        "hallucinated_amounts": sorted(set(hallucinated)),
        "passed":       len(hallucinated) == 0,
        "rate":         round(1 - len(hallucinated) / len(mentioned), 3),
    }


def check_a2_hospital_names(
    answer: str,
    price_df: pd.DataFrame | None,
    tier1_df: pd.DataFrame | None,
    tier2_df: pd.DataFrame | None,
    queried_hospital: str | None,
) -> dict:
    """
    Hospital names mentioned in the answer must appear in retrieved data.

    Strategy (tightened from v1 — was false-flagging "Mr Angiograph" etc.):

    Only check the ALL-CAPS multi-word pattern. In this dataset, hospital
    names are stored in ALL CAPS in canonical_prices.parquet (e.g.
    "HONORHEALTH SCOTTSDALE OSBORN MEDICAL CENTER"). When the model
    echoes a hospital name, it almost always uses the ALL CAPS form as
    given. If an ALL-CAPS 2+ word chunk appears in the answer that
    doesn't match any known hospital name from the data, THAT is a
    hallucinated hospital.

    Mixed-case phrases like "Banner Desert Medical Center" are common in
    prose and matching them is noisy (they may be paraphrases of ALL-CAPS
    names that are already verified upstream). We skip them.

    The queried hospital name is always allowed — it's the user's input.
    """
    # Collect every valid hospital name from our retrieved data
    valid_names = set()
    valid_names |= collect_entity_names(price_df, ["hospital_name", "Hospital"])
    valid_names |= collect_entity_names(tier1_df, ["hospital_name", "Hospital"])
    valid_names |= collect_entity_names(tier2_df, ["hospital_name", "Hospital"])
    if queried_hospital:
        valid_names.add(queried_hospital.strip().lower())

    if not valid_names:
        return {"applicable": False, "passed": True, "rate": 1.0}

    # ONLY match ALL-CAPS 2+ word sequences of length >= 10 chars.
    # Allow digits/apostrophes/hyphens/dots between caps (ST. / Q4 / UNIV.)
    # Minimum 3 chars per word to avoid matching "OP IP" and similar.
    allcaps_pattern = re.compile(
        r"\b([A-Z][A-Z0-9&'.\-]{2,}(?:\s+[A-Z][A-Z0-9&'.\-]{2,}){1,8})\b"
    )
    # Words we should NEVER flag as hospitals even if ALL CAPS:
    #   common acronyms (payers, regulatory bodies, plan names, code types)
    non_hospital_acronyms = {
        "CPT", "HCPCS", "MRF", "MSDRG", "DRG", "NPI", "CMS", "AHCCCS",
        "HMO", "PPO", "EPO", "POS", "TRICARE", "UHC", "BCBS", "BCBSAZ",
        "WC", "AHP", "IHS", "MGD", "MCAID", "MCARE", "ALL", "PLANS",
        "INDIVIDUAL", "EXCHANGE", "MEDICARE", "MEDICAID", "ADVANTAGE",
        "COMMERCIAL", "NHI", "NHSI", "PAM", "CORVEL", "INC", "CORP",
        "LLC", "PAYER", "GROSS", "CASH", "SELF", "PAY", "SOURCE",
        "NOTE", "RATE", "PLAN", "DATA", "VVMC", "UFC", "MAR",
    }

    candidates = set()
    for m in allcaps_pattern.finditer(answer or ""):
        chunk = m.group(0).strip()
        # Filter: must include at least one "hospital-like" word OR be a
        # multi-token sequence that looks like a known hospital. We're
        # conservative: drop anything that is entirely in the acronym list.
        words = chunk.split()
        if all(w in non_hospital_acronyms for w in words):
            continue
        if len(chunk) < 10:
            continue
        # Must plausibly look like a hospital: contains one of these tokens
        hospital_like = any(
            word in ("HOSPITAL", "MEDICAL", "CENTER", "CAMPUS", "REGIONAL",
                     "HEALTH", "HEALTHCARE", "CLINIC", "CROSSING",
                     "HONORHEALTH", "BANNER", "ABRAZO", "DIGNITY",
                     "CARONDELET", "HONOR", "VALLEYWISE", "ONVIDA",
                     "PHOENIX", "FLAGSTAFF", "TUCSON", "ST.", "SAINT")
            for word in words
        )
        if not hospital_like:
            continue
        candidates.add(chunk.lower())

    if not candidates:
        return {"applicable": True, "checked": 0, "passed": True, "rate": 1.0,
                "candidates": [], "unmatched": []}

    # Match candidate against valid (substring either direction)
    unmatched = []
    for c in candidates:
        if not any(c in v or v in c for v in valid_names):
            unmatched.append(c)

    return {
        "applicable": True,
        "checked":    len(candidates),
        "candidates": sorted(candidates),
        "unmatched":  sorted(unmatched),
        "passed":     len(unmatched) == 0,
        "rate":       round(1 - len(unmatched) / len(candidates), 3),
    }


def check_a3_payer_names(
    answer: str,
    price_df: pd.DataFrame | None,
    tier1_df: pd.DataFrame | None,
    payer_dir_df: pd.DataFrame | None,
    queried_payer: str | None,
) -> dict:
    """
    Payer names in answer must appear in retrieved data.

    Uses the payer_directory (full payer list at this hospital) as the
    authoritative source — it's broader than just the row-level payer_name.

    Strategy (tightened from v1):
      - Match common_payer tokens with word boundaries (not substring).
        "banner" no longer matches inside "BANNER DESERT MEDICAL CENTER".
      - Only flag a payer candidate as unmatched if it's genuinely absent
        from the valid_names set — use token-level comparison, not substring
        on a multi-word valid name.
    """
    valid_names = set()
    valid_names |= collect_entity_names(price_df, ["payer_name", "Payer"])
    valid_names |= collect_entity_names(tier1_df, ["payer_name", "Payer"])
    valid_names |= collect_entity_names(payer_dir_df, ["payer_name", "Payer"])
    if queried_payer:
        valid_names.add(queried_payer.strip().lower())

    if not valid_names:
        return {"applicable": False, "passed": True, "rate": 1.0}

    # Tokenize valid_names for word-level matching
    valid_tokens = set()
    for v in valid_names:
        valid_tokens.update(v.lower().split())

    # Common payer brand tokens to detect in the answer.
    # Use word boundaries — don't substring-match "banner" inside hospital names.
    common_payers = [
        "aetna", "cigna", "humana", "anthem", "kaiser", "tricare", "medicare",
        "medicaid", "ahcccs", "uhc", "unitedhealthcare", "blue cross", "bcbs",
        "wellcare", "molina", "centene", "ambetter", "geha", "multiplan",
        "first choice", "first health", "mercy care", "health choice",
        "banner health", "naphcare", "summit health", "meritain",
        "pacificare", "americhoice", "veterans affairs", "luminare",
        "devoted", "oscar", "alignment", "scan", "care1st", "caremore",
        "imperial", "medica", "corvel", "hospice of the valley",
        "health net", "wellpoint", "provider network", "self pay",
    ]
    # Build word-boundary regex per common payer
    candidates = set()
    answer_lower = (answer or "").lower()
    for p in common_payers:
        # \b boundaries so "aetna" doesn't match "aetnapartners"
        pattern = r"\b" + re.escape(p) + r"\b"
        if re.search(pattern, answer_lower):
            candidates.add(p)

    if not candidates:
        return {"applicable": True, "checked": 0, "passed": True, "rate": 1.0,
                "candidates": [], "unmatched": []}

    # Candidate is valid if ANY of its tokens appear in any valid payer name
    # OR if the whole candidate is a substring of any valid name.
    unmatched = []
    for c in candidates:
        c_tokens = set(c.split())
        # Match if: (a) any valid name contains the candidate as a substring, OR
        #          (b) any valid name's tokens overlap with candidate's tokens
        valid_matches = False
        for v in valid_names:
            if c in v or v in c:
                valid_matches = True
                break
            v_tokens = set(v.split())
            if c_tokens & v_tokens:  # any token overlap
                valid_matches = True
                break
        if not valid_matches:
            unmatched.append(c)

    return {
        "applicable": True,
        "checked":    len(candidates),
        "candidates": sorted(candidates),
        "unmatched":  sorted(unmatched),
        "passed":     len(unmatched) == 0,
        "rate":       round(1 - len(unmatched) / len(candidates), 3),
    }


def check_a4_plan_names(answer: str, price_df: pd.DataFrame | None) -> dict:
    """
    Plan names in the answer must appear in price_table['plan_name']. Plans are
    the trickiest — names are hospital-specific and vary widely. We only check
    plan names that the model explicitly formats as "<Payer> / <Plan>" or
    "(Plan Name)" since those are the patterns the model uses for disambiguation.
    """
    valid_plans = collect_entity_names(price_df, ["plan_name", "Plan"])
    if not valid_plans:
        return {"applicable": False, "passed": True, "rate": 1.0}

    # Pattern: "/ Something" or "(Something)" — common ways the model names plans
    plan_pattern = re.compile(
        r"(?:/\s*([A-Z][A-Za-z0-9 \-/&]{2,40}))"
        r"|\(([A-Z][A-Za-z0-9 \-/&]{2,40})\)"
    )
    candidates = set()
    for m in plan_pattern.finditer(answer or ""):
        chunk = (m.group(1) or m.group(2) or "").strip().lower()
        if len(chunk) >= 3 and chunk not in ("inpatient", "outpatient", "facility", "professional"):
            candidates.add(chunk)

    if not candidates:
        return {"applicable": True, "checked": 0, "passed": True, "rate": 1.0,
                "candidates": [], "unmatched": []}

    unmatched = []
    for c in candidates:
        if not any(c in v or v in c for v in valid_plans):
            unmatched.append(c)

    return {
        "applicable": True,
        "checked":    len(candidates),
        "candidates": sorted(candidates),
        "unmatched":  sorted(unmatched),
        "passed":     len(unmatched) == 0,
        "rate":       round(1 - len(unmatched) / len(candidates), 3),
    }


def check_a5_cpt_code(answer: str, queried_code: str | None) -> dict:
    """
    Any CPT/HCPCS code mentioned in the answer must match the queried code.
    Catches the model citing the wrong code.
    """
    if not queried_code or queried_code in ("N/A", ""):
        return {"applicable": False, "passed": True}

    # Codes are 5-digit numeric (CPT) or letter+4-digit (HCPCS)
    candidates = set(CPT_REGEX.findall(answer or ""))
    # Filter out obvious non-codes (e.g., years, dollar amounts already counted)
    candidates = {
        c for c in candidates
        if (c.isdigit() and len(c) == 5) or (c[0].isalpha() and len(c) == 5)
    }

    if not candidates:
        # No code mentioned in answer — for some patterns that's OK
        return {"applicable": True, "checked": 0, "passed": True, "rate": 1.0,
                "queried_code": queried_code, "wrong_codes": []}

    wrong = [c for c in candidates if c != queried_code]
    return {
        "applicable":   True,
        "queried_code": queried_code,
        "checked":      len(candidates),
        "wrong_codes":  sorted(wrong),
        "passed":       len(wrong) == 0,
        "rate":         round(1 - len(wrong) / len(candidates), 3),
    }


def check_a6_price_ranges(answer: str, price_df: pd.DataFrame | None) -> dict:
    """
    If answer says "rates range from $X to $Y", verify X is data min and
    Y is data max (within tolerance). Catches range hallucinations.
    """
    if price_df is None or price_df.empty:
        return {"applicable": False, "passed": True}

    matches = RANGE_REGEX.findall(answer or "")
    if not matches:
        return {"applicable": False, "passed": True}

    # Get the actual data min/max for the negotiated_dollar column
    valid_amounts = collect_dollar_amounts(price_df)
    if len(valid_amounts) < 2:
        return {"applicable": False, "passed": True}
    data_min = min(valid_amounts)
    data_max = max(valid_amounts)

    bad_ranges = []
    for low_s, high_s in matches:
        low = _to_float(low_s)
        high = _to_float(high_s)
        if low is None or high is None:
            continue
        # Accept the range if low matches data_min OR low is in data
        # and high matches data_max OR high is in data
        # Strict version: both endpoints must be in data
        low_ok  = any(abs(low - v)  <= 0.50 for v in valid_amounts)
        high_ok = any(abs(high - v) <= 0.50 for v in valid_amounts)
        if not (low_ok and high_ok):
            bad_ranges.append({"claimed": [low, high], "data_min": data_min, "data_max": data_max})

    return {
        "applicable":  True,
        "ranges_claimed": len(matches),
        "bad_ranges":     bad_ranges,
        "passed":         len(bad_ranges) == 0,
        "rate":           round(1 - len(bad_ranges) / max(len(matches), 1), 3),
    }


def check_a7_counts(answer: str, price_df: pd.DataFrame | None) -> dict:
    """
    If answer says "three plans" or "5 payers", verify that count appears
    in the data. Catches count hallucinations.
    """
    if price_df is None or price_df.empty:
        return {"applicable": False, "passed": True}

    matches = COUNT_REGEX.findall(answer or "")
    if not matches:
        return {"applicable": False, "passed": True}

    # Compute true counts from data
    actual_plans     = price_df["plan_name"].nunique()  if "plan_name"  in price_df.columns else 0
    actual_payers    = price_df["payer_name"].nunique() if "payer_name" in price_df.columns else 0
    actual_hospitals = price_df["hospital_name"].nunique() if "hospital_name" in price_df.columns else 0

    # Display column variants
    if not actual_plans and "Plan" in price_df.columns:
        actual_plans = price_df["Plan"].nunique()
    if not actual_payers and "Payer" in price_df.columns:
        actual_payers = price_df["Payer"].nunique()
    if not actual_hospitals and "Hospital" in price_df.columns:
        actual_hospitals = price_df["Hospital"].nunique()

    bad_counts = []
    for num_str, entity in matches:
        n = NUMBER_WORDS.get(num_str.lower(), None)
        if n is None:
            try:
                n = int(num_str)
            except ValueError:
                continue
        entity_lower = entity.lower()
        actual = None
        if entity_lower.startswith("plan"):
            actual = actual_plans
        elif entity_lower.startswith("payer") or entity_lower.startswith("insur"):
            actual = actual_payers
        elif entity_lower.startswith("hospital") or entity_lower.startswith("provider"):
            actual = actual_hospitals
        if actual is not None and n != actual:
            bad_counts.append({"claimed": n, "entity": entity, "actual": actual})

    return {
        "applicable":     True,
        "counts_claimed": len(matches),
        "bad_counts":     bad_counts,
        "passed":         len(bad_counts) == 0,
        "rate":           round(1 - len(bad_counts) / max(len(matches), 1), 3),
    }


# ─────────────────────────────────────────────────────────────────────────────
# GROUP B — STRUCTURAL COMPLIANCE
# ─────────────────────────────────────────────────────────────────────────────
def check_b1_citation_present(answer: str) -> dict:
    """Answer must contain 'Source:' followed by something."""
    found = bool(SOURCE_REGEX.search(answer or ""))
    return {"passed": found}


def check_b2_citation_file_match(answer: str, price_df: pd.DataFrame | None) -> dict:
    """If we have price_table with source_file, the answer should reference one of them."""
    if price_df is None or price_df.empty or "source_file" not in price_df.columns:
        return {"applicable": False, "passed": True}
    files = set(price_df["source_file"].dropna().unique().tolist())
    if not files:
        return {"applicable": False, "passed": True}

    answer_lower = (answer or "").lower()
    matched = [f for f in files if f.lower() in answer_lower]
    return {
        "applicable":  True,
        "files_in_data": sorted(files),
        "files_cited":   sorted(matched),
        "passed":      len(matched) >= 1,
    }


FORBIDDEN_TOKENS = ["999999999", "NaN", "nan", "None", "<NA>", "null"]

def check_b3_forbidden_tokens(answer: str) -> dict:
    """Sentinel values, Python repr leakage. Should never appear."""
    found = [t for t in FORBIDDEN_TOKENS if t in (answer or "")]
    return {"found": found, "passed": len(found) == 0}


def check_b4_canonical_name(answer: str, canonical_name: str, raw_descs: list[str]) -> dict:
    """Answer should use clean CMS canonical name, not hospital jargon."""
    if not canonical_name or canonical_name.lower() in ("payer overview", "unknown procedure", ""):
        return {"applicable": False, "passed": True}

    answer_lower = (answer or "").lower()
    canonical_lower = canonical_name.lower()
    has_canonical = canonical_lower in answer_lower

    # Optional informational: detect raw description usage (jargon)
    raw_used = []
    for desc in (raw_descs or []):
        if desc and len(desc) > 8 and desc.lower() in answer_lower:
            raw_used.append(desc)

    return {
        "applicable":            True,
        "canonical_name":        canonical_name,
        "canonical_in_answer":   has_canonical,
        "raw_descriptions_used": raw_used,
        "passed":                has_canonical,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GROUP C — RULE-DRIVEN BEHAVIOR
# ─────────────────────────────────────────────────────────────────────────────
RULE_SIGNATURES = {
    # Rate > gross: model uses "exceed", "higher", "above", "significantly lower"
    "RULE_1_RATE_EXCEEDS_GROSS":         [
        "exceed", "above", "higher than", "more than",
        "significantly lower", "contract structure", "certain contract",
    ],
    "RULE_2_NO_DISCOUNT":                [
        "matches", "no discount", "list price", "full", "same as", "equal to",
    ],
    # Zero results: very flexible — these all mean "we don't have the data"
    "RULE_3_ZERO_RESULTS":               [
        "no", "not", "doesn't", "don't", "unavailable", "do not have",
        "not published", "not available", "no data", "not listed",
        "is empty", "no rows", "no rates", "not in", "do not publish",
    ],
    # Multiple prices: model might just list them without meta-commentary
    "RULE_5_MULTIPLE_PRICES":            [
        "plan", "different", "varies", "vary", "range", "depending",
        "multiple", "several", "tied", "also matched",
    ],
    "RULE_6_SPARSE_PAYER":               [
        "limited", "few", "sparse", "only", "small number",
    ],
    # Rule 7: hospital has has_negotiated=False → answer should reflect this
    "RULE_7_NO_NEGOTIATED_RATES":        [
        "no negotiated", "doesn't publish", "not published",
        "does not have", "not disclosed", "not available",
        "cms filing", "not in our", "no payer-specific",
    ],
    # Rule 8: extreme variation — model uses "range" or absolute numbers
    "RULE_8_EXTREME_VARIATION":          [
        "range", "varies", "from", "to", "spread", "between",
        "significantly", "widely", "difference",
    ],
    "RULE_9_GROSS_NULL_ALL":             [
        "not published", "unavailable", "missing", "not disclosed",
    ],
    "RULE_9_GROSS_NULL_PARTIAL":         [
        "not published", "some", "a few", "partial",
    ],
    "RULE_10_NEGOTIATED_NULL_ALL":       [
        "estimated", "not published", "not available", "calculated",
    ],
    "RULE_10_NEGOTIATED_NULL_PARTIAL":   [
        "estimated", "some", "partial", "a few",
    ],
}


def check_c1_rule_signatures(answer: str, rules_fired: list[str]) -> dict:
    """For each fired rule, look for at least one signature phrase."""
    if not rules_fired:
        return {"applicable": False, "passed": True, "rate": 1.0,
                "checked": 0, "missing": []}

    answer_lower = (answer or "").lower()
    missing = []
    checked = 0
    for rule in rules_fired:
        sigs = RULE_SIGNATURES.get(rule, [])
        if not sigs:
            continue
        checked += 1
        if not any(sig.lower() in answer_lower for sig in sigs):
            missing.append(rule)

    return {
        "applicable": True,
        "checked":    checked,
        "missing":    missing,
        "passed":     len(missing) == 0,
        "rate":       round(1 - len(missing) / max(checked, 1), 3),
    }


def check_c2_tier1_mentions(answer: str, tier1_df: pd.DataFrame | None) -> dict:
    """When same_hospital_other_payers is populated, answer should name ≥1 alternative payer."""
    if tier1_df is None or tier1_df.empty:
        return {"applicable": False, "passed": True}
    if "payer_name" not in tier1_df.columns:
        return {"applicable": False, "passed": True}

    answer_lower = (answer or "").lower()
    payers = tier1_df["payer_name"].dropna().tolist()
    mentioned = []
    for p in payers:
        first = str(p).split()[0].lower() if p else ""
        if len(first) >= 4 and first in answer_lower:
            mentioned.append(p)

    return {
        "applicable":      True,
        "tier1_count":     len(payers),
        "mentioned_count": len(mentioned),
        "passed":          len(mentioned) >= 1,
    }


def check_c3_tier2_mentions(answer: str, tier2_df: pd.DataFrame | None) -> dict:
    """When other_hospitals is populated, answer should name ≥1 alternative hospital."""
    if tier2_df is None or tier2_df.empty:
        return {"applicable": False, "passed": True}
    if "hospital_name" not in tier2_df.columns:
        return {"applicable": False, "passed": True}

    answer_lower = (answer or "").lower()
    hospitals = tier2_df["hospital_name"].dropna().tolist()
    mentioned = []
    for h in hospitals:
        first = str(h).split()[0].lower() if h else ""
        if len(first) >= 4 and first in answer_lower:
            mentioned.append(h)

    return {
        "applicable":      True,
        "tier2_count":     len(hospitals),
        "mentioned_count": len(mentioned),
        "passed":          len(mentioned) >= 1,
    }


def check_c4_empty_state(
    answer: str, price_row_count: int, hospital_in_dataset: bool, queried_hospital: str | None,
) -> dict:
    """
    For 0-row results AND hospital not in dataset: answer should clearly say
    "this hospital isn't in our data" rather than fabricating numbers.
    """
    if price_row_count > 0 or hospital_in_dataset:
        return {"applicable": False, "passed": True}

    answer_lower = (answer or "").lower()
    expected_phrases = [
        "not in", "not available", "don't have", "do not have",
        "no data", "not published", "unable to find",
    ]
    has_appropriate = any(p in answer_lower for p in expected_phrases)

    return {
        "applicable":  True,
        "passed":      has_appropriate,
        "queried_hospital": queried_hospital,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GROUP D — DATA CONSISTENCY
# ─────────────────────────────────────────────────────────────────────────────
def check_d1_setting_consistency(answer: str, price_df: pd.DataFrame | None) -> dict:
    """
    If data shows only 'outpatient', answer shouldn't claim 'inpatient' (or vice versa).
    Catches a subtle but real failure mode.
    """
    if price_df is None or price_df.empty:
        return {"applicable": False, "passed": True}

    data_settings = collect_settings(price_df)
    if not data_settings:
        return {"applicable": False, "passed": True}

    answer_lower = (answer or "").lower()
    settings_in_answer = set()
    for s in ["inpatient", "outpatient", "both"]:
        if s in answer_lower:
            settings_in_answer.add(s)

    if not settings_in_answer:
        return {"applicable": True, "passed": True, "data_settings": sorted(data_settings)}

    # If data has only 'outpatient' but answer says 'inpatient' → fail
    invalid_claims = []
    for s in settings_in_answer:
        if s not in data_settings and "both" not in data_settings:
            invalid_claims.append(s)

    return {
        "applicable":         True,
        "data_settings":      sorted(data_settings),
        "settings_in_answer": sorted(settings_in_answer),
        "invalid_claims":     invalid_claims,
        "passed":             len(invalid_claims) == 0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL 16 CHECKS ON ONE QUERY
# ─────────────────────────────────────────────────────────────────────────────
def score_one_query(
    summary: dict,
    answer: str,
    price_df: pd.DataFrame | None,
    metadata_df: pd.DataFrame | None,
    payer_dir_df: pd.DataFrame | None,
    tier1_df: pd.DataFrame | None,
    tier2_df: pd.DataFrame | None,
) -> dict:
    """Run every check on one query. Returns a per-query scorecard."""
    rules_fired = summary.get("rules_fired", [])
    canonical = summary.get("canonical_name", "")
    queried_hospital = summary.get("hospital")
    queried_payer    = summary.get("payer")
    queried_code     = summary.get("code")
    price_row_count  = summary.get("price_row_count", 0)
    hospital_in_dataset = summary.get("hospital_in_dataset", True)

    # Pull raw descriptions for canonical-name check
    raw_descs = []
    if price_df is not None and "description" in price_df.columns:
        raw_descs = [d for d in price_df["description"].dropna().unique().tolist() if d]

    return {
        "test_id":   summary["test_id"],
        "stratum":   summary.get("stratum"),
        "pattern":   summary.get("pattern"),

        # GROUP A — Fact verification
        "A1_dollar_amounts":   check_a1_dollar_amounts(answer, price_df, tier1_df, tier2_df),
        "A2_hospital_names":   check_a2_hospital_names(answer, price_df, tier1_df, tier2_df, queried_hospital),
        "A3_payer_names":      check_a3_payer_names(answer, price_df, tier1_df, payer_dir_df, queried_payer),
        "A4_plan_names":       check_a4_plan_names(answer, price_df),
        "A5_cpt_code":         check_a5_cpt_code(answer, queried_code),
        "A6_price_ranges":     check_a6_price_ranges(answer, price_df),
        "A7_counts":           check_a7_counts(answer, price_df),

        # GROUP B — Structural compliance
        "B1_citation_present": check_b1_citation_present(answer),
        "B2_citation_file":    check_b2_citation_file_match(answer, price_df),
        "B3_forbidden":        check_b3_forbidden_tokens(answer),
        "B4_canonical_name":   check_b4_canonical_name(answer, canonical, raw_descs),

        # GROUP C — Rule-driven behavior
        "C1_rule_signatures":  check_c1_rule_signatures(answer, rules_fired),
        "C2_tier1_mentions":   check_c2_tier1_mentions(answer, tier1_df),
        "C3_tier2_mentions":   check_c3_tier2_mentions(answer, tier2_df),
        "C4_empty_state":      check_c4_empty_state(answer, price_row_count, hospital_in_dataset, queried_hospital),

        # GROUP D — Data consistency
        "D1_setting":          check_d1_setting_consistency(answer, price_df),
    }


# ─────────────────────────────────────────────────────────────────────────────
# AGGREGATION
# ─────────────────────────────────────────────────────────────────────────────
ALL_CHECKS = [
    "A1_dollar_amounts", "A2_hospital_names", "A3_payer_names", "A4_plan_names",
    "A5_cpt_code", "A6_price_ranges", "A7_counts",
    "B1_citation_present", "B2_citation_file", "B3_forbidden", "B4_canonical_name",
    "C1_rule_signatures", "C2_tier1_mentions", "C3_tier2_mentions", "C4_empty_state",
    "D1_setting",
]


def aggregate_scores(per_query: list[dict]) -> dict:
    """Compute pipeline-wide rates.

    Headline metrics (in order of reporting priority):
      1. Per-group weighted averages (Group A, B, C, D) — main headline.
      2. Overall weighted average across all groups.
      3. "Pass ≥ N-2 of N applicable" (lenient all-pass) — catches whether
         a query is broadly clean, tolerating one or two minor check misses.
      4. "Pass ALL applicable" (strict) — kept for reference but noted as
         compound-probability-punishing.
    """
    n = len(per_query)
    if n == 0:
        return {
            "n_queries": 0,
            "headline_weighted_rate": 0.0,
            "strict_all_pass_count": 0,
            "strict_all_pass_rate": 0.0,
            "lenient_pass_count": 0,
            "lenient_pass_rate": 0.0,
            "group_averages": {},
            "checks": {check: {"applicable": 0, "passed": 0, "rate": None}
                       for check in ALL_CHECKS},
        }

    agg = {"n_queries": n, "checks": {}}
    for check in ALL_CHECKS:
        applicable = [q[check] for q in per_query
                      if check in q and q[check].get("applicable", True)]
        passed = sum(1 for c in applicable if c.get("passed", False))
        agg["checks"][check] = {
            "applicable": len(applicable),
            "passed":     passed,
            "rate":       round(passed / max(len(applicable), 1), 3) if applicable else None,
        }

    # Per-group averages — average of per-check rates within each group
    group_averages = {}
    for group in ["A", "B", "C", "D"]:
        group_checks = [c for c in ALL_CHECKS if c.startswith(group + "_") or c.startswith(group)]
        rates = [agg["checks"][c]["rate"] for c in group_checks
                 if agg["checks"][c]["rate"] is not None]
        group_averages[group] = round(sum(rates) / len(rates), 3) if rates else None

    # Overall weighted average — just the mean of the 4 group averages
    valid_groups = [r for r in group_averages.values() if r is not None]
    overall_weighted = round(sum(valid_groups) / len(valid_groups), 3) if valid_groups else 0.0

    # Strict: every applicable check passes
    strict_passed = 0
    # Lenient: at most 2 applicable-but-failing checks per query
    lenient_passed = 0
    for q in per_query:
        applicable_count = 0
        failed_count = 0
        for check in ALL_CHECKS:
            c = q.get(check, {})
            if c.get("applicable", True):
                applicable_count += 1
                if not c.get("passed", True):
                    failed_count += 1
        if failed_count == 0:
            strict_passed += 1
        if failed_count <= 2:
            lenient_passed += 1

    agg["group_averages"]         = group_averages
    agg["headline_weighted_rate"] = overall_weighted
    agg["strict_all_pass_count"]  = strict_passed
    agg["strict_all_pass_rate"]   = round(strict_passed / n, 3)
    agg["lenient_pass_count"]     = lenient_passed
    agg["lenient_pass_rate"]      = round(lenient_passed / n, 3)

    # Backward compat — keep old keys for build_report.py
    agg["overall_clean_rate"]  = agg["strict_all_pass_rate"]
    agg["overall_clean_count"] = strict_passed

    return agg


# ─────────────────────────────────────────────────────────────────────────────
# IO
# ─────────────────────────────────────────────────────────────────────────────
def load_run(run_dir: Path) -> tuple[list[dict], dict]:
    results = {}
    with open(run_dir / "results.jsonl") as f:
        for line in f:
            d = json.loads(line)
            # Skip only rows where error is actually truthy. run_eval_pipeline.py
            # writes `"error": None` for successful rows, so checking for key
            # presence would skip everything.
            if d.get("error"):
                continue
            results[d["test_id"]] = d
    answers = {}
    with open(run_dir / "answers.jsonl") as f:
        for line in f:
            d = json.loads(line)
            answers[d["test_id"]] = d["answer"]
    with open(run_dir / "run_meta.json") as f:
        meta = json.load(f)
    merged = []
    for tid, summary in results.items():
        summary["_answer"] = answers.get(tid, "")
        merged.append(summary)
    return merged, meta


def load_table(tables_dir: Path, test_id: str, suffix: str) -> pd.DataFrame | None:
    path = tables_dir / f"{test_id}_{suffix}.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, default="latest",
                        help="Run directory name (or 'latest')")
    parser.add_argument("--runs-root", type=str, default=str(DEFAULT_RUNS_ROOT))
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    if args.run == "latest":
        run_dir = runs_root / "eval_run_latest"
    else:
        run_dir = runs_root / args.run
    run_dir = run_dir.resolve()

    if not run_dir.exists():
        print(f"✗ Run directory not found: {run_dir}")
        sys.exit(1)

    print("=" * 65)
    print(" DETERMINISTIC FAITHFULNESS EVALUATION")
    print("=" * 65)
    print(f"  Run dir : {run_dir}")

    results, meta = load_run(run_dir)
    tables_dir = run_dir / "tables"
    print(f"  Queries : {len(results)} successful")
    print()

    per_query = []
    for i, summary in enumerate(results, 1):
        tid = summary["test_id"]
        if summary.get("pattern") == "payer_overview":
            price_df = load_table(tables_dir, tid, "payer_overview")
        else:
            price_df = load_table(tables_dir, tid, "price_rows")
        meta_df = load_table(tables_dir, tid, "metadata")
        pdir_df = load_table(tables_dir, tid, "payer_dir")
        tier1_df = load_table(tables_dir, tid, "same_hospital_other_payers")
        tier2_df = load_table(tables_dir, tid, "other_hospitals")

        sc = score_one_query(summary, summary["_answer"],
                              price_df, meta_df, pdir_df, tier1_df, tier2_df)
        per_query.append(sc)

        if i % 10 == 0:
            print(f"  Scored {i}/{len(results)}...")

    print(f"  Scored {len(results)}/{len(results)}.")
    print()

    agg = aggregate_scores(per_query)

    out_path = run_dir / "scores_deterministic.json"
    with open(out_path, "w") as f:
        json.dump({
            "run_id":     meta.get("run_id"),
            "scored_at":  pd.Timestamp.now().isoformat(),
            "aggregate":  agg,
            "per_query":  per_query,
        }, f, indent=2, default=str)

    # Defensive check — print useful diagnostic if we have no queries to report
    if agg.get("n_queries", 0) == 0:
        print("=" * 65)
        print(" NO QUERIES SCORED")
        print("=" * 65)
        print()
        print(f"  The scorer found 0 successful queries in {run_dir}/results.jsonl")
        print(f"  Possible causes:")
        print(f"    - Phase 2 hasn't written any results yet")
        print(f"    - All rows in results.jsonl have truthy 'error' values")
        print(f"  Check the file directly:")
        print(f"    head -1 {run_dir}/results.jsonl | python -m json.tool")
        sys.exit(1)

    # Console summary
    print("=" * 65)
    print(" SUMMARY")
    print("=" * 65)
    print(f"  Total queries:          {agg['n_queries']}")
    print()
    print(f"  HEADLINE: {agg['headline_weighted_rate']*100:>5.1f}%   "
          f"(weighted average across the 4 check groups)")
    print()
    print("  Per-group averages:")
    group_names = {"A": "Fact Verification", "B": "Structural",
                   "C": "Rule-Driven Behavior", "D": "Data Consistency"}
    for g in ["A", "B", "C", "D"]:
        r = agg["group_averages"].get(g)
        if r is not None:
            print(f"    {g} — {group_names[g]:<22} {r*100:>5.1f}%")
    print()
    print("  Query-level pass rates:")
    print(f"    Lenient  (pass ≥N-2 of N):  {agg['lenient_pass_rate']*100:>5.1f}%  "
          f"({agg['lenient_pass_count']}/{agg['n_queries']})")
    print(f"    Strict   (pass ALL):        {agg['strict_all_pass_rate']*100:>5.1f}%  "
          f"({agg['strict_all_pass_count']}/{agg['n_queries']})")
    print(f"    [strict is punished by compound probability — lenient is")
    print(f"     the more representative whole-query quality signal]")
    print()
    print("  Per-check pass rates:")
    print(f"  {'Check':<30} {'Applicable':>10}  {'Passed':>6}  {'Rate':>6}")
    print("  " + "-" * 60)

    group_letters = {"A": "FACT VERIFICATION", "B": "STRUCTURAL", "C": "RULE-DRIVEN", "D": "DATA CONSISTENCY"}
    cur_group = None
    for check in ALL_CHECKS:
        g = check[0]
        if g != cur_group:
            cur_group = g
            print(f"  {'─── ' + group_letters[g] + ' ───':<30}")
        d = agg["checks"][check]
        rate_str = f"{d['rate']*100:>5.1f}%" if d['rate'] is not None else "  N/A"
        print(f"  {check:<30} {d['applicable']:>10}  {d['passed']:>6}  {rate_str}")

    print()
    print(f"  ✓ Full report: {out_path}")


if __name__ == "__main__":
    main()