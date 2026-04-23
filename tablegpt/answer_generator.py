"""
answer_generator.py  (integrated)
==================================
Steps 2 + 3 + 4 pipeline for Decoding Hospital Bills.

STARTUP PATTERN — call once at app startup:
    from answer_generator import init_app, get_generator
    init_app()               # loads model into GPU, registers DuckDB views

    # per query (from Gradio handler or Step 1):
    ag     = get_generator()
    result = ag.answer(code="45380", user_question="...", ...)
    print(result.answer)
    print(result.price_table)   # formatted DataFrame for display

Integration:
  - Ananya's SQL templates (steps2_and_3.py logic) used via _execute_and_gather()
  - Her pattern names AND our names both accepted
  - All edge cases from TEMPLATE_INTEGRATION.md handled
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from system_prompt import build_system_prompt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_MODEL_PATH = (
    "/home/sputtane/.cache/huggingface/hub/"
    "models--tablegpt--TableGPT2-7B/snapshots/"
    "c0ef9cb136c28f3617d51e1900e474ffb780037c"
)

# Issue 3 fix: increased from 600 to 1024 to prevent answer cut-off
MAX_NEW_TOKENS = 1024
TEMPERATURE    = 0.1
DO_SAMPLE      = False

# ─────────────────────────────────────────────────────────────────────────────
# PATTERN ALIASES
# ─────────────────────────────────────────────────────────────────────────────
_PATTERN_ALIASES: dict[str, str] = {
    # Ananya's names
    "cross_payer_comparison":    "cross_payer",
    "cross_hospital_comparison": "cross_hospital",
    "cash_price_lookup":         "cash_price",
    # Our canonical names (pass through)
    "single_lookup":             "single_lookup",
    "cross_payer":               "cross_payer",
    "cross_hospital":            "cross_hospital",
    "cash_price":                "cash_price",
    "payer_overview":            "payer_overview",
}

_TO_ANANYA: dict[str, str] = {
    "cross_payer":    "cross_payer_comparison",
    "cross_hospital": "cross_hospital_comparison",
    "cash_price":     "cash_price_lookup",
    "single_lookup":  "single_lookup",
    "payer_overview": "payer_overview",
}

_REQUIRED_FIELDS: dict[str, list[str]] = {
    "single_lookup":  ["code", "hospital", "payer"],
    "cross_payer":    ["code", "hospital"],
    "cross_hospital": ["code", "payer"],
    "cash_price":     ["code", "hospital"],
    "payer_overview": ["hospital"],
}


# ─────────────────────────────────────────────────────────────────────────────
# RESULT CONTAINER
# Issue 4: added price_table (formatted DataFrame) and full_question fields
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class AnswerResult:
    answer:          str
    cpt_code:        str
    canonical_name:  str
    query_pattern:   str
    price_row_count: int
    price_table:     Optional[pd.DataFrame] = None   # raw rows for display
    rules_fired:     list  = field(default_factory=list)
    latency_sql_ms:  float = 0.0
    latency_llm_ms:  float = 0.0
    sql_used:        str   = ""
    full_question:   str   = ""     # Issue 2: exact question sent to model
    error: Optional[str]   = None

    # ── 6.3 fallback fields ──────────────────────────────────────────────────
    # Populated when primary query returns empty or all-null rates AND the
    # queried hospital exists in our dataset. The UI renders each as a separate
    # table panel. The model also receives these via the system prompt.
    hospital_in_dataset:          bool                       = True
    same_hospital_other_payers:   Optional[pd.DataFrame]     = None
    other_hospitals:              Optional[pd.DataFrame]     = None
    fallback_appended:            bool                       = False   # post-process fallback fired


# ─────────────────────────────────────────────────────────────────────────────
# MODULE-LEVEL SINGLETON
# Issue 1: model loads ONCE at app startup via init_app(), reused every query
# ─────────────────────────────────────────────────────────────────────────────
_generator: Optional["AnswerGenerator"] = None


def init_app(
    model_path:     str = DEFAULT_MODEL_PATH,
    prices_path:    str = "",
    metadata_path:  str = "",
    payer_dir_path: str = "",
    cpt_map_path:   str = "",
) -> None:
    """
    Call ONCE at application startup (e.g. at the top of app.py before
    launching Gradio). Loads TableGPT2 into GPU memory and registers
    DuckDB views. Subsequent calls to get_generator() return the same
    already-loaded instance — no reloading.

    Example in app.py:
        from answer_generator import init_app, get_generator
        init_app()          # runs once — ~4 seconds on A100
        demo.launch()       # Gradio starts after model is ready
    """
    global _generator
    if _generator is not None:
        log.info("init_app() called again — model already loaded, skipping.")
        return
    _generator = AnswerGenerator(
        model_path     = model_path,
        prices_path    = prices_path,
        metadata_path  = metadata_path,
        payer_dir_path = payer_dir_path,
        cpt_map_path   = cpt_map_path,
    )
    log.info("init_app() complete — generator ready for queries.")


def get_generator() -> "AnswerGenerator":
    """
    Return the loaded AnswerGenerator. Call init_app() first.
    Raises RuntimeError if init_app() has not been called.
    """
    if _generator is None:
        raise RuntimeError(
            "AnswerGenerator not initialised. "
            "Call init_app() once at application startup before get_generator()."
        )
    return _generator


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
def _normalize(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    v = value.strip()
    return v if v else None


def _validate_intent(
    pattern:  str,
    code:     Optional[str],
    hospital: Optional[str],
    payer:    Optional[str],
) -> tuple[str, Optional[str], Optional[str], Optional[str]]:
    code     = _normalize(code)
    hospital = _normalize(hospital)
    payer    = _normalize(payer)
    pattern  = _normalize(pattern) or ""

    canonical = _PATTERN_ALIASES.get(pattern)
    if canonical is None:
        raise ValueError(
            f"Unknown pattern: '{pattern}'. "
            f"Accepted: {sorted(_PATTERN_ALIASES.keys())}"
        )

    required = _REQUIRED_FIELDS[canonical]
    provided = {"code": code, "hospital": hospital, "payer": payer}
    missing  = [f for f in required if not provided[f]]
    if missing:
        raise ValueError(
            f"Pattern '{canonical}' requires {required}. "
            f"Missing or empty: {missing}"
        )
    return canonical, code, hospital, payer


# ─────────────────────────────────────────────────────────────────────────────
# RULE DETECTION
# ─────────────────────────────────────────────────────────────────────────────
def detect_rules(
    price_rows: pd.DataFrame,
    meta_row:   pd.DataFrame,
    payer_dir:  pd.DataFrame,
) -> list[str]:
    fired = []

    if price_rows.empty:
        fired.append("RULE_3_ZERO_RESULTS")
        # NOTE: do NOT early-return here. RULE_6 (sparse payer) and RULE_7
        # (no negotiated rates at hospital) can still fire based on payer_dir /
        # meta_row even when price_rows is empty. Fall through to the rest of
        # the checks. The rules that look at price_rows columns will be skipped
        # naturally by the "if col in price_rows.columns" guards below.

    if "neg_exceeds_gross" in price_rows.columns:
        if price_rows["neg_exceeds_gross"].eq(True).any():
            fired.append("RULE_1_RATE_EXCEEDS_GROSS")

    if "negotiated_dollar" in price_rows.columns and "gross_charge" in price_rows.columns:
        eq_mask = (
            price_rows["negotiated_dollar"].notna()
            & price_rows["gross_charge"].notna()
            & (price_rows["negotiated_dollar"] == price_rows["gross_charge"])
        )
        if eq_mask.any():
            fired.append("RULE_2_NO_DISCOUNT")

    if "negotiated_dollar" in price_rows.columns:
        key_cols = [c for c in ["hospital_name", "payer_name"] if c in price_rows.columns]
        if key_cols:
            if (price_rows.groupby(key_cols)["negotiated_dollar"].nunique() > 1).any():
                fired.append("RULE_5_MULTIPLE_PRICES")
        valid = price_rows["negotiated_dollar"].dropna()
        if len(valid) >= 2 and valid.min() > 0 and valid.max() / valid.min() > 100:
            fired.append("RULE_8_EXTREME_VARIATION")

    # Issue 5: detect NULL gross_charge — flag for recommendation
    # Skip if price_rows is empty (mean of empty series is NaN — both
    # comparisons would be False anyway, but avoid the warning)
    if "gross_charge" in price_rows.columns and not price_rows.empty:
        gross_null_pct = price_rows["gross_charge"].isna().mean()
        if gross_null_pct == 1.0:
            fired.append("RULE_9_GROSS_NULL_ALL")       # all gross charges missing
        elif gross_null_pct > 0.5:
            fired.append("RULE_9_GROSS_NULL_PARTIAL")   # majority missing

    # NULL negotiated_dollar check
    if "negotiated_dollar" in price_rows.columns and not price_rows.empty:
        neg_null_pct = price_rows["negotiated_dollar"].isna().mean()
        if neg_null_pct == 1.0:
            fired.append("RULE_10_NEGOTIATED_NULL_ALL")
        elif neg_null_pct > 0.5:
            fired.append("RULE_10_NEGOTIATED_NULL_PARTIAL")

    if not payer_dir.empty and "row_count" in payer_dir.columns:
        if (payer_dir["row_count"] < 50).any():
            fired.append("RULE_6_SPARSE_PAYER")

    if not meta_row.empty and "has_negotiated" in meta_row.columns:
        val = meta_row.iloc[0]["has_negotiated"]
        if val is False or val == 0:
            fired.append("RULE_7_NO_NEGOTIATED_RATES")

    return fired


# ─────────────────────────────────────────────────────────────────────────────
# TABLE FORMATTER
# Issue 4: formats price_rows into a clean display table
# ─────────────────────────────────────────────────────────────────────────────
def _format_display_table(price_rows: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Returns a cleaned, consumer-friendly DataFrame for display in the UI.
    Handles both canonical_prices columns and payer_directory columns.
    """
    if price_rows.empty:
        return None

    # Detect if this is a payer_directory DataFrame (from payer_overview pattern)
    payer_dir_cols = {"hospital_name", "payer_name", "row_count", "has_negotiated"}
    if set(price_rows.columns) <= payer_dir_cols or (
        "row_count" in price_rows.columns and "negotiated_dollar" not in price_rows.columns
    ):
        table = price_rows.copy().astype(object).replace(pd.NA, "—").infer_objects(copy=False).fillna("—")
        rename_map = {
            "hospital_name":  "Hospital",
            "payer_name":     "Payer",
            "row_count":      "Services listed",
            "has_negotiated": "Has negotiated rates?",
        }
        table = table.rename(columns={k: v for k, v in rename_map.items() if k in table.columns})
        return table.reset_index(drop=True)

    # Standard price rows from canonical_prices
    display_cols = [
        "hospital_name", "payer_name", "plan_name", "setting",
        "billing_class", "negotiated_dollar", "gross_charge",
        "cash_price", "estimated_amount", "methodology",
        "neg_exceeds_gross",
    ]
    cols = [c for c in display_cols if c in price_rows.columns]
    table = price_rows[cols].copy()

    # Format money columns — null means the hospital didn't publish this price
    for col in ["negotiated_dollar", "gross_charge", "cash_price", "estimated_amount"]:
        if col in table.columns:
            table[col] = table[col].apply(
                lambda x: f"${x:,.2f}" if pd.notna(x) else "not published"
            )

    # Convert to object dtype first — neg_exceeds_gross is nullable boolean
    # which rejects string fill values directly
    table = table.astype(object)
    table = table.replace(pd.NA, "—").infer_objects(copy=False).fillna("—")

    rename_map = {
        "hospital_name":     "Hospital",
        "payer_name":        "Payer",
        "plan_name":         "Plan",
        "setting":           "Setting",
        "billing_class":     "Billing class",
        "negotiated_dollar": "Negotiated rate",
        "gross_charge":      "Gross charge",
        "cash_price":        "Cash / self-pay",
        "estimated_amount":  "Estimated amount",
        "methodology":       "Methodology",
        "neg_exceeds_gross": "Rate > gross?",
    }
    table = table.rename(columns={k: v for k, v in rename_map.items() if k in table.columns})
    return table.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# NULL RECOMMENDATION QUERY
# Issue 5: when key price fields are NULL, find hospitals that DO have data
# ─────────────────────────────────────────────────────────────────────────────
def _build_null_recommendation_rules(rules_fired: list[str]) -> str:
    """
    Adds additional instructions to the system prompt when key fields are NULL.
    Called only when RULE_9 or RULE_10 is in rules_fired.
    """
    extra = []
    if "RULE_9_GROSS_NULL_ALL" in rules_fired:
        extra.append(
            "[RULE 9 — Gross charge missing]\n"
            "Condition: gross_charge is NULL for all returned rows.\n"
            "Action: Tell the user: \"The gross charge (list price) was not "
            "published by this hospital for this procedure. You may want to "
            "check other hospitals in the dataset that do publish list prices.\""
        )
    elif "RULE_9_GROSS_NULL_PARTIAL" in rules_fired:
        extra.append(
            "[RULE 9 — Gross charge partially missing]\n"
            "Condition: gross_charge is NULL for most rows.\n"
            "Action: Note that list prices are incomplete for this procedure "
            "at this hospital. Show available values where present."
        )
    if "RULE_10_NEGOTIATED_NULL_ALL" in rules_fired:
        extra.append(
            "[RULE 10 — Negotiated rates missing]\n"
            "Condition: negotiated_dollar is NULL for all returned rows.\n"
            "Action: Tell the user: \"This hospital did not publish specific "
            "negotiated rates for this procedure. Only gross charge and/or "
            "cash price data is available. For payer-specific rates, check "
            "the payer directory for other hospitals.\""
        )
    elif "RULE_10_NEGOTIATED_NULL_PARTIAL" in rules_fired:
        extra.append(
            "[RULE 10 — Negotiated rates partially missing]\n"
            "Condition: negotiated_dollar is NULL for most rows.\n"
            "Action: Note that negotiated rates are incomplete. Show "
            "available values and suggest checking other hospitals."
        )
    return "\n\n".join(extra)


# ─────────────────────────────────────────────────────────────────────────────
# 6.3 POST-PROCESSING FALLBACK
# If the model got the structured fallback data in its prompt but failed to
# mention any of it, append a deterministic block so the user still gets value.
# ─────────────────────────────────────────────────────────────────────────────
def _answer_mentions_alternatives(
    answer: str,
    same_hospital: Optional[pd.DataFrame],
    other_hospitals: Optional[pd.DataFrame],
) -> bool:
    """
    Return True if the generated answer names at least one specific payer
    (from tier 1) or hospital (from tier 2). Conservative: only checks for
    the first word of each name, length >= 4 chars, case-insensitive.
    """
    if not answer:
        return False
    ans_lower = answer.lower()

    names_to_check: list[str] = []
    if same_hospital is not None and not same_hospital.empty and "payer_name" in same_hospital.columns:
        for p in same_hospital["payer_name"].dropna().unique()[:10]:
            first = str(p).split()[0] if p else ""
            if len(first) >= 4:
                names_to_check.append(first.lower())

    if other_hospitals is not None and not other_hospitals.empty and "hospital_name" in other_hospitals.columns:
        for h in other_hospitals["hospital_name"].dropna().unique()[:5]:
            first = str(h).split()[0] if h else ""
            if len(first) >= 4:
                names_to_check.append(first.lower())

    if not names_to_check:
        return True   # nothing to check against — don't force fallback

    return any(n in ans_lower for n in names_to_check)


def _append_structured_fallback(
    answer:          str,
    same_hospital:   Optional[pd.DataFrame],
    other_hospitals: Optional[pd.DataFrame],
) -> str:
    """
    Programmatically append a structured fallback block to the answer when
    the model failed to mention the alternatives we gave it.

    Intentionally brief — the model's answer comes first, this is the safety
    net. The UI will also render these as separate tables regardless.
    """
    parts = [answer]

    money = lambda v: f"${v:,.2f}" if pd.notna(v) else "not published"

    if same_hospital is not None and not same_hospital.empty:
        parts.append("\n\n**Other payers at this hospital with this procedure:**")
        for _, row in same_hospital.head(5).iterrows():
            payer = row.get("payer_name", "?")
            plan  = row.get("plan_name", "")
            rate  = row.get("negotiated_dollar")
            plan_str = f" / {plan}" if plan else ""
            parts.append(f"- {payer}{plan_str}: {money(rate)}")

    if other_hospitals is not None and not other_hospitals.empty:
        parts.append("\n\n**Other hospitals with this procedure (cheapest first):**")
        for _, row in other_hospitals.head(5).iterrows():
            hosp = row.get("hospital_name", "?")
            med  = row.get("median_rate")
            parts.append(f"- {hosp}: {money(med)} (median negotiated rate)")

    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# FALLBACK ANSWER
# ─────────────────────────────────────────────────────────────────────────────
def _fallback_answer(price_rows: pd.DataFrame, canonical_name: str, code: str) -> str:
    if price_rows.empty:
        return (
            f"No pricing data found for {canonical_name} (CPT {code}) "
            f"matching your search. Try a different payer or hospital."
        )
    money = lambda v: f"${v:,.2f}" if pd.notna(v) else "not published"
    lines = [f"Prices for {canonical_name} (CPT {code}):\n"]
    for _, row in price_rows.iterrows():
        plan    = f" {row.get('plan_name','')}"  if row.get("plan_name")  else ""
        setting = f" [{row.get('setting','')}]"  if row.get("setting")    else ""
        lines.append(
            f"  {row.get('payer_name','?')}{plan}{setting}: "
            f"negotiated {money(row.get('negotiated_dollar'))}, "
            f"gross {money(row.get('gross_charge'))}, "
            f"cash {money(row.get('cash_price'))}"
        )
    if "source_file" in price_rows.columns:
        lines.append(f"\nSource: {', '.join(price_rows['source_file'].unique())}")
    lines.append("\n(Model unavailable — showing raw data)")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLASS
# ─────────────────────────────────────────────────────────────────────────────
class AnswerGenerator:
    """
    Full pipeline: validate → DuckDB (Ananya's SQL) → system prompt → TableGPT2.

    Instantiated ONCE via init_app(). Retrieved via get_generator().
    Do NOT instantiate directly in request handlers.
    """

    def __init__(
        self,
        prices_path:    str = "",
        metadata_path:  str = "",
        payer_dir_path: str = "",
        cpt_map_path:   str = "",
        model_path:     str = DEFAULT_MODEL_PATH,
    ):
        data_dir = Path(os.environ.get("MRF_DATA_DIR", "."))
        prices_path    = prices_path    or str(data_dir / "canonical_prices.parquet")
        metadata_path  = metadata_path  or str(data_dir / "hospital_metadata.parquet")
        payer_dir_path = payer_dir_path or str(data_dir / "payer_directory.parquet")
        cpt_map_path   = cpt_map_path   or str(data_dir / "cpt_description_map_v2.json")

        log.info("Setting up DuckDB views...")
        self.con = duckdb.connect()
        self.con.execute(f"CREATE VIEW canonical_prices AS SELECT * FROM read_parquet('{prices_path}')")
        self.con.execute(f"CREATE VIEW hospital_metadata AS SELECT * FROM read_parquet('{metadata_path}')")
        self.con.execute(f"CREATE VIEW payer_directory AS SELECT * FROM read_parquet('{payer_dir_path}')")
        log.info("DuckDB ready.")

        # 6.3: cache the full set of hospital names for O(1) membership testing.
        # Used by _hospital_in_dataset() to distinguish "typo/unknown hospital"
        # (Mayo) from "known hospital that lacks this specific code" (Flagstaff).
        # Stored lowercased for case-insensitive comparison.
        self._known_hospitals_lower: set[str] = set(
            self.con.execute("SELECT LOWER(hospital_name) FROM hospital_metadata")
                    .fetchdf().iloc[:, 0].tolist()
        )
        log.info(f"Cached {len(self._known_hospitals_lower)} hospital names for dataset-membership lookup.")

        log.info(f"Loading CPT map from {cpt_map_path}...")
        with open(cpt_map_path) as f:
            self.cpt_map: dict = json.load(f)
        log.info(f"CPT map: {len(self.cpt_map):,} entries.")

        log.info(f"Loading TableGPT2 from {model_path} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        device = next(self.model.parameters()).device
        log.info(f"  Model on: {device}")
        log.info("TableGPT2 ready.")

    def get_canonical_name(self, code: str) -> str:
        entry = self.cpt_map.get(str(code)) if code else None
        if not entry:
            return f"Procedure {code}" if code else "Unknown procedure"
        return (
            entry.get("canonical_description")
            or entry.get("cms_shoppable_label")
            or f"Procedure {code}"
        )

    # ─────────────────────────────────────────────────────────────────────
    # 6.3 — CROSS-HOSPITAL FALLBACK HELPERS
    # ─────────────────────────────────────────────────────────────────────

    def _hospital_in_dataset(self, hospital: Optional[str]) -> bool:
        """
        Does this hospital name correspond to one of our 72 hospitals?

        Case-insensitive substring match: a user-supplied "Banner Desert"
        matches the canonical "BANNER DESERT MEDICAL CENTER". Used to
        distinguish "Mayo" (not in dataset — no alternatives to suggest)
        from "Flagstaff" (in dataset — worth suggesting alternatives).

        Returns True only if the supplied string matches >=1 known hospital.
        """
        if not hospital:
            return False
        needle = hospital.strip().lower()
        if not needle:
            return False
        return any(needle in name for name in self._known_hospitals_lower)

    def _find_same_hospital_other_payers(
        self, code: str, hospital: str, excluded_payer: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Tier 1 fallback: the hospital has this code for OTHER payers.

        Used when (hospital, code, payer) returns empty but (hospital, code)
        does not. Returns up to 10 rows showing which payers/plans DO have
        the code at this hospital.

        Fires ONLY when `excluded_payer` is supplied (i.e., single_lookup
        pattern). For cross_payer / cash_price zero-results, there's no
        "other payer" tier — query was already across payers.
        """
        if not excluded_payer:
            return pd.DataFrame()

        sql = """
            SELECT hospital_name, payer_name, plan_name, setting, billing_class,
                   negotiated_dollar, gross_charge, cash_price, methodology
            FROM   canonical_prices
            WHERE  code = $1
              AND  hospital_name ILIKE $2
              AND  payer_name   NOT ILIKE $3
              AND  negotiated_dollar IS NOT NULL
            ORDER BY negotiated_dollar ASC
            LIMIT 10
        """
        return self.con.execute(sql, [code, f"%{hospital}%", f"%{excluded_payer}%"]).fetchdf()

    def _find_other_hospitals(
        self,
        code:             str,
        excluded_hospital: Optional[str] = None,
        column:            str           = "negotiated_dollar",
    ) -> pd.DataFrame:
        """
        Tier 2 fallback: top 5 OTHER hospitals by median rate for this code.

        For single_lookup / cross_payer → column='negotiated_dollar'
        For cash_price                  → column='cash_price'

        Ranked ascending (cheapest first) by median of non-null rates.
        """
        if column not in ("negotiated_dollar", "cash_price"):
            column = "negotiated_dollar"

        if excluded_hospital:
            sql = f"""
                SELECT hospital_name,
                       MEDIAN({column}) AS median_rate,
                       COUNT(*)         AS n_rows
                FROM   canonical_prices
                WHERE  code = $1
                  AND  {column} IS NOT NULL
                  AND  hospital_name NOT ILIKE $2
                GROUP BY hospital_name
                HAVING MEDIAN({column}) IS NOT NULL
                ORDER BY median_rate ASC
                LIMIT 5
            """
            return self.con.execute(sql, [code, f"%{excluded_hospital}%"]).fetchdf()

        sql = f"""
            SELECT hospital_name,
                   MEDIAN({column}) AS median_rate,
                   COUNT(*)         AS n_rows
            FROM   canonical_prices
            WHERE  code = $1
              AND  {column} IS NOT NULL
            GROUP BY hospital_name
            HAVING MEDIAN({column}) IS NOT NULL
            ORDER BY median_rate ASC
            LIMIT 5
        """
        return self.con.execute(sql, [code]).fetchdf()

    def _should_fire_fallback(
        self,
        price_rows: pd.DataFrame,
        pattern:    str,
    ) -> bool:
        """
        Decide whether to run the 6.3 fallback queries.

        True when either:
          - price_rows is empty, OR
          - for single_lookup/cross_payer: all negotiated_dollar values are null
          - for cash_price:                all cash_price values are null

        This catches the HAVASU-type case (27 rows but every negotiated rate
        is null — Rule 10 territory) in addition to pure zero-row cases.
        """
        if price_rows.empty:
            return True
        if pattern in ("single_lookup", "cross_payer"):
            if "negotiated_dollar" in price_rows.columns:
                return price_rows["negotiated_dollar"].dropna().empty
        if pattern == "cash_price":
            if "cash_price" in price_rows.columns:
                return price_rows["cash_price"].dropna().empty
        return False

    # ─────────────────────────────────────────────────────────────────────
    # End of 6.3 helpers
    # ─────────────────────────────────────────────────────────────────────

    # ── Steps 2 + 3 ──────────────────────────────────────────────────────────
    def _execute_and_gather(
        self,
        canonical_pattern: str,
        code:     Optional[str],
        hospital: Optional[str],
        payer:    Optional[str],
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:

        PRICE_COLS = """
            hospital_name, code, code_type, description, setting,
            payer_name, plan_name, gross_charge, cash_price,
            negotiated_dollar, methodology, billing_class,
            estimated_amount, neg_exceeds_gross, source_file, source_row_id
        """

        if canonical_pattern == "single_lookup":
            sql    = f"SELECT {PRICE_COLS} FROM canonical_prices WHERE code=$1 AND hospital_name ILIKE $2 AND payer_name ILIKE $3 LIMIT 50"
            params = [code, f"%{hospital}%", f"%{payer}%"]
        elif canonical_pattern == "cross_payer":
            sql    = f"SELECT {PRICE_COLS} FROM canonical_prices WHERE code=$1 AND hospital_name ILIKE $2 ORDER BY negotiated_dollar ASC NULLS LAST LIMIT 50"
            params = [code, f"%{hospital}%"]
        elif canonical_pattern == "cross_hospital":
            sql    = f"SELECT {PRICE_COLS} FROM canonical_prices WHERE code=$1 AND payer_name ILIKE $2 ORDER BY negotiated_dollar ASC NULLS LAST LIMIT 50"
            params = [code, f"%{payer}%"]
        elif canonical_pattern == "cash_price":
            sql    = f"SELECT {PRICE_COLS} FROM canonical_prices WHERE code=$1 AND hospital_name ILIKE $2 AND cash_price IS NOT NULL ORDER BY cash_price ASC LIMIT 50"
            params = [code, f"%{hospital}%"]
        elif canonical_pattern == "payer_overview":
            sql    = "SELECT hospital_name, payer_name, row_count, has_negotiated FROM payer_directory WHERE hospital_name ILIKE $1 ORDER BY row_count DESC"
            params = [f"%{hospital}%"]
        else:
            raise ValueError(f"Unrecognised pattern: '{canonical_pattern}'")

        price_rows = self.con.execute(sql, params).fetchdf()

        if "hospital_name" in price_rows.columns and canonical_pattern != "cross_hospital":
            n = price_rows["hospital_name"].nunique()
            if n > 1:
                log.warning(
                    f"  ILIKE '%{hospital}%' matched {n} hospitals — "
                    f"consider a more specific name: "
                    f"{price_rows['hospital_name'].unique().tolist()}"
                )
        elif canonical_pattern == "cross_hospital":
            n = price_rows["hospital_name"].nunique()
            log.info(f"  cross_hospital: returned rows from {n} hospitals")

        if hospital:
            meta_rows = self.con.execute(
                "SELECT * FROM hospital_metadata WHERE hospital_name ILIKE $1 LIMIT 2",
                [f"%{hospital}%"]
            ).fetchdf()
            if len(meta_rows) > 1:
                log.warning(f"  Metadata matched {len(meta_rows)} hospitals — using first.")
            metadata = meta_rows.head(1)
        else:
            metadata = pd.DataFrame()

        if hospital:
            payer_dir = self.con.execute(
                "SELECT * FROM payer_directory WHERE hospital_name ILIKE $1 ORDER BY row_count DESC",
                [f"%{hospital}%"]
            ).fetchdf()
        elif canonical_pattern == "cross_hospital" and payer:
            payer_dir = self.con.execute(
                "SELECT hospital_name, payer_name, row_count, has_negotiated FROM payer_directory WHERE payer_name ILIKE $1 ORDER BY row_count DESC LIMIT 30",
                [f"%{payer}%"]
            ).fetchdf()
        else:
            payer_dir = pd.DataFrame()

        return price_rows, metadata, payer_dir, sql

    # ── Step 4: model inference ───────────────────────────────────────────────
    def _call_model(self, system_prompt: str, user_question: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": (
                f"Answer this question based on the data and rules above:\n\n"
                f"{user_question}"
            )},
        ]
        text   = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        input_len = inputs.input_ids.shape[1]
        log.info(f"  Prompt tokens: {input_len:,}  (128K context — {128000-input_len:,} remaining)")

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                do_sample=DO_SAMPLE,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        response_ids = output_ids[0][input_len:]
        return self.tokenizer.decode(response_ids, skip_special_tokens=True).strip()

    # ── Payer overview ────────────────────────────────────────────────────────
    def payer_overview(self, hospital: str, user_question: str) -> AnswerResult:
        t0 = time.time()
        payer_dir = self.con.execute(
            "SELECT * FROM payer_directory WHERE hospital_name ILIKE $1 ORDER BY row_count DESC",
            [f"%{hospital}%"]
        ).fetchdf()
        metadata = self.con.execute(
            "SELECT * FROM hospital_metadata WHERE hospital_name ILIKE $1 LIMIT 1",
            [f"%{hospital}%"]
        ).fetchdf()
        latency_sql = (time.time() - t0) * 1000

        # Bug 2 fix: payer_overview previously bypassed detect_rules entirely.
        # Now we run rule detection on the metadata + payer_dir so RULE_7
        # (no negotiated rates) and RULE_6 (sparse payer) can fire for this
        # pattern. price_rows is empty by design — payer_overview doesn't
        # query canonical_prices.
        rules_fired = detect_rules(pd.DataFrame(), metadata, payer_dir)
        if rules_fired:
            log.info(f"  payer_overview rules: {rules_fired}")

        # Inject NULL-recommendation rules if RULE_9/10 fired (rare for
        # payer_overview but cheap to handle uniformly with other patterns).
        null_rules_text = _build_null_recommendation_rules(rules_fired)

        system_prompt = build_system_prompt(
            price_rows=pd.DataFrame(), meta_row=metadata, payer_dir=payer_dir,
            canonical_name="(all procedures — payer overview)", cpt_code="N/A",
            extra_rules=null_rules_text,
        )
        t1 = time.time()
        try:
            ans = self._call_model(system_prompt, user_question)
        except Exception as e:
            payers = payer_dir["payer_name"].tolist() if not payer_dir.empty else []
            ans    = (
                f"{hospital} has {len(payers)} payers:\n"
                + "\n".join(f"  - {p}" for p in payers)
                + f"\n\n(Model error: {e})"
            )
        latency_llm = (time.time() - t1) * 1000

        return AnswerResult(
            answer=ans, cpt_code="N/A", canonical_name="payer overview",
            query_pattern="payer_overview", price_row_count=0,
            price_table=_format_display_table(payer_dir),
            rules_fired=rules_fired,
            latency_sql_ms=round(latency_sql, 1),
            latency_llm_ms=round(latency_llm, 1),
            full_question=user_question,
            hospital_in_dataset=self._hospital_in_dataset(hospital),
        )

    # ── Main entry point ──────────────────────────────────────────────────────
    def answer(
        self,
        code:          Optional[str],
        user_question: str,
        query_pattern: str           = "single_lookup",
        hospital:      Optional[str] = None,
        payer:         Optional[str] = None,
    ) -> AnswerResult:
        """
        Full pipeline for one user question.
        Accepts both Ananya's pattern names and our canonical names.
        Returns AnswerResult with .answer (text) and .price_table (DataFrame).
        """

        # Issue 2: log the exact question being sent
        log.info(f"User question: {user_question!r}")

        try:
            canonical_pattern, code, hospital, payer = _validate_intent(
                query_pattern, code, hospital, payer
            )
        except ValueError as e:
            log.error(f"Intent validation failed: {e}")
            return AnswerResult(
                answer=f"Could not process this query: {e}",
                cpt_code=str(code), canonical_name="", query_pattern=query_pattern,
                price_row_count=0, error=str(e), full_question=user_question,
            )

        if canonical_pattern == "payer_overview":
            return self.payer_overview(hospital or "", user_question)

        canonical_name = self.get_canonical_name(code)
        log.info(
            f"Query: pattern={canonical_pattern}  code={code}  "
            f"hospital={hospital!r}  payer={payer!r}"
        )

        # Steps 2 + 3
        t0 = time.time()
        try:
            price_rows, meta_row, payer_dir, sql_used = self._execute_and_gather(
                canonical_pattern, code, hospital, payer
            )
        except Exception as e:
            log.error(f"DuckDB error: {e}")
            return AnswerResult(
                answer=_fallback_answer(pd.DataFrame(), canonical_name, code or ""),
                cpt_code=str(code), canonical_name=canonical_name,
                query_pattern=canonical_pattern, price_row_count=0,
                error=str(e), full_question=user_question,
            )
        latency_sql = (time.time() - t0) * 1000
        log.info(
            f"DuckDB: {len(price_rows)} price rows, "
            f"{len(meta_row)} metadata rows, "
            f"{len(payer_dir)} payer dir rows  ({latency_sql:.0f}ms)"
        )

        rules_fired = detect_rules(price_rows, meta_row, payer_dir)
        if rules_fired:
            log.info(f"Rules triggered: {rules_fired}")

        # ─────────────────────────────────────────────────────────────────────
        # 6.3 — CROSS-HOSPITAL FALLBACK
        # Trigger when primary query returned empty OR all-null rates AND the
        # queried hospital is in our dataset. Otherwise (e.g., "Mayo") we
        # surface a clean "not in dataset" message instead.
        # ─────────────────────────────────────────────────────────────────────
        same_hospital_other_payers: Optional[pd.DataFrame] = None
        other_hospitals:            Optional[pd.DataFrame] = None
        hospital_in_dataset = self._hospital_in_dataset(hospital) if hospital else True

        should_fallback = self._should_fire_fallback(price_rows, canonical_pattern)
        if should_fallback and code:
            if hospital and not hospital_in_dataset:
                log.info(f"  6.3 fallback: hospital '{hospital}' not in dataset — skipping alternatives.")
            else:
                log.info(f"  6.3 fallback: empty/all-null result, gathering alternatives for code={code}")

                # Tier 1: same hospital, other payers (single_lookup only)
                if canonical_pattern == "single_lookup" and hospital and payer:
                    same_hospital_other_payers = self._find_same_hospital_other_payers(
                        code=code, hospital=hospital, excluded_payer=payer
                    )
                    if not same_hospital_other_payers.empty:
                        log.info(f"  Tier 1: {len(same_hospital_other_payers)} other payers at same hospital")
                    else:
                        same_hospital_other_payers = None  # normalize to None

                # Tier 2: other hospitals with same code
                fallback_column = "cash_price" if canonical_pattern == "cash_price" else "negotiated_dollar"
                other_hospitals = self._find_other_hospitals(
                    code=code, excluded_hospital=hospital, column=fallback_column,
                )
                if not other_hospitals.empty:
                    log.info(f"  Tier 2: {len(other_hospitals)} other hospitals with this code")
                else:
                    other_hospitals = None

        # Build system prompt — inject NULL-specific rules if triggered (Issue 5)
        # Plus 6.3 fallback blocks if alternatives were found.
        null_rules_text = _build_null_recommendation_rules(rules_fired)
        system_prompt = build_system_prompt(
            price_rows=price_rows,
            meta_row=meta_row,
            payer_dir=payer_dir,
            canonical_name=canonical_name,
            cpt_code=code or "N/A",
            extra_rules=null_rules_text,
            same_hospital_other_payers=same_hospital_other_payers,
            other_hospitals=other_hospitals,
        )

        t1 = time.time()
        try:
            ans   = self._call_model(system_prompt, user_question)
            error = None
        except torch.cuda.OutOfMemoryError:
            ans   = _fallback_answer(price_rows, canonical_name, code or "")
            error = "CUDA OOM"
            log.error(error)
        except Exception as e:
            ans   = _fallback_answer(price_rows, canonical_name, code or "")
            error = str(e)
            log.error(f"Model error: {e}")
        latency_llm = (time.time() - t1) * 1000
        log.info(f"TableGPT2 responded in {latency_llm:.0f}ms")

        # ─────────────────────────────────────────────────────────────────────
        # 6.3 POST-PROCESSING CHECK
        # If we gave the model fallback alternatives but it didn't mention any,
        # append a deterministic block. Trust TableGPT first; backstop second.
        # ─────────────────────────────────────────────────────────────────────
        fallback_appended = False
        has_alternatives = (same_hospital_other_payers is not None) or (other_hospitals is not None)
        if has_alternatives and not error:
            if not _answer_mentions_alternatives(ans, same_hospital_other_payers, other_hospitals):
                log.warning(
                    "  Model did not mention any of the fallback alternatives — "
                    "appending structured fallback block."
                )
                ans = _append_structured_fallback(ans, same_hospital_other_payers, other_hospitals)
                fallback_appended = True

        return AnswerResult(
            answer=ans,
            cpt_code=code or "N/A",
            canonical_name=canonical_name,
            query_pattern=canonical_pattern,
            price_row_count=len(price_rows),
            price_table=_format_display_table(price_rows),   # Issue 4
            rules_fired=rules_fired,
            latency_sql_ms=round(latency_sql, 1),
            latency_llm_ms=round(latency_llm, 1),
            sql_used=sql_used,
            full_question=user_question,   # Issue 2
            error=error,
            # 6.3 fields
            hospital_in_dataset=hospital_in_dataset,
            same_hospital_other_payers=same_hospital_other_payers,
            other_hospitals=other_hospitals,
            fallback_appended=fallback_appended,
        )