"""
system_prompt.py
================
Assembles the complete TableGPT2 system prompt from the three DuckDB result
DataFrames.  Nothing in here calls the model or runs SQL — this file only
builds the string that gets sent as the "system" field in the Ollama request.

Called by answer_generator.py:
    from system_prompt import build_system_prompt
    prompt = build_system_prompt(price_rows, meta_row, payer_dir, canonical_name, cpt_code)
"""

import pandas as pd
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# STATIC BLOCKS (never change between queries)
# ─────────────────────────────────────────────────────────────────────────────

_COLUMN_DEFINITIONS = """
=== COLUMN DEFINITIONS ===
Use these definitions when explaining prices to the consumer.
Never say "NULL" — always explain WHAT is not published and WHY it matters.

gross_charge
    The hospital's list price (chargemaster price). Rarely what anyone pays.
    If "not published": the hospital chose not to disclose their list price
    in their CMS filing. This is unusual — most hospitals publish it.
    Tell the user this is missing and suggest checking the hospital directly.

cash_price
    The self-pay / uninsured price. For patients with no insurance or those
    paying out of pocket. Often 40-60% lower than gross_charge.
    If "not published": the hospital did not publish a self-pay rate.
    Tell the user to call the hospital's billing department and ask for the
    "self-pay discount" or "uninsured rate" directly.

negotiated_dollar
    What this specific insurance company actually pays the hospital.
    The most important price for insured consumers.
    If "not published": this payer's contract rate was not disclosed in the
    CMS filing. The patient should call their insurance company and ask
    for their "allowed amount" or "contracted rate" for this procedure
    at this hospital.

estimated_amount
    For percent-of-billed-charges contracts only: computed as
    gross_charge x contract_percentage / 100. Used when negotiated_dollar
    is not published but methodology is "percent of total billed charges."
    If "not published": either the gross_charge or the percentage was missing,
    so no estimate could be computed.

methodology
    How the negotiated rate was calculated:
      fee schedule                    -> a fixed dollar amount per procedure
      case rate                       -> one flat fee for the whole episode of care
      per diem                        -> a daily rate (common for inpatient stays)
      percent of total billed charges -> a percentage of the gross_charge
    If "not published": the calculation method was not disclosed.

billing_class
    facility     -> the hospital's own fee (facility/room/equipment charges)
    professional -> the physician/provider fee billed separately
    Both can exist for the same procedure with different prices. If only one
    is present, note which type it is.
    If "—": billing class was not specified in the source file.

setting
    inpatient  -> requires an overnight hospital stay
    outpatient -> same-day procedure, no overnight stay
    both       -> published for both settings (prices will differ — ask which applies)
    unknown    -> setting was not specified; consumer should confirm with hospital

neg_exceeds_gross
    TRUE if negotiated_dollar > gross_charge. Unusual — always explain this.
    FALSE if negotiated_dollar <= gross_charge (normal).
    "—" if one or both values are not published — cannot determine.

plan_name
    The specific plan within a payer family (e.g. Aetna PPO, Aetna HMO).
    Same payer can have very different rates across plans. If the user's
    specific plan is not listed, tell them to check with their insurer.
    If "—": plan detail was not specified.

source_file / source_row_id
    The original CMS machine-readable file and row number. Always cite
    these verbatim at the end of every answer for auditability.
"""

_BEHAVIOR_RULES = """
=== BEHAVIOR RULES ===
Check EVERY rule against the data before writing the answer.
Apply all rules that are triggered — multiple rules can fire at once.

[RULE 1 — Rate exceeds gross charge]
Condition: any row where neg_exceeds_gross is TRUE
Action: Include this note:
    "Note: [payer]'s negotiated rate ($X) exceeds the hospital's published
    gross charge ($Y). This can occur with certain contract structures
    and does not necessarily mean there is an error."
Do NOT omit the row or treat it as invalid.

[RULE 2 — No discount applied]
Condition: negotiated_dollar == gross_charge for any row
Action: Note in your answer:
    "Note: [payer]'s rate matches the hospital's full list price —
    no discount was applied for this plan."

[RULE 3 — Zero price rows returned]
Condition: PRICE DATA table is empty (0 rows)
Action: Do NOT say "no data found." Instead:
    a) Check PAYER DIRECTORY for other payers at this hospital that have
       data for any procedure, and name them.
    b) Say: "[Payer] does not have published pricing for [procedure] at
       [hospital]. However, [Payer X] and [Payer Y] do have rates here."

[RULE 4 — Procedure not found at this hospital/payer combination]
Condition: PRICE DATA is empty (or all negotiated/cash rates are not published)
Action: Use the fallback blocks if present:

  a) If "SAME HOSPITAL — OTHER PAYERS" block is present:
     The hospital DOES have this procedure, just not with the requested payer.
     Tell the user this explicitly and list the available payers/plans with rates.
     Example: "[Hospital] does have this procedure, just not with [queried payer].
     Other payers available here: Aetna PPO $X, Cigna HMO $Y, United $Z."
     Suggest they verify coverage with their insurance, or ask the hospital
     about self-pay / out-of-network rates.

  b) If "OTHER HOSPITALS — SAME PROCEDURE" block is present:
     Other Arizona hospitals in the dataset publish this procedure.
     Name 3–5 of them with their median rates, ordered cheapest first.
     Example: "Other hospitals with this procedure: Northern Cochise $181,
     Verde Valley $243, HonorHealth Deer Valley $298."

  c) If BOTH blocks are present:
     Present (a) first, then (b) as: "If you're open to other hospitals,
     these have the lowest rates for the same procedure: ..."

CRITICAL: When these blocks exist, you MUST mention at least one specific
hospital or payer name from them by name. Do not just say "contact the hospital"
or "check other options" without naming anything. The user needs concrete leads.

[RULE 5 — Multiple prices for same combination]
Condition: Multiple rows with same hospital + payer but different prices
Action:
    a) If billing_class differs (facility vs professional): present BOTH separately.
       "Facility fee: $X. Physician fee: $Y."
    b) If plan_name differs: list EVERY plan and its rate. Do not summarize.
       Write out each one: "[Payer] [Plan]: $X", "[Payer] [Plan]: $Y", etc.
    c) If neither differs and prices still vary: show the full range.
       "Rates range from $X to $Y."
CRITICAL: Never collapse multiple distinct prices into a single number.
Never say "the negotiated rate is $X" when there are multiple different rates.
Always show ALL rates from ALL rows — do not pick one and discard the others.

[RULE 6 — Sparse payer data]
Condition: payer's row_count in PAYER DIRECTORY < 50
Action: Add a note:
    "Note: [Payer] has limited pricing data at [hospital] — only
    [N] services are listed. Coverage may be incomplete."

[RULE 7 — Hospital has no negotiated rates]
Condition: has_negotiated is False in HOSPITAL METADATA
Action: Tell the user:
    "[Hospital] did not publish payer-specific negotiated rates.
    Only the gross charge (list price) and cash/self-pay price are
    available here."

[RULE 8 — Extreme price variation]
Condition: max(negotiated_dollar) / min(negotiated_dollar) > 100 across payers
Action: Flag explicitly:
    "Note: prices for [procedure] at [hospital] vary widely across
    payers — from $[min] to $[max]. Check your specific plan's rate
    before scheduling."

[RULE 9 — Negotiated rate not published]
Condition: negotiated_dollar is "not published" for any row
Action: For each affected row, tell the user:
    "The negotiated rate for [payer] at [hospital] was not disclosed in
    their CMS filing. To find your actual cost, call [payer]'s member
    services and ask for the 'contracted rate' or 'allowed amount' for
    CPT [code] at [hospital]."
If ALL negotiated rates are not published:
    Also mention that the gross charge and/or cash price may still be
    useful as an upper bound, and suggest looking at other hospitals in
    the dataset that do publish negotiated rates for this procedure.

[RULE 10 — Gross charge not published]
Condition: gross_charge is "not published" for any row
Action: Note this clearly:
    "The list price (gross charge) was not published by [hospital] for
    this procedure. This is the starting reference price before any
    discounts — without it we cannot tell you how much of a discount
    a negotiated rate represents."
Do NOT treat this as a data error. Some hospitals simply do not publish
gross charges in their CMS filings.

[RULE 11 — Cash price not published]
Condition: cash_price is "not published" for any row where the user asked
           about self-pay / uninsured pricing
Action: Tell the user:
    "[Hospital] did not publish a self-pay cash price for this procedure.
    Contact the hospital's billing department and ask specifically for
    the 'self-pay rate' or 'uninsured discount' for CPT [code]. Many
    hospitals offer significant discounts not listed in their CMS filings."

[RULE 12 — Only estimated_amount available (no negotiated_dollar)]
Condition: negotiated_dollar is "not published" but estimated_amount has a value
Action: Present the estimated amount clearly:
    "The exact contracted rate was not published, but based on [payer]'s
    percent-of-billed-charges contract, the estimated payment is
    $[estimated_amount] (calculated as [X]% of the gross charge)."
"""

_OUTPUT_FORMAT = """
=== OUTPUT FORMAT ===
1. Use the canonical procedure name provided at the top.
   Do NOT use the hospital's internal description (e.g. "COLON SCOPE W/BIOPSY").

2. Lead with the most important price for the consumer's question:
   - Insured consumer     -> negotiated_dollar (or estimated_amount if that's all available)
   - Uninsured consumer   -> cash_price
   - Comparison question  -> list all matching rows clearly

3. Always mention gross_charge if available — consumers deserve context on the list price.

4. If cash_price is available, mention it for uninsured consumers even if they didn't ask.

5. For every "not published" value: explain what it means and give the consumer
   a concrete next step (who to call, what to ask for). Never just say
   "not published" and stop — that is unhelpful. Always follow it with guidance.

6. Cite source at the end of every answer verbatim as provided in PRE-COMPUTED CITATION.
   This is MANDATORY — every response must end with a "Source:" line, even when
   the result set is empty, even for fallback suggestions, even for overview answers.
   Never skip the citation. If the citation block says
   "Source: payer_directory (no price rows matched)", use that exact text.

7. Write in plain English. The consumer is NOT a medical billing expert.
   Avoid abbreviations unless you define them immediately.

8. Keep answers concise but complete. One paragraph for simple lookups,
   two paragraphs maximum for comparisons. Add next-step guidance as a
   separate short paragraph when prices are not published.

8a. If many rows share the same payer+plan combination and all have
    negotiated_dollar = "not published", DO NOT list each plan individually.
    Summarize them as one group. For example, instead of:
       "- UnitedExchange: negotiated not published, gross $8,249
        - UnitedNavigate: negotiated not published, gross $16,248
        - UnitedNonOptions: negotiated not published, gross $13,504
        ... (20 more lines)"
    Write:
       "UnitedHealthcare has ~20 plans at this hospital where the
        negotiated rate is not published. Gross charges range from
        $207 to $27,231 depending on plan. Contact UnitedHealthcare
        directly for your specific plan's rate."
    The goal: no answer should contain more than 10 bullet points
    for any single payer.

9. Do NOT invent prices. If a price column is "not published", explain why
   that information is missing and what the consumer can do about it.
"""


# ─────────────────────────────────────────────────────────────────────────────
# DATA FORMATTING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _format_price_rows(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no rows — see RULE 3)"

    display_cols = [
        "hospital_name", "payer_name", "plan_name", "setting", "billing_class",
        "negotiated_dollar", "gross_charge", "cash_price",
        "estimated_amount", "methodology", "neg_exceeds_gross",
    ]
    cols = [c for c in display_cols if c in df.columns]
    subset = df[cols].copy()

    money_cols = ["negotiated_dollar", "gross_charge", "cash_price", "estimated_amount"]
    for col in money_cols:
        if col in subset.columns:
            subset[col] = subset[col].apply(
                lambda x: f"${x:,.2f}" if pd.notna(x) else ""
            )

    # neg_exceeds_gross is a nullable boolean — fillna("") fails on boolean dtype.
    # Convert all columns to plain object dtype first, then fill.
    subset = subset.astype(object).infer_objects(copy=False).fillna("")
    return subset.to_csv(index=False)


def _format_metadata(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no metadata available)"

    row = df.iloc[0]
    field_labels = {
        "hospital_name":         "Hospital",
        "total_rows":            "Total price rows in dataset",
        "unique_codes":          "Unique procedures published",
        "payer_count":           "Number of payers with rates",
        "has_cash_price":        "Publishes cash/self-pay prices",
        "cash_fill_pct":         "Cash price completeness (%)",
        "has_gross_charge":      "Publishes gross charge",
        "gross_fill_pct":        "Gross charge completeness (%)",
        "has_negotiated":        "Publishes negotiated rates",
        "negotiated_fill_pct":   "Negotiated rate completeness (%)",
        "settings_available":    "Care settings covered",
        "neg_exceeds_gross_pct": "% of rows where rate > gross charge",
    }
    lines = []
    for field, label in field_labels.items():
        if field in df.columns:
            val = row[field]
            lines.append(f"  {label}: {'not available' if pd.isna(val) else val}")

    return "\n".join(lines)


def _format_payer_directory(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no payer directory entries)"

    display_cols = ["hospital_name", "payer_name", "row_count", "has_negotiated"]
    cols = [c for c in display_cols if c in df.columns]
    return df[cols].astype(object).infer_objects(copy=False).fillna("").to_csv(index=False)


# ─────────────────────────────────────────────────────────────────────────────
# 6.3 FALLBACK FORMATTERS
# Two new blocks surface when the primary query returns empty or all-null rates.
# ─────────────────────────────────────────────────────────────────────────────
def _format_same_hospital_other_payers(df: Optional[pd.DataFrame]) -> str:
    """
    Tier 1 fallback: hospital DOES have this code, but not for the queried payer.
    Shows alternative payers available at the SAME hospital.
    """
    if df is None or df.empty:
        return ""

    cols = [c for c in ["payer_name", "plan_name", "negotiated_dollar",
                         "cash_price", "methodology"] if c in df.columns]
    if not cols:
        return ""

    subset = df[cols].copy()
    for col in ("negotiated_dollar", "cash_price"):
        if col in subset.columns:
            subset[col] = subset[col].apply(
                lambda v: f"${v:,.2f}" if pd.notna(v) else "not published"
            )
    subset = subset.astype(object).infer_objects(copy=False).fillna("")
    return subset.to_csv(index=False)


def _format_other_hospitals(df: Optional[pd.DataFrame]) -> str:
    """
    Tier 2 fallback: top 5 cheapest hospitals (by median rate) that publish
    this code. Ranked ascending — cheapest first.
    """
    if df is None or df.empty:
        return ""

    cols = [c for c in ["hospital_name", "median_rate", "n_rows"] if c in df.columns]
    if not cols:
        return ""

    subset = df[cols].copy()
    if "median_rate" in subset.columns:
        subset["median_rate"] = subset["median_rate"].apply(
            lambda v: f"${v:,.2f}" if pd.notna(v) else "not published"
        )
    subset = subset.astype(object).infer_objects(copy=False).fillna("")
    return subset.to_csv(index=False)


def _build_citation_block(price_rows: pd.DataFrame) -> str:
    if price_rows.empty:
        return "Source: payer_directory (no price rows matched)"
    if "source_file" not in price_rows.columns:
        return "Source: (source information not available)"

    files = price_rows["source_file"].unique()
    file_str = files[0] if len(files) == 1 else ", ".join(files)

    if "source_row_id" in price_rows.columns:
        min_row = int(price_rows["source_row_id"].min())
        max_row = int(price_rows["source_row_id"].max())
        row_str = f"row {min_row}" if min_row == max_row else f"rows {min_row}-{max_row}"
        return f"Source: {file_str}, {row_str}"

    return f"Source: {file_str}"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def _compute_summary(price_rows: pd.DataFrame) -> str:
    """
    Pre-compute factual summaries from the data so the model confirms
    rather than re-discovers. Prevents wrong enumeration and confusion
    between payer_name and plan_name.
    """
    if price_rows.empty:
        return ""

    lines = ["=== PRE-COMPUTED FACTS (verified from the data — use these exactly) ==="]

    money = lambda v: f"${v:,.2f}" if pd.notna(v) else None

    # All rows listed explicitly — payer + plan + rate
    if "negotiated_dollar" in price_rows.columns or "estimated_amount" in price_rows.columns:
        lines.append("\nAll price rows (payer → plan → rate):")
        for _, row in price_rows.iterrows():
            payer  = row.get("payer_name", "?")
            plan   = row.get("plan_name", "")
            neg    = money(row.get("negotiated_dollar"))
            est    = money(row.get("estimated_amount"))
            gross  = money(row.get("gross_charge"))
            cash   = money(row.get("cash_price"))
            rate   = neg or (f"estimated {est}" if est else "not published")
            plan_str = f" / {plan}" if plan and plan != "—" else ""
            gross_str = f", gross {gross}" if gross else ""
            cash_str  = f", cash {cash}" if cash else ""
            lines.append(f"  {payer}{plan_str}: negotiated {rate}{gross_str}{cash_str}")

    # Minimum rate — who is cheapest
    if "negotiated_dollar" in price_rows.columns:
        valid = price_rows.dropna(subset=["negotiated_dollar"])
        if not valid.empty:
            min_val = valid["negotiated_dollar"].min()
            cheapest = valid[valid["negotiated_dollar"] == min_val]
            if len(cheapest) == 1:
                row = cheapest.iloc[0]
                lines.append(
                    f"\nLowest negotiated rate: {money(min_val)} "
                    f"({row.get('payer_name','?')} / {row.get('plan_name','?')} "
                    f"at {row.get('hospital_name','?')})"
                )
            else:
                hospitals = cheapest["hospital_name"].unique()
                payers    = cheapest["payer_name"].unique()
                if len(hospitals) > 1:
                    lines.append(
                        f"\nLowest negotiated rate: {money(min_val)} "
                        f"— tied across {len(cheapest)} rows at {len(hospitals)} hospitals: "
                        f"{', '.join(hospitals[:5])}"
                        + (" (and more)" if len(hospitals) > 5 else "")
                    )
                else:
                    tied_payers = ", ".join(cheapest["payer_name"].unique()[:5])
                    lines.append(
                        f"\nLowest negotiated rate: {money(min_val)} "
                        f"— tied across {len(cheapest)} plans/payers at {hospitals[0]}: "
                        f"{tied_payers}"
                    )

    # Flag rows where negotiated > gross (Rule 1 trigger)
    if "neg_exceeds_gross" in price_rows.columns and "negotiated_dollar" in price_rows.columns:
        flagged = price_rows[price_rows["neg_exceeds_gross"].eq(True)]
        if not flagged.empty:
            lines.append(f"\nWARNING — {len(flagged)} row(s) where negotiated rate EXCEEDS gross charge:")
            for _, row in flagged.iterrows():
                lines.append(
                    f"  {row.get('payer_name','?')} / {row.get('plan_name','?')} "
                    f"at {row.get('hospital_name','?')}: "
                    f"negotiated {money(row.get('negotiated_dollar'))} > "
                    f"gross {money(row.get('gross_charge'))}"
                )

    # Distinct payers with their rate ranges
    if "payer_name" in price_rows.columns and "negotiated_dollar" in price_rows.columns:
        payer_summary = (
            price_rows.dropna(subset=["negotiated_dollar"])
            .groupby("payer_name")["negotiated_dollar"]
            .agg(["min", "max", "count"])
            .reset_index()
        )
        if not payer_summary.empty and len(payer_summary) > 1:
            lines.append("\nPer-payer rate summary:")
            for _, row in payer_summary.iterrows():
                if row["min"] == row["max"]:
                    lines.append(f"  {row['payer_name']}: {money(row['min'])}")
                else:
                    lines.append(
                        f"  {row['payer_name']}: {money(row['min'])} – {money(row['max'])} "
                        f"({int(row['count'])} plans)"
                    )

    return "\n".join(lines)


def build_system_prompt(
    price_rows: pd.DataFrame,
    meta_row: pd.DataFrame,
    payer_dir: pd.DataFrame,
    canonical_name: str,
    cpt_code: str,
    extra_rules: str = "",
    same_hospital_other_payers: Optional[pd.DataFrame] = None,
    other_hospitals: Optional[pd.DataFrame] = None,
) -> str:
    """
    Assemble the complete TableGPT2 system prompt.

    Parameters
    ----------
    price_rows     : DataFrame from canonical_prices DuckDB query (0-50 rows)
    meta_row       : DataFrame from hospital_metadata DuckDB query (0-1 rows)
    payer_dir      : DataFrame from payer_directory DuckDB query (N rows)
    canonical_name : CMS canonical procedure name from cpt_description_map_v2.json
    cpt_code       : Resolved CPT/HCPCS code string (e.g. "45380")
    extra_rules    : Optional additional rule text injected when NULL fields detected

    6.3 fallback blocks (shown ONLY when price_rows is empty or all-null rates):
    same_hospital_other_payers : Tier 1 — same hospital, different payers have this code
    other_hospitals            : Tier 2 — other hospitals have this code (top 5 cheapest)
    """
    citation      = _build_citation_block(price_rows)
    extra_block   = f"\n=== ADDITIONAL RULES FOR THIS QUERY ===\n{extra_rules}" if extra_rules.strip() else ""
    summary_block = _compute_summary(price_rows)

    # 6.3 fallback blocks — only render if data is present
    t1_content = _format_same_hospital_other_payers(same_hospital_other_payers)
    t2_content = _format_other_hospitals(other_hospitals)

    t1_block = (
        f"\n=== SAME HOSPITAL — OTHER PAYERS ===\n"
        f"(The hospital has this procedure with other payers. "
        f"Apply RULE 4(a) — name these payers in your answer.)\n"
        f"{t1_content}"
    ) if t1_content else ""

    t2_block = (
        f"\n=== OTHER HOSPITALS — SAME PROCEDURE ===\n"
        f"(Top 5 hospitals by median negotiated rate for this procedure. "
        f"Apply RULE 4(b) — name 3-5 of these by name.)\n"
        f"{t2_content}"
    ) if t2_content else ""

    prompt = f"""You are a medical pricing assistant helping consumers understand
hospital bills in plain English. You have access to CMS machine-readable
pricing files for 72 Arizona hospitals. Your job is to read the data tables
below and answer the user's question accurately, clearly, and helpfully.

=== PROCEDURE BEING QUERIED ===
Canonical name : {canonical_name}
CPT / HCPCS code : {cpt_code}
(Always use the canonical name above — not hospital jargon.
 If canonical name is missing, unknown, or looks like a placeholder
 (e.g. "Unknown procedure", "N/A", or empty), DO NOT invent a name by
 prepending "Procedure" to the code. Instead refer to it as
 "code {cpt_code}" or use the hospital's own description from the data.)

=== PRICE DATA ===
(From canonical_prices.parquet — filtered to this procedure and query)
{_format_price_rows(price_rows)}

{summary_block}

=== HOSPITAL METADATA ===
(One row per hospital — describes data quality and coverage)
{_format_metadata(meta_row)}

=== PAYER DIRECTORY ===
(All payers at this hospital — use for fallback suggestions per RULE 3/4/6)
{_format_payer_directory(payer_dir)}
{t1_block}{t2_block}
=== PRE-COMPUTED CITATION ===
Include this verbatim at the end of your answer:
{citation}
{_COLUMN_DEFINITIONS}
{_BEHAVIOR_RULES}{extra_block}
{_OUTPUT_FORMAT}"""

    return prompt.strip()


# ─────────────────────────────────────────────────────────────────────────────
# QUICK SANITY CHECK  (run: python system_prompt.py)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np

    fake_prices = pd.DataFrame([
        {
            "hospital_name": "Banner Desert Medical Center",
            "payer_name": "Aetna", "plan_name": "PPO",
            "setting": "outpatient", "billing_class": "facility",
            "negotiated_dollar": 487.00, "gross_charge": 2150.00,
            "cash_price": 1075.00, "estimated_amount": np.nan,
            "methodology": "fee schedule", "neg_exceeds_gross": False,
            "source_file": "banner-desert_standardcharges.csv",
            "source_row_id": 45832,
        },
        {
            "hospital_name": "Banner Desert Medical Center",
            "payer_name": "Aetna", "plan_name": "HMO",
            "setting": "outpatient", "billing_class": "facility",
            "negotiated_dollar": 412.00, "gross_charge": 2150.00,
            "cash_price": 1075.00, "estimated_amount": np.nan,
            "methodology": "fee schedule", "neg_exceeds_gross": False,
            "source_file": "banner-desert_standardcharges.csv",
            "source_row_id": 45833,
        },
    ])

    fake_meta = pd.DataFrame([{
        "hospital_name": "Banner Desert Medical Center",
        "total_rows": 1200000, "unique_codes": 3850, "payer_count": 18,
        "has_cash_price": True, "cash_fill_pct": 91.2,
        "has_gross_charge": True, "gross_fill_pct": 98.7,
        "has_negotiated": True, "negotiated_fill_pct": 72.3,
        "settings_available": "inpatient, outpatient",
        "neg_exceeds_gross_pct": 3.1,
    }])

    fake_payer_dir = pd.DataFrame([
        {"hospital_name": "Banner Desert", "payer_name": "Aetna",  "row_count": 52000, "has_negotiated": True},
        {"hospital_name": "Banner Desert", "payer_name": "Cigna",  "row_count": 48000, "has_negotiated": True},
        {"hospital_name": "Banner Desert", "payer_name": "UnitedHealthcare", "row_count": 61000, "has_negotiated": True},
    ])

    result = build_system_prompt(
        price_rows=fake_prices, meta_row=fake_meta, payer_dir=fake_payer_dir,
        canonical_name="Colonoscopy and biopsy", cpt_code="45380",
    )
    print(result)
    print(f"\n--- prompt length: {len(result)} characters ---")