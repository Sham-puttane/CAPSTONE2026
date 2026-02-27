

import re
import json
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────

SENTINEL_VALUES = [999999999, 9999999, 99999999]

GROSS_COL_PATS   = ["standard_charge|gross",        "gross_charge",  "gross charge"]
CASH_COL_PATS    = ["standard_charge|discounted_cash","cash_price",   "cash price", "self_pay"]
MIN_COL_PATS     = ["standard_charge|min",           "min_charge"]
MAX_COL_PATS     = ["standard_charge|max",           "max_charge"]
DESC_COL_PATS    = ["description", "item_description", "service_description"]
CODE_TYPE_PATS   = ["code|1|type", "code|2|type", "code|3|type", "code_type"]
SETTING_PATS     = ["setting"]

VALID_CODE_TYPES = {"MS-DRG", "APR-DRG", "CPT", "HCPCS", "RC", "CDM", "ICD", "NDC", "APC", "HIPPS"}
CPT_HCPCS_TYPES  = {"CPT", "HCPCS"}
DRG_TYPES        = {"MS-DRG", "APR-DRG"}

CPT_RE    = re.compile(r'^\d{4}[A-Z0-9]?$')
HCPCS_RE  = re.compile(r'^[A-Z]\d{4}$')
MSDRG_RE  = re.compile(r'^\d{1,3}$')
APRDRG_RE = re.compile(r'^\d{3,4}$')

# CMS 70 Shoppable Services
CMS_SHOPPABLE = {
    "Psychotherapy 30 min":                  ["90832"],
    "Psychotherapy 45 min":                  ["90834"],
    "Psychotherapy 60 min":                  ["90837"],
    "Family psychotherapy (no patient)":     ["90846"],
    "Family psychotherapy (with patient)":   ["90847"],
    "Group psychotherapy":                   ["90853"],
    "Psychiatric diagnostic evaluation":     ["90791"],
    "Initial hospital care, low":            ["99221"],
    "Initial hospital care, mid":            ["99222"],
    "Initial hospital care, high":           ["99223"],
    "Subsequent hospital care, low":         ["99231"],
    "Subsequent hospital care, mid":         ["99232"],
    "Subsequent hospital care, high":        ["99233"],
    "Hospital discharge, 30 min":            ["99238"],
    "Hospital discharge, >30 min":           ["99239"],
    "New patient visit, low":                ["99201","99202"],
    "New patient visit, mid":                ["99203"],
    "New patient visit, mid-high":           ["99204"],
    "New patient visit, high":               ["99205"],
    "Established patient, minimal":          ["99211"],
    "Established patient, low":              ["99212"],
    "Established patient, mid":              ["99213"],
    "Established patient, mid-high":         ["99214"],
    "Established patient, high":             ["99215"],
    "ED visit, minor":                       ["99281"],
    "ED visit, low":                         ["99282"],
    "ED visit, mid":                         ["99283"],
    "ED visit, high":                        ["99284"],
    "ED visit, very high":                   ["99285"],
    "Preventive, new 18-39":                 ["99385"],
    "Preventive, new 40-64":                 ["99386"],
    "Preventive, established 18-39":         ["99395"],
    "Preventive, established 40-64":         ["99396"],
    "Online E/M, 5-10 min":                  ["99421"],
    "Online E/M, 11-20 min":                 ["99422"],
    "Online E/M, 21+ min":                   ["99423"],
    "Comprehensive metabolic panel":         ["80053"],
    "Lipid panel":                           ["80061"],
    "TSH":                                   ["84443"],
    "CBC":                                   ["85025","85027"],
    "HbA1c":                                 ["83036"],
    "Urinalysis":                            ["81003"],
    "Blood glucose":                         ["82947"],
    "Urine culture":                         ["87086"],
    "Strep test":                            ["87880"],
    "Influenza test":                        ["87804"],
    "ECG":                                   ["93000"],
    "Transthoracic echo":                    ["93306"],
    "Stress test":                           ["93015"],
    "Cardiac cath":                          ["93454","93455","93456"],
    "Chest X-ray, 2 views":                  ["71046"],
    "Abdominal ultrasound":                  ["76700"],
    "Pelvic ultrasound":                     ["76856"],
    "CT head w/o contrast":                  ["70450"],
    "CT chest w/o contrast":                 ["71250"],
    "CT abdomen & pelvis":                   ["74177"],
    "MRI brain w/o contrast":               ["70553"],
    "MRI knee":                              ["73721"],
    "Mammography screening":                 ["77067"],
    "Colonoscopy, diagnostic":               ["45378"],
    "Colonoscopy with biopsy":               ["45380"],
    "Upper GI endoscopy":                    ["43239"],
    "Cataract surgery":                      ["66984"],
    "Hip replacement":                       ["27130"],
    "Knee replacement":                      ["27447"],
    "Lumbar spinal fusion":                  ["22612"],
    "Appendectomy":                          ["44950","44960"],
    "Tonsillectomy <12yo":                   ["42820"],
    "Cesarean delivery":                     ["59510"],
    "Vaginal delivery":                      ["59400"],
}

PAYER_ALIASES = {
    "aetna":           "Aetna",
    "blue cross":      "BCBS",   "bcbs":        "BCBS",
    "bluecross":       "BCBS",   "blue shield": "BCBS",
    "cigna":           "Cigna",
    "humana":          "Humana",
    "united":          "UnitedHealth",
    "unitedhealthcare":"UnitedHealth", "uhc": "UnitedHealth",
    "optum":           "Optum",
    "medicare":        "Medicare",
    "medicaid":        "Medicaid",
    "tricare":         "TRICARE",
    "molina":          "Molina",
    "centene":         "Centene",
    "wellcare":        "WellCare",
    "oscar":           "Oscar",
    "multiplan":       "MultiPlan",
    "first health":    "First Health",
    "health net":      "Health Net",
}

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _find(df, patterns):
    """First column matching any pattern substring (case-insensitive)."""
    lower = {c.lower(): c for c in df.columns}
    for pat in patterns:
        for lc, orig in lower.items():
            if pat.lower() in lc:
                return orig
    return None

def _find_all(df, patterns):
    lower = {c.lower(): c for c in df.columns}
    out = []
    for pat in patterns:
        for lc, orig in lower.items():
            if pat.lower() in lc and orig not in out:
                out.append(orig)
    return out

def _code_value_cols(df):
    """code|1, code|2 ... but NOT code|1|type."""
    pat = re.compile(r'^code\|\d+$', re.IGNORECASE)
    cols = [c for c in df.columns if pat.match(c)]
    for alt in ["hcpcs_code", "cpt_code", "drg_code", "local_code"]:
        if alt in df.columns:
            cols.append(alt)
    return cols

def _pct(n, total):
    return round(100 * n / total, 2) if total else 0

def _flag(condition, level="WARN"):
    return level if condition else "OK"

def _payer_dollar_cols(df):
    """dict: payer_name -> [list of negotiated_dollar columns]."""
    out = defaultdict(list)
    for c in df.columns:
        if "negotiated_dollar" in c.lower():
            parts = re.split(r'[|‖]', c)
            if len(parts) >= 3:
                out[parts[1].strip()].append(c)
    return out

def _code_type_pairs(df):
    """Return list of (code_value, code_type) from all code columns."""
    code_cols = _code_value_cols(df)
    type_map = {
        re.sub(r'\|type$', '', c.lower()): c
        for c in df.columns if re.search(r'code\|\d+\|type', c.lower())
    }
    fallback_type_col = _find(df, CODE_TYPE_PATS)
    pairs = []
    for cc in code_cols:
        tcc = type_map.get(cc.lower()) or fallback_type_col
        if tcc and tcc in df.columns:
            sub = df[[cc, tcc]].copy()
            sub = sub[sub[cc].notna() & (sub[cc].astype(str).str.strip() != '')]
            for row in sub.itertuples(index=False):
                pairs.append((str(row[0]).strip(), str(row[1]).strip()))
        else:
            for v in df[cc].dropna():
                if str(v).strip():
                    pairs.append((str(v).strip(), ''))
    return pairs

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 1 — File metadata
# ──────────────────────────────────────────────────────────────────────────────

def check_metadata(df, filepath, report):
    code_type_col = _find(df, CODE_TYPE_PATS)
    code_types = set()
    if code_type_col:
        code_types = set(df[code_type_col].dropna().astype(str).str.upper().unique())

    setting_col = _find(df, SETTING_PATS)
    settings = set()
    if setting_col:
        settings = set(df[setting_col].dropna().astype(str).str.lower().unique())
    has_inp = any("inpatient"  in s for s in settings)
    has_out = any("outpatient" in s for s in settings)
    setting_type = ("Both" if has_inp and has_out
                    else "Inpatient only" if has_inp
                    else "Outpatient only" if has_out
                    else "Unknown")

    report["file_metadata"] = {
        "file":               str(filepath),
        "format":             "WIDE",
        "rows":               len(df),
        "columns":            len(df.columns),
        "code_types_present": sorted(code_types & VALID_CODE_TYPES),
        "setting_type":       setting_type,
        "analysis_timestamp": datetime.now().isoformat(),
    }

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 2 — Missing values
# ──────────────────────────────────────────────────────────────────────────────

def check_missing_values(df, report):
    total = len(df)
    key_cols = (
        _find_all(df, DESC_COL_PATS) +
        _code_value_cols(df) +
        _find_all(df, CODE_TYPE_PATS) +
        _find_all(df, GROSS_COL_PATS) +
        _find_all(df, CASH_COL_PATS) +
        _find_all(df, SETTING_PATS)
    )
    missing = {}
    for col in key_cols:
        if col in df.columns:
            n = int(df[col].isna().sum() + (df[col] == '').sum())
            missing[col] = {"missing_count": n, "missing_pct": _pct(n, total)}

    code_cols = _code_value_cols(df)
    if code_cols:
        no_code = df[code_cols].apply(lambda r: r.isna().all() or (r == '').all(), axis=1).sum()
        missing["_rows_with_no_codes"] = int(no_code)

    report["missing_values"] = missing
    report["flags"]["missing_values"] = _flag(
        any(v.get("missing_pct", 0) > 20 for v in missing.values() if isinstance(v, dict))
    )

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 3 — Gross charge
# ──────────────────────────────────────────────────────────────────────────────

def check_gross_charge(df, report):
    total  = len(df)
    gc_col = _find(df, GROSS_COL_PATS)
    result = {"column_found": gc_col}
    if gc_col:
        s = pd.to_numeric(df[gc_col], errors='coerce')
        filled = int(s.notna().sum())
        result.update({
            "fill_count":      filled,
            "fill_pct":        _pct(filled, total),
            "zero_count":      int((s == 0).sum()),
            "negative_count":  int((s < 0).sum()),
            "min":             float(s.min()) if filled else None,
            "max":             float(s.max()) if filled else None,
            "mean":            round(float(s.mean()), 2) if filled else None,
            "median":          round(float(s.median()), 2) if filled else None,
        })
    else:
        result["fill_pct"] = 0
    report["gross_charge"] = result
    report["flags"]["gross_charge_fill"] = _flag(result["fill_pct"] < 50)

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 4 — Cash / self-pay price
# ──────────────────────────────────────────────────────────────────────────────

def check_cash_price(df, report):
    total  = len(df)
    cp_col = _find(df, CASH_COL_PATS)
    result = {"column_found": cp_col}
    if cp_col:
        s = pd.to_numeric(df[cp_col], errors='coerce')
        filled = int(s.notna().sum())
        result.update({
            "fill_count": filled,
            "fill_pct":   _pct(filled, total),
            "zero_count": int((s == 0).sum()),
            "min":        float(s.min()) if filled else None,
            "max":        float(s.max()) if filled else None,
        })
    else:
        result["fill_pct"] = 0
    report["cash_price"] = result
    report["flags"]["cash_price_fill"] = _flag(result["fill_pct"] < 50)

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 5 — Sentinel / placeholder values
# ──────────────────────────────────────────────────────────────────────────────

def check_sentinel_values(df, report):
    charge_cols = (
        _find_all(df, GROSS_COL_PATS) +
        _find_all(df, CASH_COL_PATS) +
        _find_all(df, MIN_COL_PATS) +
        _find_all(df, MAX_COL_PATS) +
        [c for c in df.columns if "negotiated_dollar" in c.lower()]
    )
    results = {}
    for col in charge_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors='coerce').dropna()
        hits = {str(sv): int((s == sv).sum()) for sv in SENTINEL_VALUES if (s == sv).any()}
        if hits:
            results[col] = hits
    report["sentinel_values"] = results
    report["flags"]["has_999999999"] = _flag(
        any("999999999" in str(v) for v in results.values())
    )

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 6 — Price consistency
# ──────────────────────────────────────────────────────────────────────────────

def check_price_consistency(df, report):
    gc_col  = _find(df, GROSS_COL_PATS)
    cp_col  = _find(df, CASH_COL_PATS)
    min_col = _find(df, MIN_COL_PATS)
    max_col = _find(df, MAX_COL_PATS)
    results = {}

    if min_col and max_col:
        mn = pd.to_numeric(df[min_col], errors='coerce')
        mx = pd.to_numeric(df[max_col], errors='coerce')
        results["min_greater_than_max"] = int(((mn > mx) & mn.notna() & mx.notna()).sum())

    if gc_col and cp_col:
        gc = pd.to_numeric(df[gc_col], errors='coerce')
        cp = pd.to_numeric(df[cp_col], errors='coerce')
        results["cash_exceeds_gross"] = int(((cp > gc) & gc.notna() & cp.notna()).sum())

    if gc_col:
        gc = pd.to_numeric(df[gc_col], errors='coerce').dropna()
        if len(gc) > 1:
            med = gc.median()
            if med > 0:
                results["gross_outliers_high_10x_median"] = int((gc > 10 * med).sum())
                results["gross_outliers_low_001x_median"] = int((gc < 0.01 * med).sum())

    neg_dollar_cols = [c for c in df.columns if "negotiated_dollar" in c.lower()]
    if len(neg_dollar_cols) > 2:
        num_df = df[neg_dollar_cols].apply(pd.to_numeric, errors='coerce')
        def all_same(row):
            vals = row.dropna().values
            return len(vals) > 1 and len(set(vals)) == 1
        results["rows_uniform_across_all_payers"] = int(num_df.apply(all_same, axis=1).sum())

    report["price_consistency"] = results
    report["flags"]["price_consistency"] = _flag(
        results.get("min_greater_than_max", 0) > 0 or
        results.get("cash_exceeds_gross", 0) > 0,
        "ERROR"
    )

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 7 — Code types & formats
# ──────────────────────────────────────────────────────────────────────────────

def check_code_types(df, report):
    pairs = _code_type_pairs(df)

    type_counts = defaultdict(int)
    for _, ct in pairs:
        type_counts[ct] += 1

    has_cpt = any(ct.upper() in CPT_HCPCS_TYPES for _, ct in pairs)
    has_drg = any(ct.upper() in DRG_TYPES        for _, ct in pairs)

    # Code format validation
    fmt_errors = defaultdict(int)
    for code, ct in pairs:
        ct_up = ct.upper()
        if ct_up == "CPT"     and not CPT_RE.match(code):    fmt_errors["CPT"]     += 1
        elif ct_up == "HCPCS" and not HCPCS_RE.match(code):  fmt_errors["HCPCS"]   += 1
        elif ct_up == "MS-DRG"  and not MSDRG_RE.match(code):  fmt_errors["MS-DRG"]  += 1
        elif ct_up == "APR-DRG" and not APRDRG_RE.match(code): fmt_errors["APR-DRG"] += 1

    # Duplicate (code, type) combos
    pair_counts = defaultdict(int)
    for p in pairs:
        pair_counts[p] += 1
    dupes = {f"{k[0]}({k[1]})": v for k, v in pair_counts.items() if v > 1}

    # DRG + CPT on same row (multi-code wide rows)
    multi_type_cols = [c for c in df.columns if re.search(r'code\|\d+\|type', c.lower())]
    drg_cpt_conflict = 0
    if len(multi_type_cols) >= 2:
        def _conflict(row):
            types = {str(row.get(c, '')).strip().upper() for c in multi_type_cols
                     if str(row.get(c, '')).strip().upper() not in ('', 'NAN')}
            return bool(types & DRG_TYPES) and bool(types & CPT_HCPCS_TYPES)
        drg_cpt_conflict = int(df.apply(_conflict, axis=1).sum())

    result = {
        "code_type_distribution":      dict(type_counts),
        "has_CPT_or_HCPCS":           has_cpt,
        "has_DRG":                     has_drg,
        "unrecognized_code_types":     [ct for ct in type_counts
                                        if ct.upper() not in VALID_CODE_TYPES
                                        and ct not in ('', 'nan')],
        "code_format_errors":          dict(fmt_errors),
        "duplicate_code_count":        len(dupes),
        "top_duplicate_codes":         dict(sorted(dupes.items(), key=lambda x: -x[1])[:10]),
        "codes_with_missing_type":     sum(1 for _, ct in pairs if ct in ('', 'nan', 'None')),
        "rows_with_DRG_and_CPT_on_same_row": drg_cpt_conflict,
    }
    report["code_checks"] = result
    report["flags"]["no_CPT_HCPCS"]       = _flag(not has_cpt)
    report["flags"]["drg_cpt_same_row"]   = _flag(drg_cpt_conflict > 0)
    report["flags"]["code_format_errors"] = _flag(sum(fmt_errors.values()) > 0)

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 8 — CPT ↔ APR-DRG setting consistency  ★ NEW
# ──────────────────────────────────────────────────────────────────────────────

def check_cpt_apdrg_consistency(df, report):
    """
    Deep consistency check between code type and setting field.

    Rules enforced:
    1. INPATIENT rows must NOT carry CPT/HCPCS as the primary code type
       (inpatient billing uses DRG groupers; CPT on inpatient = billing error)
    2. OUTPATIENT rows must NOT carry MS-DRG or APR-DRG as primary code type
       (DRGs are episode-level groupers, not appropriate for outpatient claims)
    3. Any single row that has BOTH a DRG code type AND a CPT code type across
       its code columns (code|1|type = MS-DRG, code|2|type = CPT) is a conflict
       regardless of setting
    4. APR-DRG severity level check: APR-DRG codes should be paired with a
       severity-of-illness (SOI) level (1-4). Rows with APR-DRG but missing
       a second code column that could carry the SOI are flagged.
    5. CPT codes on inpatient rows that also have a DRG code present —
       flagged separately as "CPT used as supplemental on inpatient" (less severe,
       sometimes legitimate for professional component billing, but worth noting)
    """
    setting_col   = _find(df, SETTING_PATS)
    code_type_col = _find(df, CODE_TYPE_PATS)

    if not setting_col or not code_type_col:
        report["cpt_apdrg_consistency"] = {
            "skipped": "Requires both setting and code_type columns",
            "setting_col_found":    setting_col,
            "code_type_col_found":  code_type_col,
        }
        report["flags"]["cpt_apdrg_consistency"] = "SKIP"
        return

    result = {}

    setting  = df[setting_col].astype(str).str.lower().str.strip()
    codetype = df[code_type_col].astype(str).str.upper().str.strip()

    inp_mask = setting.str.contains("inpatient",  na=False)
    out_mask = setting.str.contains("outpatient", na=False)
    cpt_mask = codetype.isin(CPT_HCPCS_TYPES)
    drg_mask = codetype.isin(DRG_TYPES)
    aprdrg_mask = codetype == "APR-DRG"
    msdrg_mask  = codetype == "MS-DRG"

    # Rule 1: CPT/HCPCS as primary code on inpatient row
    r1 = int((inp_mask & cpt_mask).sum())
    result["inpatient_rows_with_CPT_primary"] = r1
    if r1 > 0:
        sample = df[inp_mask & cpt_mask][[setting_col, code_type_col] + _code_value_cols(df)[:1]]
        result["inpatient_CPT_sample_rows"] = sample.head(5).to_dict(orient="records")

    # Rule 2: DRG as primary code on outpatient row
    r2 = int((out_mask & drg_mask).sum())
    result["outpatient_rows_with_DRG_primary"] = r2
    if r2 > 0:
        sample = df[out_mask & drg_mask][[setting_col, code_type_col] + _code_value_cols(df)[:1]]
        result["outpatient_DRG_sample_rows"] = sample.head(5).to_dict(orient="records")

    # Rule 3: Same row has DRG in one code column and CPT in another
    multi_type_cols = [c for c in df.columns if re.search(r'code\|\d+\|type', c.lower())]
    drg_cpt_same_row = 0
    if len(multi_type_cols) >= 2:
        def _drg_and_cpt(row):
            types = {str(row.get(c, '')).strip().upper() for c in multi_type_cols}
            return bool(types & DRG_TYPES) and bool(types & CPT_HCPCS_TYPES)
        drg_cpt_same_row = int(df.apply(_drg_and_cpt, axis=1).sum())
    result["rows_with_DRG_and_CPT_in_any_code_column"] = drg_cpt_same_row

    # Rule 4: APR-DRG rows — check for a secondary code column (SOI level)
    # APR-DRG typically needs SOI (1=minor, 2=moderate, 3=major, 4=extreme)
    aprdrg_rows = df[aprdrg_mask]
    code_cols = _code_value_cols(df)
    if len(code_cols) >= 2 and len(aprdrg_rows) > 0:
        # Secondary code col should have a numeric 1-4 value (SOI)
        soi_col = code_cols[1] if len(code_cols) > 1 else None
        if soi_col:
            soi_vals = pd.to_numeric(aprdrg_rows[soi_col], errors='coerce')
            valid_soi = soi_vals.isin([1, 2, 3, 4])
            missing_soi = int((~valid_soi).sum())
            result["aprdrg_rows_missing_valid_SOI_level"] = missing_soi
            result["aprdrg_soi_distribution"] = {
                str(int(k)): int(v)
                for k, v in soi_vals.value_counts(dropna=True).items()
                if not pd.isna(k)
            }

    # Rule 5: CPT on inpatient where a DRG also exists on that same row
    if len(multi_type_cols) >= 2:
        def _cpt_supplemental_inp(row):
            types = {str(row.get(c, '')).strip().upper() for c in multi_type_cols}
            return (setting.get(row.name, '').lower().find("inpatient") >= 0 and
                    bool(types & CPT_HCPCS_TYPES) and bool(types & DRG_TYPES))
        try:
            r5 = int(df.apply(_cpt_supplemental_inp, axis=1).sum())
        except Exception:
            r5 = 0
        result["inpatient_rows_CPT_as_supplemental_to_DRG"] = r5

    # Setting distribution cross-tab with code types
    try:
        crosstab = pd.crosstab(
            df[setting_col].astype(str).str.lower().str.strip(),
            df[code_type_col].astype(str).str.upper().str.strip()
        )
        result["setting_x_code_type_crosstab"] = crosstab.to_dict()
    except Exception:
        pass

    # Overall verdict
    violations = r1 + r2 + drg_cpt_same_row
    result["total_consistency_violations"] = violations

    report["cpt_apdrg_consistency"] = result
    report["flags"]["cpt_apdrg_consistency"] = _flag(violations > 0, "ERROR")

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 9 — Overlapping / duplicate services
# ──────────────────────────────────────────────────────────────────────────────

def check_overlapping_services(df, report):
    desc_col = _find(df, DESC_COL_PATS)
    code_cols = _code_value_cols(df)
    code_col  = code_cols[0] if code_cols else None
    result = {}

    if desc_col and code_col:
        combo = df[[desc_col, code_col]].copy()
        combo = combo[combo[code_col].notna() & (combo[code_col].astype(str).str.strip() != '')]
        result["exact_duplicate_rows"] = int(combo.duplicated(keep=False).sum())

    if code_col and desc_col:
        grp = df.groupby(code_col)[desc_col].nunique()
        amb = grp[grp > 1]
        result["codes_with_multiple_descriptions"] = int(len(amb))
        result["top_ambiguous_codes"] = dict(amb.nlargest(5).astype(str))

    report["overlapping_services"] = result
    report["flags"]["overlapping_services"] = _flag(
        result.get("exact_duplicate_rows", 0) > 0
    )

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 10 — Setting field
# ──────────────────────────────────────────────────────────────────────────────

def check_setting(df, report):
    setting_col   = _find(df, SETTING_PATS)
    code_type_col = _find(df, CODE_TYPE_PATS)
    result = {"column_found": setting_col}

    if setting_col:
        counts = df[setting_col].value_counts(dropna=False).to_dict()
        result["setting_distribution"] = {str(k): int(v) for k, v in counts.items()}
        result["missing_setting"]      = int(df[setting_col].isna().sum())
        if code_type_col:
            drg_out = df[
                df[code_type_col].astype(str).str.upper().isin(DRG_TYPES) &
                df[setting_col].astype(str).str.lower().str.contains("outpatient", na=False)
            ]
            result["drg_codes_marked_outpatient"] = int(len(drg_out))

    report["setting_checks"] = result
    report["flags"]["setting_missing"] = _flag(result.get("missing_setting", 0) > 0)

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 11 — Payer-column fill rates (wide-specific)
# ──────────────────────────────────────────────────────────────────────────────

def check_payer_coverage(df, report):
    payer_cols = _payer_dollar_cols(df)
    meth_cols  = [c for c in df.columns if "methodology" in c.lower()]
    total      = len(df)

    payer_fill = {}
    for payer, cols in payer_cols.items():
        num = df[cols].apply(pd.to_numeric, errors='coerce')
        filled = int(num.notna().any(axis=1).sum())
        payer_fill[payer] = {"filled_rows": filled, "fill_pct": _pct(filled, total)}

    ghost = [p for p, v in payer_fill.items() if v["fill_pct"] == 0]

    meth_dist = {}
    if meth_cols:
        flat = df[meth_cols].values.flatten()
        meth_dist = {str(k): int(v)
                     for k, v in pd.Series(flat).value_counts(dropna=True).items()}

    # Column naming convention compliance
    # CMS spec: standard_charge|<Payer>|<Type>‖<Plan>|<field>
    non_compliant_cols = [
        c for c in df.columns
        if "standard_charge" in c.lower() and "|" in c
        and not re.search(r'standard_charge\|.+\|.+', c)
    ]

    report["payer_coverage"] = {
        "payer_count":              len(payer_cols),
        "payers":                   list(payer_cols.keys()),
        "payer_fill_rates":         payer_fill,
        "ghost_payers_0pct_fill":   ghost,
        "methodology_distribution": meth_dist,
        "non_compliant_col_names":  non_compliant_cols[:20],
    }
    report["flags"]["ghost_payers"] = _flag(len(ghost) > 0)

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 12 — Negotiated rates vs gross charge
# ──────────────────────────────────────────────────────────────────────────────

def check_negotiated_vs_gross(df, report):
    gc_col         = _find(df, GROSS_COL_PATS)
    neg_dollar_cols = [c for c in df.columns if "negotiated_dollar" in c.lower()]

    if not gc_col or not neg_dollar_cols:
        report["negotiated_vs_gross"] = {"skipped": "Missing gross or negotiated_dollar columns"}
        return

    gc = pd.to_numeric(df[gc_col], errors='coerce')
    exceeds_total, equals_total = 0, 0
    zero_total = 0
    payer_level = {}

    for col in neg_dollar_cols:
        nd    = pd.to_numeric(df[col], errors='coerce')
        valid = gc.notna() & nd.notna()
        exc   = int(((nd > gc) & valid).sum())
        eq    = int(((nd == gc) & valid & (gc > 0)).sum())
        zero  = int(((nd == 0) & valid).sum())
        if exc or eq or zero:
            parts = re.split(r'[|‖]', col)
            payer = parts[1].strip() if len(parts) >= 2 else col
            payer_level[payer] = {
                "negotiated_exceeds_gross": exc,
                "negotiated_equals_gross":  eq,
                "negotiated_is_zero":       zero,
            }
        exceeds_total += exc
        equals_total  += eq
        zero_total    += zero

    report["negotiated_vs_gross"] = {
        "total_rows_negotiated_exceeds_gross": exceeds_total,
        "total_rows_negotiated_equals_gross":  equals_total,
        "total_rows_negotiated_is_zero":       zero_total,
        "payer_breakdown":                     payer_level,
    }
    report["flags"]["negotiated_exceeds_gross"] = _flag(exceeds_total > 0, "ERROR")
    report["flags"]["negotiated_equals_gross"]  = _flag(equals_total  > 0)
    report["flags"]["zero_negotiated_rates"]    = _flag(zero_total    > 0)

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 13 — CMS Shoppable service coverage
# ──────────────────────────────────────────────────────────────────────────────

def check_cms_shoppable(df, report):
    code_cols     = _code_value_cols(df)
    code_type_col = _find(df, CODE_TYPE_PATS)

    present_cpts = set()
    for cc in code_cols:
        if cc not in df.columns:
            continue
        if code_type_col:
            mask = df[code_type_col].astype(str).str.upper().isin(CPT_HCPCS_TYPES)
            vals = df.loc[mask, cc].dropna().astype(str).str.strip()
        else:
            vals = df[cc].dropna().astype(str).str.strip()
        present_cpts.update(vals)

    found, missing = {}, {}
    for service, codes in CMS_SHOPPABLE.items():
        matched = [c for c in codes if c in present_cpts]
        (found if matched else missing)[service] = matched or codes

    total = len(CMS_SHOPPABLE)
    n_found = len(found)
    report["cms_shoppable_coverage"] = {
        "total_cms_shoppable": total,
        "found_count":         n_found,
        "missing_count":       len(missing),
        "coverage_pct":        round(100 * n_found / total, 1),
        "missing_services":    missing,
    }
    report["flags"]["cms_shoppable_coverage"] = _flag(
        report["cms_shoppable_coverage"]["coverage_pct"] < 80
    )

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 14 — RC codes without description
# ──────────────────────────────────────────────────────────────────────────────

def check_rc_without_description(df, report):
    code_type_col = _find(df, CODE_TYPE_PATS)
    desc_col      = _find(df, DESC_COL_PATS)

    if not code_type_col or not desc_col:
        report["rc_without_description"] = {"skipped": "Missing code_type or description column"}
        return

    rc_mask = df[code_type_col].astype(str).str.upper() == "RC"
    rc_rows  = df[rc_mask]
    no_desc  = rc_rows[desc_col].isna() | (rc_rows[desc_col].astype(str).str.strip() == '')
    count    = int(no_desc.sum())
    total_rc = int(rc_mask.sum())

    report["rc_without_description"] = {
        "total_rc_rows":              total_rc,
        "rc_rows_missing_description": count,
        "pct_missing":                round(100 * count / max(total_rc, 1), 1),
    }
    report["flags"]["rc_without_description"] = _flag(count > 0)

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 15 — Price drift (internal: same code, wildly different gross charge)
# ──────────────────────────────────────────────────────────────────────────────

def check_price_drift(df, report, prev_df=None):
    gc_col   = _find(df, GROSS_COL_PATS)
    code_col = _code_value_cols(df)
    code_col = code_col[0] if code_col else None
    result   = {}

    if prev_df is not None and gc_col and code_col:
        if gc_col in prev_df.columns and code_col in prev_df.columns:
            cur  = df[[code_col, gc_col]].copy().rename(columns={gc_col: "cur_gross"})
            prev = prev_df[[code_col, gc_col]].copy().rename(columns={gc_col: "prev_gross"})
            cur["cur_gross"]   = pd.to_numeric(cur["cur_gross"],  errors='coerce')
            prev["prev_gross"] = pd.to_numeric(prev["prev_gross"], errors='coerce')
            merged = cur.merge(prev, on=code_col, how="inner")
            merged = merged[merged["cur_gross"].notna() & merged["prev_gross"].notna() & (merged["prev_gross"] > 0)]
            merged["pct_change"] = ((merged["cur_gross"] - merged["prev_gross"]) / merged["prev_gross"] * 100).round(1)
            big = merged[merged["pct_change"].abs() > 50]
            result = {
                "yoy_compared":            True,
                "codes_with_50pct_change": int(len(big)),
                "top_price_jumps":         big.nlargest(10, "pct_change")[
                    [code_col, "prev_gross", "cur_gross", "pct_change"]
                ].to_dict(orient="records"),
            }
            report["flags"]["large_yoy_price_drift"] = _flag(len(big) > 0)
    elif gc_col and code_col:
        gc  = pd.to_numeric(df[gc_col], errors='coerce')
        tmp = df[[code_col]].copy()
        tmp["gc"] = gc
        tmp = tmp[tmp["gc"] > 0].dropna()
        grp = tmp.groupby(code_col)["gc"].agg(["min", "max"])
        grp["ratio"] = grp["max"] / grp["min"]
        ext = grp[grp["ratio"] > 100]
        result = {
            "yoy_compared":                      False,
            "codes_with_100x_internal_range":     int(len(ext)),
            "top_extreme_range_codes":            {
                str(k): {"min": round(v["min"], 2), "max": round(v["max"], 2), "ratio": round(v["ratio"], 1)}
                for k, v in ext.nlargest(10, "ratio").iterrows()
            },
        }
        report["flags"]["extreme_internal_price_range"] = _flag(len(ext) > 0)

    report["price_drift"] = result

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 16 — Drug fields (NDC rows)
# ──────────────────────────────────────────────────────────────────────────────

def check_drug_fields(df, report):
    code_type_col = _find(df, CODE_TYPE_PATS)
    drug_unit_col = _find(df, ["drug_unit_of_measurement"])
    drug_type_col = _find(df, ["drug_type_of_measurement"])

    ndc_count = 0
    ndc_rows  = pd.DataFrame()
    if code_type_col:
        mask      = df[code_type_col].astype(str).str.upper().str.contains("NDC", na=False)
        ndc_rows  = df[mask]
        ndc_count = len(ndc_rows)

    result = {
        "ndc_rows":            ndc_count,
        "drug_unit_col_found": drug_unit_col,
        "drug_type_col_found": drug_type_col,
    }
    if ndc_count > 0 and drug_unit_col:
        missing = ndc_rows[drug_unit_col].isna().sum() + (ndc_rows[drug_unit_col] == '').sum()
        result["ndc_rows_missing_drug_unit"] = int(missing)

    report["drug_fields"] = result
    report["flags"]["ndc_missing_drug_unit"] = _flag(
        result.get("ndc_rows_missing_drug_unit", 0) > 0
    )

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 17 — Estimated amounts (wide-specific: per-payer estimated_amount cols)
# ──────────────────────────────────────────────────────────────────────────────

def check_estimated_amounts(df, report):
    est_cols   = [c for c in df.columns if "estimated_amount"    in c.lower()]
    neg_dollar = [c for c in df.columns if "negotiated_dollar"   in c.lower()]
    neg_pct    = [c for c in df.columns if "negotiated_percentage" in c.lower()]

    result = {
        "estimated_amount_cols":     len(est_cols),
        "negotiated_dollar_cols":    len(neg_dollar),
        "negotiated_percentage_cols":len(neg_pct),
    }

    if est_cols and neg_dollar:
        nd_df  = df[neg_dollar].apply(pd.to_numeric, errors='coerce')
        est_df = df[est_cols].apply(pd.to_numeric, errors='coerce')
        both_empty = nd_df.isna().all(axis=1) & est_df.isna().all(axis=1)
        result["rows_missing_both_negotiated_and_estimated"] = int(both_empty.sum())

    report["estimated_amounts"] = result

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 18 — Payer name normalization
# ──────────────────────────────────────────────────────────────────────────────

def check_payer_name_normalization(df, report):
    payer_names = list(_payer_dollar_cols(df).keys())
    canonical_map, ungrouped = {}, []

    for name in payer_names:
        nl = name.lower()
        matched = next((canon for alias, canon in PAYER_ALIASES.items() if alias in nl), None)
        if matched:
            canonical_map[name] = matched
        else:
            ungrouped.append(name)

    groups = defaultdict(list)
    for raw, canon in canonical_map.items():
        groups[canon].append(raw)

    inconsistent = {k: v for k, v in groups.items() if len(v) > 1}

    report["payer_name_normalization"] = {
        "total_payers":                     len(payer_names),
        "canonical_mapping":                canonical_map,
        "ungrouped_payers":                 ungrouped,
        "inconsistent_names_same_payer":    inconsistent,
    }
    report["flags"]["payer_name_inconsistency"] = _flag(len(inconsistent) > 0)

# ──────────────────────────────────────────────────────────────────────────────
# RUNNER — execute all wide checks
# ──────────────────────────────────────────────────────────────────────────────

ALL_WIDE_CHECKS = [
    ("Missing Values",              check_missing_values),
    ("Gross Charge",                check_gross_charge),
    ("Cash Price",                  check_cash_price),
    ("Sentinel Values",             check_sentinel_values),
    ("Price Consistency",           check_price_consistency),
    ("Code Types & Formats",        check_code_types),
    ("CPT ↔ APR-DRG Consistency",  check_cpt_apdrg_consistency),
    ("Overlapping Services",        check_overlapping_services),
    ("Setting Field",               check_setting),
    ("Payer Column Coverage",       check_payer_coverage),
    ("Negotiated vs Gross",         check_negotiated_vs_gross),
    ("CMS Shoppable Coverage",      check_cms_shoppable),
    ("RC Without Description",      check_rc_without_description),
    ("Drug Fields",                 check_drug_fields),
    ("Estimated Amounts",           check_estimated_amounts),
    ("Payer Name Normalization",    check_payer_name_normalization),
]


def run_wide_checks(df, filepath, report, prev_df=None):
    """Run all wide-format checks. Mutates report in-place."""
    check_metadata(df, filepath, report)
    for name, fn in ALL_WIDE_CHECKS:
        try:
            fn(df, report)
        except Exception as e:
            report[name] = {"error": str(e)}
            report["flags"][name] = "ERROR"
    # Price drift needs prev_df passed explicitly
    try:
        check_price_drift(df, report, prev_df=prev_df)
    except Exception as e:
        report["price_drift"] = {"error": str(e)}


def _detect_header_row(csv_path, max_rows=10):
    """
    Detect which row contains the actual header by looking for known column names.
    Returns the number of rows to skip (0 if header is on first row).
    """
    known_headers = {"description", "code|1", "standard_charge", "setting", "gross"}
    
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        for i, line in enumerate(f):
            if i >= max_rows:
                break
            line_lower = line.lower()
            matches = sum(1 for h in known_headers if h in line_lower)
            if matches >= 2:
                return i
    return 0


def process_single_file(csv_path, output_path=None):
    """Process a single CSV file and return the report."""
    print(f"Loading {csv_path.name}...")
    
    skip_rows = _detect_header_row(csv_path)
    if skip_rows > 0:
        print(f"  Detected {skip_rows} metadata row(s) before header, skipping...")

    # Robust encoding handling: try UTF-8 first, then fall back to Latin-1
    try:
        df = pd.read_csv(csv_path, low_memory=False, skiprows=skip_rows, encoding="utf-8")
    except UnicodeDecodeError:
        print("  UTF-8 decode failed, retrying with latin-1 encoding...")
        df = pd.read_csv(csv_path, low_memory=False, skiprows=skip_rows, encoding="latin-1")
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")

    print("  Running wide-format checks...")
    report = {"flags": {}}
    run_wide_checks(df, str(csv_path), report)

    if output_path:
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"  Report saved to: {output_path}")
    
    return report


def process_folder(folder_path, output_folder=None):
    """Process all CSV files in a folder."""
    folder = Path(folder_path)
    csv_files = sorted(folder.glob("*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {folder}")
        return
    
    if output_folder:
        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)
    else:
        output_folder = folder
    
    print(f"Found {len(csv_files)} CSV files in {folder}\n")
    
    results = {}
    for i, csv_path in enumerate(csv_files, 1):
        print(f"[{i}/{len(csv_files)}] Processing {csv_path.name}")
        output_path = output_folder / f"{csv_path.stem}_report.json"
        try:
            report = process_single_file(csv_path, output_path)
            results[csv_path.name] = {"status": "success", "flags": report.get("flags", {})}
        except Exception as e:
            print(f"  ERROR: {e}")
            results[csv_path.name] = {"status": "error", "error": str(e)}
        print()
    
    summary_path = output_folder / "_batch_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Batch summary saved to: {summary_path}")
    
    success = sum(1 for r in results.values() if r["status"] == "success")
    print(f"\nCompleted: {success}/{len(csv_files)} files processed successfully")


if __name__ == "__main__":
    import sys
    import json
    from pathlib import Path

    if len(sys.argv) < 2:
        print("Usage: python wide_csv_checks.py <csv_file_or_folder> [output]")
        print("  csv_file_or_folder : Path to a CSV file or folder containing CSVs")
        print("  output             : (Optional) Output JSON file or folder for reports")
        print("                       If not provided, saves reports alongside input files")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    if not input_path.exists():
        print(f"Error: Path not found: {input_path}")
        sys.exit(1)

    output_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else None

    if input_path.is_dir():
        process_folder(input_path, output_path)
    else:
        if output_path is None:
            output_path = input_path.with_name(f"{input_path.stem}_report.json")
        process_single_file(input_path, output_path)