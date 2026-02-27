import csv
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd

from wide_csv_checks import process_single_file
from mrf_profiler import find_header_row, profile_schema_a


# Columns requested for the final Excel (order preserved)
ALL_COLUMNS: List[str] = [
    "hospital_name",
    "hospital_file",
    "file_format",
    "health_rank",
    "overall_health_score",
    "total_errors",
    "total_warnings",
    "total_ok",
    "error_flags",
    "warning_flags",
    "total_rows",
    "total_columns",
    "payer_count",
    "plan_count",
    "billing_classes",
    "settings_distribution",
    "code_types_present",
    "has_CPT",
    "has_DRG",
    "unique_code_type_count",
    "unrecognized_code_types",
    "codes_with_missing_type",
    "code_format_errors",
    "suspicious_high_duplicates",
    "total_code_type_pairs",
    "cpt_apdrg_total_violations",
    "inpatient_rows_CPT_primary",
    "outpatient_rows_DRG_primary",
    "codes_mixed_DRG_CPT_types",
    "codes_both_MSDRG_APRDRG",
    "aprdrg_rows_missing_SOI",
    "aprdrg_soi_distribution",
    "gross_charge_fill_pct",
    "gross_charge_min",
    "gross_charge_max",
    "gross_charge_mean",
    "gross_charge_zero_count",
    "gross_charge_negative_count",
    "codes_varying_gross_across_payers",
    "cash_price_fill_pct",
    "cash_price_zero_count",
    "codes_varying_cash_across_payers",
    "has_999999999",
    "sentinel_columns_affected",
    "min_greater_than_max_rows",
    "cash_exceeds_gross_rows",
    "neg_exceeds_gross_rows",
    "neg_equals_gross_rows",
    "neg_is_zero_rows",
    "gross_outliers_high_10x",
    "gross_outliers_low_001x",
    "unique_payer_plan_combos",
    "median_rows_per_payer",
    "payers_below_50pct_median",
    "ghost_payers",
    "ghost_payer_count",
    "rows_with_no_rate_at_all",
    "rows_method_but_no_rate",
    "neg_pct_above_100",
    "neg_pct_below_1",
    "unrecognized_methodologies",
    "methodology_distribution",
    "payers_multiple_methodologies",
    "exact_duplicate_rows",
    "same_service_payer_diff_prices",
    "codes_multi_desc_per_payer",
    "codes_multi_methodology_per_payer",
    "missing_setting_rows",
    "drg_codes_marked_outpatient",
    "billing_class_distribution",
    "cms_shoppable_coverage_pct",
    "cms_shoppable_found",
    "cms_shoppable_missing_count",
    "cms_shoppable_missing_services",
    "total_rc_rows",
    "rc_rows_missing_description",
    "ndc_rows",
    "ndc_rows_missing_drug_unit",
    "ndc_rows_missing_drug_type",
    "yoy_drift_compared",
    "codes_yoy_50pct_change",
    "codes_100x_internal_range",
    "ungrouped_payer_names",
    "payer_name_inconsistency_count",
    "missing_values_flagged_cols",
    "flag_missing_values",
    "flag_gross_charge_fill",
    "flag_cash_price_fill",
    "flag_has_999999999",
    "flag_price_consistency",
    "flag_neg_exceeds_gross",
    "flag_neg_equals_gross",
    "flag_zero_neg_rates",
    "flag_no_CPT_HCPCS",
    "flag_code_format_errors",
    "flag_cpt_apdrg_consistency",
    "flag_ghost_payers",
    "flag_payer_coverage_gaps",
    "flag_missing_rates",
    "flag_unrealistic_neg_pct",
    "flag_duplicate_rows",
    "flag_price_ambiguity",
    "flag_setting_missing",
    "flag_cms_shoppable",
    "flag_rc_without_description",
    "flag_ndc_missing_drug_unit",
    "flag_extreme_price_range",
    "flag_yoy_price_drift",
    "flag_payer_name_inconsistency",
    "gross_fill_rank",
    "cash_fill_rank",
    "cms_shoppable_rank",
]


def _infer_hospital_name(filename: str) -> str:
    """Best-effort hospital name from filename."""
    stem = Path(filename).stem
    # Drop trailing _standardcharges or similar suffixes
    lower = stem.lower()
    for suf in ["_standardcharges", "-standardcharges", " standardcharges"]:
        if lower.endswith(suf):
            stem = stem[: -len(suf)]
            break
    # Drop leading ID if present (e.g. 621811285_...)
    parts = stem.split("_", 1)
    if len(parts) == 2 and parts[0].replace("-", "").isdigit():
        stem = parts[1]
    return stem


def _header_profile(csv_path: Path) -> Tuple[int, Dict[str, Any]]:
    """Return (plan_count, schema_a_profile) based on header only."""
    header_row = find_header_row(str(csv_path))
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        for _ in range(header_row):
            next(reader, None)
        header = next(reader, [])
    columns = [str(c).strip() for c in header]
    schema_a = profile_schema_a(columns)

    plans_by_payer = schema_a.get("plans_per_payer", {})
    plan_set = {pl for pls in plans_by_payer.values() for pl in pls}
    plan_count = len(plan_set)
    return plan_count, schema_a


def _summarize_report(csv_path: Path, report: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a single wide_csv_checks report into one row for Excel."""
    row: Dict[str, Any] = {col: None for col in ALL_COLUMNS}

    filename = csv_path.name
    row["hospital_file"] = filename
    row["hospital_name"] = _infer_hospital_name(filename)

    meta = report.get("file_metadata", {})
    row["file_format"] = meta.get("format")
    row["total_rows"] = meta.get("rows")
    row["total_columns"] = meta.get("columns")

    flags = report.get("flags", {})
    error_flags = [k for k, v in flags.items() if str(v).upper() == "ERROR"]
    warning_flags = [k for k, v in flags.items() if str(v).upper() == "WARN"]
    ok_flags = [k for k, v in flags.items() if str(v).upper() not in ("ERROR", "WARN")]

    row["total_errors"] = len(error_flags)
    row["total_warnings"] = len(warning_flags)
    row["total_ok"] = len(ok_flags)
    row["error_flags"] = ", ".join(sorted(error_flags))
    row["warning_flags"] = ", ".join(sorted(warning_flags))

    # Health score per spec:
    # Overall Health Score = 100 − (errors × 10) − (warnings × 3), clipped at 0
    score = 100 - 10 * row["total_errors"] - 3 * row["total_warnings"]
    row["overall_health_score"] = max(0, score)

    # Payer coverage
    payer_cov = report.get("payer_coverage", {})
    row["payer_count"] = payer_cov.get("payer_count")

    payer_fill = payer_cov.get("payer_fill_rates", {}) or {}
    if payer_fill:
        filled_rows = [v.get("filled_rows", 0) for v in payer_fill.values()]
        fill_pcts = [v.get("fill_pct", 0) for v in payer_fill.values()]
        row["median_rows_per_payer"] = float(np.median(filled_rows)) if filled_rows else None
        if fill_pcts:
            median_fill = float(np.median(fill_pcts))
            row["payers_below_50pct_median"] = int(
                sum(1 for p in fill_pcts if p < 0.5 * median_fill)
            )
    ghost = payer_cov.get("ghost_payers_0pct_fill", []) or []
    row["ghost_payers"] = ", ".join(ghost) if ghost else None
    row["ghost_payer_count"] = len(ghost)
    row["methodology_distribution"] = json.dumps(
        payer_cov.get("methodology_distribution") or {}
    )

    # Gross charge
    gross = report.get("gross_charge", {})
    row["gross_charge_fill_pct"] = gross.get("fill_pct")
    row["gross_charge_min"] = gross.get("min")
    row["gross_charge_max"] = gross.get("max")
    row["gross_charge_mean"] = gross.get("mean")
    row["gross_charge_zero_count"] = gross.get("zero_count")
    row["gross_charge_negative_count"] = gross.get("negative_count")

    # Cash price
    cash = report.get("cash_price", {})
    row["cash_price_fill_pct"] = cash.get("fill_pct")
    row["cash_price_zero_count"] = cash.get("zero_count")

    # Sentinel values
    sentinel = report.get("sentinel_values", {})
    row["has_999999999"] = any(
        "999999999" in str(v) for v in sentinel.values()
    ) or (str(flags.get("has_999999999", "")).upper() in ("WARN", "ERROR"))
    row["sentinel_columns_affected"] = len(sentinel) if sentinel else 0

    # Price consistency
    pc = report.get("price_consistency", {}) or {}
    row["min_greater_than_max_rows"] = pc.get("min_greater_than_max")
    row["cash_exceeds_gross_rows"] = pc.get("cash_exceeds_gross")
    row["gross_outliers_high_10x"] = pc.get("gross_outliers_high_10x_median")
    row["gross_outliers_low_001x"] = pc.get("gross_outliers_low_001x_median")

    # Negotiated vs gross
    neg = report.get("negotiated_vs_gross", {}) or {}
    row["neg_exceeds_gross_rows"] = neg.get("total_rows_negotiated_exceeds_gross")
    row["neg_equals_gross_rows"] = neg.get("total_rows_negotiated_equals_gross")
    row["neg_is_zero_rows"] = neg.get("total_rows_negotiated_is_zero")

    # Code checks
    code = report.get("code_checks", {}) or {}
    dist = code.get("code_type_distribution") or {}
    row["code_types_present"] = ", ".join(sorted(dist.keys()))
    row["has_CPT"] = bool(code.get("has_CPT_or_HCPCS"))
    row["has_DRG"] = bool(code.get("has_DRG"))
    row["unique_code_type_count"] = len(dist)
    row["unrecognized_code_types"] = ", ".join(
        code.get("unrecognized_code_types") or []
    )
    row["codes_with_missing_type"] = code.get("codes_with_missing_type")
    fmt_errs = code.get("code_format_errors") or {}
    row["code_format_errors"] = int(sum(fmt_errs.values()))
    row["suspicious_high_duplicates"] = code.get("duplicate_code_count")
    row["total_code_type_pairs"] = int(sum(dist.values())) if dist else None

    # CPT / APR-DRG consistency
    cap = report.get("cpt_apdrg_consistency", {}) or {}
    row["cpt_apdrg_total_violations"] = cap.get("total_consistency_violations")
    row["inpatient_rows_CPT_primary"] = cap.get("inpatient_rows_with_CPT_primary")
    row["outpatient_rows_DRG_primary"] = cap.get("outpatient_rows_with_DRG_primary")
    row["codes_mixed_DRG_CPT_types"] = cap.get(
        "rows_with_DRG_and_CPT_in_any_code_column"
    )
    row["aprdrg_rows_missing_SOI"] = cap.get("aprdrg_rows_missing_valid_SOI_level")
    soi_dist = cap.get("aprdrg_soi_distribution")
    if soi_dist is not None:
        row["aprdrg_soi_distribution"] = json.dumps(soi_dist)

    # Overlapping services
    ov = report.get("overlapping_services", {}) or {}
    row["exact_duplicate_rows"] = ov.get("exact_duplicate_rows")

    # Setting / billing
    setting = report.get("setting_checks", {}) or {}
    row["missing_setting_rows"] = setting.get("missing_setting")
    row["drg_codes_marked_outpatient"] = setting.get("drg_codes_marked_outpatient")
    settings_dist = setting.get("setting_distribution")
    if settings_dist is not None:
        row["settings_distribution"] = json.dumps(settings_dist)

    # CMS shoppable
    cms = report.get("cms_shoppable_coverage", {}) or {}
    row["cms_shoppable_coverage_pct"] = cms.get("coverage_pct")
    row["cms_shoppable_found"] = cms.get("found_count")
    row["cms_shoppable_missing_count"] = cms.get("missing_count")
    missing_services = cms.get("missing_services") or {}
    row["cms_shoppable_missing_services"] = ", ".join(sorted(missing_services.keys()))

    # RC without description
    rc = report.get("rc_without_description", {}) or {}
    row["total_rc_rows"] = rc.get("total_rc_rows")
    row["rc_rows_missing_description"] = rc.get("rc_rows_missing_description")

    # Drug fields
    drug = report.get("drug_fields", {}) or {}
    row["ndc_rows"] = drug.get("ndc_rows")
    row["ndc_rows_missing_drug_unit"] = drug.get("ndc_rows_missing_drug_unit")

    # Price drift
    drift = report.get("price_drift", {}) or {}
    if drift:
        row["yoy_drift_compared"] = bool(drift.get("yoy_compared"))
        if drift.get("yoy_compared"):
            row["codes_yoy_50pct_change"] = drift.get("codes_with_50pct_change")
        else:
            row["codes_100x_internal_range"] = drift.get(
                "codes_with_100x_internal_range"
            )

    # Payer name normalization
    payer_norm = report.get("payer_name_normalization", {}) or {}
    ungrouped = payer_norm.get("ungrouped_payers") or []
    inconsistent = payer_norm.get("inconsistent_names_same_payer") or {}
    row["ungrouped_payer_names"] = ", ".join(ungrouped) if ungrouped else None
    row["payer_name_inconsistency_count"] = len(inconsistent)

    # Missing values summary
    missing = report.get("missing_values", {}) or {}
    flagged_cols = [
        col
        for col, vals in missing.items()
        if isinstance(vals, dict) and vals.get("missing_pct", 0) > 0
    ]
    row["missing_values_flagged_cols"] = ", ".join(flagged_cols)

    # Per-flag columns (as severity strings)
    def _flag(name: str) -> Any:
        val = flags.get(name)
        return val if val is not None else None

    row["flag_missing_values"] = _flag("missing_values")
    row["flag_gross_charge_fill"] = _flag("gross_charge_fill")
    row["flag_cash_price_fill"] = _flag("cash_price_fill")
    row["flag_has_999999999"] = _flag("has_999999999")
    row["flag_price_consistency"] = _flag("price_consistency")
    row["flag_neg_exceeds_gross"] = _flag("negotiated_exceeds_gross")
    row["flag_neg_equals_gross"] = _flag("negotiated_equals_gross")
    row["flag_zero_neg_rates"] = _flag("zero_negotiated_rates")
    row["flag_no_CPT_HCPCS"] = _flag("no_CPT_HCPCS")
    row["flag_code_format_errors"] = _flag("code_format_errors")
    row["flag_cpt_apdrg_consistency"] = _flag("cpt_apdrg_consistency")
    row["flag_ghost_payers"] = _flag("ghost_payers")
    row["flag_setting_missing"] = _flag("setting_missing")
    row["flag_cms_shoppable"] = _flag("cms_shoppable_coverage")
    row["flag_rc_without_description"] = _flag("rc_without_description")
    row["flag_ndc_missing_drug_unit"] = _flag("ndc_missing_drug_unit")
    row["flag_extreme_price_range"] = _flag("extreme_internal_price_range")
    row["flag_yoy_price_drift"] = _flag("large_yoy_price_drift")
    row["flag_payer_name_inconsistency"] = _flag("payer_name_inconsistency")

    # Placeholders for flags/metrics we don't currently compute explicitly
    for col in [
        "codes_varying_gross_across_payers",
        "codes_varying_cash_across_payers",
        "rows_with_no_rate_at_all",
        "rows_method_but_no_rate",
        "neg_pct_above_100",
        "neg_pct_below_1",
        "unrecognized_methodologies",
        "payers_multiple_methodologies",
        "same_service_payer_diff_prices",
        "codes_multi_desc_per_payer",
        "codes_multi_methodology_per_payer",
        "billing_class_distribution",
        "ndc_rows_missing_drug_type",
        "codes_both_MSDRG_APRDRG",
        "flag_payer_coverage_gaps",
        "flag_missing_rates",
        "flag_unrealistic_neg_pct",
        "flag_duplicate_rows",
        "flag_price_ambiguity",
    ]:
        # Ensure key exists; value will remain None
        row.setdefault(col, None)

    return row


def build_excel_for_folder(folder_path: Path, excel_path: Path) -> None:
    """Run wide checks for every CSV in folder and export a single Excel summary."""
    folder = Path(folder_path)
    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise SystemExit(f"No CSV files found in {folder}")

    # Where to save individual JSON reports (helpful for debugging / reuse)
    reports_dir = folder / "WIDE_REPORTS"
    reports_dir.mkdir(exist_ok=True)

    rows: List[Dict[str, Any]] = []

    for csv_path in csv_files:
        print(f"Processing {csv_path.name} ...")
        # Run full wide checks and write a per-file JSON report
        report_path = reports_dir / f"{csv_path.stem}_report.json"
        report = process_single_file(csv_path, report_path)

        # Add header-derived info (payer/plan/combos)
        try:
            plan_count, schema_a = _header_profile(csv_path)
        except Exception:
            plan_count, schema_a = (None, {})

        row = _summarize_report(csv_path, report)
        row["plan_count"] = plan_count
        row["unique_payer_plan_combos"] = schema_a.get(
            "unique_payer_plan_combos"
        ) if schema_a else None

        rows.append(row)

    df = pd.DataFrame(rows, columns=ALL_COLUMNS)

    # Rank-based columns
    def _rank(col_name: str, rank_col: str) -> None:
        vals = pd.to_numeric(df[col_name], errors="coerce")
        df[rank_col] = vals.rank(ascending=False, method="min").astype("Int64")

    _rank("gross_charge_fill_pct", "gross_fill_rank")
    _rank("cash_price_fill_pct", "cash_fill_rank")
    _rank("cms_shoppable_coverage_pct", "cms_shoppable_rank")

    # Health rank (higher overall_health_score is better)
    health_vals = pd.to_numeric(df["overall_health_score"], errors="coerce")
    df["health_rank"] = health_vals.rank(ascending=False, method="min").astype("Int64")

    excel_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(excel_path, index=False)
    print(f"\nExcel summary written to: {excel_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print(
            "Usage: python wide_batch_health_summary.py <wide_csv_folder> <output_excel_path>"
        )
        raise SystemExit(1)

    build_excel_for_folder(Path(sys.argv[1]), Path(sys.argv[2]))

