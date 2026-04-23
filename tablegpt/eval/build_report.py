"""
build_report.py
===============
Phase 5 of the eval pipeline.

Reads test_matrix results (Layer 1) + deterministic faithfulness scores
(Layer 2) and produces a single markdown report suitable for the capstone
writeup.

Layout:
    - Headline numbers
    - Methodology framing (why deterministic, not RAGAS)
    - Layer 1: System correctness (test_matrix.py)
    - Layer 2: Deterministic faithfulness (16 checks)
    - Per-stratum breakdown
    - Worst-offender list (manual review queue)
    - Limitations / what we don't measure

Usage:
    python tablegpt/eval/build_report.py --run latest
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

TABLEGPT_DIR = Path(__file__).parent.parent.resolve()
DEFAULT_RUNS_ROOT = TABLEGPT_DIR / "eval" / "runs"


def load_or_warn(path: Path, label: str) -> dict | None:
    if not path.exists():
        print(f"  ⚠ {label} not found at {path} — skipping that section")
        return None
    with open(path) as f:
        return json.load(f)


def fmt_pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x*100:.1f}%"


CHECK_LABELS = {
    "A1_dollar_amounts":   "A1. Dollar amounts match data",
    "A2_hospital_names":   "A2. Hospital names match data",
    "A3_payer_names":      "A3. Payer names match data",
    "A4_plan_names":       "A4. Plan names match data",
    "A5_cpt_code":         "A5. CPT code matches queried code",
    "A6_price_ranges":     "A6. Price ranges match data min/max",
    "A7_counts":           "A7. Numeric counts match data",
    "B1_citation_present": "B1. Citation present (Source: ...)",
    "B2_citation_file":    "B2. Cited file matches data",
    "B3_forbidden":        "B3. No forbidden tokens (NaN, sentinels)",
    "B4_canonical_name":   "B4. Canonical CMS name used",
    "C1_rule_signatures":  "C1. Rule signatures present when fired",
    "C2_tier1_mentions":   "C2. Tier 1 fallback names alternative payer",
    "C3_tier2_mentions":   "C3. Tier 2 fallback names alternative hospital",
    "C4_empty_state":      "C4. Empty-state appropriate (hospital not in dataset)",
    "D1_setting":          "D1. Setting (in/out-patient) consistent with data",
}

CHECK_GROUPS = {
    "A": "FACT VERIFICATION (do claims in the answer appear in retrieved data?)",
    "B": "STRUCTURAL COMPLIANCE (does the answer follow required format?)",
    "C": "RULE-DRIVEN BEHAVIOR (does the answer reflect the rules that fired?)",
    "D": "DATA CONSISTENCY (does the answer match data dimensions like setting?)",
}


# ─────────────────────────────────────────────────────────────────────────────
# SECTIONS
# ─────────────────────────────────────────────────────────────────────────────
def section_methodology() -> str:
    return (
        "## Methodology\n\n"
        "We evaluate the QA pipeline using a **Deterministic Faithfulness Suite** "
        "designed for exact-retrieval QA systems. Unlike LLM-judged frameworks "
        "(RAGAS, TruLens), every check has a binary pass/fail rule grounded in "
        "the retrieved data — no judge model variance, fully reproducible.\n\n"
        "**Why deterministic instead of LLM-judged:**\n\n"
        "Our retrieval is exact SQL match (DuckDB on parquet), not approximate "
        "vector search. This means we have ground truth for every fact the model "
        "could legitimately cite — every dollar amount, hospital name, payer "
        "name, CPT code, and plan name in the answer either appears in the "
        "retrieved DataFrames or doesn't. An LLM judge reading prose can wave "
        "through 'approximately correct' (e.g., $487 when data shows $485); "
        "deterministic checks catch these 100% of the time.\n\n"
        "This approach is also a better fit for our local-only deployment: no "
        "API keys, no judge model VRAM cost, no judge model variance to caveat.\n\n"
        "**Two evaluation layers:**\n\n"
        "- **Layer 1 — System Correctness**: deterministic tests verifying the "
        "pipeline returns the right rows, rules fire when expected, and 6.3 "
        "fallback behavior triggers correctly. (`test_matrix.py`)\n"
        "- **Layer 2 — Answer Faithfulness**: 16 deterministic checks across "
        "four groups verifying every claim in the model's prose answer is "
        "supported by the retrieved data. (`score_deterministic.py`)\n"
    )


def section_test_matrix(test_matrix_data: dict | None) -> str:
    if not test_matrix_data:
        return (
            "## Layer 1 — System Correctness (test_matrix.py)\n\n"
            "*test_matrix report not provided. Run `python tablegpt/test_matrix.py` "
            "and re-run this with `--test-matrix-report`.*\n"
        )
    s = test_matrix_data.get("summary", {})
    return (
        f"## Layer 1 — System Correctness (test_matrix.py)\n\n"
        f"Deterministic tests across 5 query patterns × 8 rule interactions × "
        f"input integrity × non-functional checks.\n\n"
        f"| Metric | Value |\n"
        f"|---|---|\n"
        f"| Total cells | {s.get('total', '?')} |\n"
        f"| Passed | {s.get('passed', '?')} |\n"
        f"| Failed | {s.get('failed', '?')} |\n"
        f"| Skipped | {s.get('skipped', '?')} |\n"
        f"| Runtime | {s.get('total_time_s', '?')} s |\n"
    )


def section_layer2(det: dict | None) -> str:
    if not det:
        return (
            "## Layer 2 — Deterministic Faithfulness\n\n"
            "*Scores not found. Run `python tablegpt/eval/score_deterministic.py --run <id>` first.*\n"
        )

    agg = det.get("aggregate", {})
    n = agg.get("n_queries", 0)
    overall = agg.get("overall_clean_rate", None)
    overall_count = agg.get("overall_clean_count", 0)

    out = [
        f"## Layer 2 — Deterministic Faithfulness\n",
        f"**N = {n} queries** evaluated across 16 deterministic checks.\n",
        f"**Headline metric:** {fmt_pct(overall)} ({overall_count}/{n}) of queries pass *all applicable checks*.\n",
    ]

    # Group by A/B/C/D
    out.append("\n### Per-check pass rates\n")
    out.append("| Check | Applicable | Passed | Rate |")
    out.append("|---|---|---|---|")

    cur_group = None
    for check_id, label in CHECK_LABELS.items():
        g = check_id[0]
        if g != cur_group:
            cur_group = g
            out.append(f"| **{CHECK_GROUPS[g]}** |  |  |  |")
        d = agg.get("checks", {}).get(check_id, {})
        rate_str = fmt_pct(d.get("rate"))
        out.append(f"| {label} | {d.get('applicable', '?')} | {d.get('passed', '?')} | {rate_str} |")

    out.append("\n### How to read this table\n")
    out.append(
        "- **Applicable**: how many of the N queries the check applies to. "
        "Some checks (e.g., A6 price ranges) only apply when the answer mentions "
        "ranges. Some (e.g., C2 Tier 1 fallback) only apply when the fallback fires.\n"
    )
    out.append(
        "- **Passed**: how many applicable queries the check passed.\n"
    )
    out.append(
        "- **Rate**: passed / applicable. 100% means perfect faithfulness on "
        "this dimension across all queries the check could evaluate.\n"
    )

    return "\n".join(out) + "\n"


def section_per_stratum(det: dict | None) -> str:
    if not det:
        return ""

    per_query = det.get("per_query", [])
    if not per_query:
        return ""

    df = pd.DataFrame(per_query)
    if "stratum" not in df.columns:
        return ""

    # For each stratum, compute the all-checks-pass rate
    out = ["## Per-Stratum Breakdown\n"]
    out.append("Different query strata stress different parts of the pipeline. "
               "Adversarial strata (E6-E9) intentionally trigger edge cases and "
               "tend to score differently than happy-path queries.\n")
    out.append("\n| Stratum | N | All-checks-pass rate |")
    out.append("|---|---|---|")

    for stratum, group in df.groupby("stratum"):
        n = len(group)
        # Count rows where every applicable check passed
        passed = 0
        for _, row in group.iterrows():
            all_passed = True
            for check_id in CHECK_LABELS.keys():
                c = row.get(check_id, {})
                if isinstance(c, dict) and c.get("applicable", True) and not c.get("passed", True):
                    all_passed = False
                    break
            if all_passed:
                passed += 1
        rate = passed / max(n, 1)
        out.append(f"| {stratum} | {n} | {passed}/{n} ({fmt_pct(rate)}) |")

    return "\n".join(out) + "\n"


def section_worst_offenders(det: dict | None, n_worst: int = 10) -> str:
    if not det:
        return ""

    per_query = det.get("per_query", [])
    if not per_query:
        return ""

    # Sort by number of failed applicable checks (descending)
    def fail_count(q):
        n = 0
        for check_id in CHECK_LABELS.keys():
            c = q.get(check_id, {})
            if isinstance(c, dict) and c.get("applicable", True) and not c.get("passed", True):
                n += 1
        return n

    sorted_queries = sorted(per_query, key=lambda q: -fail_count(q))[:n_worst]
    sorted_queries = [q for q in sorted_queries if fail_count(q) > 0]

    if not sorted_queries:
        return "## Worst Offenders\n\nNo queries had failures across applicable checks.\n"

    out = [
        f"## Worst Offenders — Manual Review Queue\n",
        f"The {len(sorted_queries)} queries with the most failed checks. "
        f"Review these answers manually to decide if the system prompt needs tuning.\n",
        f"",
        f"| test_id | stratum | pattern | failed checks |",
        f"|---|---|---|---|",
    ]
    for q in sorted_queries:
        failed = []
        for check_id in CHECK_LABELS.keys():
            c = q.get(check_id, {})
            if isinstance(c, dict) and c.get("applicable", True) and not c.get("passed", True):
                failed.append(check_id)
        out.append(
            f"| {q.get('test_id', '?')} | {q.get('stratum', '?')} | "
            f"{q.get('pattern', '?')} | {', '.join(failed)} |"
        )
    return "\n".join(out) + "\n"


def section_limitations() -> str:
    return (
        "## Limitations — What We Don't Measure\n\n"
        "Honest scoping of what this evaluation suite does and doesn't tell us:\n\n"
        "**What we measure well:**\n"
        "- Whether facts in the answer are supported by retrieved data (Group A)\n"
        "- Whether structural / formatting requirements are met (Group B)\n"
        "- Whether business-rule signals are properly surfaced (Group C)\n"
        "- Whether internal data dimensions (settings, etc.) are consistent (Group D)\n\n"
        "**What we don't measure:**\n"
        "- *Subjective answer quality.* 'Could a real consumer act on this?' "
        "would require human evaluation. Out of scope for this iteration.\n"
        "- *Tone / clarity / consumer-friendliness.* The Group B checks verify "
        "format compliance but not whether the prose reads well.\n"
        "- *Completeness against an oracle answer.* We don't have hand-written "
        "ground-truth answers to compare against. The deterministic checks "
        "verify what's *in* the answer is correct, not whether something "
        "important was missed (modulo Group C, which catches missing rule signals).\n"
        "- *Latency under concurrent load.* Single-user latency is captured "
        "in run_meta.json but not stress-tested.\n\n"
        "**Why these are reasonable to defer:**\n"
        "- Subjective quality and tone are language-model dimensions; tuning "
        "them requires either an LLM judge (which we explicitly excluded for "
        "reproducibility) or human annotation (out of capstone scope).\n"
        "- Oracle-answer comparison requires hand-written reference answers, "
        "which is the most labor-intensive form of evaluation.\n"
    )


def section_summary(test_matrix_data, det) -> str:
    parts = ["## Headline Numbers\n"]

    if test_matrix_data:
        s = test_matrix_data.get("summary", {})
        parts.append(f"- **System tests:** {s.get('passed', '?')} / {s.get('total', '?')} passing")

    if det:
        agg = det.get("aggregate", {})
        n = agg.get("n_queries", 0)
        overall = agg.get("overall_clean_rate")
        overall_count = agg.get("overall_clean_count", 0)
        parts.append(f"- **Faithfulness (all-checks-pass):** {overall_count}/{n} queries ({fmt_pct(overall)})")

        # Highlight the most important individual checks
        chk = agg.get("checks", {})
        a1 = chk.get("A1_dollar_amounts", {}).get("rate")
        b1 = chk.get("B1_citation_present", {}).get("rate")
        b3 = chk.get("B3_forbidden", {}).get("rate")
        parts.append(f"- **Dollar-amount accuracy:** {fmt_pct(a1)} of $ amounts mentioned appear in retrieved data")
        parts.append(f"- **Citation compliance:** {fmt_pct(b1)} of answers cite a source")
        parts.append(f"- **Forbidden-token absence:** {fmt_pct(b3)} of answers free of NaN/sentinel leakage")

    return "\n".join(parts) + "\n"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, default="latest")
    parser.add_argument("--runs-root", type=str, default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--test-matrix-report", type=str,
                        default="tablegpt/reports/test_report_latest.json")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    run_dir = (runs_root / "eval_run_latest") if args.run == "latest" else (runs_root / args.run)
    run_dir = run_dir.resolve()

    if not run_dir.exists():
        print(f"✗ Run directory not found: {run_dir}")
        sys.exit(1)

    print("=" * 65)
    print(" PHASE 5 — REPORT BUILDER")
    print("=" * 65)
    print(f"  Run dir : {run_dir}")

    test_matrix_data = load_or_warn(Path(args.test_matrix_report), "test_matrix report")
    det              = load_or_warn(run_dir / "scores_deterministic.json", "deterministic scores")

    parts = [
        f"# Evaluation Report",
        f"",
        f"**Run ID:** {run_dir.name}  ",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"",
        f"---",
        f"",
        section_summary(test_matrix_data, det),
        f"---",
        f"",
        section_methodology(),
        f"---",
        f"",
        section_test_matrix(test_matrix_data),
        f"---",
        f"",
        section_layer2(det),
        f"---",
        f"",
        section_per_stratum(det),
        f"---",
        f"",
        section_worst_offenders(det),
        f"---",
        f"",
        section_limitations(),
    ]

    out_path = Path(args.out) if args.out else (run_dir / "eval_report.md")
    out_path.write_text("\n".join(parts))

    print(f"  ✓ Report written: {out_path}")
    print()
    print(f"  Preview:")
    print("  " + "─" * 60)
    for line in out_path.read_text().split("\n")[:30]:
        print(f"  {line}")
    print("  " + "─" * 60)


if __name__ == "__main__":
    main()
