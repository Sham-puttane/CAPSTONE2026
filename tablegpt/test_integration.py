"""
test_integration.py
===================
Integration tests for the full Steps 2+3+4 pipeline.
Run from CAPSTONE/ root:
    python tablegpt/test_integration.py
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd

# ── Path setup ────────────────────────────────────────────────────────────────
# Add tablegpt/ to sys.path so system_prompt and answer_generator resolve
# correctly regardless of where Python is invoked from.
TABLEGPT_DIR = Path(__file__).parent.resolve()
CAPSTONE_DIR = TABLEGPT_DIR.parent.resolve()
for p in [str(TABLEGPT_DIR), str(CAPSTONE_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from answer_generator import AnswerGenerator, _validate_intent, _PATTERN_ALIASES

DATA_DIR = Path(os.environ.get("MRF_DATA_DIR", "/home/sputtane/CAPSTONE/data"))
MODEL_PATH = (
    "/home/sputtane/.cache/huggingface/hub/"
    "models--tablegpt--TableGPT2-7B/snapshots/"
    "c0ef9cb136c28f3617d51e1900e474ffb780037c"
)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Validation tests (no model needed, runs instantly)
# ─────────────────────────────────────────────────────────────────────────────

def run_validation_tests():
    print("\n" + "="*65)
    print(" SECTION 1 — Validation tests (no model required)")
    print("="*65)
    passed = 0
    failed = 0

    def check(label, condition, detail=""):
        nonlocal passed, failed
        if condition:
            print(f"  PASS  {label}")
            passed += 1
        else:
            print(f"  FAIL  {label}" + (f" — {detail}" if detail else ""))
            failed += 1

    # Pattern alias translation
    check("Ananya 'cross_payer_comparison'    -> 'cross_payer'",
          _PATTERN_ALIASES.get("cross_payer_comparison") == "cross_payer")
    check("Ananya 'cross_hospital_comparison' -> 'cross_hospital'",
          _PATTERN_ALIASES.get("cross_hospital_comparison") == "cross_hospital")
    check("Ananya 'cash_price_lookup'         -> 'cash_price'",
          _PATTERN_ALIASES.get("cash_price_lookup") == "cash_price")
    check("Our 'single_lookup'  passes through",
          _PATTERN_ALIASES.get("single_lookup") == "single_lookup")
    check("Our 'payer_overview' passes through",
          _PATTERN_ALIASES.get("payer_overview") == "payer_overview")

    # Required field validation
    try:
        _validate_intent("single_lookup", code="45380", hospital="Banner", payer=None)
        check("single_lookup missing payer raises ValueError", False, "no error raised")
    except ValueError:
        check("single_lookup missing payer raises ValueError", True)

    try:
        _validate_intent("cross_payer_comparison", code=None, hospital="Banner", payer=None)
        check("cross_payer_comparison missing code raises ValueError", False, "no error raised")
    except ValueError:
        check("cross_payer_comparison missing code raises ValueError", True)

    try:
        _validate_intent("payer_overview", code=None, hospital=None, payer=None)
        check("payer_overview missing hospital raises ValueError", False, "no error raised")
    except ValueError:
        check("payer_overview missing hospital raises ValueError", True)

    # Empty string -> None
    try:
        _validate_intent("single_lookup", code="45380", hospital="Banner", payer="")
        check("empty string payer raises ValueError", False, "no error raised")
    except ValueError:
        check("empty string payer raises ValueError", True)

    # Unknown pattern
    try:
        _validate_intent("invalid_pattern", code="45380", hospital="Banner", payer="Aetna")
        check("unknown pattern raises ValueError", False, "no error raised")
    except ValueError:
        check("unknown pattern raises ValueError", True)

    # Valid translation
    pattern, c, h, p = _validate_intent(
        "cross_payer_comparison", code="45380", hospital="Banner Desert", payer=None
    )
    check("cross_payer_comparison -> cross_payer",
          pattern == "cross_payer", f"got '{pattern}'")
    check("code preserved", c == "45380", f"got '{c}'")
    check("hospital preserved", h == "Banner Desert", f"got '{h}'")
    check("payer None passes through", p is None, f"got '{p}'")

    print(f"\n  {passed} passed, {failed} failed")
    return failed == 0


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Pipeline tests (model required)
# ─────────────────────────────────────────────────────────────────────────────

PIPELINE_TESTS = [
    {
        "id":           "TEST 1 — Single lookup, our pattern name",
        "desc":         "Aetna colonoscopy at Banner Desert",
        "inputs": {
            "code":          "45380",
            "user_question": "How much does Aetna pay for colonoscopy at Banner Desert?",
            "query_pattern": "single_lookup",
            "hospital":      "Banner Desert",
            "payer":         "Aetna",
        },
        "expect_rows": "any",
        "expect_rule": None,
    },
    {
        "id":           "TEST 2 — Cross-payer, Ananya's name",
        "desc":         "All payers for colonoscopy at Banner Desert",
        "inputs": {
            "code":          "45380",
            "user_question": "Which payer has the lowest rate for colonoscopy at Banner Desert?",
            "query_pattern": "cross_payer_comparison",
            "hospital":      "Banner Desert",
            "payer":         None,
        },
        "expect_rows": "any",
        "expect_rule": None,
    },
    {
        "id":           "TEST 3 — Cross-hospital, Ananya's name",
        "desc":         "Aetna colonoscopy across all hospitals",
        "inputs": {
            "code":          "45380",
            "user_question": "Which hospital has the lowest Aetna rate for colonoscopy?",
            "query_pattern": "cross_hospital_comparison",
            "hospital":      None,
            "payer":         "Aetna",
        },
        "expect_rows": "any",
        "expect_rule": None,
    },
    {
        "id":           "TEST 4 — Cash price, Ananya's name",
        "desc":         "Cash price at Flagstaff (expect zero rows — hospital has no data)",
        "inputs": {
            "code":          "45380",
            "user_question": "What is the self-pay cash price for a colonoscopy at Flagstaff?",
            "query_pattern": "cash_price_lookup",
            "hospital":      "Flagstaff",
            "payer":         None,
        },
        "expect_rows": "zero",
        "expect_rule": "RULE_3_ZERO_RESULTS",
    },
    {
        "id":           "TEST 5 — Payer overview",
        "desc":         "All payers at Yuma Regional",
        "inputs": {
            "code":          None,
            "user_question": "Which insurance companies have published rates at Yuma Regional?",
            "query_pattern": "payer_overview",
            "hospital":      "Yuma Regional",
            "payer":         None,
        },
        "expect_rows": "zero",
        "expect_rule": None,
    },
    {
        "id":           "TEST 6 — Zero results fallback",
        "desc":         "FakePayer at Banner Desert — expect alternative suggestions",
        "inputs": {
            "code":          "45380",
            "user_question": "What does FakePayer pay for colonoscopy at Banner Desert?",
            "query_pattern": "single_lookup",
            "hospital":      "Banner Desert",
            "payer":         "FakePayer",
        },
        "expect_rows": "zero",
        "expect_rule": "RULE_3_ZERO_RESULTS",
    },
]


def run_pipeline_tests(ag: AnswerGenerator):
    print("\n" + "="*65)
    print(" SECTION 2 — Pipeline tests (model + real data)")
    print("="*65)

    results = []
    total_start = time.time()

    for t in PIPELINE_TESTS:
        print(f"\n{'─'*65}")
        print(f" {t['id']}")
        print(f" {t['desc']}")

        r = ag.answer(**t["inputs"])

        row_ok = (
            (t["expect_rows"] == "any"  and r.price_row_count >= 0) or
            (t["expect_rows"] == "zero" and r.price_row_count == 0) or
            (isinstance(t["expect_rows"], int) and r.price_row_count >= t["expect_rows"])
        )
        rule_ok = (
            t["expect_rule"] is None or
            t["expect_rule"] in r.rules_fired
        )
        status = "PASS" if (row_ok and rule_ok and not r.error) else "FAIL"

        print(f"\n  Status        : {status}")
        print(f"  Pattern used  : {r.query_pattern}")
        print(f"  Question sent : {r.full_question}")
        print(f"  Price rows    : {r.price_row_count}")
        print(f"  Rules fired   : {r.rules_fired if r.rules_fired else 'none'}")
        print(f"\n  ┌─────────────────────────────────┐")
        print(f"  │ Timing breakdown                │")
        print(f"  │ DuckDB query : {r.latency_sql_ms:>7.0f} ms        │")
        print(f"  │ TableGPT2   : {r.latency_llm_ms:>7.0f} ms        │")
        print(f"  │ Total       : {r.latency_sql_ms + r.latency_llm_ms:>7.0f} ms        │")
        print(f"  └─────────────────────────────────┘")

        if r.error:
            print(f"\n  ERROR: {r.error}")

        # Price table
        if r.price_table is not None and not r.price_table.empty:
            print(f"\n  PRICE TABLE:")
            pd.set_option("display.max_columns", None)
            pd.set_option("display.width", 140)
            pd.set_option("display.max_colwidth", 25)
            for line in r.price_table.to_string(index=False).split("\n"):
                print(f"    {line}")

        # Full answer
        print(f"\n  ANSWER:\n")
        for line in r.answer.split("\n"):
            print(f"    {line}")

        results.append((t["id"], status, r))

    total = time.time() - total_start

    # Summary
    print("\n" + "="*65)
    print(" SUMMARY")
    print("="*65)
    print(f"  Total time : {total:.1f}s\n")
    print(f"  {'Test':<12} {'Status':<8} {'Rows':<6} {'SQL ms':<10} {'LLM ms':<10} Rules")
    print(f"  {'─'*12} {'─'*8} {'─'*6} {'─'*10} {'─'*10} {'─'*30}")
    for label, status, r in results:
        short = label.split("—")[0].strip()
        rules = ", ".join(r.rules_fired) if r.rules_fired else "none"
        print(
            f"  {short:<12} {status:<8} {r.price_row_count:<6} "
            f"{r.latency_sql_ms:<10.0f} {r.latency_llm_ms:<10.0f} {rules}"
        )

    passed = sum(1 for _, s, _ in results if s == "PASS")
    failed  = len(results) - passed
    print(f"\n  {passed}/{len(results)} passed")
    return failed == 0

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — Extended tests with different CPT codes
# ─────────────────────────────────────────────────────────────────────────────

EXTENDED_TESTS = [
    {
        "id":           "TEST 7 — MRI brain with contrast (CPT 70553)",
        "desc":         "Single lookup — tests a high-cost imaging procedure",
        "inputs": {
            "code":          "70553",
            "user_question": "How much does UnitedHealthcare pay for an MRI of the brain with contrast at HonorHealth Scottsdale Shea?",
            "query_pattern": "single_lookup",
            "hospital":      "HonorHealth Scottsdale Shea",
            "payer":         "UnitedHealthcare",
        },
        "expect_rows": "any",
        "expect_rule": None,
    },
    {
        "id":           "TEST 8 — Hip replacement (CPT 27130) cross-payer",
        "desc":         "Cross-payer on a major surgical procedure — tests Rule 8 extreme variation",
        "inputs": {
            "code":          "27130",
            "user_question": "Which payer has the lowest rate for total hip replacement at Banner Desert?",
            "query_pattern": "cross_payer_comparison",
            "hospital":      "Banner Desert",
            "payer":         None,
        },
        "expect_rows": "any",
        "expect_rule": None,
    },
    {
        "id":           "TEST 9 — Emergency room visit (CPT 99285) cash price",
        "desc":         "Self-pay price for highest-level ER visit",
        "inputs": {
            "code":          "99285",
            "user_question": "What is the self-pay cash price for an emergency room visit at Mayo Clinic Phoenix?",
            "query_pattern": "cash_price_lookup",
            "hospital":      "Mayo",
            "payer":         None,
        },
        "expect_rows": "any",
        "expect_rule": None,
    },
    {
        "id":           "TEST 10 — Mammogram (CPT 77067) cross-hospital",
        "desc":         "Cross-hospital on a common screening procedure — tests cost variation across AZ",
        "inputs": {
            "code":          "77067",
            "user_question": "Which Arizona hospital has the lowest Cigna rate for a screening mammogram?",
            "query_pattern": "cross_hospital_comparison",
            "hospital":      None,
            "payer":         "Cigna",
        },
        "expect_rows": "any",
        "expect_rule": None,
    },
    {
        "id":           "TEST 11 — C-section (CPT 59510) Rule 7 test",
        "desc":         "Hospital that may only publish gross/cash — tests Rule 7 no-negotiated-rates",
        "inputs": {
            "code":          "59510",
            "user_question": "What does Blue Cross Blue Shield pay for a C-section at Yuma Regional?",
            "query_pattern": "single_lookup",
            "hospital":      "Yuma Regional",
            "payer":         "Blue Cross",
        },
        "expect_rows": "any",
        "expect_rule": None,
    },
    {
        "id":           "TEST 12 — Knee arthroscopy (CPT 29881) Rule 1 hunt",
        "desc":         "Cross-payer hunt for neg_exceeds_gross rows — tests Rule 1 flagging",
        "inputs": {
            "code":          "29881",
            "user_question": "What do all payers pay for knee arthroscopy at Flagstaff Medical Center?",
            "query_pattern": "cross_payer_comparison",
            "hospital":      "Flagstaff",
            "payer":         None,
        },
        "expect_rows": "any",
        "expect_rule": None,
    },
]


def run_extended_tests(ag: AnswerGenerator):
    print("\n" + "="*65)
    print(" SECTION 3 — Extended tests (different CPT codes)")
    print("="*65)

    results = []
    total_start = time.time()

    for t in EXTENDED_TESTS:
        print(f"\n{'─'*65}")
        print(f" {t['id']}")
        print(f" {t['desc']}")

        r = ag.answer(**t["inputs"])

        row_ok = (
            (t["expect_rows"] == "any"  and r.price_row_count >= 0) or
            (t["expect_rows"] == "zero" and r.price_row_count == 0) or
            (isinstance(t["expect_rows"], int) and r.price_row_count >= t["expect_rows"])
        )
        rule_ok = (
            t["expect_rule"] is None or
            t["expect_rule"] in r.rules_fired
        )
        status = "PASS" if (row_ok and rule_ok and not r.error) else "FAIL"

        print(f"\n  Status        : {status}")
        print(f"  Pattern used  : {r.query_pattern}")
        print(f"  Price rows    : {r.price_row_count}")
        print(f"  Rules fired   : {r.rules_fired if r.rules_fired else 'none'}")
        print(f"\n  ┌─────────────────────────────────┐")
        print(f"  │ Timing breakdown                │")
        print(f"  │ DuckDB query : {r.latency_sql_ms:>7.0f} ms        │")
        print(f"  │ TableGPT2   : {r.latency_llm_ms:>7.0f} ms        │")
        print(f"  │ Total       : {r.latency_sql_ms + r.latency_llm_ms:>7.0f} ms        │")
        print(f"  └─────────────────────────────────┘")

        if r.error:
            print(f"\n  ERROR: {r.error}")

        if r.price_table is not None and not r.price_table.empty:
            print(f"\n  PRICE TABLE:")
            pd.set_option("display.max_columns", None)
            pd.set_option("display.width", 140)
            pd.set_option("display.max_colwidth", 25)
            for line in r.price_table.to_string(index=False).split("\n"):
                print(f"    {line}")

        print(f"\n  ANSWER:\n")
        for line in r.answer.split("\n"):
            print(f"    {line}")

        results.append((t["id"], status, r))

    total = time.time() - total_start

    print("\n" + "="*65)
    print(" EXTENDED SUMMARY")
    print("="*65)
    print(f"  Total time : {total:.1f}s\n")
    print(f"  {'Test':<12} {'Status':<8} {'Rows':<6} {'SQL ms':<10} {'LLM ms':<10} Rules")
    print(f"  {'─'*12} {'─'*8} {'─'*6} {'─'*10} {'─'*10} {'─'*35}")
    for label, status, r in results:
        short = label.split("—")[0].strip()
        rules = ", ".join(r.rules_fired) if r.rules_fired else "none"
        print(
            f"  {short:<12} {status:<8} {r.price_row_count:<6} "
            f"{r.latency_sql_ms:<10.0f} {r.latency_llm_ms:<10.0f} {rules}"
        )
    passed = sum(1 for _, s, _ in results if s == "PASS")
    print(f"\n  {passed}/{len(results)} passed")
    return (sum(1 for _, s, _ in results if s == "PASS")) == len(results)
# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*65)
    print(" Integration test — Decoding Hospital Bills")
    print(" Tests Ananya's SQL + TableGPT2 pipeline")
    print("="*65)

    section1_ok = run_validation_tests()
    if not section1_ok:
        print("\n  Section 1 failed — fix before loading model.")
        sys.exit(1)

    print("\n Loading AnswerGenerator (model loads once for all tests)...")
    ag = AnswerGenerator(model_path=MODEL_PATH)

    section2_ok = run_pipeline_tests(ag)
    section3_ok = run_extended_tests(ag)

    total_ok = section1_ok and section2_ok and section3_ok
    print(f"\n{'='*65}")
    print(f" FINAL: Section 1: {'PASS' if section1_ok else 'FAIL'} | "
          f"Section 2: {'PASS' if section2_ok else 'FAIL'} | "
          f"Section 3: {'PASS' if section3_ok else 'FAIL'}")
    print(f"{'='*65}")
    sys.exit(0 if total_ok else 1)


