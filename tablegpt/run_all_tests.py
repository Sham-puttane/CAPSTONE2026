"""
run_all_tests.py
================
Tests all 5 query patterns + key behavior rules against real parquet data.
Run from CAPSTONE/ root:
    python tablegpt/run_all_tests.py
"""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(__file__))

from answer_generator import AnswerGenerator

# ── Config ────────────────────────────────────────────────────────────────────
DATA = os.environ.get("MRF_DATA_DIR", "/home/sputtane/CAPSTONE/data")
SNAP = "/home/sputtane/.cache/huggingface/hub/models--tablegpt--TableGPT2-7B/snapshots/c0ef9cb136c28f3617d51e1900e474ffb780037c"

PRICES    = f"{DATA}/canonical_prices.parquet"
METADATA  = f"{DATA}/hospital_metadata.parquet"
PAYER_DIR = f"{DATA}/payer_directory.parquet"
CPT_MAP   = f"{DATA}/cpt_description_map_v2.json"

# ── Load once ─────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print(" Loading AnswerGenerator (model loads once, reused for all tests)")
print("="*65)

ag = AnswerGenerator(
    prices_path    = PRICES,
    metadata_path  = METADATA,
    payer_dir_path = PAYER_DIR,
    cpt_map_path   = CPT_MAP,
    model_path     = SNAP,
)

# ── Test definitions ──────────────────────────────────────────────────────────
TESTS = [
    {
        "id":       "TEST 1 — Single lookup (Rule 5: multiple prices)",
        "desc":     "Aetna rates for colonoscopy at Banner Desert — expect multiple plan prices",
        "code":     "45380",
        "question": "How much does Aetna pay for a colonoscopy with biopsy at Banner Desert?",
        "pattern":  "single_lookup",
        "hospital": "Banner Desert",
        "payer":    "Aetna",
    },
    {
        "id":       "TEST 2 — Cross-payer comparison",
        "desc":     "All payers for colonoscopy at Banner Desert — which is cheapest?",
        "code":     "45380",
        "question": "Which payer has the lowest rate for a colonoscopy with biopsy at Banner Desert Medical Center?",
        "pattern":  "cross_payer",
        "hospital": "Banner Desert",
        "payer":    None,
    },
    {
        "id":       "TEST 3 — Cash/self-pay price",
        "desc":     "Uninsured patient asking out-of-pocket cost",
        "code":     "45380",
        "question": "What is the cash price for a colonoscopy at Flagstaff Medical Center if I have no insurance?",
        "pattern":  "cash_price",
        "hospital": "Flagstaff",
        "payer":    None,
    },
    {
        "id":       "TEST 4 — Zero results / Rule 3 fallback",
        "desc":     "Payer that does not exist at this hospital — expect fallback suggestions",
        "code":     "45380",
        "question": "What does FakePayer Insurance pay for a colonoscopy at Banner Desert?",
        "pattern":  "single_lookup",
        "hospital": "Banner Desert",
        "payer":    "FakePayer",
    },
    {
        "id":       "TEST 5 — Payer overview",
        "desc":     "Which insurance companies have rates at Yuma Regional?",
        "code":     "N/A",
        "question": "Which insurance companies have published rates at Yuma Regional Medical Center?",
        "pattern":  "payer_overview",
        "hospital": "Yuma Regional",
        "payer":    None,
    },
]

# ── Run all tests ─────────────────────────────────────────────────────────────
results = []
total_start = time.time()

for t in TESTS:
    print("\n" + "="*65)
    print(f" {t['id']}")
    print(f" {t['desc']}")
    print("="*65)

    r = ag.answer(
        code          = t["code"],
        user_question = t["question"],
        query_pattern = t["pattern"],
        hospital      = t["hospital"],
        payer         = t["payer"],
    )

    print(f"\nANSWER:\n{r.answer}")
    print(f"\n{'─'*40}")
    print(f"  Price rows    : {r.price_row_count}")
    print(f"  Rules fired   : {r.rules_fired if r.rules_fired else 'none'}")
    print(f"  SQL latency   : {r.latency_sql_ms:.0f} ms")
    print(f"  LLM latency   : {r.latency_llm_ms:.0f} ms")
    if r.error:
        print(f"  ERROR         : {r.error}")

    results.append(r)

# ── Summary ───────────────────────────────────────────────────────────────────
total_elapsed = time.time() - total_start

print("\n" + "="*65)
print(" SUMMARY")
print("="*65)
print(f"  Total time      : {total_elapsed:.1f}s")
print(f"  Avg SQL latency : {sum(r.latency_sql_ms for r in results)/len(results):.0f} ms")
print(f"  Avg LLM latency : {sum(r.latency_llm_ms for r in results)/len(results):.0f} ms")
print()

labels = [t["id"].split("—")[0].strip() for t in TESTS]
for label, r in zip(labels, results):
    status = "ERROR" if r.error else "OK"
    rules  = ", ".join(r.rules_fired) if r.rules_fired else "none"
    print(f"  {label:<12} {status:<8} rows={r.price_row_count:<4} rules={rules}")

print()
