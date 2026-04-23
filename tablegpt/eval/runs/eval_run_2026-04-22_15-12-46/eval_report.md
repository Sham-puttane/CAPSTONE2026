# Evaluation Report

**Run ID:** eval_run_2026-04-22_15-12-46  
**Generated:** 2026-04-22 15:26

---

## Headline Numbers

- **System tests:** 47 / 48 passing
- **Faithfulness (all-checks-pass):** 6/83 queries (7.2%)
- **Dollar-amount accuracy:** 96.4% of $ amounts mentioned appear in retrieved data
- **Citation compliance:** 72.3% of answers cite a source
- **Forbidden-token absence:** 98.8% of answers free of NaN/sentinel leakage

---

## Methodology

We evaluate the QA pipeline using a **Deterministic Faithfulness Suite** designed for exact-retrieval QA systems. Unlike LLM-judged frameworks (RAGAS, TruLens), every check has a binary pass/fail rule grounded in the retrieved data — no judge model variance, fully reproducible.

**Why deterministic instead of LLM-judged:**

Our retrieval is exact SQL match (DuckDB on parquet), not approximate vector search. This means we have ground truth for every fact the model could legitimately cite — every dollar amount, hospital name, payer name, CPT code, and plan name in the answer either appears in the retrieved DataFrames or doesn't. An LLM judge reading prose can wave through 'approximately correct' (e.g., $487 when data shows $485); deterministic checks catch these 100% of the time.

This approach is also a better fit for our local-only deployment: no API keys, no judge model VRAM cost, no judge model variance to caveat.

**Two evaluation layers:**

- **Layer 1 — System Correctness**: deterministic tests verifying the pipeline returns the right rows, rules fire when expected, and 6.3 fallback behavior triggers correctly. (`test_matrix.py`)
- **Layer 2 — Answer Faithfulness**: 16 deterministic checks across four groups verifying every claim in the model's prose answer is supported by the retrieved data. (`score_deterministic.py`)

---

## Layer 1 — System Correctness (test_matrix.py)

Deterministic tests across 5 query patterns × 8 rule interactions × input integrity × non-functional checks.

| Metric | Value |
|---|---|
| Total cells | 48 |
| Passed | 47 |
| Failed | 0 |
| Skipped | 1 |
| Runtime | 304.8 s |

---

## Layer 2 — Deterministic Faithfulness

**N = 83 queries** evaluated across 16 deterministic checks.

**Headline metric:** 7.2% (6/83) of queries pass *all applicable checks*.


### Per-check pass rates

| Check | Applicable | Passed | Rate |
|---|---|---|---|
| **FACT VERIFICATION (do claims in the answer appear in retrieved data?)** |  |  |  |
| A1. Dollar amounts match data | 83 | 80 | 96.4% |
| A2. Hospital names match data | 83 | 53 | 63.9% |
| A3. Payer names match data | 83 | 65 | 78.3% |
| A4. Plan names match data | 56 | 48 | 85.7% |
| A5. CPT code matches queried code | 78 | 62 | 79.5% |
| A6. Price ranges match data min/max | 3 | 3 | 100.0% |
| A7. Numeric counts match data | 5 | 1 | 20.0% |
| **STRUCTURAL COMPLIANCE (does the answer follow required format?)** |  |  |  |
| B1. Citation present (Source: ...) | 83 | 60 | 72.3% |
| B2. Cited file matches data | 0 | 0 | — |
| B3. No forbidden tokens (NaN, sentinels) | 83 | 82 | 98.8% |
| B4. Canonical CMS name used | 78 | 45 | 57.7% |
| **RULE-DRIVEN BEHAVIOR (does the answer reflect the rules that fired?)** |  |  |  |
| C1. Rule signatures present when fired | 66 | 31 | 47.0% |
| C2. Tier 1 fallback names alternative payer | 10 | 9 | 90.0% |
| C3. Tier 2 fallback names alternative hospital | 25 | 22 | 88.0% |
| C4. Empty-state appropriate (hospital not in dataset) | 0 | 0 | — |
| **DATA CONSISTENCY (does the answer match data dimensions like setting?)** |  |  |  |
| D1. Setting (in/out-patient) consistent with data | 56 | 55 | 98.2% |

### How to read this table

- **Applicable**: how many of the N queries the check applies to. Some checks (e.g., A6 price ranges) only apply when the answer mentions ranges. Some (e.g., C2 Tier 1 fallback) only apply when the fallback fires.

- **Passed**: how many applicable queries the check passed.

- **Rate**: passed / applicable. 100% means perfect faithfulness on this dimension across all queries the check could evaluate.


---

## Per-Stratum Breakdown

Different query strata stress different parts of the pipeline. Adversarial strata (E6-E9) intentionally trigger edge cases and tend to score differently than happy-path queries.


| Stratum | N | All-checks-pass rate |
|---|---|---|
| adversarial_no_negotiated | 5 | 1/5 (20.0%) |
| adversarial_rule1_or_8 | 5 | 0/5 (0.0%) |
| adversarial_wrong_code | 10 | 2/10 (20.0%) |
| adversarial_wrong_payer | 10 | 0/10 (0.0%) |
| cash_price | 9 | 2/9 (22.2%) |
| cross_hospital | 7 | 0/7 (0.0%) |
| cross_payer | 13 | 1/13 (7.7%) |
| payer_overview | 5 | 0/5 (0.0%) |
| single_payer_happy | 19 | 0/19 (0.0%) |

---

## Worst Offenders — Manual Review Queue

The 10 queries with the most failed checks. Review these answers manually to decide if the system prompt needs tuning.


| test_id | stratum | pattern | failed checks |
|---|---|---|---|
| E6_03 | adversarial_wrong_payer | single_lookup | A1_dollar_amounts, A2_hospital_names, A4_plan_names, B1_citation_present, B4_canonical_name |
| E8_03 | adversarial_rule1_or_8 | cross_payer | A1_dollar_amounts, A2_hospital_names, A3_payer_names, B1_citation_present, C1_rule_signatures |
| E2_06 | cross_payer | cross_payer | A2_hospital_names, A4_plan_names, B1_citation_present, C1_rule_signatures |
| E2_07 | cross_payer | cross_payer | A2_hospital_names, A3_payer_names, A4_plan_names, B1_citation_present |
| E2_12 | cross_payer | cross_payer | A2_hospital_names, A5_cpt_code, B4_canonical_name, C1_rule_signatures |
| E3_04 | cross_hospital | cross_hospital | A3_payer_names, A5_cpt_code, B4_canonical_name, C1_rule_signatures |
| E7_02 | adversarial_wrong_code | cross_payer | A1_dollar_amounts, A2_hospital_names, B1_citation_present, B4_canonical_name |
| E8_02 | adversarial_rule1_or_8 | cross_payer | A2_hospital_names, A3_payer_names, B1_citation_present, C1_rule_signatures |
| E1_02 | single_payer_happy | single_lookup | A5_cpt_code, B1_citation_present, C1_rule_signatures |
| E1_03 | single_payer_happy | single_lookup | A2_hospital_names, A3_payer_names, A5_cpt_code |

---

## Limitations — What We Don't Measure

Honest scoping of what this evaluation suite does and doesn't tell us:

**What we measure well:**
- Whether facts in the answer are supported by retrieved data (Group A)
- Whether structural / formatting requirements are met (Group B)
- Whether business-rule signals are properly surfaced (Group C)
- Whether internal data dimensions (settings, etc.) are consistent (Group D)

**What we don't measure:**
- *Subjective answer quality.* 'Could a real consumer act on this?' would require human evaluation. Out of scope for this iteration.
- *Tone / clarity / consumer-friendliness.* The Group B checks verify format compliance but not whether the prose reads well.
- *Completeness against an oracle answer.* We don't have hand-written ground-truth answers to compare against. The deterministic checks verify what's *in* the answer is correct, not whether something important was missed (modulo Group C, which catches missing rule signals).
- *Latency under concurrent load.* Single-user latency is captured in run_meta.json but not stress-tested.

**Why these are reasonable to defer:**
- Subjective quality and tone are language-model dimensions; tuning them requires either an LLM judge (which we explicitly excluded for reproducibility) or human annotation (out of capstone scope).
- Oracle-answer comparison requires hand-written reference answers, which is the most labor-intensive form of evaluation.
