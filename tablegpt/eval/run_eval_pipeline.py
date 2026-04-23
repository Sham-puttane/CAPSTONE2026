"""
run_eval_pipeline.py
====================
Phase 2 of the eval pipeline.

Reads eval_queries.jsonl (from Phase 1) and runs every query through the real
AnswerGenerator. Saves all results — answer text, raw DataFrames, rules fired,
6.3 fallback tables — to a timestamped run directory.

This is the "data collection" step. Phases 3, 4, 5 score what comes out of here.

Output structure (per run):
    tablegpt/eval/runs/eval_run_<timestamp>/
        ├── run_meta.json           # eval set hash, model path, runtime stats
        ├── results.jsonl           # one line per query: full AnswerResult metadata
        ├── answers.jsonl           # one line per query: just answer text
        └── tables/
            ├── E1_01_price_rows.parquet
            ├── E1_01_metadata.parquet
            ├── E1_01_payer_dir.parquet
            ├── E6_03_same_hospital_other_payers.parquet  (Tier 1 hits)
            ├── E7_05_other_hospitals.parquet              (Tier 2 hits)
            └── ...

Usage:
    python tablegpt/eval/run_eval_pipeline.py
    python tablegpt/eval/run_eval_pipeline.py --queries my_queries.jsonl --limit 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── Path setup so we can import answer_generator ─────────────────────────────
TABLEGPT_DIR = Path(__file__).parent.parent.resolve()   # .../tablegpt/
CAPSTONE_DIR = TABLEGPT_DIR.parent.resolve()            # .../CAPSTONE/
for p in [str(TABLEGPT_DIR), str(CAPSTONE_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from answer_generator import AnswerGenerator

DATA_DIR = Path(os.environ.get("MRF_DATA_DIR", "/home/sputtane/CAPSTONE/data"))
MODEL_PATH = (
    "/home/sputtane/.cache/huggingface/hub/"
    "models--tablegpt--TableGPT2-7B/snapshots/"
    "c0ef9cb136c28f3617d51e1900e474ffb780037c"
)

DEFAULT_EVAL_QUERIES = TABLEGPT_DIR / "eval" / "eval_queries.jsonl"
DEFAULT_RUNS_ROOT    = TABLEGPT_DIR / "eval" / "runs"


def _safe_to_parquet(df: pd.DataFrame, path) -> None:
    """
    Write a DataFrame to parquet, normalizing mixed-type object columns first.

    Background: AnswerGenerator's _format_display_table() produces DataFrames
    where nullable-bool columns (neg_exceeds_gross / "Rate > gross?") are cast
    to object dtype with a mix of True, False, and the string "—" for NULL.
    PyArrow refuses to write such columns — it tries to infer a single type.

    Fix: for every object-dtype column, cast every value to str. Downstream
    scorers don't care whether "Rate > gross?" is a real bool or a string.
    """
    if df is None or df.empty:
        return
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            # Stringify every non-null value. pd.NA / NaN become the literal
            # '—' that _format_display_table already uses for display.
            df[col] = df[col].astype(str).where(df[col].notna(), "—")
    df.to_parquet(path)


# ─────────────────────────────────────────────────────────────────────────────
# RUN ONE QUERY THROUGH THE PIPELINE
# Mirrors viz_capture.capture_one() — saves all DataFrames + answer + metadata.
# ─────────────────────────────────────────────────────────────────────────────
def run_one(ag: AnswerGenerator, spec: dict, tables_dir: Path) -> tuple[dict, str]:
    """
    Execute one eval query. Save all DataFrames to parquet.

    Returns a (result_summary, answer_text) tuple. result_summary is JSON-safe.
    """
    test_id = spec["test_id"]
    # answer() expects: code, user_question, query_pattern, hospital, payer
    inputs = {
        "code":          spec.get("code"),
        "user_question": spec["user_question"],
        "query_pattern": spec["query_pattern"],
        "hospital":      spec.get("hospital"),
        "payer":         spec.get("payer"),
    }

    t0 = time.time()
    result = ag.answer(**inputs)
    elapsed = time.time() - t0

    canonical_pattern = result.query_pattern

    # Save the price_table — for payer_overview, name it differently to make the
    # downstream scorers' life easier (they need to know it's not real prices).
    #
    # IMPORTANT: for non-payer_overview patterns, we save the RAW price_rows
    # (from _execute_and_gather — includes source_file and numeric columns)
    # as {tid}_price_rows.parquet. This is what the deterministic scorer needs.
    # The pretty display-formatted version is saved separately as
    # {tid}_price_table_display.parquet for UI debugging / inspection.
    if canonical_pattern == "payer_overview":
        if result.price_table is not None and not result.price_table.empty:
            _safe_to_parquet(result.price_table, tables_dir / f"{test_id}_payer_overview.parquet")
    else:
        # Re-pull raw data so scorers see source_file + numeric columns,
        # not the display-formatted strings.
        try:
            raw_price_rows, meta, pdir, _ = ag._execute_and_gather(
                canonical_pattern,
                result.cpt_code if result.cpt_code != "N/A" else None,
                inputs.get("hospital"),
                inputs.get("payer"),
            )
            if not raw_price_rows.empty:
                _safe_to_parquet(raw_price_rows, tables_dir / f"{test_id}_price_rows.parquet")
            if not meta.empty:
                _safe_to_parquet(meta, tables_dir / f"{test_id}_metadata.parquet")
            if not pdir.empty:
                _safe_to_parquet(pdir, tables_dir / f"{test_id}_payer_dir.parquet")
        except Exception as e:
            print(f"    ⚠ {test_id}: re-pull failed — {e}")
            # Fallback: save the display table so downstream doesn't crash completely
            if result.price_table is not None and not result.price_table.empty:
                _safe_to_parquet(result.price_table, tables_dir / f"{test_id}_price_rows.parquet")

        # Also save the formatted display table (for UI inspection / debugging)
        if result.price_table is not None and not result.price_table.empty:
            _safe_to_parquet(result.price_table, tables_dir / f"{test_id}_price_table_display.parquet")

    # 6.3 fallback DataFrames — critical for scoring Tier 1/2 behavior
    if result.same_hospital_other_payers is not None and not result.same_hospital_other_payers.empty:
        _safe_to_parquet(
            result.same_hospital_other_payers,
            tables_dir / f"{test_id}_same_hospital_other_payers.parquet"
        )
    if result.other_hospitals is not None and not result.other_hospitals.empty:
        _safe_to_parquet(
            result.other_hospitals,
            tables_dir / f"{test_id}_other_hospitals.parquet"
        )

    summary = {
        "test_id":             test_id,
        "stratum":             spec.get("stratum"),
        "pattern":             canonical_pattern,
        "code":                result.cpt_code,
        "canonical_name":      result.canonical_name,
        "hospital":            inputs.get("hospital"),
        "payer":               inputs.get("payer"),
        "user_question":       inputs.get("user_question"),
        "price_row_count":     result.price_row_count,
        "rules_fired":         result.rules_fired,
        "hospital_in_dataset": result.hospital_in_dataset,
        "fallback_appended":   result.fallback_appended,
        "has_tier1": (
            result.same_hospital_other_payers is not None
            and not result.same_hospital_other_payers.empty
        ),
        "has_tier2": (
            result.other_hospitals is not None
            and not result.other_hospitals.empty
        ),
        "answer_length_chars": len(result.answer or ""),
        "latency_sql_ms":      result.latency_sql_ms,
        "latency_llm_ms":      result.latency_llm_ms,
        "total_elapsed_s":     round(elapsed, 1),
        "error":               result.error,
        # Carry forward the spec's expectations for the scorers
        "spec_expectations": {
            k: v for k, v in spec.items()
            if k.startswith("expected_")
        },
    }
    return summary, result.answer or ""


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=str, default=str(DEFAULT_EVAL_QUERIES),
                        help="Path to eval_queries.jsonl")
    parser.add_argument("--out-root", type=str, default=str(DEFAULT_RUNS_ROOT),
                        help="Root dir for run outputs (a timestamped subdir is created)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap number of queries (useful for debugging)")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH,
                        help="Path to TableGPT2 model")
    args = parser.parse_args()

    print("=" * 65)
    print(" PHASE 2 — EVAL PIPELINE RUN")
    print("=" * 65)

    # Load queries
    queries_path = Path(args.queries)
    if not queries_path.exists():
        print(f"  ✗ Queries file not found: {queries_path}")
        print(f"    Run Phase 1 first: python tablegpt/eval/generate_eval_set.py")
        sys.exit(1)

    with open(queries_path) as f:
        queries = [json.loads(line) for line in f]

    if args.limit:
        queries = queries[:args.limit]
        print(f"  ⚠ LIMIT applied: only running first {args.limit} queries")

    print(f"  Queries  : {len(queries)} from {queries_path}")
    print(f"  Model    : {args.model_path}")

    # Set up run directory
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(args.out_root) / f"eval_run_{run_id}"
    tables_dir = run_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Output   : {run_dir}")
    print()

    # Load the model (one-time, ~4 sec on A100)
    print("  Loading TableGPT2...")
    ag = AnswerGenerator(model_path=args.model_path)
    print("  ✓ Model loaded.")
    print()

    # Run every query, save everything
    summary_rows: list[dict] = []
    answers_path = run_dir / "answers.jsonl"
    results_path = run_dir / "results.jsonl"
    t_start = time.time()
    failed_count = 0

    with open(answers_path, "w") as ans_fh, open(results_path, "w") as res_fh:
        for i, spec in enumerate(queries, 1):
            test_id = spec["test_id"]
            stratum = spec.get("stratum", "?")
            print(f"  [{i:>3}/{len(queries)}]  {test_id} [{stratum:<28}]  ", end="", flush=True)
            try:
                summary, answer_text = run_one(ag, spec, tables_dir)
                summary_rows.append(summary)

                # Two output streams: full metadata + just text
                res_fh.write(json.dumps(summary, default=str) + "\n")
                ans_fh.write(json.dumps({
                    "test_id": test_id,
                    "stratum": stratum,
                    "pattern": summary["pattern"],
                    "user_question": summary["user_question"],
                    "answer": answer_text,
                }) + "\n")
                res_fh.flush()
                ans_fh.flush()

                # Console summary line
                rules_short = ",".join(r.replace("RULE_", "")[:8] for r in summary["rules_fired"])
                tier_flag = ""
                if summary["has_tier1"]: tier_flag += "T1"
                if summary["has_tier2"]: tier_flag += "T2"
                print(f"rows={summary['price_row_count']:>3}  {summary['total_elapsed_s']:>5.1f}s  "
                      f"rules={rules_short:<25}  {tier_flag}")
            except Exception as e:
                failed_count += 1
                print(f"✗ FAILED — {type(e).__name__}: {e}")
                summary_rows.append({"test_id": test_id, "stratum": stratum, "error": str(e)})
                res_fh.write(json.dumps({"test_id": test_id, "error": str(e)}) + "\n")
                res_fh.flush()

    total_elapsed = time.time() - t_start

    # Write run metadata for downstream scorers
    run_meta = {
        "run_id":         run_id,
        "timestamp":      datetime.now().isoformat(),
        "queries_path":   str(queries_path),
        "model_path":     args.model_path,
        "data_dir":       str(DATA_DIR),
        "total_queries":  len(queries),
        "successful":     len(queries) - failed_count,
        "failed":         failed_count,
        "total_elapsed_s": round(total_elapsed, 1),
        "by_stratum": {},
    }
    for s in summary_rows:
        if "error" in s:
            continue
        st = s.get("stratum", "unknown")
        run_meta["by_stratum"].setdefault(st, 0)
        run_meta["by_stratum"][st] += 1

    with open(run_dir / "run_meta.json", "w") as f:
        json.dump(run_meta, f, indent=2)

    # Convenience symlink so downstream phases can reference "latest"
    latest_link = Path(args.out_root) / "eval_run_latest"
    if latest_link.exists() or latest_link.is_symlink():
        latest_link.unlink()
    try:
        latest_link.symlink_to(run_dir.name)
    except OSError:
        pass

    print()
    print("=" * 65)
    print(" PHASE 2 COMPLETE")
    print("=" * 65)
    print(f"  Total      : {len(queries)} queries")
    print(f"  Successful : {len(queries) - failed_count}")
    print(f"  Failed     : {failed_count}")
    print(f"  Runtime    : {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"  Per query  : {total_elapsed/max(len(queries),1):.1f}s")
    print()
    print(f"  Outputs:")
    print(f"    {results_path}        — full per-query metadata")
    print(f"    {answers_path}        — answer text only")
    print(f"    {run_dir}/run_meta.json")
    print(f"    {tables_dir}/         — DataFrames per query (~{len(list(tables_dir.glob('*.parquet')))} files)")
    print()
    print(f"  Next: python tablegpt/eval/score_rulebased.py --run {run_dir.name}")
    print(f"        python tablegpt/eval/score_ragas.py     --run {run_dir.name}")


if __name__ == "__main__":
    main()