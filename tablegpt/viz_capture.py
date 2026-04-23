"""
viz_capture.py
==============
Runs the SAME specs as test_matrix.py but captures the full pipeline output
needed for visualization design — raw DataFrames, not just CSV strings.

Why a separate runner:
    test_matrix.py serialises everything to JSON, which forces DataFrames into
    CSV strings. For visualization design we need the actual DataFrames so we
    can inspect column dtypes, null patterns, row counts, and the 6.3 fallback
    tables (which don't make it into test_matrix's 'contexts' field at all).

What this writes:
    reports/viz_capture/
      ├── viz_capture_<timestamp>/
      │   ├── summary.json                 # one row per query — metadata only
      │   ├── answers.jsonl                # one line per query — full text answers
      │   └── tables/
      │       ├── A1_price_rows.parquet
      │       ├── A1_metadata.parquet
      │       ├── A1_payer_dir.parquet
      │       ├── D7_same_hospital_other_payers.parquet   (6.3 Tier 1)
      │       ├── D7_other_hospitals.parquet              (6.3 Tier 2)
      │       └── ...

How to use it:
    1. Run this: python tablegpt/viz_capture.py
    2. Load the parquets into a notebook to design charts against real data
    3. The answer strings in answers.jsonl tell us what TableGPT already says
       in prose — visualizations should complement, not duplicate

Runtime: same as test_matrix model run (~5 minutes on A100).
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── Path setup (same as test_matrix) ─────────────────────────────────────────
TABLEGPT_DIR = Path(__file__).parent.resolve()
CAPSTONE_DIR = TABLEGPT_DIR.parent.resolve()
for p in [str(TABLEGPT_DIR), str(CAPSTONE_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from answer_generator import AnswerGenerator

# Reuse the probe + spec machinery from test_matrix — zero duplication
from test_matrix import (
    probe_data,
    build_group_a_specs,
    build_group_b_specs,
    build_group_d_specs,
)


DATA_DIR = Path(os.environ.get("MRF_DATA_DIR", "/home/sputtane/CAPSTONE/data"))
MODEL_PATH = (
    "/home/sputtane/.cache/huggingface/hub/"
    "models--tablegpt--TableGPT2-7B/snapshots/"
    "c0ef9cb136c28f3617d51e1900e474ffb780037c"
)

REPORT_ROOT = TABLEGPT_DIR / "reports" / "viz_capture"


# ─────────────────────────────────────────────────────────────────────────────
# CAPTURE ONE QUERY
# ─────────────────────────────────────────────────────────────────────────────
def capture_one(ag: AnswerGenerator, spec: dict, tables_dir: Path) -> dict:
    """
    Run a single spec through the real pipeline and save every DataFrame it
    touched. Returns a summary row (JSON-safe) for the outer index.
    """
    test_id = spec["test_id"]
    inputs = spec["inputs"]

    t0 = time.time()
    result = ag.answer(**inputs)
    elapsed = time.time() - t0

    canonical_pattern = result.query_pattern

    # payer_overview is structurally different — its "price_table" IS the payer
    # directory (there's no code/price query). Save under a clearer filename
    # so notebook code doesn't get fooled.
    if canonical_pattern == "payer_overview":
        if result.price_table is not None and not result.price_table.empty:
            result.price_table.to_parquet(tables_dir / f"{test_id}_payer_overview.parquet")
    else:
        # Price table — production's primary result. Saved as parquet to preserve
        # dtypes (float, bool, nullable). CSV would lose that.
        #
        # Note: we save result.price_table (the display-formatted DataFrame) rather
        # than the raw SQL rows because that's what the UI will actually render.
        # The formatted version has null handling, rounding, and the columns in
        # the order the answer uses them.
        if result.price_table is not None and not result.price_table.empty:
            result.price_table.to_parquet(tables_dir / f"{test_id}_price_rows.parquet")

        # Re-pull the raw DataFrames for metadata and payer_dir via another
        # _execute_and_gather call. These don't live on AnswerResult directly
        # because the original design only kept the display table.
        try:
            _, meta, pdir, _ = ag._execute_and_gather(
                canonical_pattern,
                result.cpt_code if result.cpt_code != "N/A" else None,
                inputs.get("hospital"),
                inputs.get("payer"),
            )
            if not meta.empty:
                meta.to_parquet(tables_dir / f"{test_id}_metadata.parquet")
            if not pdir.empty:
                pdir.to_parquet(tables_dir / f"{test_id}_payer_dir.parquet")
        except Exception as e:
            print(f"    ⚠ {test_id}: could not re-pull metadata/payer_dir — {e}")

    # 6.3 fallback DataFrames — the whole reason this runner exists.
    # These never make it into test_matrix's JSON but they drive the Tier 1
    # and Tier 2 visualizations (alternative-payer chart, alternative-hospital chart).
    if result.same_hospital_other_payers is not None and not result.same_hospital_other_payers.empty:
        result.same_hospital_other_payers.to_parquet(
            tables_dir / f"{test_id}_same_hospital_other_payers.parquet"
        )
    if result.other_hospitals is not None and not result.other_hospitals.empty:
        result.other_hospitals.to_parquet(
            tables_dir / f"{test_id}_other_hospitals.parquet"
        )

    # JSON-safe summary row for the index
    return {
        "test_id": test_id,
        "group": spec["group"],
        "description": spec["description"],
        "pattern": result.query_pattern,
        "code": result.cpt_code,
        "canonical_name": result.canonical_name,
        "hospital": inputs.get("hospital"),
        "payer": inputs.get("payer"),
        "user_question": inputs.get("user_question"),
        "price_row_count": result.price_row_count,
        "rules_fired": result.rules_fired,
        "hospital_in_dataset": result.hospital_in_dataset,
        "fallback_appended": result.fallback_appended,
        "has_tier1": (
            result.same_hospital_other_payers is not None
            and not result.same_hospital_other_payers.empty
        ),
        "has_tier2": (
            result.other_hospitals is not None
            and not result.other_hospitals.empty
        ),
        "tier1_row_count": (
            len(result.same_hospital_other_payers)
            if result.same_hospital_other_payers is not None else 0
        ),
        "tier2_row_count": (
            len(result.other_hospitals)
            if result.other_hospitals is not None else 0
        ),
        "answer_length_chars": len(result.answer or ""),
        "latency_sql_ms": result.latency_sql_ms,
        "latency_llm_ms": result.latency_llm_ms,
        "total_elapsed_s": round(elapsed, 1),
        "error": result.error,
    }, result.answer or ""


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 65)
    print(" VIZ CAPTURE — full pipeline with DataFrame persistence")
    print("=" * 65)

    # Build probes + specs (reusing test_matrix logic)
    print("\n[1/3] Discovering probes...")
    probes = probe_data()

    print("\n[2/3] Building specs from probes...")
    all_specs: list[dict] = []
    all_specs.extend(build_group_a_specs(probes))
    all_specs.extend(build_group_b_specs(probes))
    all_specs.extend(build_group_d_specs(probes))
    print(f"    Total model specs: {len(all_specs)}")

    # Report directory for this run
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = REPORT_ROOT / f"viz_capture_{run_id}"
    tables_dir = run_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    print(f"    Writing to: {run_dir}")

    # Load the model once
    print("\n[3/3] Loading AnswerGenerator (one-time model load)...")
    ag = AnswerGenerator(model_path=MODEL_PATH)

    # Run each spec, capture everything
    summary_rows: list[dict] = []
    answers_path = run_dir / "answers.jsonl"

    t_start = time.time()
    with open(answers_path, "w") as answers_fh:
        for i, spec in enumerate(all_specs, 1):
            test_id = spec["test_id"]
            print(f"  [{i:>2}/{len(all_specs)}]  {test_id} — {spec['description'][:55]}")
            try:
                summary_row, answer_text = capture_one(ag, spec, tables_dir)
                summary_rows.append(summary_row)
                # Write answer as JSONL — one line per query
                answers_fh.write(json.dumps({
                    "test_id": test_id,
                    "pattern": summary_row["pattern"],
                    "user_question": summary_row["user_question"],
                    "answer": answer_text,
                }) + "\n")
                answers_fh.flush()   # survive a mid-run crash
            except Exception as e:
                print(f"      ✗ FAILED — {e}")
                summary_rows.append({
                    "test_id": test_id,
                    "group": spec["group"],
                    "error": str(e),
                })

    total_elapsed = time.time() - t_start

    # Write summary index
    summary_path = run_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "total_specs": len(all_specs),
            "successful": sum(1 for r in summary_rows if not r.get("error")),
            "failed": sum(1 for r in summary_rows if r.get("error")),
            "total_elapsed_s": round(total_elapsed, 1),
            "rows": summary_rows,
        }, f, indent=2, default=str)

    # Also symlink a "latest" dir for easy notebook access
    latest = REPORT_ROOT / "viz_capture_latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    try:
        latest.symlink_to(run_dir.name)
    except OSError:
        pass   # Windows or permission issue — not critical

    # Print a nice summary
    print("\n" + "=" * 65)
    print(" CAPTURE COMPLETE")
    print("=" * 65)
    print(f"  Total queries : {len(all_specs)}")
    print(f"  Successful    : {sum(1 for r in summary_rows if not r.get('error'))}")
    print(f"  Failed        : {sum(1 for r in summary_rows if r.get('error'))}")
    print(f"  Runtime       : {total_elapsed:.1f}s")
    print(f"\n  Artifacts     : {run_dir}")
    print(f"    summary.json : pattern/row-count/rules per query")
    print(f"    answers.jsonl: one line per query with full text")
    print(f"    tables/      : parquet per DataFrame (price_rows, metadata,")
    print(f"                    payer_dir, same_hospital_other_payers, other_hospitals)")
    print(f"\n  Load tip (for a notebook):")
    print(f'    from pathlib import Path; import pandas as pd, json')
    print(f'    run = Path("tablegpt/reports/viz_capture/viz_capture_latest")')
    print(f'    prices_A8 = pd.read_parquet(run / "tables/A8_price_rows.parquet")')


if __name__ == "__main__":
    main()
