"""
================================================================================
retrieval_pipeline.py  —  Team Ohio, Hospital Price Transparency Project
================================================================================

PIPELINE FLOW:
    User Query
        ↓
    Stage 1 — ChromaDB    : semantic search → top-k CPT codes
        ↓
    resolve_procedure()   : check if top-1 is ambiguous
        ↓ (if ambiguous)  → return options to UI for user to pick
        ↓ (if resolved)   → continue with single code
    Stage 2 — DuckDB      : fetch price rows from parquet
        ↓
    Stage 3 — Reranker    : cross-encoder scoring → top-5 rows
        ↓
    Stage 4 — Winner      : select single best CPT code
        ↓
    format_for_tablegpt() : structured prompt for TableGPT

FILES NEEDED (same directory):
    chroma_db/                   built by vectorize.py
    canonical_prices.parquet     canonical MRF price data
    cpt_description_map_v3.json  built by build_cpt_map.py
    ambiguity_map.json           built by teammate

HOW TO USE:
    # Single query
    python retrieval_pipeline.py --query "colonoscopy with biopsy" --hospital "Banner"

    # With all filters
    python retrieval_pipeline.py \
        --query    "total knee replacement" \
        --hospital "HonorHealth" \
        --payer    "Aetna" \
        --setting  "inpatient"

    # Show TableGPT prompt
    python retrieval_pipeline.py --query "chest X-ray" --prompt

    # Interactive mode
    python retrieval_pipeline.py --interactive
================================================================================
"""

import json
import os
import math
import argparse
import shlex

import duckdb
import pandas as pd
import torch
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder


# ── Configuration ─────────────────────────────────────────────────────────────

CHROMA_DB_DIR  = "./chroma_db_v3"
PARQUET_PATH   = "./canonical_prices.parquet"
CPT_MAP_PATH   = "./cpt_description_map_v3.json"
AMBIGUITY_PATH = "./ambiguity_map.json"

EMBED_MODEL    = "pritamdeka/S-PubMedBert-MS-MARCO"
RERANK_MODEL   = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K_CHROMA   = 10
DUCKDB_LIMIT   = 200
TOP_K_RERANKER = 5

DISPLAY_COLS = [
    'hospital_name', 'code', 'canonical_description',
    'payer_name', 'negotiated_dollar', 'setting'
]


# ── Global state ──────────────────────────────────────────────────────────────

_embed_model       = None
_reranker          = None
_chroma_collection = None
_cpt_map           = None
_ambiguity_map     = None
_device            = None


# ── Initialization ────────────────────────────────────────────────────────────

def _detect_device():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  -> CUDA GPU: {name} ({vram:.1f} GB)")
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print(f"  -> Apple MPS (M-series GPU)")
        return 'mps'
    print(f"  -> CPU")
    return 'cpu'


def initialize():
    """
    Load all models, connect to ChromaDB, load CPT map and ambiguity map.
    Call once at startup.
    """
    global _embed_model, _reranker, _chroma_collection
    global _cpt_map, _ambiguity_map, _device

    print("Initializing retrieval pipeline...")
    print("=" * 60)

    print("\n[1] Detecting device...")
    _device = _detect_device()

    print(f"\n[2] Loading embedding model: {EMBED_MODEL}")
    try:
        _embed_model = SentenceTransformer(EMBED_MODEL, device=_device)
        print(f"    -> Loaded on {_device.upper()}")
    except Exception as e:
        print(f"    -> Failed: {e} — retrying on CPU")
        _device      = 'cpu'
        _embed_model = SentenceTransformer(EMBED_MODEL, device='cpu')
        print(f"    -> Loaded on CPU")

    print(f"\n[3] Loading reranker: {RERANK_MODEL}")
    try:
        _reranker = CrossEncoder(RERANK_MODEL, device=_device)
        print(f"    -> Loaded on {_device.upper()}")
    except Exception as e:
        print(f"    -> Failed: {e} — retrying on CPU")
        _reranker = CrossEncoder(RERANK_MODEL, device='cpu')
        print(f"    -> Loaded on CPU")

    print(f"\n[4] Connecting to ChromaDB: {CHROMA_DB_DIR}")
    client             = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    _chroma_collection = client.get_collection("cpt_codes")
    print(f"    -> {_chroma_collection.count():,} vectors")

    print(f"\n[5] Loading CPT map: {CPT_MAP_PATH}")
    with open(CPT_MAP_PATH, encoding='utf-8') as f:
        _cpt_map = json.load(f)
    print(f"    -> {len(_cpt_map):,} codes")

    print(f"\n[6] Loading ambiguity map: {AMBIGUITY_PATH}")
    with open(AMBIGUITY_PATH, encoding='utf-8') as f:
        _ambiguity_map = json.load(f)
    ambiguous = sum(1 for v in _ambiguity_map.values() if len(v) > 1)
    print(f"    -> {len(_ambiguity_map):,} groups, {ambiguous:,} ambiguous")

    print("\n" + "=" * 60)
    print("Pipeline ready.")
    print("=" * 60)


def _check_initialized():
    if _embed_model is None:
        raise RuntimeError("Call initialize() first.")


# ── Stage 1: ChromaDB ─────────────────────────────────────────────────────────

def search_cpt_codes(query, top_k=TOP_K_CHROMA):
    """Embed query and find top-k CPT codes from ChromaDB."""
    _check_initialized()

    query_vec = _embed_model.encode(
        [query], normalize_embeddings=True
    ).tolist()

    results = _chroma_collection.query(
        query_embeddings = query_vec,
        n_results        = top_k,
        include          = ['metadatas', 'distances']
    )

    codes        = [m['code'] for m in results['metadatas'][0]]
    import re
    view_match = re.search(r'\b(\d+)\s*view', query.lower())
    if view_match:
        view_num = view_match.group(1)
        preferred = [
            c for c in codes
            if view_num in _cpt_map.get(c, {})
                              .get('canonical_description', '').lower()
        ]
        if preferred:
            # Put preferred codes first, keep rest after
            rest = [c for c in codes if c not in preferred]
            codes = preferred + rest
            print(f"  -> Boosted codes matching '{view_num} view': {preferred}")

    return codes


# ── Disambiguation ────────────────────────────────────────────────────────────

def resolve_procedure(top_code):
    """
    Check if top-1 ChromaDB result is ambiguous.

    Returns:
        {'type': 'resolved',  'code': '45380', 'description': '...'}
        {'type': 'ambiguous', 'canonical': '...', 'options': [{code, label}, ...]}
    """
    _check_initialized()

    entry     = _cpt_map.get(top_code, {})
    canonical = entry.get('canonical_description', top_code)
    options   = _ambiguity_map.get(canonical, [])

    if len(options) <= 1:
        return {'type': 'resolved', 'code': top_code, 'description': canonical}

    return {'type': 'ambiguous', 'canonical': canonical, 'options': options}


# ── Stage 2: DuckDB ───────────────────────────────────────────────────────────

def fetch_price_rows(codes, hospital_name=None, payer_name=None, setting=None):
    """
    Query canonical_prices.parquet for price rows matching CPT codes.
    Uses DuckDB — no RAM load. Optional filters by hospital, payer, setting.
    """
    _check_initialized()

    if not codes:
        return pd.DataFrame()

    codes_sql = tuple(codes) if len(codes) > 1 else f"('{codes[0]}')"

    filters = []
    if hospital_name:
        filters.append(f"LOWER(hospital_name) LIKE '%{hospital_name.lower()}%'")
    if payer_name:
        filters.append(f"LOWER(payer_name) LIKE '%{payer_name.lower()}%'")
    if setting:
        filters.append(f"setting = '{setting}'")
    extra = ("AND " + " AND ".join(filters)) if filters else ""

    sql = f"""
        SELECT
            hospital_name, code, description, payer_name, plan_name,
            setting, gross_charge, cash_price, negotiated_dollar,
            estimated_amount, methodology, billing_class
        FROM '{PARQUET_PATH}'
        WHERE code      IN {codes_sql}
        AND   code_type = 'CPT'
        AND (
            gross_charge      IS NOT NULL OR
            cash_price        IS NOT NULL OR
            negotiated_dollar IS NOT NULL OR
            estimated_amount  IS NOT NULL
        )
        {extra}
        LIMIT {DUCKDB_LIMIT}
    """

    df = duckdb.sql(sql).df()
    df['canonical_description'] = df['code'].apply(
        lambda c: _cpt_map.get(c, {}).get('canonical_description', c)
    )

    print(f"\n[Stage 2] DuckDB returned {len(df):,} rows for {len(codes)} code(s)")
    if df.empty:
        print(f"  -> No rows. Try relaxing or removing filters.")

    return df


# ── Stage 3: Reranker ─────────────────────────────────────────────────────────

def rerank_rows(query, df, top_k=TOP_K_RERANKER):
    """
    Score each price row against the query using cross-encoder.
    Returns top_k rows sorted by relevance score descending.
    """
    _check_initialized()

    if df.empty:
        print(f"\n[Stage 3] No rows to rerank")
        return df

    def row_to_text(row):
        desc     = row.get('canonical_description', row.get('description', ''))
        hospital = row.get('hospital_name', '')
        payer    = row.get('payer_name', '')
        setting  = row.get('setting', '')
        rate     = row.get('negotiated_dollar', '')
        return f"{desc} at {hospital} with {payer} {setting} rate ${rate}"

    row_texts = df.apply(row_to_text, axis=1).tolist()
    pairs     = [(query, rt) for rt in row_texts]
    scores    = _reranker.predict(pairs)

    df = df.copy()
    df['rerank_score'] = scores
    df = df.sort_values('rerank_score', ascending=False).head(top_k)
    df = df.reset_index(drop=True)

    print(f"\n[Stage 3] Reranked {len(row_texts)} rows → kept top {top_k}")
    print(f"  Score range: {scores.min():.3f} → {scores.max():.3f}")

    return df


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def retrieve(query, hospital_name=None, payer_name=None,
             setting=None, top_k_chroma=TOP_K_CHROMA,
             top_k_reranker=TOP_K_RERANKER):
    """
    Full retrieval pipeline.

    Returns:
        pd.DataFrame  — price rows for winning CPT code
        dict          — {'type': 'ambiguous', ...} — disambiguation needed
        empty DataFrame — no results
    """
    print(f"\n{'='*60}")
    print(f"QUERY : {query}")
    if hospital_name: print(f"FILTER: hospital = {hospital_name}")
    if payer_name:    print(f"FILTER: payer    = {payer_name}")
    if setting:       print(f"FILTER: setting  = {setting}")
    print(f"{'='*60}")

    # Stage 1 — ChromaDB
    codes = search_cpt_codes(query, top_k=top_k_chroma)
    if not codes:
        print("No CPT codes matched.")
        return pd.DataFrame()

    # Disambiguation check
    resolution = resolve_procedure(codes[0])
    if resolution['type'] == 'ambiguous':
        print(f"\n[Disambiguation needed]")
        print(f"  '{resolution['canonical']}' matches "
              f"{len(resolution['options'])} procedures:")
        for opt in resolution['options']:
            print(f"    CPT {opt['code']} — {opt['label']}")
        return resolution

    resolved_code = resolution['code']
    print(f"\n[Resolved] CPT {resolved_code} — {resolution['description']}")

    # Stage 2 — DuckDB
    df = fetch_price_rows([resolved_code], hospital_name, payer_name, setting)
    if df.empty:
        return pd.DataFrame()

    # Stage 3 — Reranker
    reranked = rerank_rows(query, df, top_k=top_k_reranker)
    if reranked.empty:
        return pd.DataFrame()

    # Stage 4 — Winning code → all rows for that code sorted by price
    winning_code  = reranked.iloc[0]['code']
    winning_desc  = reranked.iloc[0]['canonical_description']
    winning_score = reranked.iloc[0]['rerank_score']

    final_df = df[df['code'] == winning_code].copy()
    final_df = final_df.sort_values('negotiated_dollar', ascending=True)
    final_df = final_df.reset_index(drop=True)

    print(f"\n[Stage 4] Winning CPT: {winning_code} — {winning_desc}")
    print(f"  Rerank score : {winning_score:.4f}")
    print(f"  Rows returned: {len(final_df)}")

    print(f"\n{'='*60}")
    print(f"RESULT: CPT {winning_code} — {winning_desc}")
    print(f"{'='*60}\n")
    avail = [c for c in DISPLAY_COLS if c in final_df.columns]
    print(final_df[avail].to_string(index=False))

    return final_df


# ── TableGPT Formatting ───────────────────────────────────────────────────────

def format_for_tablegpt(df, query):
    if df.empty:
        return f"No price data found for: {query}"

    cols = [c for c in [
        'hospital_name', 'canonical_description', 'payer_name',
        'plan_name', 'setting', 'gross_charge', 'cash_price',
        'negotiated_dollar', 'estimated_amount', 'methodology'
    ] if c in df.columns]

    return f"""You are a hospital price transparency assistant.

User question: {query}

Retrieved price data (source: Arizona hospital machine-readable files):
{df[cols].to_string(index=False)}

Instructions:
- Answer using ONLY the data above
- Always cite hospital name, payer name, and rate
- If negotiated_dollar exceeds gross_charge, flag it
- If multiple hospitals show different rates, present the range
- If data is incomplete, say so explicitly
"""


# ── Disambiguation handler ────────────────────────────────────────────────────

def handle_disambiguation(resolution, query, hospital_name=None,
                          payer_name=None, setting=None, show_prompt=False):
    """Prompt user to pick from ambiguous options, then run normal flow."""
    options = resolution['options']
    print(f"\nWhich '{resolution['canonical']}' procedure did you mean?")
    for i, opt in enumerate(options, 1):
        print(f"  {i:>2}. CPT {opt['code']} — {opt['label']}")

    choice = input("\nEnter number or CPT code: ").strip()

    if choice.isdigit() and 1 <= int(choice) <= len(options):
        chosen_code = options[int(choice) - 1]['code']
    else:
        chosen_code = choice.strip().upper()

    print(f"\n-> Selected CPT {chosen_code}")

    df = fetch_price_rows([chosen_code], hospital_name, payer_name, setting)
    if df.empty:
        return pd.DataFrame()

    reranked     = rerank_rows(query, df, top_k=TOP_K_RERANKER)
    winning_code = reranked.iloc[0]['code']
    final_df     = df[df['code'] == winning_code].copy()
    final_df     = final_df.sort_values('negotiated_dollar').reset_index(drop=True)

    avail = [c for c in DISPLAY_COLS if c in final_df.columns]
    print(f"\n{'='*60}")
    print(f"RESULT: CPT {winning_code}")
    print(f"{'='*60}\n")
    print(final_df[avail].to_string(index=False))

    if show_prompt:
        print(f"\n{'='*60}\nTableGPT prompt:\n{'='*60}")
        print(format_for_tablegpt(final_df, query))

    return final_df


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Team Ohio — Retrieval Pipeline"
    )
    parser.add_argument("--query",       "-q", type=str,  default=None)
    parser.add_argument("--hospital",          type=str,  default=None)
    parser.add_argument("--payer",             type=str,  default=None)
    parser.add_argument("--setting",           type=str,  default=None,
                        choices=["inpatient", "outpatient"])
    parser.add_argument("--top_k",             type=int,  default=TOP_K_RERANKER)
    parser.add_argument("--prompt",            action="store_true")
    parser.add_argument("--interactive", "-i", action="store_true")
    args = parser.parse_args()

    initialize()

    # ── Interactive mode ──
    if args.interactive:
        print("\n" + "="*60)
        print("Interactive mode — type query and press Enter")
        print("Inline flags: --hospital  --payer  --setting  --prompt")
        print("Type 'exit' to quit")
        print("="*60)

        while True:
            try:
                raw = input("\nQuery> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if raw.lower() in ("exit", "quit", "q"):
                print("Exiting.")
                break
            if not raw:
                continue

            parts    = shlex.split(raw)
            sub      = argparse.ArgumentParser(add_help=False)
            sub.add_argument("query",      nargs="*")
            sub.add_argument("--hospital", default=args.hospital)
            sub.add_argument("--payer",    default=args.payer)
            sub.add_argument("--setting",  default=args.setting)
            sub.add_argument("--top_k",    type=int, default=args.top_k)
            sub.add_argument("--prompt",   action="store_true")
            sub_args, _ = sub.parse_known_args(parts)

            q = " ".join(sub_args.query).strip()
            if not q:
                print("No query provided.")
                continue

            result = retrieve(
                query          = q,
                hospital_name  = sub_args.hospital,
                payer_name     = sub_args.payer,
                setting        = sub_args.setting,
                top_k_reranker = sub_args.top_k
            )

            if isinstance(result, dict) and result.get('type') == 'ambiguous':
                handle_disambiguation(
                    result, q,
                    hospital_name = sub_args.hospital,
                    payer_name    = sub_args.payer,
                    setting       = sub_args.setting,
                    show_prompt   = sub_args.prompt
                )
            elif isinstance(result, pd.DataFrame) and not result.empty:
                if sub_args.prompt:
                    print(f"\n{'='*60}\nTableGPT prompt:\n{'='*60}")
                    print(format_for_tablegpt(result, q))

    # ── Single query mode ──
    else:
        if args.query is None:
            parser.print_help()
            print("\nError: --query is required.")
            exit(1)

        result = retrieve(
            query          = args.query,
            hospital_name  = args.hospital,
            payer_name     = args.payer,
            setting        = args.setting,
            top_k_reranker = args.top_k
        )

        if isinstance(result, dict) and result.get('type') == 'ambiguous':
            handle_disambiguation(
                result, args.query,
                hospital_name = args.hospital,
                payer_name    = args.payer,
                setting       = args.setting,
                show_prompt   = args.prompt
            )
        elif isinstance(result, pd.DataFrame) and not result.empty:
            if args.prompt:
                print(f"\n{'='*60}\nTableGPT prompt:\n{'='*60}")
                print(format_for_tablegpt(result, args.query))