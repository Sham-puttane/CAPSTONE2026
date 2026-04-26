"""
================================================================================
retrieval_pipeline.py  —  Team Ohio, Hospital Price Transparency Project
================================================================================

WHAT THIS SCRIPT DOES:
    Implements the full retrieval pipeline for the QA system.

    Stage 1 — ChromaDB: semantic search over CPT codes
        - Embeds the user query using the same model used during vectorization
        - Finds top-k most similar CPT codes from ChromaDB
        - Returns matched CPT codes + similarity scores

    Stage 2 — DuckDB: price lookup from parquet
        - Queries canonical_prices.parquet for price rows matching CPT codes
        - Optional filters: hospital_name, payer_name, setting
        - Streams directly from parquet — no RAM load

    Stage 3 — Reranker: cross-encoder scoring
        - Scores each retrieved price row against the original query
        - Keeps top-k most relevant rows for TableGPT

    Output — format_for_tablegpt():
        - Converts final rows into a structured prompt for TableGPT

WHAT IS NOT IN THIS SCRIPT:
    - vectorize.py handles ChromaDB ingestion (run that first)
    - build_cpt_map.py handles JSON creation (run that before vectorize.py)
    - TableGPT integration is downstream of this script

HOW TO USE:

    As a module (import into your TableGPT integration):
        from retrieval_pipeline import initialize, retrieve, format_for_tablegpt
        initialize()
        result = retrieve("colonoscopy with biopsy", hospital_name="Banner")
        prompt = format_for_tablegpt(result, "colonoscopy with biopsy at Banner")

    As a standalone script (test queries):
        python retrieval_pipeline.py

DEPENDENCIES:
    pip install sentence-transformers chromadb duckdb pandas torch
================================================================================
"""

import json
import os
import math

import duckdb
import pandas as pd
import torch
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Configuration — update paths to match your setup
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CHROMA_DB_DIR = "./chroma_db_v2"
PARQUET_PATH  = "./canonical_prices.parquet"
CPT_MAP_PATH  = "./cpt_description_map_v2.json"

# Must match the model used in vectorize.py exactly
# If you re-vectorized with pritamdeka/S-PubMedBert-MS-MARCO, change this too
EMBED_MODEL  = "pritamdeka/S-PubMedBert-MS-MARCO"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval settings
TOP_K_CHROMA   = 10    # CPT codes returned from ChromaDB
DUCKDB_LIMIT   = 200   # max price rows fetched per query
TOP_K_RERANKER = 5     # rows kept after reranking for TableGPT


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Global state — loaded once by initialize()
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_embed_model      = None
_reranker         = None
_chroma_collection = None
_cpt_map          = None
_device           = None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Initialization
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _detect_device() -> str:
    """
    Detect best available device:
        CUDA  → Nvidia GPU
        MPS   → Apple Silicon GPU
        CPU   → fallback
    """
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
    Load all models and connect to ChromaDB.
    Call this ONCE before running any queries.
    Keeps models in memory for fast repeated queries.
    """
    global _embed_model, _reranker, _chroma_collection, _cpt_map, _device

    print("Initializing retrieval pipeline...")
    print("="*60)

    # Detect device
    print("\n[1] Detecting device...")
    _device = _detect_device()

    # Load embedding model — MUST match model used in vectorize.py
    print(f"\n[2] Loading embedding model: {EMBED_MODEL}")
    print(f"    (Cached locally after first download)")
    try:
        _embed_model = SentenceTransformer(EMBED_MODEL, device=_device)
        print(f"    -> Loaded on {_device.upper()}")
    except Exception as e:
        print(f"    -> Failed on {_device.upper()}: {e}")
        print(f"    -> Retrying on CPU...")
        _device      = 'cpu'
        _embed_model = SentenceTransformer(EMBED_MODEL, device='cpu')
        print(f"    -> Loaded on CPU")

    # Load reranker
    print(f"\n[3] Loading reranker: {RERANK_MODEL}")
    try:
        _reranker = CrossEncoder(RERANK_MODEL, device=_device)
        print(f"    -> Loaded on {_device.upper()}")
    except Exception as e:
        print(f"    -> Failed on {_device.upper()}: {e}")
        print(f"    -> Retrying on CPU...")
        _reranker = CrossEncoder(RERANK_MODEL, device='cpu')
        print(f"    -> Loaded on CPU")

    # Connect to ChromaDB
    print(f"\n[4] Connecting to ChromaDB: {CHROMA_DB_DIR}")
    client             = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    _chroma_collection = client.get_collection("cpt_codes")
    print(f"    -> Connected. {_chroma_collection.count():,} vectors in collection")

    # Load CPT map
    print(f"\n[5] Loading CPT map: {CPT_MAP_PATH}")
    with open(CPT_MAP_PATH, encoding='utf-8') as f:
        _cpt_map = json.load(f)
    print(f"    -> {len(_cpt_map):,} codes loaded")

    print("\n" + "="*60)
    print("Pipeline ready. Call retrieve() to run queries.")
    print("="*60)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Stage 1: ChromaDB Semantic Search
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def search_cpt_codes(
    query: str,
    top_k: int = TOP_K_CHROMA
) -> list[str]:
    """
    Stage 1: Find the top-k CPT codes most relevant to the user query.

    How it works:
        1. Embed the query using the same model as vectorization
        2. ChromaDB computes cosine similarity against all 10,579 CPT vectors
        3. Returns the top-k closest CPT codes

    The vectors in ChromaDB encode embed_text which contains:
        canonical_description + all unique MRF descriptions for that code
    This means the search understands both clean procedure names
    and hospital billing abbreviations.

    Args:
        query : natural language user question
        top_k : how many CPT codes to return (default 10)

    Returns:
        list of CPT code strings e.g. ['45380', '44389', '45378', ...]
    """
    _check_initialized()

    # Embed the query
    query_vec = _embed_model.encode(
        [query],
        normalize_embeddings=True
    ).tolist()

    # Query ChromaDB
    results = _chroma_collection.query(
        query_embeddings = query_vec,
        n_results        = top_k,
        include          = ['metadatas', 'distances']
    )

    codes        = [m['code'] for m in results['metadatas'][0]]
    distances    = results['distances'][0]
    descriptions = [m['canonical_description'] for m in results['metadatas'][0]]

    print(f"[Stage 1] ChromaDB matched {len(codes)} CPT codes:")
    for i, (code, desc, dist) in enumerate(zip(codes, descriptions, distances), 1):
        print(f"  {i:>2}. CPT {code}  sim={1-dist:.4f}  {desc}")

    return codes


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Stage 2: DuckDB Price Lookup
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def fetch_price_rows(
    codes: list[str],
    hospital_name: str = None,
    payer_name: str    = None,
    setting: str       = None
) -> pd.DataFrame:
    """
    Stage 2: Fetch actual price rows from the canonical parquet for the
    matched CPT codes.

    How it works:
        DuckDB queries canonical_prices.parquet directly — no RAM load.
        Filters narrow results by hospital, payer, and setting.
        Only rows with at least one price field are returned.

    Args:
        codes         : list of CPT codes from Stage 1
        hospital_name : optional partial hospital name filter (case insensitive)
        payer_name    : optional partial payer name filter (case insensitive)
        setting       : optional exact setting filter ('inpatient'/'outpatient')

    Returns:
        DataFrame with price rows, enriched with canonical_description column
    """
    _check_initialized()

    if not codes:
        return pd.DataFrame()

    # Build SQL IN clause
    codes_sql = (
        tuple(codes) if len(codes) > 1
        else f"('{codes[0]}')"
    )

    # Build optional WHERE filters
    filters = []
    if hospital_name:
        filters.append(
            f"LOWER(hospital_name) LIKE '%{hospital_name.lower()}%'"
        )
    if payer_name:
        filters.append(
            f"LOWER(payer_name) LIKE '%{payer_name.lower()}%'"
        )
    if setting:
        filters.append(f"setting = '{setting}'")

    extra_filters = ("AND " + " AND ".join(filters)) if filters else ""

    sql = f"""
        SELECT
            hospital_name,
            code,
            description,
            payer_name,
            plan_name,
            setting,
            gross_charge,
            cash_price,
            negotiated_dollar,
            estimated_amount,
            methodology,
            billing_class
        FROM '{PARQUET_PATH}'
        WHERE code      IN {codes_sql}
        AND   code_type = 'CPT'
        AND (
            gross_charge      IS NOT NULL OR
            cash_price        IS NOT NULL OR
            negotiated_dollar IS NOT NULL OR
            estimated_amount  IS NOT NULL
        )
        {extra_filters}
        LIMIT {DUCKDB_LIMIT}
    """

    df = duckdb.sql(sql).df()

    # Add canonical description from CPT map for display
    # (replaces inconsistent hospital MRF descriptions with clean CMS label)
    df['canonical_description'] = df['code'].apply(
        lambda c: _cpt_map.get(c, {}).get('canonical_description', c)
    )

    print(f"\n[Stage 2] DuckDB returned {len(df):,} price rows "
          f"for {len(codes)} CPT codes")
    if df.empty:
        print(f"  -> No rows found. Check hospital/payer spelling or "
              f"try without filters.")

    return df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Stage 3: Cross-Encoder Reranking
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def rerank_rows(
    query: str,
    df: pd.DataFrame,
    top_k: int = TOP_K_RERANKER
) -> pd.DataFrame:
    """
    Stage 3: Rerank price rows using a cross-encoder.

    How it works:
        ChromaDB finds CPT codes independently of the price data.
        DuckDB fetches up to 200 price rows for those codes.
        The reranker reads BOTH the query and each row together
        and scores relevance precisely.

        Each row is converted to text:
            "[procedure] at [hospital] with [payer] [setting] rate $[amount]"

        The cross-encoder then scores each (query, row_text) pair.
        Higher score = more relevant to the query.

    Why reranking matters:
        Without it, the top result from DuckDB is arbitrary (first 200 rows).
        With it, the most relevant hospital+payer+procedure combination
        for the specific query surfaces to the top.

    Args:
        query : original user query
        df    : DataFrame from Stage 2
        top_k : how many rows to keep for TableGPT (default 5)

    Returns:
        DataFrame of top_k rows sorted by rerank_score descending
    """
    _check_initialized()

    if df.empty:
        print(f"\n[Stage 3] No rows to rerank")
        return df

    # Convert each row to a text string for the cross-encoder
    def row_to_text(row) -> str:
        desc     = row.get('canonical_description', row.get('description', ''))
        hospital = row.get('hospital_name', '')
        payer    = row.get('payer_name', '')
        setting  = row.get('setting', '')
        rate     = row.get('negotiated_dollar', '')
        return f"{desc} at {hospital} with {payer} {setting} rate ${rate}"

    row_texts = df.apply(row_to_text, axis=1).tolist()

    # Score each (query, row_text) pair with the cross-encoder
    pairs  = [(query, rt) for rt in row_texts]
    scores = _reranker.predict(pairs)

    # Sort by score, keep top_k
    df = df.copy()
    df['rerank_score'] = scores
    df = df.sort_values('rerank_score', ascending=False)
    df = df.head(top_k).reset_index(drop=True)

    print(f"\n[Stage 3] Reranked {len(row_texts)} rows → keeping top {top_k}")
    print(f"  Score range: {scores.min():.3f} to {scores.max():.3f}")

    return df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Full Pipeline
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def retrieve(
    query: str,
    hospital_name: str  = None,
    payer_name: str     = None,
    setting: str        = None,
    top_k_chroma: int   = TOP_K_CHROMA,
    top_k_reranker: int = TOP_K_RERANKER
) -> pd.DataFrame:
    """
    Full retrieval pipeline.
    Returns price rows for the single best-matching CPT code.

    Stage 1 — ChromaDB : finds top-k candidate CPT codes
    Stage 2 — DuckDB   : fetches price rows for those codes
    Stage 3 — Reranker : scores rows, selects the top-scoring CPT code
    Stage 4 — Filter   : returns all rows for that one winning CPT code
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

    # Stage 2 — DuckDB
    df = fetch_price_rows(codes, hospital_name, payer_name, setting)
    if df.empty:
        return pd.DataFrame()

    # Stage 3 — Reranker → find winning CPT code
    reranked = rerank_rows(query, df, top_k=top_k_reranker)
    if reranked.empty:
        return pd.DataFrame()

    # Stage 4 — Select single best CPT code
    winning_code = reranked.iloc[0]['code']
    winning_desc = reranked.iloc[0]['canonical_description']
    winning_score = reranked.iloc[0]['rerank_score']

    print(f"\n[Stage 4] Winning CPT code selected:")
    print(f"  Code        : {winning_code}")
    print(f"  Description : {winning_desc}")
    print(f"  Rerank score: {winning_score:.4f}")

    # Return all rows from DuckDB result for that one code
    final_df = df[df['code'] == winning_code].copy()
    final_df = final_df.sort_values(
        'negotiated_dollar', ascending=True
    ).reset_index(drop=True)

    print(f"  Rows returned: {len(final_df)} "
          f"(all price rows for CPT {winning_code})")

    print(f"\n{'='*60}")
    print(f"RESULT: CPT {winning_code} — {winning_desc}")
    print(f"{'='*60}\n")

    display_cols = [c for c in [
        'hospital_name', 'code', 'canonical_description',
        'payer_name', 'negotiated_dollar', 'setting'
    ] if c in final_df.columns]
    print(final_df[display_cols].to_string(index=False))

    return final_df
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TableGPT Formatting
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def format_for_tablegpt(df: pd.DataFrame, query: str) -> str:
    """
    Convert the retrieved rows into a structured prompt for TableGPT.

    TableGPT receives this as context and generates a grounded natural
    language answer citing actual hospital and payer data.

    Args:
        df    : DataFrame from retrieve()
        query : original user question

    Returns:
        Formatted prompt string ready to pass to TableGPT
    """
    if df.empty:
        return f"No price data found for: {query}"

    display_cols = [c for c in [
        'hospital_name', 'canonical_description', 'payer_name',
        'plan_name', 'setting', 'gross_charge', 'cash_price',
        'negotiated_dollar', 'estimated_amount', 'methodology'
    ] if c in df.columns]

    table_str = df[display_cols].to_string(index=False)

    return f"""You are a hospital price transparency assistant.

User question: {query}

Retrieved price data (source: Arizona hospital machine-readable files):
{table_str}

Instructions:
- Answer using ONLY the data above — do not estimate or invent prices
- Always cite the hospital name, payer name, and rate in your answer
- If negotiated_dollar exceeds gross_charge, flag this as anomalous
- If multiple hospitals show different rates, present the range
- If data is incomplete or missing, say so explicitly
"""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Internal helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _check_initialized():
    if _embed_model is None:
        raise RuntimeError(
            "Pipeline not initialized. Call initialize() first."
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CLI — run queries directly from the terminal
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
USAGE EXAMPLES:

    # Basic query — procedure only
    python retrieval_pipeline.py --query "colonoscopy with biopsy"

    # With hospital filter
    python retrieval_pipeline.py --query "colonoscopy with biopsy" --hospital "Banner"

    # With hospital + payer filter
    python retrieval_pipeline.py \
        --query    "colonoscopy with biopsy" \
        --hospital "Banner" \
        --payer    "Aetna"

    # With all filters
    python retrieval_pipeline.py \
        --query    "total knee replacement" \
        --hospital "HonorHealth" \
        --payer    "Blue Cross" \
        --setting  "inpatient"

    # Control how many results to return
    python retrieval_pipeline.py \
        --query  "MRI brain scan" \
        --top_k  10

    # Show the TableGPT prompt at the end
    python retrieval_pipeline.py \
        --query  "colonoscopy with biopsy" \
        --payer  "Aetna" \
        --prompt

    # Interactive mode — keeps asking for queries until you type 'exit'
    python retrieval_pipeline.py --interactive
"""

import argparse


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Team Ohio — Hospital Price Transparency Retrieval Pipeline",
        formatter_class=argparse.RawTextHelpFormatter
    )

    # Query arguments
    parser.add_argument(
        "--query", "-q",
        type=str,
        default=None,
        help="Natural language query (e.g. 'colonoscopy with biopsy')"
    )
    parser.add_argument(
        "--hospital",
        type=str,
        default=None,
        help="Partial hospital name filter (e.g. 'Banner', 'HonorHealth')"
    )
    parser.add_argument(
        "--payer",
        type=str,
        default=None,
        help="Partial payer name filter (e.g. 'Aetna', 'Blue Cross')"
    )
    parser.add_argument(
        "--setting",
        type=str,
        default=None,
        choices=["inpatient", "outpatient"],
        help="Setting filter: 'inpatient' or 'outpatient'"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=TOP_K_RERANKER,
        help=f"Number of results to return (default: {TOP_K_RERANKER})"
    )
    parser.add_argument(
        "--prompt",
        action="store_true",
        help="Print the TableGPT prompt at the end"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Interactive mode — enter multiple queries one after another"
    )

    args = parser.parse_args()

    # Initialize pipeline once regardless of mode
    initialize()

    # ── Interactive mode ──────────────────────────────────────────────────────
    if args.interactive:
        print("\n" + "="*60)
        print("Interactive mode — type a query and press Enter")
        print("Optional flags per query:")
        print("  --hospital <name>   filter by hospital")
        print("  --payer <name>      filter by payer")
        print("  --setting <type>    inpatient or outpatient")
        print("  --prompt            show TableGPT prompt")
        print("Type 'exit' or 'quit' to stop")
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

            # Parse inline flags from interactive input
            # e.g. "colonoscopy --hospital Banner --payer Aetna"
            import shlex
            parts   = shlex.split(raw)
            sub_parser = argparse.ArgumentParser(add_help=False)
            sub_parser.add_argument("query", nargs="*")
            sub_parser.add_argument("--hospital", default=args.hospital)
            sub_parser.add_argument("--payer",    default=args.payer)
            sub_parser.add_argument("--setting",  default=args.setting)
            sub_parser.add_argument("--top_k",    type=int, default=args.top_k)
            sub_parser.add_argument("--prompt",   action="store_true")
            sub_args, _ = sub_parser.parse_known_args(parts)

            q = " ".join(sub_args.query).strip()
            if not q:
                print("No query provided. Try again.")
                continue

            result = retrieve(
                query         = q,
                hospital_name = sub_args.hospital,
                payer_name    = sub_args.payer,
                setting       = sub_args.setting,
                top_k_reranker = sub_args.top_k
            )

            if sub_args.prompt and not result.empty:
                print("\n" + "="*60)
                print("TableGPT prompt:")
                print("="*60)
                print(format_for_tablegpt(result, q))

    # ── Single query mode ─────────────────────────────────────────────────────
    else:
        if args.query is None:
            parser.print_help()
            print("\nError: --query is required in single query mode.")
            print("       Use --interactive for an interactive session.")
            exit(1)

        result = retrieve(
            query          = args.query,
            hospital_name  = args.hospital,
            payer_name     = args.payer,
            setting        = args.setting,
            top_k_reranker = args.top_k
        )

        if args.prompt and not result.empty:
            print("\n" + "="*60)
            print("TableGPT prompt:")
            print("="*60)
            print(format_for_tablegpt(result, args.query))