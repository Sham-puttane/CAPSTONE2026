"""
================================================================================
vectorize.py  —  Team Ohio, Hospital Price Transparency Project
================================================================================

WHAT GETS VECTORIZED:
    Only the cpt_description_map.json — one vector per CPT code.
    Specifically the embed_text field per entry which contains:
        - canonical_description  (CMS official label)
        - mrf_descriptions       (all unique hospital descriptions for that code)
    
    Example for CPT 45380:
        embed_text = "Colonoscopy and biopsy | COLON SCOPE W/BIOPSY | 
                      COLONOSCOPY, FLEXIBLE; WITH BIOPSY, SINGLE OR MULTIPLE"

    The parquet file (prices, hospitals, payers) is NOT vectorized.
    Prices are fetched at query time via DuckDB.

EMBEDDING MODEL OPTIONS:
    General (current):
        BAAI/bge-small-en-v1.5          130MB  fast, good general retrieval
    
    Medical (recommended upgrade):
        pritamdeka/S-PubMedBert-MS-MARCO  440MB  PubMed + retrieval fine-tuned
        NLP4Science/pubmedbert-sentence-transformer  440MB  biomedical similarity

DEVICE:
    Automatically uses GPU (CUDA or Apple MPS) if available.
    Falls back to CPU if no GPU detected.

HOW TO RUN:
    # With default medical model:
    python vectorize.py --cpt_map cpt_description_map.json --db_dir chroma_db/

    # With a specific model:
    python vectorize.py \
        --cpt_map  cpt_description_map.json \
        --db_dir   chroma_db/ \
        --model    pritamdeka/S-PubMedBert-MS-MARCO
================================================================================
"""

import argparse
import json
import os
import math
import torch
from sentence_transformers import SentenceTransformer
import chromadb


# ── DEFAULTS ──────────────────────────────────────────────────────────────────

# Medical retrieval model — better for clinical/billing terminology than BGE
DEFAULT_MODEL   = "pritamdeka/S-PubMedBert-MS-MARCO"
COLLECTION_NAME = "cpt_codes"

# ChromaDB hard limit per upsert call
CHROMA_UPSERT_LIMIT = 5000

# Embedding batch sizes
CPU_BATCH = 128
GPU_BATCH = 512


# ── DEVICE DETECTION ──────────────────────────────────────────────────────────

def detect_device() -> str:
    """
    Detect best available device in priority order:
        1. CUDA  — Nvidia GPU (Linux/Windows)
        2. MPS   — Apple Silicon GPU (Mac M1/M2/M3)
        3. CPU   — fallback for all other cases
    """
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"    -> CUDA GPU detected: {name} ({vram:.1f} GB VRAM)")
        return 'cuda'

    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print(f"    -> Apple MPS (M-series GPU) detected")
        return 'mps'

    print(f"    -> No GPU detected — using CPU")
    return 'cpu'


# ── MAIN ──────────────────────────────────────────────────────────────────────

def vectorize(cpt_map_path: str, db_dir: str, model_name: str):

    # Step 1 — load CPT map
    print(f"\n[1] Loading CPT map: {cpt_map_path}")
    with open(cpt_map_path, encoding='utf-8') as f:
        cpt_map = json.load(f)
    print(f"    -> {len(cpt_map):,} CPT codes loaded")

    # Show a sample of what gets embedded
    sample_code = list(cpt_map.keys())[0]
    sample_entry = cpt_map[sample_code]
    print(f"\n    Sample — CPT {sample_code}:")
    print(f"    canonical_description : {sample_entry.get('canonical_description', 'N/A')}")
    print(f"    embed_text (truncated) : {sample_entry.get('embed_text', 'N/A')[:100]}...")

    # Step 2 — detect device
    print(f"\n[2] Detecting device...")
    device           = detect_device()
    embed_batch_size = GPU_BATCH if device in ('cuda', 'mps') else CPU_BATCH
    print(f"    -> Embedding batch size: {embed_batch_size}")

    # Step 3 — load model
    print(f"\n[3] Loading embedding model: {model_name}")
    print(f"    (Downloads on first run, cached locally after)")

    # MPS sometimes has issues with some models — fallback to CPU if load fails
    try:
        model = SentenceTransformer(model_name, device=device)
        print(f"    -> Model loaded on {device.upper()}")
    except Exception as e:
        print(f"    -> Failed to load on {device.upper()}: {e}")
        print(f"    -> Falling back to CPU")
        device = 'cpu'
        embed_batch_size = CPU_BATCH
        model = SentenceTransformer(model_name, device='cpu')
        print(f"    -> Model loaded on CPU")

    # Step 4 — set up ChromaDB
    print(f"\n[4] Setting up ChromaDB at: {db_dir}")
    os.makedirs(db_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=db_dir)

    # Delete existing collection for clean re-run
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"    -> Existing collection deleted (clean re-run)")
    except Exception:
        pass

    collection = client.create_collection(
        name     = COLLECTION_NAME,
        metadata = {"hnsw:space": "cosine"}  # cosine similarity for sentence embeddings
    )
    print(f"    -> Collection '{COLLECTION_NAME}' created")

    # Step 5 — build embedding inputs
    print(f"\n[5] Preparing {len(cpt_map):,} entries...")
    ids       = []
    texts     = []   # embed_text → becomes the vector
    metadatas = []   # stored alongside vector for retrieval

    for code, entry in cpt_map.items():
        embed_text = entry.get('embed_text', entry.get('canonical_description', code))
        ids.append(code)
        texts.append(embed_text)
        metadatas.append({
            'code':                  code,
            'code_type':             entry.get('code_type', 'CPT'),
            'canonical_description': entry.get('canonical_description', ''),
            'source':                entry.get('source', ''),
        })

    print(f"    -> {len(ids):,} entries prepared")
    print(f"\n    What gets embedded per code:")
    print(f"      embed_text = canonical_description + all unique MRF descriptions")
    print(f"      metadata   = code, code_type, canonical_description (for display)")
    print(f"      prices     = NOT here — fetched from parquet at query time via DuckDB")

    # Step 6 — embed
    print(f"\n[6] Embedding {len(texts):,} texts on {device.upper()}...")
    print(f"    (This is the slow step — ~10 min CPU, ~1 min GPU)")
    embeddings = model.encode(
        texts,
        batch_size           = embed_batch_size,
        show_progress_bar    = True,
        normalize_embeddings = True   # required for cosine similarity
    ).tolist()
    print(f"    -> Embeddings done")

    # Step 7 — upsert to ChromaDB in chunks (hard limit: 5461 per call)
    print(f"\n[7] Upserting to ChromaDB in chunks of {CHROMA_UPSERT_LIMIT}...")
    for start in range(0, len(ids), CHROMA_UPSERT_LIMIT):
        end = start + CHROMA_UPSERT_LIMIT
        collection.upsert(
            ids        = ids[start:end],
            embeddings = embeddings[start:end],
            metadatas  = metadatas[start:end],
            documents  = texts[start:end]
        )
        print(f"    -> Upserted {min(end, len(ids)):,} / {len(ids):,}")

    print(f"\n{'='*60}")
    print(f"Vectorization complete")
    print(f"  Model used     : {model_name}")
    print(f"  Device used    : {device.upper()}")
    print(f"  Vectors stored : {len(ids):,} CPT codes")
    print(f"  DB saved to    : {db_dir}")
    print(f"  Collection     : {COLLECTION_NAME}")
    print(f"{'='*60}")

    # Step 8 — sanity check
    print(f"\n[8] Sanity check queries...\n")
    test_queries = [
        "colonoscopy with biopsy",
        "total knee replacement",
        "MRI brain scan",
        "annual wellness visit",
        "lap chole",            # abbreviation — tests medical vocab
        "COLON W/BX",           # billing abbreviation
    ]

    for q in test_queries:
        qvec = model.encode([q], normalize_embeddings=True).tolist()
        results = collection.query(
            query_embeddings = qvec,
            n_results        = 3,
            include          = ['metadatas', 'distances']
        )
        print(f"  Query: '{q}'")
        for meta, dist in zip(results['metadatas'][0], results['distances'][0]):
            print(f"    CPT {meta['code']} (sim={1-dist:.4f}) — {meta['canonical_description']}")
        print()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description='Vectorize CPT description map into ChromaDB — Team Ohio'
    )
    p.add_argument('--cpt_map', required=True,
                   help='Path to cpt_description_map.json')
    p.add_argument('--db_dir',  required=False, default='chroma_db/',
                   help='Directory to save ChromaDB (default: chroma_db/)')
    p.add_argument('--model',   required=False, default=DEFAULT_MODEL,
                   help=f'Embedding model name (default: {DEFAULT_MODEL})')
    args = p.parse_args()

    vectorize(
        cpt_map_path = args.cpt_map,
        db_dir       = args.db_dir,
        model_name   = args.model,
    )