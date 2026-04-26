"""
================================================================================
build_cpt_map.py  —  Team Ohio, Hospital Price Transparency Project
================================================================================

WHAT THIS SCRIPT DOES:
    Builds cpt_description_map.json — the canonical CPT lookup table.

    TWO processing stages:

    STAGE 1 — CMS RVU Layer (PPRRVU25_JAN.csv or .xlsx)
        Loads the CMS Physician Fee Schedule file.
        Extracts one canonical_description per CPT code.
        CPT only — HCPCS Level II codes excluded.
        Junk codes excluded — 406 inactive/meaningless codes removed:
            - 362 "NO ACTIVE CODE DESCRIPTION" entries
            - 25  "AMFS" entries
            - 19  "APC" entries
        These junk codes would pollute ChromaDB search results if kept.

    STAGE 2 — MRF Layer (final_tall_csvs/ and final_wide_csvs/)
        Scans all 73 Arizona hospital MRF CSV files.
        Collects every unique description hospitals used for each CPT code.
        Both Tall and Wide format files handled identically.
        CPT codes may appear in code|1, code|2, or code|3 — all scanned.
        MRF descriptions enrich embed_text for RAG retrieval vocabulary.

    NO MERGING (Approach A removed):
        Each CPT code keeps its own entry.
        Disambiguation of codes sharing the same canonical description
        is handled at query time by resolve_procedure() in retrieval_pipeline.py
        using ambiguity_map.json — not at build time.

OUTPUT FORMAT (one entry per CPT code):
    {
        "45380": {
            "code_type": "CPT",
            "canonical_description": "Colonoscopy and biopsy",
            "source": "CMS_PFS_RVU25A_JAN2025",
            "mrf_descriptions": [
                "COLON SCOPE W/BIOPSY",
                "COLONOSCOPY FLEXIBLE WITH BIOPSY",
                ...
            ],
            "embed_text": "Colonoscopy and biopsy | COLON SCOPE W/BIOPSY | ..."
        }
    }

HOW TO RUN:
    # CMS layer only (quick first pass, no MRF descriptions):
    python build_cpt_map.py --rvu PPRRVU25_JAN.xlsx --output cpt_description_map.json

    # Full run with MRF descriptions:
    python build_cpt_map.py \
        --rvu      PPRRVU25_JAN.xlsx \
        --tall_dir final_tall_csvs/ \
        --wide_dir final_wide_csvs/ \
        --output   cpt_description_map.json

    # Full run with profiling reports (skips hospitals with no CPT codes):
    python build_cpt_map.py \
        --rvu          PPRRVU25_JAN.xlsx \
        --tall_dir     final_tall_csvs/ \
        --wide_dir     final_wide_csvs/ \
        --profile_dir  profiling_reports/ \
        --output       cpt_description_map.json
================================================================================
"""

import argparse
import json
import os
import re
from collections import defaultdict

import pandas as pd


# ── CODE FORMAT VALIDATORS ────────────────────────────────────────────────────
# CPT codes  = exactly 5 digits        e.g. 45380, 99213
# HCPCS codes = letter + 4 digits      e.g. G0439 — excluded in this pipeline

CPT_RE   = re.compile(r'^\d{5}$')
HCPCS_RE = re.compile(r'^[A-Z]\d{4}$')

def classify_code(code) -> str | None:
    """Returns 'CPT', 'HCPCS', or None."""
    if not code:
        return None
    code = str(code).strip().upper()
    if CPT_RE.match(code):   return 'CPT'
    if HCPCS_RE.match(code): return 'HCPCS'
    return None


# ── JUNK CODE EXCLUSION LIST ──────────────────────────────────────────────────
# 406 inactive or meaningless CPT codes that would pollute ChromaDB results.
# Sources:
#   - 362 codes with description "NO ACTIVE CODE DESCRIPTION" in RVU25A
#   - 25  codes with description starting with "AMFS"
#   - 19  codes with description starting with "APC"
#
# IMPORTANT: Replace the placeholder set below with the actual 406 code IDs
# from your teammate's analysis before running.
# Format: EXCLUDED_CODES = {"00000", "00001", ...}
# These are excluded in load_rvu() before any further processing.

EXCLUDED_CODES = {
    # ── paste your 406 junk code IDs here ──
    # Example format (replace with real codes):
    # "00100", "00102", "00103",
}

# Descriptions that indicate a junk/inactive code
# Even if the code ID isn't in EXCLUDED_CODES, these description patterns
# will catch additional junk entries
JUNK_DESCRIPTION_PATTERNS = [
    "NO ACTIVE CODE",
    "AMFS",
    "APC ",
]


# ── MRF HEADER SKIP ───────────────────────────────────────────────────────────
# All MRF files have exactly 2 metadata rows before the real column header:
#   Row 1: hospital metadata (hospital_name, last_updated_on, version...)
#   Row 2: blank or continuation
#   Row 3: real column headers (description, code|1, code|1|type, ...)

MRF_HEADER_SKIP = 2


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 1: CMS RVU File
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def load_rvu(rvu_path: str, excluded: set = None) -> dict:
    """
    Load PPRRVU25_JAN.csv or .xlsx and extract CPT code → canonical description.

    Filters applied (in order):
        1. Skip 9 junk rows at top of file (CMS metadata)
        2. Drop modifier rows (MOD column filled = code variant, not new code)
        3. CPT only — drop HCPCS Level II codes (letter + 4 digits)
        4. Drop junk codes by ID (EXCLUDED_CODES set)
        5. Drop junk codes by description pattern (JUNK_DESCRIPTION_PATTERNS)

    Returns: {code: {code_type, canonical_description, source}}
    """
    print(f"\n[Stage 1] Loading CMS RVU file: {rvu_path}")

    # Handle both Excel and CSV formats
    ext = os.path.splitext(rvu_path)[1].lower()
    if ext in ('.xlsx', '.xls'):
        df = pd.read_excel(rvu_path, skiprows=9, header=0, dtype=str)
    else:
        try:
            df = pd.read_csv(
                rvu_path, skiprows=9, header=0,
                dtype=str, encoding='utf-8'
            )
        except UnicodeDecodeError:
            df = pd.read_csv(
                rvu_path, skiprows=9, header=0,
                dtype=str, encoding='latin-1'
            )

    df.columns        = df.columns.str.strip()
    df['HCPCS']       = df['HCPCS'].str.strip()
    df['DESCRIPTION'] = df['DESCRIPTION'].str.strip()
    df = df.dropna(subset=['HCPCS', 'DESCRIPTION'])

    total_raw = len(df)

    # Filter 1: Drop modifier rows
    # MOD filled = variant of base code (e.g. 99213-25), not a separate code
    if 'MOD' in df.columns:
        df = df[df['MOD'].isna() | (df['MOD'].str.strip() == '')]

    # Filter 2: CPT only — drop HCPCS Level II
    df['code_type'] = df['HCPCS'].apply(classify_code)
    df = df[df['code_type'] == 'CPT']

    after_cpt_filter = len(df)

    # Filter 3: Drop junk codes by ID (from file or hardcoded set)
    effective_excluded = excluded if excluded is not None else EXCLUDED_CODES
    if effective_excluded:
        before = len(df)
        df = df[~df['HCPCS'].isin(effective_excluded)]
        excluded_by_id = before - len(df)
        print(f"  -> {excluded_by_id} junk codes excluded by ID")
    else:
        print(f"  -> No junk codes to exclude by ID")
        excluded_by_id = 0

    # Filter 4: Drop junk codes by description pattern
    before = len(df)
    pattern_mask = df['DESCRIPTION'].str.upper().apply(
        lambda d: any(p in d for p in JUNK_DESCRIPTION_PATTERNS)
    )
    df = df[~pattern_mask]
    excluded_by_pattern = before - len(df)
    if excluded_by_pattern > 0:
        print(f"  -> {excluded_by_pattern} junk codes excluded by description pattern")

    # Build result dict
    result = {}
    for _, row in df.iterrows():
        result[row['HCPCS']] = {
            'code_type':             'CPT',
            'canonical_description': row['DESCRIPTION'],
            'source':                'CMS_PFS_RVU25A_JAN2025',
        }

    print(f"  -> Raw rows in file          : {total_raw:,}")
    print(f"  -> After CPT filter          : {after_cpt_filter:,}")
    print(f"  -> After junk code exclusion : {len(result):,}")
    print(f"  -> Total excluded            : {total_raw - len(result):,}")

    return result


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 2: MRF CSV Files
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def extract_best_code(row: pd.Series, code_cols: list) -> str | None:
    """
    Scan code|1, code|2, code|3 ... in order.
    Return the first valid CPT code found.
    HCPCS Level II codes are skipped.
    """
    for col in code_cols:
        val = row.get(col)
        if val and str(val).strip().upper() not in ('NAN', 'NONE', ''):
            code = str(val).strip().upper()
            if classify_code(code) == 'CPT':
                return code
    return None


def load_profile_hints(profile_dir: str) -> dict:
    """
    Read profiling JSONs to find which hospitals have no CPT codes.
    Those hospitals are skipped during MRF scanning to save time.

    Returns: {basename: has_cpt (bool)}
    """
    if not profile_dir or not os.path.isdir(profile_dir):
        return {}

    print(f"\n  [Profiles] Reading from: {profile_dir}")
    hints = {}
    for fname in os.listdir(profile_dir):
        if not fname.endswith('.json'):
            continue
        try:
            with open(os.path.join(profile_dir, fname)) as f:
                report = json.load(f)
            has_cpt = report.get('code_checks', {}).get('has_CPT_or_HCPCS', True)
            base    = (fname
                       .replace('_tall_report.json', '')
                       .replace('_wide_report.json', ''))
            hints[base] = has_cpt
        except Exception as e:
            print(f"    [WARN] {fname}: {e}")

    print(f"  -> Hints loaded for {len(hints)} hospitals")
    return hints


def scan_mrf_folder(
    folder_path: str,
    label: str,
    hints: dict,
    desc_map: defaultdict
) -> tuple:
    """
    Scan all CSVs in one folder (tall or wide) and collect
    unique descriptions per CPT code.

    Both Tall and Wide formats share the same lefthand columns
    (description, code|1 ... code|N). Wide payer columns are ignored.

    Returns: (files_processed, rows_processed, files_skipped)
    """
    csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
    if not csv_files:
        print(f"  [WARN] No CSV files found in {folder_path}")
        return 0, 0, 0

    print(f"\n  [{label}] {len(csv_files)} files in {folder_path}")
    processed = skipped = total_rows = 0

    for fname in sorted(csv_files):
        fpath = os.path.join(folder_path, fname)
        base  = fname.replace('.csv', '')

        # Skip hospitals confirmed to have no CPT codes
        if hints.get(base) is False:
            print(f"    [SKIP] {fname} — no CPT codes per profiling report")
            skipped += 1
            continue

        try:
            # Skip 2 metadata rows, row 3 = real column headers
            # latin-1 handles Windows-encoded MRF files
            df = pd.read_csv(
                fpath,
                skiprows   = MRF_HEADER_SKIP,
                header     = 0,
                dtype      = str,
                low_memory = True,
                encoding   = 'latin-1',
                usecols    = lambda c: (
                    c == 'description' or
                    bool(re.match(r'^code\|\d+$', c))
                )
            )

            if 'description' not in df.columns:
                print(f"    [SKIP] {fname} — no description column")
                continue

            # Find all code columns sorted numerically
            code_cols = sorted(
                [c for c in df.columns if re.match(r'^code\|\d+$', c)],
                key=lambda c: int(c.split('|')[1])
            )
            if not code_cols:
                print(f"    [SKIP] {fname} — no code columns")
                continue

            # Clean descriptions
            df['description'] = df['description'].str.strip().str.upper()
            df = df[df['description'].notna() & (df['description'] != '')]

            # Find best CPT code per row (HCPCS excluded)
            df['best_code'] = df.apply(
                lambda r: extract_best_code(r, code_cols), axis=1
            )
            valid = df[df['best_code'].notna()]

            if len(valid) == 0:
                print(f"    [WARN] {fname} — no valid CPT codes found")
                continue

            # Collect unique descriptions per code
            for code, grp in valid.groupby('best_code'):
                unique = set(grp['description'].unique()) - {'', 'NAN', 'NONE'}
                desc_map[code].update(unique)

            total_rows += len(valid)
            processed  += 1
            print(f"    ok  {fname}: {len(valid):,} valid rows "
                  f"({len(code_cols)} code cols scanned)")

        except Exception as e:
            print(f"    [ERROR] {fname}: {e}")

    return processed, total_rows, skipped


def load_mrf_descriptions(
    tall_dir: str,
    wide_dir: str,
    profile_dir: str
) -> dict:
    """
    Scan final_tall_csvs/ and final_wide_csvs/ and collect
    unique descriptions per CPT code across all 73 hospitals.

    Returns: {code: set_of_unique_descriptions}
    """
    print(f"\n[Stage 2] Scanning MRF files for hospital descriptions")
    hints    = load_profile_hints(profile_dir)
    desc_map = defaultdict(set)

    tp = tr = ts = 0

    if tall_dir and os.path.isdir(tall_dir):
        p, r, s = scan_mrf_folder(tall_dir, 'TALL', hints, desc_map)
        tp += p; tr += r; ts += s
    elif tall_dir:
        print(f"  [WARN] --tall_dir not found: {tall_dir}")

    if wide_dir and os.path.isdir(wide_dir):
        p, r, s = scan_mrf_folder(wide_dir, 'WIDE', hints, desc_map)
        tp += p; tr += r; ts += s
    elif wide_dir:
        print(f"  [WARN] --wide_dir not found: {wide_dir}")

    print(f"\n  -> Files processed : {tp}")
    print(f"  -> Files skipped   : {ts}")
    print(f"  -> Valid rows read : {tr:,}")
    print(f"  -> Unique codes    : {len(desc_map):,}")

    return {k: v for k, v in desc_map.items()}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EMBED TEXT BUILDER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_embed_text(entry: dict) -> str:
    """
    Build the embed_text field from canonical + MRF descriptions.

    Format: "canonical | mrf_desc_1 | mrf_desc_2 | ..."

    The canonical description comes FIRST so it anchors the vector.
    MRF descriptions follow — they add vocabulary breadth so hospital
    billing abbreviations like "COLON W/BX" still match "colonoscopy biopsy".

    Duplicates (MRF descriptions matching canonical) are removed.
    """
    canonical = entry.get('canonical_description', '')
    mrf       = entry.get('mrf_descriptions', [])

    parts = [canonical]
    for desc in mrf:
        if desc.upper() != canonical.upper():
            parts.append(desc)

    return ' | '.join(parts) if parts else canonical



# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# JUNK CODE LOADER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def load_excluded_codes(junk_codes_path: str) -> set:
    """
    Load junk code IDs from a JSON file at runtime.
    Supports three formats:
        Format A — plain list:       ["00100", "00102", ...]
        Format B — dict with key:    {"codes": ["00100", ...]}
        Format C — dict keyed by code: {"00100": {...}, ...}
    """
    with open(junk_codes_path, encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, list):
        return set(str(c).strip() for c in data)
    if isinstance(data, dict) and 'codes' in data:
        return set(str(c).strip() for c in data['codes'])
    if isinstance(data, dict):
        return set(str(k).strip() for k in data.keys())
    return set()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN BUILD FUNCTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_map(
    rvu_path: str,
    tall_dir: str,
    wide_dir: str,
    profile_dir: str,
    output_path: str,
    junk_codes_path: str = None
):
    """
    Main build function — runs both stages and saves the JSON.

    Stage 1: Load CMS RVU → canonical descriptions, junk codes excluded
    Stage 2: Scan MRFs    → collect hospital descriptions per code
    Save:    Write JSON   → one entry per CPT code, embed_text built
    """

    # Load junk codes — combine hardcoded set + file
    excluded = set(EXCLUDED_CODES)
    if junk_codes_path and os.path.exists(junk_codes_path):
        from_file = load_excluded_codes(junk_codes_path)
        excluded.update(from_file)
        print(f"\nJunk codes: {len(from_file):,} from file + {len(EXCLUDED_CODES)} hardcoded = {len(excluded):,} total")
    elif junk_codes_path:
        print(f"\n[WARN] --junk_codes file not found: {junk_codes_path}")

    # Stage 1 — CMS canonical descriptions (junk codes excluded)
    cpt_map = load_rvu(rvu_path, excluded)

    # Stage 2 — MRF descriptions
    if tall_dir or wide_dir:
        mrf_desc_map = load_mrf_descriptions(tall_dir, wide_dir, profile_dir)

        enriched = new_codes = 0
        for code, descs in mrf_desc_map.items():
            desc_list = sorted(descs)
            if code in cpt_map:
                # Enrich existing entry with hospital descriptions
                cpt_map[code]['mrf_descriptions'] = desc_list
                enriched += 1
            else:
                # Code seen in MRFs but not in CMS file
                # Skip if it's a junk code
                if code in (excluded if excluded is not None else EXCLUDED_CODES):
                    continue
                # Only add CPT codes
                ct = classify_code(code)
                if ct == 'CPT':
                    cpt_map[code] = {
                        'code_type':             'CPT',
                        'canonical_description': desc_list[0],
                        'mrf_descriptions':      desc_list,
                        'source':                'MRF_FALLBACK',
                    }
                    new_codes += 1

        print(f"\n  -> {enriched:,} codes enriched with MRF descriptions")
        print(f"  -> {new_codes:,} new codes added from MRF (not in CMS file)")

    else:
        print(f"\n[Stage 2] No --tall_dir or --wide_dir — skipping MRF layer")

    # Build embed_text for every entry
    for entry in cpt_map.values():
        entry['embed_text'] = build_embed_text(entry)

    # Save
    os.makedirs(
        os.path.dirname(output_path) if os.path.dirname(output_path) else '.',
        exist_ok=True
    )
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(cpt_map, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Build complete")
    print(f"  Total CPT entries : {len(cpt_map):,}")
    print(f"  Saved to          : {output_path}")
    print(f"{'='*60}")

    # Spot checks
    print(f"\nSpot checks:")
    for code in ['45380', '27447', '99213']:
        if code in cpt_map:
            e = cpt_map[code]
            print(f"\n  CPT {code}:")
            print(f"    canonical      : {e['canonical_description']}")
            print(f"    mrf count      : {len(e.get('mrf_descriptions', []))}")
            print(f"    embed_text     : {e['embed_text'][:100]}...")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CLI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description='Build cpt_description_map.json — Team Ohio'
    )
    p.add_argument('--rvu',
        required=True,
        help='Path to PPRRVU25_JAN.csv or .xlsx')
    p.add_argument('--tall_dir',
        required=False, default=None,
        help='Path to final_tall_csvs/ folder')
    p.add_argument('--wide_dir',
        required=False, default=None,
        help='Path to final_wide_csvs/ folder')
    p.add_argument('--profile_dir',
        required=False, default=None,
        help='Path to profiling JSONs folder (optional)')
    p.add_argument('--output',
        required=False, default='cpt_description_map.json',
        help='Output JSON path (default: cpt_description_map.json)')
    p.add_argument('--junk_codes',
        required=False, default=None,
        help='Path to JSON file with junk code IDs to exclude (e.g. chroma_exclude_codes.json)')
    args = p.parse_args()

    build_map(
        rvu_path        = args.rvu,
        tall_dir        = args.tall_dir,
        wide_dir        = args.wide_dir,
        profile_dir     = args.profile_dir,
        output_path     = args.output,
        junk_codes_path = args.junk_codes,
    )