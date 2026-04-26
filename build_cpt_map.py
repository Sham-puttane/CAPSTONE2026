"""
================================================================================
build_cpt_map.py  —  Team Ohio, Hospital Price Transparency Project
================================================================================

WHAT THIS SCRIPT DOES:
    Builds cpt_description_map.json with one entry per CPT/HCPCS code.
    Each entry has:
        canonical_description  : consistent CMS label, used for display in answers
        mrf_descriptions       : all unique descriptions seen across hospital MRFs
        embed_text             : both combined, goes into ChromaDB as the vector

MRF FILE STRUCTURE ASSUMED:
    Row 1 : hospital metadata (hospital_name, last_updated_on, version, etc.)
    Row 2 : blank or continuation of metadata
    Row 3 : real column headers (description, code|1, code|1|type, ...)
    Row 4+: actual data

    Both Tall (final_tall_csvs/) and Wide (final_wide_csvs/) are handled.
    Both formats share the same lefthand columns for description and codes.
    Wide files just have additional payer columns to the right — ignored here.

HOW TO RUN:
    # CMS only (no MRF descriptions yet):
    python build_cpt_map.py \
        --rvu    PPRRVU25_JAN.csv \
        --output data/cpt_description_map.json

    # Full run with both Tall and Wide MRF folders:
    python build_cpt_map.py \
        --rvu      PPRRVU25_JAN.csv \
        --tall_dir final_tall_csvs/ \
        --wide_dir final_wide_csvs/ \
        --output   data/cpt_description_map.json

    # Full run with profiling reports (skips hospitals with no CPT codes):
    python build_cpt_map.py \
        --rvu          PPRRVU25_JAN.csv \
        --tall_dir     final_tall_csvs/ \
        --wide_dir     final_wide_csvs/ \
        --profile_dir  profiling_reports/ \
        --output       data/cpt_description_map.json
================================================================================
"""

import argparse
import json
import re
import os
from collections import defaultdict
import pandas as pd


# ── CODE FORMAT VALIDATORS ────────────────────────────────────────────────────
# CPT codes  = exactly 5 digits        e.g. 45380, 99213
# HCPCS codes = letter + 4 digits      e.g. G0439, A0021

CPT_RE   = re.compile(r'^\d{5}$')
HCPCS_RE = re.compile(r'^[A-Z]\d{4}$')

def classify_code(code):
    if not code:
        return None
    code = str(code).strip().upper()
    if CPT_RE.match(code):   return 'CPT'
    if HCPCS_RE.match(code): return 'HCPCS'
    return None


# ── LAYER 1: CMS RVU FILE ─────────────────────────────────────────────────────
# PPRRVU25_JAN.csv from RVU25A.zip downloaded from CMS.
# Used only for code + description. All payment/RVU columns are ignored.
# File has 9 junk rows before real data — skiprows=9 handles that.

def load_rvu(rvu_path):
    print(f"\n[Layer 1] Loading CMS RVU file: {rvu_path}")

    ext = os.path.splitext(rvu_path)[1].lower()
    if ext in ('.xlsx', '.xls'):
        # Excel file — openpyxl handles it, skiprows skips the 9 junk rows
        df = pd.read_excel(rvu_path, skiprows=9, header=0, dtype=str)
    else:
        # CSV file — try utf-8 first, fall back to latin-1 for Windows-encoded files
        try:
            df = pd.read_csv(rvu_path, skiprows=9, header=0, dtype=str, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(rvu_path, skiprows=9, header=0, dtype=str, encoding='latin-1')

    df.columns = df.columns.str.strip()
    df['HCPCS']       = df['HCPCS'].str.strip()
    df['DESCRIPTION'] = df['DESCRIPTION'].str.strip()
    df = df.dropna(subset=['HCPCS', 'DESCRIPTION'])

    # Drop modifier rows — MOD filled means variant of a base code, not new code
    if 'MOD' in df.columns:
        df = df[df['MOD'].isna() | (df['MOD'].str.strip() == '')]

    df['code_type'] = df['HCPCS'].apply(classify_code)
    df = df[df['code_type'] == 'CPT']  # CPT only — drop HCPCS Level II codes

    result = {}
    for _, row in df.iterrows():
        result[row['HCPCS']] = {
            'code_type':             row['code_type'],
            'canonical_description': row['DESCRIPTION'],
            'source':                'CMS_PFS_RVU25A_JAN2025',
        }
    print(f"  -> {len(result):,} codes loaded")
    return result


# ── LAYER 2: MRF CSV FILES ───────────────────────────────────────────────────
# Raw CSV files from hospitalpricingfiles.org.
#
# HEADER STRUCTURE (all your MRFs):
#   skiprows=2 — always skip exactly the first 2 rows:
#       Row 1: hospital metadata (hospital_name, last_updated_on, version, etc.)
#       Row 2: blank or continuation row
#       Row 3: real column headers — description, code|1, code|1|type, ...
#
# BOTH TALL AND WIDE FORMATS:
#   Tall files (final_tall_csvs/): one payer per row
#   Wide files (final_wide_csvs/): one procedure per row, many payer columns
#   For description harvesting we only read the LEFT side of the file
#   (description + code columns) which is identical in both formats.
#
# CPT LOCATION VARIES BY HOSPITAL:
#   Some hospitals: CPT in code|1
#   Copper Springs: CPT in code|3 (code|1=CDM, code|2=RC, code|3=CPT)
#   Script scans all code columns and picks first valid CPT/HCPCS found.

MRF_HEADER_SKIP = 2


def extract_best_code(row, code_cols):
    """Scans code|1 through code|N, returns first valid CPT/HCPCS found."""
    for col in code_cols:
        val = row.get(col)
        if val and str(val).strip().upper() not in ('NAN', 'NONE', ''):
            code = str(val).strip().upper()
            if classify_code(code):
                return code
    return None


def load_profile_hints(profile_dir):
    """
    Reads profiling JSONs to find which hospitals have no CPT codes at all.
    Those get skipped to save scanning time.
    """
    if not profile_dir or not os.path.isdir(profile_dir):
        return {}
    print(f"\n[Profiles] Reading from: {profile_dir}")
    hints = {}
    for fname in os.listdir(profile_dir):
        if not fname.endswith('.json'):
            continue
        try:
            with open(os.path.join(profile_dir, fname)) as f:
                report = json.load(f)
            has_cpt = report.get('code_checks', {}).get('has_CPT_or_HCPCS', True)
            base = (fname
                    .replace('_tall_report.json', '')
                    .replace('_wide_report.json', ''))
            hints[base] = has_cpt
        except Exception as e:
            print(f"  [WARN] {fname}: {e}")
    print(f"  -> Hints loaded for {len(hints)} hospitals")
    return hints


def scan_mrf_folder(folder_path, label, hints, desc_map):
    """
    Scans all CSVs in one folder (tall or wide) and updates desc_map in place.
    Returns (files_processed, rows_processed, files_skipped) counts.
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

        # Skip hospitals where profiling confirmed no CPT/HCPCS codes
        if hints.get(base) is False:
            print(f"    [SKIP] {fname} — no CPT/HCPCS per profiling report")
            skipped += 1
            continue

        try:
            # Skip exactly 2 metadata rows, row 3 = real column headers
            # encoding='latin-1' handles Windows-encoded MRF files
            df = pd.read_csv(
                fpath,
                skiprows=MRF_HEADER_SKIP,
                header=0,
                dtype=str,
                low_memory=True,
                encoding='latin-1',
                usecols=lambda c: (
                    c == 'description' or
                    bool(re.match(r'^code\|\d+$', c))
                )
            )

            if 'description' not in df.columns:
                print(f"    [SKIP] {fname} — no description column after skip")
                continue

            # Find all code|N columns sorted numerically
            code_cols = sorted(
                [c for c in df.columns if re.match(r'^code\|\d+$', c)],
                key=lambda c: int(c.split('|')[1])
            )
            if not code_cols:
                print(f"    [SKIP] {fname} — no code columns found")
                continue

            # Clean description, drop blank rows
            df['description'] = df['description'].str.strip().str.upper()
            df = df[df['description'].notna() & (df['description'] != '')]

            # Find best CPT/HCPCS per row
            df['best_code'] = df.apply(
                lambda r: extract_best_code(r, code_cols), axis=1
            )
            valid = df[df['best_code'].notna()]

            if len(valid) == 0:
                print(f"    [WARN] {fname} — no valid CPT/HCPCS in any code column")
                continue

            # Collect unique descriptions per code
            for code, grp in valid.groupby('best_code'):
                unique = set(grp['description'].unique()) - {'', 'NAN', 'NONE'}
                desc_map[code].update(unique)

            total_rows += len(valid)
            processed  += 1
            print(f"    ok  {fname}: {len(valid):,} valid rows ({len(code_cols)} code cols scanned)")

        except Exception as e:
            print(f"    [ERROR] {fname}: {e}")

    return processed, total_rows, skipped


def load_mrf_descriptions(tall_dir, wide_dir, profile_dir):
    """
    Scans final_tall_csvs/ and final_wide_csvs/ and collects unique descriptions
    per CPT/HCPCS code across all hospitals.
    Returns {code: set_of_unique_descriptions}
    """
    print(f"\n[Layer 2] Scanning MRF files")
    hints    = load_profile_hints(profile_dir)
    desc_map = defaultdict(set)

    total_processed = total_rows = total_skipped = 0

    if tall_dir and os.path.isdir(tall_dir):
        p, r, s = scan_mrf_folder(tall_dir, 'TALL', hints, desc_map)
        total_processed += p; total_rows += r; total_skipped += s
    elif tall_dir:
        print(f"  [WARN] --tall_dir not found: {tall_dir}")

    if wide_dir and os.path.isdir(wide_dir):
        p, r, s = scan_mrf_folder(wide_dir, 'WIDE', hints, desc_map)
        total_processed += p; total_rows += r; total_skipped += s
    elif wide_dir:
        print(f"  [WARN] --wide_dir not found: {wide_dir}")

    print(f"\n  -> Files processed : {total_processed}")
    print(f"  -> Files skipped   : {total_skipped}")
    print(f"  -> Valid rows read : {total_rows:,}")
    print(f"  -> Unique codes    : {len(desc_map):,}")

    return {k: v for k, v in desc_map.items()}


# ── EMBED TEXT ────────────────────────────────────────────────────────────────
# Combines both layers into one string for ChromaDB embedding.
# Format: "canonical_description | mrf_desc_1 | mrf_desc_2 | ..."
# The canonical description always comes first.
# MRF descriptions that are identical to the canonical are deduplicated.

def build_embed_text(entry):
    parts = [entry['canonical_description']]
    for d in entry.get('mrf_descriptions', []):
        if d.upper() != entry['canonical_description'].upper():
            parts.append(d)
    return ' | '.join(parts)


# ── MAIN ──────────────────────────────────────────────────────────────────────

def build_map(rvu_path, tall_dir, wide_dir, profile_dir, output_path):

    # Layer 1 — CMS canonical descriptions
    cpt_map = load_rvu(rvu_path)

    # Layer 2 — MRF descriptions from tall and wide folders
    if tall_dir or wide_dir:
        mrf_desc_map = load_mrf_descriptions(tall_dir, wide_dir, profile_dir)
        enriched = new_codes = 0
        for code, descs in mrf_desc_map.items():
            desc_list = sorted(descs)
            if code in cpt_map:
                cpt_map[code]['mrf_descriptions'] = desc_list
                enriched += 1
            else:
                # Valid code seen in MRFs but absent from CMS file
                # Only add if it's a CPT code — skip HCPCS
                ct = classify_code(code)
                if ct == 'CPT':
                    cpt_map[code] = {
                        'code_type':             ct,
                        'canonical_description': desc_list[0],
                        'mrf_descriptions':      desc_list,
                        'source':                'MRF_FALLBACK',
                    }
                    new_codes += 1
        print(f"\n  -> {enriched:,} existing codes enriched with MRF descriptions")
        print(f"  -> {new_codes:,} new codes added from MRF data (not in CMS file)")
    else:
        print(f"\n[Layer 2] No --tall_dir or --wide_dir provided — skipping MRF layer")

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
    print(f"Saved {len(cpt_map):,} codes -> {output_path}")
    if '45380' in cpt_map:
        print(f"\nSample (CPT 45380):")
        print(json.dumps(cpt_map['45380'], indent=4))
    print('='*60)


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description='Build cpt_description_map.json — Team Ohio price transparency project'
    )
    p.add_argument('--rvu',
        required=True,
        help='Path to PPRRVU25_JAN.csv (from RVU25A.zip downloaded from CMS)')
    p.add_argument('--tall_dir',
        required=False, default=None,
        help='Path to final_tall_csvs/ folder')
    p.add_argument('--wide_dir',
        required=False, default=None,
        help='Path to final_wide_csvs/ folder')
    p.add_argument('--profile_dir',
        required=False, default=None,
        help='Path to folder containing profiling JSONs (optional)')
    p.add_argument('--output',
        required=False, default='data/cpt_description_map.json',
        help='Output path for the JSON (default: data/cpt_description_map.json)')
    args = p.parse_args()

    build_map(
        rvu_path    = args.rvu,
        tall_dir    = args.tall_dir,
        wide_dir    = args.wide_dir,
        profile_dir = args.profile_dir,
        output_path = args.output,
    )