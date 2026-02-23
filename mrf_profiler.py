"""
Hospital MRF (Machine-Readable File) Profiler
=============================================
Run this on each hospital CSV to get a standardized profile.
Works for both Schema A (wide/payer-as-columns) and Schema B (long/payer-as-rows).

Usage:
    python mrf_profiler.py <path_to_csv>
    python mrf_profiler.py file1.csv file2.csv file3.csv

Output:
    Prints a structured profile to stdout.
    Also saves a JSON summary to <filename>_profile.json
"""

import pandas as pd
import csv
import sys
import json
import os
import re
from collections import Counter, defaultdict

# ============================================================
# 1. DETECT HEADER ROW
# ============================================================
def find_header_row(filepath, max_check=10):
    """
    Detect header by finding row containing 'description' and ('code' or 'standard_charge').
    Uses csv.reader to correctly handle embedded newlines in quoted fields.
    """
    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if i >= max_check:
                    break
                row_lower = [str(cell).lower().strip() for cell in row]
                row_text = ' '.join(row_lower)
                if 'description' in row_text and ('code' in row_text or 'standard_charge' in row_text):
                    return i
    except Exception:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            for i in range(max_check):
                line = f.readline().lower()
                if 'description' in line and ('code' in line or 'standard_charge' in line):
                    return i
    return 0

# ============================================================
# 2. DETECT SCHEMA TYPE
# ============================================================
def detect_schema_type(columns):
    """
    Schema A (Wide): payer names embedded in headers like standard_charge|Aetna|Plan|negotiated_dollar
    Schema B (Long): has payer_name and plan_name columns
    """
    cols_lower = [c.lower().strip() for c in columns]
    has_payer_col = 'payer_name' in cols_lower or 'payer name' in cols_lower
    has_plan_col = 'plan_name' in cols_lower or 'plan name' in cols_lower

    payer_encoded_cols = [c for c in columns if c.count('|') >= 2 and 'standard_charge' in c.lower()]

    if has_payer_col and has_plan_col:
        return 'B_LONG'
    elif len(payer_encoded_cols) > 10:
        return 'A_WIDE'
    elif has_payer_col or has_plan_col:
        return 'B_LONG'
    elif len(payer_encoded_cols) > 0:
        return 'A_WIDE'
    else:
        return 'UNKNOWN'

# ============================================================
# 3. EXTRACT METADATA ROWS
# ============================================================
def extract_metadata(filepath, header_row):
    metadata = {}
    if header_row == 0:
        return metadata

    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            reader = csv.reader(f)
            rows = []
            for i, row in enumerate(reader):
                if i >= header_row:
                    break
                rows.append(row)

        if len(rows) >= 2:
            keys = [str(cell).strip() for cell in rows[0] if str(cell).strip()]
            vals = [str(cell).strip() for cell in rows[1]]
            for k, v in zip(keys, vals):
                k_clean = k.lower().replace(' ', '_').replace('\n', '_').replace('\r', '')
                v_clean = v.replace('\n', ' ').replace('\r', '').strip()
                if k_clean and k_clean != 'nan' and v_clean:
                    metadata[k_clean] = v_clean
    except Exception as e:
        metadata['_parse_error'] = str(e)

    return metadata

# ============================================================
# 4. PROFILE SCHEMA A (WIDE FORMAT)
# ============================================================
def profile_schema_a(columns):
    """Extract payer/plan info encoded in column headers (no need for df)."""
    profile = {}

    payer_plans = set()
    charge_fields_found = set()
    payer_col_groups = defaultdict(list)

    for col in columns:
        parts = col.split('|')
        if len(parts) >= 3 and 'standard_charge' in parts[0].lower():
            payer = parts[1].strip()
            plan = parts[2].strip()
            payer_plans.add((payer, plan))

            if len(parts) >= 4:
                charge_field = parts[3].strip().lower()
                charge_fields_found.add(charge_field)

            payer_col_groups[(payer, plan)].append(col)

        elif len(parts) >= 3 and ('estimated_amount' in parts[0].lower() or 'additional_payer_notes' in parts[0].lower()):
            payer = parts[1].strip()
            plan = parts[2].strip()
            payer_plans.add((payer, plan))
            payer_col_groups[(payer, plan)].append(col)

    payers = sorted(set(p for p, _ in payer_plans))
    plans_by_payer = defaultdict(list)
    for p, pl in sorted(payer_plans):
        plans_by_payer[p].append(pl)

    profile['unique_payers'] = payers
    profile['payer_count'] = len(payers)
    profile['unique_payer_plan_combos'] = len(payer_plans)
    profile['plans_per_payer'] = {p: pls for p, pls in sorted(plans_by_payer.items())}
    profile['charge_fields_in_headers'] = sorted(charge_fields_found)
    profile['columns_per_payer_plan'] = {
        f"{p}|{pl}": len(cols)
        for (p, pl), cols in sorted(payer_col_groups.items(), key=lambda x: -len(x[1]))[:5]
    }

    base_charge_cols = []
    for col in columns:
        col_lower = col.lower()
        if col_lower in ['standard_charge|gross', 'standard_charge|discounted_cash',
                         'standard_charge|min', 'standard_charge|max']:
            base_charge_cols.append(col)
    profile['base_charge_columns'] = base_charge_cols

    return profile

# ============================================================
# 5. STREAMING: SCHEMA B (LONG)
# ============================================================
def profile_schema_b_streaming(filepath, header_row, chosen_engine, columns, chunksize=100_000):
    profile = {}

    cols_lower = {c.lower().strip(): c for c in columns}
    payer_col = cols_lower.get('payer_name') or cols_lower.get('payer name')
    plan_col = cols_lower.get('plan_name') or cols_lower.get('plan name')

    payer_counter = Counter()
    payer_set = set()
    plan_set = set()
    combo_set = set()

    if not payer_col and not plan_col:
        return profile

    read_kwargs = dict(
        skiprows=header_row,
        encoding="latin-1",
        on_bad_lines='skip',
        engine=chosen_engine,
        chunksize=chunksize
    )
    if chosen_engine == 'c':
        read_kwargs['low_memory'] = False

    for chunk in pd.read_csv(filepath, **read_kwargs):
        if payer_col and payer_col in chunk.columns:
            payer_vals = chunk[payer_col].dropna().astype(str).str.strip()
            payer_counter.update(payer_vals.tolist())
            payer_set.update(payer_vals.unique().tolist())

        if plan_col and plan_col in chunk.columns:
            plan_vals = chunk[plan_col].dropna().astype(str).str.strip()
            plan_set.update(plan_vals.unique().tolist())

        if payer_col and plan_col and payer_col in chunk.columns and plan_col in chunk.columns:
            sub = chunk[[payer_col, plan_col]].dropna()
            if not sub.empty:
                p = sub[payer_col].astype(str).str.strip().tolist()
                pl = sub[plan_col].astype(str).str.strip().tolist()
                combo_set.update(zip(p, pl))

    profile['unique_payers'] = sorted(payer_set)
    profile['payer_count'] = len(payer_set)
    profile['unique_plans'] = sorted(plan_set)
    profile['plan_count'] = len(plan_set)
    profile['unique_payer_plan_combos'] = len(combo_set)
    profile['rows_per_payer'] = dict(payer_counter.most_common(10))

    plans_by_payer = defaultdict(set)
    for p, pl in combo_set:
        plans_by_payer[p].add(pl)
    profile['plans_per_payer'] = {p: sorted(list(pls)) for p, pls in sorted(plans_by_payer.items())}

    profile['charge_columns'] = [c for c in columns if
                                ('standard_charge' in c.lower()
                                 or 'estimated_amount' in c.lower()
                                 or 'negotiated' in c.lower())]
    return profile

# ============================================================
# 6. STREAMING COMMON PROFILING (ALL ROWS, SAFE FOR 10K COLS)
# ============================================================
def profile_common_streaming(filepath, header_row, chosen_engine, columns, schema_type, chunksize=100_000):
    """
    Full-file streaming profile.

    IMPORTANT for 10K+ columns:
    - Do NOT do chunk.isnull().sum().sum() (too expensive on wide files)
    - Do NOT numeric-convert every column
    - Focus quality stats on a targeted subset of columns
    """
    profile = {}

    # Identify key columns
    desc_col = next((c for c in columns if c.lower().strip() == 'description'), None)
    setting_col = next((c for c in columns if c.lower().strip() == 'setting'), None)
    billing_col = next((c for c in columns if c.lower().strip() == 'billing_class'), None)

    code_type_cols = [c for c in columns if re.match(r'code\|?\d*\|type', c.lower().strip())]
    code_cols = [c for c in columns if re.match(r'code\|?\d*$', c.lower().strip())]
    method_cols = [c for c in columns if 'methodology' in c.lower()]

    gross_col = next((c for c in columns if c.lower().strip() == 'standard_charge|gross'), None)
    cash_col  = next((c for c in columns if c.lower().strip() == 'standard_charge|discounted_cash'), None)
    min_col   = next((c for c in columns if c.lower().strip() == 'standard_charge|min'), None)
    max_col   = next((c for c in columns if c.lower().strip() == 'standard_charge|max'), None)

    total_rows = 0

    procedure_set = set()
    procedure_samples = []

    code_types_found = set()
    methodologies_found = set()
    settings_counter = Counter()
    billing_counter = Counter()

    # Charge presence
    charge_presence = {
        'gross': {'column_exists': gross_col is not None, 'non_null_count': 0, 'valid_numeric_count': 0, 'sample_values': []},
        'discounted_cash': {'column_exists': cash_col is not None, 'non_null_count': 0, 'valid_numeric_count': 0, 'sample_values': []},
        'min': {'column_exists': min_col is not None, 'non_null_count': 0, 'valid_numeric_count': 0, 'sample_values': []},
        'max': {'column_exists': max_col is not None, 'non_null_count': 0, 'valid_numeric_count': 0, 'sample_values': []},
    }

    # Data quality (targeted)
    placeholder_999999999_count = 0
    total_cells_targeted = 0
    total_null_cells_targeted = 0

    # Choose a targeted set of columns to compute null/placeholder stats on.
    # For Schema A with 10K columns, this keeps runtime sane.
    targeted_cols = []
    for c in [desc_col, setting_col, billing_col, gross_col, cash_col, min_col, max_col]:
        if c and c in columns:
            targeted_cols.append(c)
    targeted_cols += code_cols[:10]       # only first 10 code cols
    targeted_cols += code_type_cols[:10]  # only first 10 code_type cols
    targeted_cols += method_cols[:10]     # only first 10 methodology cols
    targeted_cols = [c for c in targeted_cols if c is not None]

    read_kwargs = dict(
        skiprows=header_row,
        encoding="latin-1",
        on_bad_lines='skip',
        engine=chosen_engine,
        chunksize=chunksize
    )
    if chosen_engine == 'c':
        read_kwargs['low_memory'] = False

    def _to_numeric(series):
        return pd.to_numeric(series, errors='coerce')

    def _update_charge(name, col, chunk):
        if not col or col not in chunk.columns:
            return
        non_null = chunk[col].dropna()
        charge_presence[name]['non_null_count'] += int(len(non_null))
        if len(non_null) > 0:
            numeric = _to_numeric(non_null).dropna()
            real_values = numeric[(numeric > 0) & (numeric < 999999999)]
            charge_presence[name]['valid_numeric_count'] += int(len(real_values))
            if len(charge_presence[name]['sample_values']) < 5 and len(real_values) > 0:
                needed = 5 - len(charge_presence[name]['sample_values'])
                charge_presence[name]['sample_values'].extend(real_values.head(needed).tolist())

    for chunk in pd.read_csv(filepath, **read_kwargs):
        n = len(chunk)
        total_rows += n

        # description
        if desc_col and desc_col in chunk.columns:
            vals = chunk[desc_col].dropna().astype(str).str.strip()
            if not vals.empty:
                if len(procedure_samples) < 10:
                    needed = 10 - len(procedure_samples)
                    procedure_samples.extend(vals.head(needed).tolist())
                # NOTE: if this becomes too large, switch to approximate method.
                procedure_set.update(vals.unique().tolist())

        # code types
        for ctc in code_type_cols:
            if ctc in chunk.columns:
                ctvals = chunk[ctc].dropna().astype(str).str.strip().unique().tolist()
                for v in ctvals:
                    if v:
                        code_types_found.add(v)

        # setting / billing
        if setting_col and setting_col in chunk.columns:
            settings_counter.update(chunk[setting_col].dropna().astype(str).str.strip().tolist())
        if billing_col and billing_col in chunk.columns:
            billing_counter.update(chunk[billing_col].dropna().astype(str).str.strip().tolist())

        # methodologies
        for mc in method_cols:
            if mc in chunk.columns:
                mvals = chunk[mc].dropna().astype(str).str.strip().unique().tolist()
                for v in mvals:
                    if v:
                        methodologies_found.add(v)

        # targeted null stats (safe)
        if targeted_cols:
            sub = chunk[targeted_cols]
            total_cells_targeted += int(sub.shape[0] * sub.shape[1])
            total_null_cells_targeted += int(sub.isnull().sum().sum())

        # targeted placeholder stats (safe)
        for col in [gross_col, cash_col, min_col, max_col] + code_cols[:10]:
            if col and col in chunk.columns:
                try:
                    num = _to_numeric(chunk[col])
                    placeholder_999999999_count += int((num == 999999999).sum())
                except Exception:
                    pass

        # charge presence
        _update_charge('gross', gross_col, chunk)
        _update_charge('discounted_cash', cash_col, chunk)
        _update_charge('min', min_col, chunk)
        _update_charge('max', max_col, chunk)

    # finalize
    profile['total_rows'] = total_rows
    profile['total_columns'] = len(columns)

    if desc_col:
        profile['unique_procedures'] = len(procedure_set)
        profile['sample_procedures'] = procedure_samples[:10]

    profile['code_columns'] = code_cols
    profile['code_type_columns'] = code_type_cols
    profile['code_types_used'] = sorted(code_types_found)

    if settings_counter:
        profile['settings'] = dict(settings_counter)
    if billing_counter:
        profile['billing_classes'] = dict(billing_counter)

    profile['methodologies_used'] = sorted(methodologies_found)

    # fill rate based on full total_rows
    for k in ['gross', 'discounted_cash', 'min', 'max']:
        if charge_presence[k].get('column_exists') and total_rows > 0:
            nn = charge_presence[k]['non_null_count']
            charge_presence[k]['fill_rate'] = f"{(nn / total_rows) * 100:.1f}%"
    profile['charge_presence'] = charge_presence

    quality = {}
    # For very wide schema A files, we only computed null rate on targeted columns.
    if schema_type == 'A_WIDE':
        quality['null_rate_scope'] = 'targeted_columns_only (wide file optimization)'
        quality['targeted_columns_count'] = len(targeted_cols)
        quality['overall_null_rate'] = (
            f"{(total_null_cells_targeted / total_cells_targeted) * 100:.1f}%"
            if total_cells_targeted else "N/A"
        )
    else:
        # For B_LONG, targeted is still ok; you can change to full if you want.
        quality['null_rate_scope'] = 'targeted_columns_only'
        quality['targeted_columns_count'] = len(targeted_cols)
        quality['overall_null_rate'] = (
            f"{(total_null_cells_targeted / total_cells_targeted) * 100:.1f}%"
            if total_cells_targeted else "N/A"
        )

    quality['placeholder_999999999_count'] = int(placeholder_999999999_count)
    profile['data_quality'] = quality

    return profile

# ============================================================
# 7. MAIN PROFILER
# ============================================================
def profile_file(filepath):
    print(f"\n{'='*70}")
    print(f"PROFILING: {os.path.basename(filepath)}")
    print(f"{'='*70}")

    result = {
        'filename': os.path.basename(filepath),
        'filepath': filepath,
        'filesize_mb': round(os.path.getsize(filepath) / (1024*1024), 2)
    }
    print(f"File size: {result['filesize_mb']} MB")

    # Step 1: Find header row
    header_row = find_header_row(filepath)
    result['header_row_index'] = header_row
    print(f"Header row detected at: row {header_row}")

    # Step 2: Extract metadata
    metadata = extract_metadata(filepath, header_row)
    result['metadata'] = metadata
    if metadata:
        print(f"Metadata: {json.dumps(metadata, indent=2)}")

    # Step 3: Read small sample to detect engine/columns/schema
    try:
        print("Reading file header/sample (for schema detection)...")

        chosen_engine = None
        df_sample = None
        columns = None

        for engine in ['c', 'python']:
            try:
                read_kwargs = dict(
                    skiprows=header_row,
                    nrows=5,
                    encoding="latin-1",
                    on_bad_lines='skip',
                    engine=engine
                )
                if engine == 'c':
                    read_kwargs['low_memory'] = False
                df_sample = pd.read_csv(filepath, **read_kwargs)
                columns = df_sample.columns.tolist()
                col_text = ' '.join(c.lower() for c in columns)
                if 'description' in col_text:
                    chosen_engine = engine
                    break
            except Exception:
                if engine == 'python':
                    raise
                continue

        print(f"CSV engine: {chosen_engine}")

        schema_type = detect_schema_type(columns)
        result['schema_type'] = schema_type
        print(f"Schema type: {schema_type}")

        # Count total rows without loading full file
        print("Counting total rows...")
        total_lines = 0
        try:
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                reader = csv.reader(f)
                for _ in reader:
                    total_lines += 1
        except Exception:
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                for _ in f:
                    total_lines += 1
        total_data_rows = total_lines - header_row - 1
        result['total_rows_in_file'] = total_data_rows
        print(f"Total data rows in file: {total_data_rows:,}")
        print(f"Total columns: {len(columns)}")

    except Exception as e:
        result['load_error'] = str(e)
        print(f"ERROR loading file: {e}")
        return result

    # Step 4: Save all column names
    result['all_columns'] = columns

    # Step 5: Schema-specific profiling
    if schema_type == 'A_WIDE':
        result['schema_a_profile'] = profile_schema_a(columns)
        print(f"\n--- Schema A (Wide) Profile ---")
        print(f"Unique payers: {result['schema_a_profile']['payer_count']}")
        print(f"Unique payer-plan combos: {result['schema_a_profile']['unique_payer_plan_combos']}")
        print(f"Payers: {result['schema_a_profile']['unique_payers']}")

    elif schema_type == 'B_LONG':
        print("\nProfiling Schema B (Long) across ALL rows (streaming)...")
        result['schema_b_profile'] = profile_schema_b_streaming(
            filepath, header_row, chosen_engine, columns, chunksize=100_000
        )
        print(f"\n--- Schema B (Long) Profile ---")
        print(f"Unique payers: {result['schema_b_profile'].get('payer_count', 'N/A')}")
        print(f"Unique payer-plan combos: {result['schema_b_profile'].get('unique_payer_plan_combos', 'N/A')}")

    # Step 6: Common profiling across ALL rows
    print("\nProfiling Common fields across ALL rows (streaming)...")
    result['common_profile'] = profile_common_streaming(
        filepath, header_row, chosen_engine, columns, schema_type, chunksize=100_000
    )

    common = result['common_profile']
    print(f"\n--- Common Profile ---")
    print(f"Total rows (full file): {common.get('total_rows', 'N/A')}")
    print(f"Unique procedures (full file): {common.get('unique_procedures', 'N/A')}")
    print(f"Code types: {common.get('code_types_used', [])}")
    print(f"Settings: {common.get('settings', {})}")
    print(f"Billing classes: {common.get('billing_classes', {})}")
    print(f"Methodologies: {common.get('methodologies_used', [])}")
    print(f"Charge presence: {json.dumps(common.get('charge_presence', {}), indent=2)}")
    print(f"Data quality: {json.dumps(common.get('data_quality', {}), indent=2)}")

    if common.get('sample_procedures'):
        print(f"\nSample procedures:")
        for p in common['sample_procedures'][:10]:
            print(f"  - {p}")

    # Step 7: Save JSON profile
    json_path = filepath.rsplit('.', 1)[0] + '_profile.json'

    def make_serializable(obj):
        if isinstance(obj, (pd.Timestamp, pd.Timedelta)):
            return str(obj)
        if isinstance(obj, (set, frozenset)):
            return list(obj)
        if hasattr(obj, 'item'):
            return obj.item()
        if isinstance(obj, dict):
            return {str(k): make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [make_serializable(i) for i in obj]
        return obj

    result_serializable = make_serializable(result)

    with open(json_path, 'w') as f:
        json.dump(result_serializable, f, indent=2, default=str)
    print(f"\nJSON profile saved to: {json_path}")

    return result

# ============================================================
# 8. COMPARISON SUMMARY (unchanged)
# ============================================================
def print_comparison(results):
    print(f"\n\n{'='*70}")
    print("CROSS-FILE COMPARISON SUMMARY")
    print(f"{'='*70}\n")

    headers = ['Attribute'] + [r.get('metadata', {}).get('hospital_name', r['filename'][:30])
                               for r in results]
    rows = []
    rows.append(['File Size (MB)'] + [str(r.get('filesize_mb', '?')) for r in results])
    rows.append(['Schema Type'] + [r.get('schema_type', '?') for r in results])
    rows.append(['CMS Version'] + [r.get('metadata', {}).get('version', '?') for r in results])
    rows.append(['Total Rows'] + [f"{r.get('total_rows_in_file', '?'):,}" if isinstance(r.get('total_rows_in_file'), int) else '?'
                                  for r in results])
    rows.append(['Total Columns'] + [str(len(r.get('all_columns', []))) for r in results])

    payer_counts = []
    for r in results:
        if r.get('schema_type') == 'A_WIDE':
            payer_counts.append(str(r.get('schema_a_profile', {}).get('payer_count', '?')))
        elif r.get('schema_type') == 'B_LONG':
            payer_counts.append(str(r.get('schema_b_profile', {}).get('payer_count', '?')))
        else:
            payer_counts.append('?')
    rows.append(['Payer Count'] + payer_counts)

    combo_counts = []
    for r in results:
        if r.get('schema_type') == 'A_WIDE':
            combo_counts.append(str(r.get('schema_a_profile', {}).get('unique_payer_plan_combos', '?')))
        elif r.get('schema_type') == 'B_LONG':
            combo_counts.append(str(r.get('schema_b_profile', {}).get('unique_payer_plan_combos', '?')))
        else:
            combo_counts.append('?')
    rows.append(['Payer-Plan Combos'] + combo_counts)

    rows.append(['Unique Procedures'] + [
        str(r.get('common_profile', {}).get('unique_procedures', '?')) for r in results
    ])
    rows.append(['Code Types'] + [
        ', '.join(r.get('common_profile', {}).get('code_types_used', ['?'])) for r in results
    ])
    rows.append(['Settings'] + [
        ', '.join(r.get('common_profile', {}).get('settings', {}).keys()) for r in results
    ])
    rows.append(['Methodologies'] + [
        ', '.join(r.get('common_profile', {}).get('methodologies_used', ['?']))[:50] for r in results
    ])

    for charge_type in ['gross', 'discounted_cash', 'min', 'max']:
        presence = []
        for r in results:
            cp = r.get('common_profile', {}).get('charge_presence', {}).get(charge_type, {})
            if cp.get('column_exists'):
                presence.append(f"Yes ({cp.get('fill_rate', '?')})")
            else:
                presence.append('No')
        rows.append([f'Has {charge_type}'] + presence)

    rows.append(['Null Rate'] + [
        r.get('common_profile', {}).get('data_quality', {}).get('overall_null_rate', '?') for r in results
    ])
    rows.append(['999999999 placeholders'] + [
        str(r.get('common_profile', {}).get('data_quality', {}).get('placeholder_999999999_count', '?')) for r in results
    ])

    col_widths = [max(len(str(row[i])) for row in [headers] + rows) + 2 for i in range(len(headers))]
    col_widths = [min(w, 35) for w in col_widths]

    header_line = '  '.join(str(h).ljust(col_widths[i])[:col_widths[i]] for i, h in enumerate(headers))
    print(header_line)
    print('-' * len(header_line))

    for row in rows:
        line = '  '.join(str(v).ljust(col_widths[i])[:col_widths[i]] for i, v in enumerate(row))
        print(line)

    print(f"\n\n--- PAYER OVERLAP ACROSS HOSPITALS ---")
    all_payers = {}
    for r in results:
        hospital = r.get('metadata', {}).get('hospital_name', r['filename'][:30])
        if r.get('schema_type') == 'A_WIDE':
            payers = r.get('schema_a_profile', {}).get('unique_payers', [])
        elif r.get('schema_type') == 'B_LONG':
            payers = r.get('schema_b_profile', {}).get('unique_payers', [])
        else:
            payers = []

        for p in payers:
            p_normalized = p.upper().strip()
            all_payers.setdefault(p_normalized, []).append(hospital)

    print(f"\nPayers appearing in multiple hospitals:")
    for payer, hospitals in sorted(all_payers.items(), key=lambda x: -len(x[1])):
        if len(hospitals) > 1:
            print(f"  {payer}: {len(hospitals)} hospitals - {', '.join(hospitals)}")

    print(f"\nPayers appearing in only one hospital:")
    single_payers = [(p, h[0]) for p, h in all_payers.items() if len(h) == 1]
    for payer, hospital in sorted(single_payers):
        print(f"  {payer}: {hospital}")

    print(f"\n\n--- KEY SCHEMA DIFFERENCES TO HANDLE ---")
    schema_types = set(r.get('schema_type', '?') for r in results)
    print(f"Schema types found: {schema_types}")

    all_code_types = set()
    for r in results:
        all_code_types.update(r.get('common_profile', {}).get('code_types_used', []))
    print(f"All code types across files: {sorted(all_code_types)}")

    all_methodologies = set()
    for r in results:
        all_methodologies.update(r.get('common_profile', {}).get('methodologies_used', []))
    print(f"All methodologies across files: {sorted(all_methodologies)}")

    versions = set()
    for r in results:
        versions.add(r.get('metadata', {}).get('version', '?'))
    print(f"CMS schema versions: {sorted(versions)}")

# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python mrf_profiler.py <file1.csv> [file2.csv] [file3.csv] ...")
        print("\nThis script profiles hospital Machine-Readable Files (MRFs)")
        print("and outputs a structured analysis for each file.")
        sys.exit(1)

    filepaths = sys.argv[1:]
    results = []

    for fp in filepaths:
        if not os.path.exists(fp):
            print(f"WARNING: File not found: {fp}")
            continue

        try:
            result = profile_file(fp)
            results.append(result)
        except Exception as e:
            print(f"ERROR profiling {fp}: {e}")
            import traceback
            traceback.print_exc()

    if len(results) > 1:
        print_comparison(results)

    print(f"\n\nDone! Profiled {len(results)} file(s).")
    print("JSON profiles saved alongside each CSV file.")
    print("\nTIP: Share the JSON profile files or the terminal output back with me")
    print("and I can design the canonical schema and parsers based on the actual data.")
