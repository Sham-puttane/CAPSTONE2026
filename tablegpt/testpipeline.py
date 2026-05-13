import os
# save as CAPSTONE/tablegpt/test_pipeline.py
# run with: python tablegpt/test_pipeline.py

import duckdb
import pandas as pd
from pathlib import Path

DATA = Path(os.environ.get("MRF_DATA_DIR", "/home/sputtane/CAPSTONE/data"))   # ← change this

print("=== Step 1: Verify parquet files load ===")
con = duckdb.connect()
con.execute(f"CREATE VIEW cp AS SELECT * FROM read_parquet('{DATA}/canonical_prices.parquet')")
con.execute(f"CREATE VIEW hm AS SELECT * FROM read_parquet('{DATA}/hospital_metadata.parquet')")
con.execute(f"CREATE VIEW pd AS SELECT * FROM read_parquet('{DATA}/payer_directory.parquet')")

row_count = con.execute("SELECT COUNT(*) FROM cp").fetchone()[0]
print(f"  canonical_prices: {row_count:,} rows")

hospitals = con.execute("SELECT COUNT(DISTINCT hospital_name) FROM cp").fetchone()[0]
print(f"  distinct hospitals: {hospitals}")

print()
print("=== Step 2: Pick a real hospital + payer + code to test ===")
# Get a real combination that actually has data
sample = con.execute("""
    SELECT hospital_name, payer_name, code, COUNT(*) as cnt
    FROM cp
    WHERE negotiated_dollar IS NOT NULL
    GROUP BY hospital_name, payer_name, code
    ORDER BY cnt DESC
    LIMIT 5
""").fetchdf()
print(sample.to_string())

print()
print("=== Step 3: Run a real single_lookup query ===")
# Take the top result from above and query it
top = sample.iloc[0]
hospital = top["hospital_name"]
payer    = top["payer_name"]
code     = top["code"]
print(f"  Testing: {hospital} | {payer} | CPT {code}")

price_rows = con.execute(f"""
    SELECT hospital_name, payer_name, plan_name, setting, billing_class,
           negotiated_dollar, gross_charge, cash_price, methodology,
           neg_exceeds_gross, source_file, source_row_id
    FROM cp
    WHERE code = '{code}'
      AND hospital_name ILIKE '%{hospital[:15]}%'
      AND payer_name    ILIKE '%{payer[:15]}%'
    LIMIT 10
""").fetchdf()

print(f"  Got {len(price_rows)} price rows")
print(price_rows[["payer_name","plan_name","negotiated_dollar","gross_charge","methodology"]].to_string())

print()
print("=== Step 4: Build the system prompt and check token count ===")
import sys
sys.path.insert(0, str(Path(__file__).parent))
from system_prompt import build_system_prompt

meta_row  = con.execute(f"SELECT * FROM hm WHERE hospital_name ILIKE '%{hospital[:15]}%' LIMIT 1").fetchdf()
payer_dir = con.execute(f"SELECT * FROM pd WHERE hospital_name ILIKE '%{hospital[:15]}%' ORDER BY row_count DESC").fetchdf()

prompt = build_system_prompt(
    price_rows=price_rows,
    meta_row=meta_row,
    payer_dir=payer_dir,
    canonical_name=f"Procedure {code}",   # use real name once CPT map is wired in
    cpt_code=code,
)
tokens_est = len(prompt) // 3
print(f"  Prompt chars  : {len(prompt):,}")
print(f"  Tokens (est.) : {tokens_est:,}  ({'OK' if tokens_est < 8192 else 'WARNING: exceeds 8192'})")

print()
print("=== Step 5: Call TableGPT2 ===")
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

MODEL_PATH = "/home/sputtane/.cache/huggingface/hub/models--tablegpt--TableGPT2-7B/snapshots/c0ef9cb136c28f3617d51e1900e474ffb780037c"
print(f"  Loading model from {MODEL_PATH} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model.eval()
print(f"  Model on: {next(model.parameters()).device}")

messages = [
    {"role": "system", "content": prompt},
    {"role": "user",   "content": f"What does {payer} pay for CPT {code} at {hospital}?"},
]
text   = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)

import time
t0 = time.time()
with torch.no_grad():
    output_ids = model.generate(
        **inputs, max_new_tokens=400,
        temperature=0.1, do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
elapsed = time.time() - t0

response_ids = output_ids[0][inputs.input_ids.shape[1]:]
answer = tokenizer.decode(response_ids, skip_special_tokens=True).strip()

print(f"  Generation time: {elapsed:.1f}s")
print()
print("=== ANSWER ===")
print(answer)