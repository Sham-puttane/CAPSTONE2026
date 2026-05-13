# Decoding Hospital Bills

**Team Ohio · ASU FSE 570 Capstone · Spring 2026**

Decoding Hospital Bills is an end-to-end question answering system for hospital price transparency data. It allows users to ask natural-language questions about hospital procedure prices, payer-specific negotiated rates, self-pay prices, and cross-hospital comparisons.

Instead of manually searching through large, inconsistent machine-readable files, users can ask questions like:

- What does Aetna pay for colonoscopy at Banner Desert?
- Which hospital has the lowest Cigna rate for screening mammography?
- What is the self-pay price for this procedure?
- Which insurers are listed for this hospital?

The system combines:
- a **RAG-based CPT resolution layer**
- **DuckDB-based structured retrieval**
- a **TableGPT2-based answer generation layer**
- a **React frontend** for interaction

The underlying dataset covers **72 Arizona hospitals** and a **25.3 million row canonical pricing table**.

---

## Project Overview

Hospital machine-readable price files are difficult to use because hospitals publish them in inconsistent formats, with ambiguous pricing fields, inconsistent payer representations, and very large tables. This project standardizes those files into a canonical dataset and builds a question-answering pipeline on top of them so users can retrieve meaningful answers directly from hospital price data.

The system has four main stages:

1. **Procedure Resolution**  
   Natural language procedure names are mapped to a CPT code using direct lookup or semantic retrieval over a ChromaDB vector store.

2. **Structured Retrieval**  
   Predefined SQL templates query the canonical Parquet dataset using DuckDB. SQL is not LLM-generated.

3. **Metadata-Grounded Reasoning**  
   Hospital metadata and payer directory information support fallback logic and clarify missing or sparse pricing cases.

4. **Answer Generation**  
   TableGPT2 converts verified retrieval results into grounded, consumer-readable answers.

---

## Repository Structure

```text
~/CAPSTONE/
├── api.py                          # FastAPI wrapper for TableGPT2 (:8000)
├── rag_server.py                   # RAG sidecar FastAPI app (:8001)
├── steps2_and_3.py                 # SQL templates / support logic
├── requirements.txt
│
├── tablegpt/                       # Step 4 — TableGPT2 pipeline
│   ├── answer_generator.py
│   ├── system_prompt.py
│   ├── test_integration.py
│   └── testpipeline.py
│
├── rag/                            # Step 1 — RAG pipeline
│   ├── retrieval_pipeline.py
│   ├── cpt_description_map_v3.json
│   ├── ambiguity_map.json
│   └── chroma_db_v3/              # ChromaDB vector store (DO NOT move/rename)
│
├── data/                           # Not included in this repo
│   ├── canonical_prices.parquet   # 25M+ rows
│   ├── hospital_metadata.parquet
│   ├── payer_directory.parquet
│   └── dropdown_items.json
│
└── ui/                             # React + Vite frontend
    ├── package.json
    ├── vite.config.ts
    └── src/
        └── config.ts              # Main deployment config file
```

---

## Data

The `data/` folder is intentionally **not included** in this repository.

It should contain:

- `canonical_prices.parquet`
- `hospital_metadata.parquet`
- `payer_directory.parquet`
- `dropdown_items.json`

### Download Data

Add your Drive link here:

**[Download project data from Google Drive](PASTE_GOOGLE_DRIVE_LINK_HERE)**

After downloading, place the files inside:

```bash
~/CAPSTONE/data/
```

---

## Prerequisites

You need:

- Python 3
- Node.js / npm
- Access to the required model files in your environment
- A populated `data/` folder
- The `rag/chroma_db_v3/` folder available
- Recommended environment with GPU support for TableGPT2

The project was developed and tested in an ASU HPC cluster workflow with a Python environment for the backend and a Node-enabled environment for the frontend.

---

## Setup

### 1. Clone the repository

```bash
git clone <YOUR_REPO_URL>
cd CAPSTONE
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv capstone_env
source ~/CAPSTONE/capstone_env/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

If needed, install the main packages manually:

```bash
pip install fastapi uvicorn transformers torch accelerate duckdb pandas pyarrow
pip install sentence-transformers "numpy<2"
pip install "chromadb>=0.5.0"
```

### 4. Install frontend dependencies

```bash
cd ~/CAPSTONE/ui
npm install
```

---

## How to Run

The system runs using **three services**, each started in a separate terminal.

### Terminal 1 — Start the RAG server

```bash
source ~/CAPSTONE/capstone_env/bin/activate
cd ~/CAPSTONE
uvicorn rag_server:app --host 0.0.0.0 --port 8001
```

This starts the CPT resolution and retrieval sidecar on port `8001`.

### Terminal 2 — Start the answer generation API

```bash
source ~/CAPSTONE/capstone_env/bin/activate
export MRF_DATA_DIR=/home/sputtane/CAPSTONE/data
cd ~/CAPSTONE
uvicorn api:app --host 0.0.0.0 --port 8000
```

This starts the main TableGPT2-backed answer API on port `8000`.

### Terminal 3 — Start the frontend

```bash
source activate genai24.10
cd ~/CAPSTONE/ui
npm install
npm run dev -- --host 0.0.0.0 --port 5173
```

This starts the React + Vite frontend on port `5173`.

---

## Frontend Configuration

Edit:

```text
ui/src/config.ts
```

Use:

```ts
export const RAG_API_BASE     = 'http://localhost:8001'
export const ANSWER_API_BASE  = 'http://localhost:8000'
export const USE_MOCK_ANSWERS = false
```

This is the main file to update for deployment or environment-specific API URLs.

---

## Verify the Services

Run these checks after starting the servers:

```bash
curl http://localhost:8001/health
curl http://localhost:8000/health
```

Additional useful checks:

```bash
curl http://localhost:8001/hospitals
curl "http://localhost:8001/payers?hospital=Banner+Desert"
curl "http://localhost:8001/procedures?q=colon"
```

---

## Run Integration Tests

```bash
source ~/CAPSTONE/capstone_env/bin/activate
export MRF_DATA_DIR=/home/sputtane/CAPSTONE/data
cd ~/CAPSTONE
python tablegpt/test_integration.py
```

Expected result:

```text
47/48 PASS
1 SKIP (intentional)
```

---

## Supported Query Types

The system supports:

- Single payer lookup
- Cross-payer comparison
- Cross-hospital comparison
- Cash / self-pay lookup
- Payer overview

Example questions:

- “What does Aetna pay for colonoscopy at Banner Desert?”
- “Which payer has the lowest rate for this procedure at a hospital?”
- “Which hospital has the lowest rate for a given payer?”
- “What is the self-pay price for this procedure?”
- “Which insurers are published for this hospital?”

---

## Architecture Summary

```text
Browser / UI
    ↓
React Frontend (Vite, port 5173)
    ↓
RAG Sidecar (FastAPI, port 8001)
    - Procedure resolution
    - ChromaDB retrieval
    - CPT disambiguation
    ↓
TableGPT2 API (FastAPI, port 8000)
    - DuckDB SQL retrieval
    - Metadata-aware reasoning
    - Answer generation
    ↓
Response returned to UI
```

---

## Evaluation Summary

Based on the final report, the system achieved:

- **Accuracy:** 90.9%
- **Exact Match:** 92.8%
- **Precision:** 100.0%
- **Recall:** 63.2%
- **F1:** 72.3%
- **Rule Compliance:** 90.0%

A key result is that the system avoids hallucinated prices by grounding answers in structured retrieval outputs.

---

## Notes

- `data/` is excluded from the repository and must be downloaded separately.
- If ChromaDB errors after environment changes, rebuild the vector store.
- The project focuses on outpatient CPT-coded services for more reliable comparison across hospitals.
- For deployment, `ui/src/config.ts` is the main file to update.

---

## Team

**Team Ohio**  
Arizona State University  
FSE 570 Data Science Capstone

- Ananya Somani
- Chinmayi Mysore Srinidhi
- Gunika Dhingra
- Shambhavi Madhukar Puttane
- Vikash Raghavender Babu
