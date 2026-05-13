# Decoding Hospital Bills: A Smart QA System for Machine-Readable Price Transparency Data

**Team Ohio · ASU FSE 570 Capstone · Spring 2026**

Decoding Hospital Bills is an end-to-end question answering system that helps users query hospital price transparency data in plain English. Instead of manually searching through large, inconsistent machine-readable files, users can ask questions such as:

- “What does Aetna pay for colonoscopy at Banner Desert?”
- “Which hospital has the lowest Cigna rate for screening mammography?”
- “What is the self-pay price for this procedure?”
- “Which insurers are listed for this hospital?”

The system combines structured SQL retrieval over normalized hospital pricing tables with a Retrieval-Augmented Generation (RAG) layer for CPT code resolution and a TableGPT2-based answer generation layer for grounded, consumer-readable responses. The underlying dataset covers **72 Arizona hospitals** and a **25.3 million row canonical pricing table**. :contentReference[oaicite:2]{index=2} :contentReference[oaicite:3]{index=3}

---

## Project Overview

Hospital machine-readable files are difficult to use in practice because hospitals publish them in inconsistent formats, with ambiguous pricing fields and very large tables. This project standardizes those files into a canonical dataset and builds a QA pipeline on top of them so users can retrieve meaningful answers directly from hospital price data. :contentReference[oaicite:4]{index=4} :contentReference[oaicite:5]{index=5}

The system has four core stages:

1. **Procedure Resolution**  
   Natural language procedure names are mapped to a CPT code using direct lookup or semantic retrieval over a ChromaDB vector store.

2. **Structured Retrieval**  
   Predefined SQL templates query the canonical Parquet dataset using DuckDB. SQL is not LLM-generated.

3. **Metadata-Grounded Reasoning**  
   Hospital metadata and payer directory information support fallback logic and clarify missing or sparse pricing cases.

4. **Answer Generation**  
   TableGPT2 converts verified retrieval results into grounded, readable answers with source-aware formatting. :contentReference[oaicite:6]{index=6} :contentReference[oaicite:7]{index=7}

---

## Repository Structure

```text
CAPSTONE/
├── api.py                          # FastAPI wrapper for TableGPT2 (:8000)
├── rag_server.py                   # RAG sidecar FastAPI app (:8001)
├── steps2_and_3.py                 # SQL templates / pipeline support
├── requirements.txt
│
├── tablegpt/                       # TableGPT2 pipeline
│   ├── answer_generator.py
│   ├── system_prompt.py
│   ├── test_integration.py
│   └── testpipeline.py
│
├── rag/                            # RAG pipeline
│   ├── retrieval_pipeline.py
│   ├── cpt_description_map_v3.json
│   ├── ambiguity_map.json
│   └── chroma_db_v3/              # ChromaDB vector store
│
├── data/                           # Not included in this repo
│   ├── canonical_prices.parquet
│   ├── hospital_metadata.parquet
│   ├── payer_directory.parquet
│   └── dropdown_items.json
│
└── ui/                             # React + Vite frontend
    ├── package.json
    ├── vite.config.ts
    └── src/
        └── config.ts
