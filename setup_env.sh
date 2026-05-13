#!/bin/bash
# =============================================================================
# setup_env.sh — Team Ohio CAPSTONE virtual environment
# Run once from the CAPSTONE/ root directory:
#     bash setup_env.sh
# =============================================================================

set -e

VENV_NAME="capstone_env"
PYTHON="python3.11"

echo ""
echo "========================================"
echo " Team Ohio CAPSTONE — environment setup"
echo "========================================"
echo ""

# ── Create venv ───────────────────────────────────────────────────────────────
echo "[1/5] Creating virtual environment: $VENV_NAME ..."
$PYTHON -m venv $VENV_NAME
source $VENV_NAME/bin/activate
echo "      Python: $(python --version)"
echo "      Location: $(which python)"

# ── Upgrade pip ───────────────────────────────────────────────────────────────
echo ""
echo "[2/5] Upgrading pip ..."
pip install --upgrade pip setuptools wheel --quiet

# ── PyTorch FIRST — CUDA build for A100 ──────────────────────────────────────
echo ""
echo "[3/5] Installing PyTorch (CUDA 12.6 build for A100) ..."
pip install \
    torch==2.7.0 \
    torchaudio==2.7.0 \
    torchvision==0.22.0 \
    --index-url https://download.pytorch.org/whl/cu126 \
    --quiet
echo "      torch: $(python -c 'import torch; print(torch.__version__)')"
echo "      CUDA:  $(python -c 'import torch; print(torch.cuda.is_available())')"

# ── Core ML stack ─────────────────────────────────────────────────────────────
echo ""
echo "[4/5] Installing ML + data stack ..."
pip install \
    "transformers==4.52.2" \
    "accelerate==1.7.0" \
    "sentence-transformers==3.4.1" \
    "tokenizers>=0.21.0" \
    "safetensors>=0.4.0" \
    "duckdb==1.5.1" \
    "pandas>=2.0.0" \
    "numpy>=2.0.0" \
    "pyarrow>=14.0.0" \
    "chromadb==0.5.13" \
    "gradio==5.0.1" \
    "requests>=2.28.0" \
    --quiet

# ── LangChain — ONLY what Gunika's retrieval.py actually imports ──────────────
# We skip langchain-chroma entirely. chromadb 0.5.13 is used directly.
# All langchain packages at consistent 0.3.x — no more version fights.
echo ""
echo "[5/5] Installing LangChain (consistent 0.3.x family) ..."
pip install \
    "langchain-core==0.3.63" \
    "langchain==0.3.25" \
    "langchain-community==0.3.24" \
    "langchain-text-splitters==0.3.8" \
    "langchain-huggingface>=0.1.0" \
    --quiet

# ── Verify ────────────────────────────────────────────────────────────────────
echo ""
echo "========================================"
echo " Checking for conflicts ..."
echo "========================================"
pip check && echo "  Clean — no conflicts." || true

# ── Versions summary ──────────────────────────────────────────────────────────
echo ""
echo "Installed versions:"
python -c "
import importlib, sys
packages = [
    'torch', 'transformers', 'accelerate',
    'sentence_transformers', 'duckdb', 'pandas',
    'numpy', 'chromadb', 'gradio',
    'langchain', 'langchain_core',
]
for p in packages:
    try:
        m = importlib.import_module(p)
        v = getattr(m, '__version__', '?')
        print(f'  {p:<30} {v}')
    except ImportError:
        print(f'  {p:<30} NOT FOUND')
"

echo ""
echo "========================================"
echo " Done."
echo "========================================"
echo ""
echo "Activate with:"
echo "    source ~/CAPSTONE/$VENV_NAME/bin/activate"
echo ""
echo "Run test pipeline with:"
echo "    export MRF_DATA_DIR=~/CAPSTONE/data"
echo "    python tablegpt/test_pipeline.py"
echo ""