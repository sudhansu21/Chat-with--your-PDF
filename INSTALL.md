# Installation Guide

## Quick Install (Recommended for Mac with Anaconda)

Since you have Anaconda, follow these steps for a smooth installation:

### Step 1: Install Heavy Dependencies via Conda

```bash
cd /Users/anshu/Documents/GitProjects/AI_space/rag_foundation

# Install PyTorch and FAISS via conda (handles Mac builds better)
conda install -c conda-forge pytorch faiss-cpu -y
```

This installs:
- **pytorch**: Required by sentence-transformers (~200MB)
- **faiss-cpu**: Vector database (~50MB)

### Step 2: Install Python Packages via Pip

```bash
# Install remaining dependencies
pip install -r requirements.txt
```

This installs:
- langchain, pypdf2, sentence-transformers, flask, etc.

**First run will also download the embedding model (~80MB)** - this is normal!

### Step 3: Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env if using HuggingFace (optional)
# nano .env
```

### Step 4: Install Ollama (Recommended for LLM)

```bash
# Install Ollama
curl https://ollama.ai/install.sh | sh

# Download Llama 2 model (~3.8GB)
ollama pull llama2

# Verify installation
ollama list
```

### Step 5: Verify Installation

```bash
# Test the complete pipeline
python scripts/test_pipeline.py
```

**Expected output:**
```
✓ Created sample PDF (5 pages)
✓ Pipeline initialized
✓ Indexed successfully (23 chunks)
✓ Answered 5 test questions
✓ All tests passed!
```

---

## Alternative: Install Everything via Conda

If you prefer to use conda for everything:

```bash
# Create a new conda environment (optional but recommended)
conda create -n rag python=3.9 -y
conda activate rag

# Install all conda-available packages
conda install -c conda-forge pytorch faiss-cpu flask numpy requests -y

# Install remaining packages via pip
pip install langchain langchain-community pypdf2 sentence-transformers huggingface-hub python-dotenv reportlab
```

---

## Troubleshooting

### "No module named 'torch'"
```bash
conda install -c conda-forge pytorch
```

### "No module named 'faiss'"
```bash
conda install -c conda-forge faiss-cpu
```

### "sentence-transformers depends on torch"
- Install PyTorch first via conda (see Step 1 above)
- Then install sentence-transformers via pip

### "Conda is taking forever"
```bash
# Use mamba for faster solving (optional)
conda install mamba -c conda-forge
mamba install -c conda-forge pytorch faiss-cpu
```

### Check What's Installed

```bash
# Check conda packages
conda list | grep -E 'torch|faiss'

# Check pip packages
pip list | grep -E 'sentence|langchain|flask'
```

---

## Manual Package Installation

If you prefer to install packages one by one:

```bash
# 1. Core ML libraries (via conda)
conda install -c conda-forge pytorch faiss-cpu -y

# 2. RAG framework
pip install langchain langchain-community

# 3. PDF processing
pip install pypdf2

# 4. Embeddings
pip install sentence-transformers

# 5. LLM integration
pip install huggingface-hub

# 6. Web framework
pip install flask

# 7. Utilities
pip install python-dotenv requests reportlab
```

---

## Verify Installation

```python
# Test imports
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import faiss; print(f'FAISS: {faiss.__version__}')"
python -c "import sentence_transformers; print('sentence-transformers: OK')"
python -c "import langchain; print('LangChain: OK')"
python -c "import flask; print('Flask: OK')"
```

All should complete without errors.

---

## Quick Start After Installation

```bash
# Test with sample data
python scripts/test_pipeline.py

# Or start the web interface
python app.py

# Or use CLI
python cli.py stats
```

---

## System Requirements

- **Python**: 3.8, 3.9, 3.10, or 3.11
- **Disk Space**: ~3GB (PyTorch + models + Ollama)
- **RAM**: 4GB minimum, 8GB recommended
- **OS**: macOS, Linux, or Windows

---

## What Gets Installed

| Package | Size | Purpose |
|---------|------|---------|
| pytorch | ~200MB | ML framework for embeddings |
| faiss-cpu | ~50MB | Vector database |
| sentence-transformers | ~80MB | First run downloads model |
| langchain | ~20MB | RAG framework |
| flask | ~5MB | Web framework |
| Other packages | ~30MB | PDF parsing, utilities |
| **Total** | **~385MB** | Plus Ollama if you choose |

Add **~3.8GB** if you install Ollama with llama2.

---

## Getting Help

If you encounter issues:

1. Check conda version: `conda --version` (should be ≥4.10)
2. Check Python version: `python --version` (should be 3.8-3.11)
3. Update conda: `conda update conda`
4. Create fresh environment: `conda create -n rag_test python=3.9`

Still stuck? Check the error message and:
- Search for the error on Stack Overflow
- Check package documentation
- Open an issue on the library's GitHub
