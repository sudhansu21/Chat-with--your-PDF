# Quick Start Guide - RAG PDF Chat

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies (2 minutes)

Since you have Anaconda, we'll use conda for the heavy packages:

```bash
cd /Users/anshu/Documents/GitProjects/AI_space/rag_foundation

# Method A: Use the automated install script (recommended)
bash scripts/install.sh

# Method B: Manual installation
# Install PyTorch and FAISS via conda (avoids build issues)
conda install -c conda-forge pytorch faiss-cpu -y

# Install other dependencies via pip
pip install -r requirements.txt
```

**What this installs:**
- PyTorch (~200MB) - ML framework needed by sentence-transformers
- FAISS (~50MB) - Vector database for similarity search  
- LangChain, Flask, and other Python packages
- First run will also download the embedding model (~80MB)

### Step 2: Choose Your LLM (1 minute)

**Option A: Ollama (Recommended - Local & Free)**
```bash
# Install Ollama
curl https://ollama.ai/install.sh | sh

# Download Llama 2 model (~3.8GB)
ollama pull llama2

# Test it's working
ollama list
```

**Option B: HuggingFace API (Cloud & Free Tier)**
```bash
# 1. Get API key: https://huggingface.co/settings/tokens
# 2. Copy environment file
cp .env.example .env
# 3. Edit .env and set:
#    LLM_PROVIDER=huggingface
#    HUGGINGFACE_API_KEY=your_key_here
```

### Step 3: Test It Works (2 minutes)

```bash
# Run the end-to-end test
python scripts/test_pipeline.py
```

**Expected output**:
```
✓ Created sample PDF (5 pages)
✓ Pipeline initialized
✓ Indexed successfully (23 chunks)
✓ Answered 5 test questions with sources
✓ All tests passed!
```

### Step 4: Start Using It!

**Web Interface** (recommended for exploration):
```bash
python app.py
# Open http://localhost:5000 in your browser
```

**Command Line** (for automation):
```bash
# Index a PDF
python cli.py index your_document.pdf

# Ask a question
python cli.py query "What is the dental deductible?"

# View stats
python cli.py stats
```

---

## 📝 Example Usage

### Web UI

1. **Upload**: Click upload area, select employee handbook PDF
2. **Wait**: ~30 seconds for indexing (you'll see progress)
3. **Chat**: Ask "How much is the dental deductible?"
4. **Answer**: Get response with page number citations!

### CLI

```bash
# Index an employee benefits handbook
python cli.py index ~/Downloads/benefits_2026.pdf

# Output:
# ✓ Indexed successfully:
#   Filename: benefits_2026.pdf
#   Pages: 25
#   Chunks created: 87
#   Total vectors in DB: 87

# Ask questions
python cli.py query "What are the vacation days?"

# Output:
# Answer:
# Employees receive 15-30 days of PTO per year depending on tenure...
#
# Sources (3 chunks):
#   1. benefits_2026.pdf, Page 12 (Relevance: 92%)
#   2. benefits_2026.pdf, Page 12 (Relevance: 88%)
#   3. benefits_2026.pdf, Page 1 (Relevance: 65%)
```

---

## 🔧 Troubleshooting

### "No module named X"
```bash
pip install -r requirements.txt
```

### "Ollama connection failed"
```bash
# Make sure Ollama is running
ollama serve

# In another terminal, check models
ollama list

# Pull llama2 if needed
ollama pull llama2
```

### "Index not found"
```bash
# You need to index a PDF first
python cli.py index your_document.pdf
```

### "FAISS installation failed"
```bash
# Use conda instead of pip
conda install -c conda-forge faiss-cpu
```

---

## 📚 Learn More

- **README.md** - Full documentation
- **docs/ARCHITECTURE.md** - How RAG works
- **docs/LIBRARIES.md** - Every library explained
- **docs/DATABASE_GUIDE.md** - Database inspection

---

## 🎯 Common Questions

**Q: How big can my PDF be?**  
A: Up to 50MB by default. Larger files work but take longer to process.

**Q: How many PDFs can I index?**  
A: Unlimited! They all go into the same vector database.

**Q: Can I delete a specific document?**  
A: Currently you'd need to delete the whole index and re-index. A future version could add per-document deletion.

**Q: Is my data private?**  
A: With Ollama, 100% private (everything local). With HuggingFace, questions are sent to their API.

**Q: How accurate are the answers?**  
A: Very accurate if the information is in the PDF! The system only answers from the context it retrieves.

**Q: Can I use this for production?**  
A: This is educational. For production, consider paid services like Pinecone (vector DB) and GPT-4 (LLM) for better quality.

---

## 🚀 You're Ready!

```bash
# Run the web app
python app.py

# Open http://localhost:5000

# Upload a PDF and start chatting!
```

**Have fun learning about RAG!** 🤖
