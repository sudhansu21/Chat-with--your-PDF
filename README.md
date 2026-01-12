# RAG Foundation - Chat with Your PDF 🤖

A simple Retrieval Augmented Generation (RAG) system to understand the core concepts of **embedding**, **indexing**, and **retrieval**. Upload PDF documents (like employee handbooks) and ask questions to get precise answers with source citations.

![Architecture](docs/diagrams/rag_architecture_flow_1767827640464.png)

## 🎯 What This Project Teaches

This project demonstrates the **fundamental RAG workflow**:

1. **Embedding**: Converting text into numerical vectors that capture semantic meaning
2. **Indexing**: Storing these vectors in a searchable database
3. **Retrieval**: Finding relevant information using similarity search
4. **Generation**: Creating natural language answers from retrieved context

## ✨ Features

- 📄 **PDF Upload & Processing**: Upload any PDF and extract text automatically
- 🔍 **Semantic Search**: Find relevant information using meaning, not just keywords
- 💬 **Q&A Interface**: Ask questions in natural language
- 📚 **Source Citations**: Every answer includes page numbers and relevance scores
- 🌐 **Web UI**: Modern, responsive web interface
- 🖥️ **CLI**: Command-line tools for testing and automation
- 🆓 **100% Free Tools**: Uses completely open-source components

## 🛠️ Technology Stack

| Component | Library | Purpose |
|-----------|---------|---------|
| **PDF Parsing** | PyPDF2 | Extract text from PDF files |
| **Text Chunking** | LangChain | Split text intelligently |
| **Embeddings** | sentence-transformers | Convert text to vectors |
| **Vector Database** | FAISS | Store and search embeddings |
| **LLM** | HuggingFace/Ollama | Generate answers |
| **Web Framework** | Flask | Web interface |

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- At least 4GB RAM
- ~2GB disk space for models

### Step 1: Clone/Download the Project

```bash
cd /Users/anshu/Documents/GitProjects/AI_space/rag_foundation
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On Mac/Linux
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- LangChain for text processing
- sentence-transformers for embeddings
- FAISS for vector storage
- PyPDF2 for PDF parsing
- Flask for web interface
- Other utilities

**Note**: First run will also download the embedding model (~80MB).

### Step 4: Configure LLM Provider

You have two options for the LLM:

#### Option A: Ollama (Recommended - Completely Local)

1. Install Ollama:
   ```bash
   curl https://ollama.ai/install.sh | sh
   ```

2. Download a model:
   ```bash
   ollama pull llama2
   ```

3. Set in `.env`:
   ```bash
   cp .env.example .env
   # Edit .env and set: LLM_PROVIDER=ollama
   ```

#### Option B: HuggingFace API (Cloud-based)

1. Get free API key from: https://huggingface.co/settings/tokens

2. Set in `.env`:
   ```bash
   cp .env.example .env
   # Edit .env and set:
   # LLM_PROVIDER=huggingface
   # HUGGINGFACE_API_KEY=your_key_here
   ```

## 🚀 Quick Start

### Using the Web Interface

1. Start the Flask server:
   ```bash
   python app.py
   ```

2. Open your browser to: http://localhost:5000

3. Upload a PDF document

4. Start asking questions!

### Using the Command Line

#### Index a PDF:
```bash
python cli.py index tests/sample_handbook.pdf
```

#### Ask a question:
```bash
python cli.py query "What is the dental deductible?"
```

#### List indexed documents:
```bash
python cli.py list
```

#### View database stats:
```bash
python cli.py stats
```

#### Inspect database:
```bash
python cli.py inspect --show-sample
```

## 📖 How It Works

### Indexing Phase (One-time per document)

```
PDF → Extract Text → Split into Chunks → Generate Embeddings → Store in Vector DB
```

1. **PDF Processing**: PyPDF2 extracts text from all pages
2. **Text Chunking**: LangChain splits into ~512 character chunks with overlap
3. **Embedding Generation**: sentence-transformers converts each chunk to a 384-dimensional vector
4. **Storage**: FAISS indexes vectors for fast similarity search

### Query Phase (Each question)

```
Question → Embed → Search Similar Chunks → Retrieve Context → LLM → Answer
```

1. **Question Embedding**: Convert question to same 384-dimensional space
2. **Similarity Search**: FAISS finds top-3 most similar chunks (cosine similarity)
3. **Context Retrieval**: Get original text and metadata from matched chunks
4. **Answer Generation**: LLM generates natural language answer from context

## 🧪 Testing

### Quick Test

A test script is provided for end-to-end testing:

```bash
python scripts/test_pipeline.py
```

### Example Questions

Upload an employee handbook and try:
- "How much is the dental deductible?"
- "What are the vacation days?"
- "How do I file a claim?"
- "What is covered under dental benefits?"

## 📁 Project Structure

```
rag_foundation/
├── app.py                  # Flask web application
├── cli.py                  # Command-line interface
├── config.py               # Configuration settings
├── requirements.txt        # Python dependencies
├── .env.example           # Environment variables template
│
├── src/                    # Source code
│   ├── pdf_processor.py    # PDF text extraction
│   ├── chunker.py          # Text chunking
│   ├── embedder.py         # Embedding generation
│   ├── vector_store.py     # FAISS vector database
│   ├── retriever.py        # Similarity search
│   ├── llm_handler.py      # LLM integration
│   └── rag_pipeline.py     # Main orchestrator
│
├── data/                   # Data directory (auto-created)
│   ├── uploads/            # Uploaded PDFs
│   ├── vector_db/          # FAISS index files
│   └── processed/          # Processed chunks
│
├── docs/                   # Documentation
│   ├── ARCHITECTURE.md
│   ├── LIBRARIES.md
│   └── diagrams/
│
└── tests/                  # Test files
```

## 🔍 How to Inspect the Database

### Method 1: CLI Inspect Command

```bash
python cli.py inspect --show-sample --num-samples 5
```

This shows:
- Vector count and dimensions
- Sample chunks with metadata
- Database statistics

### Method 2: Python REPL

```python
import faiss
import pickle

# Load FAISS index
index = faiss.read_index('data/vector_db/index.faiss')
print(f"Total vectors: {index.ntotal}")

# Load metadata
with open('data/vector_db/index.pkl', 'rb') as f:
    metadata = pickle.load(f)

# View first chunk
print(metadata[0])
```

### Method 3: Use the Vector Store Class

```python
from src.vector_store import VectorStore

store = VectorStore(dimension=384)
store.load('data/vector_db/index.faiss')
print(store.get_stats())
```

## 📚 Library Documentation

See [docs/LIBRARIES.md](docs/LIBRARIES.md) for detailed information about each library used and why it was chosen.

## 🏭 Industry Standard Tools (Production Use)

While this project uses free tools, here's what industry uses for production:

| Component | Free Tool | Industry Standard |
|-----------|-----------|-------------------|
| Vector DB | FAISS (local) | Pinecone, Weaviate, Qdrant Cloud |
| Embeddings | sentence-transformers | OpenAI Embeddings |
| LLM | HuggingFace/Ollama | GPT-4, Claude, Gemini |
| Framework | Custom | LlamaIndex with monitoring |
| Storage | Local files | S3, Cloud Storage |

## 🤔 Troubleshooting

### "No module named 'sentence_transformers'"
```bash
pip install -r requirements.txt
```

### "Ollama connection failed"
```bash
# Install Ollama
curl https://ollama.ai/install.sh | sh

# Pull a model
ollama pull llama2
```

### "HuggingFace API error"
- Check your API key in `.env`
- Verify internet connection
- Check API rate limits

### "FAISS index not found"
- You need to index a PDF first
- Run: `python cli.py index your_file.pdf`

## 📖 Further Reading

- [Architecture Documentation](docs/ARCHITECTURE.md)
- [Library Guide](docs/LIBRARIES.md)
- [Database Guide](docs/DATABASE_GUIDE.md)

## 🎓 Learning Resources

- **RAG Overview**: https://www.pinecone.io/learn/retrieval-augmented-generation/
- **Vector Embeddings**: https://www.deeplearning.ai/short-courses/google-cloud-vertex-ai/
- **FAISS**: https://github.com/facebookresearch/faiss
- **LangChain**: https://python.langchain.com/docs/get_started/introduction

## 📝 License

This is an educational project for learning RAG concepts.

## 🙏 Acknowledgments

- **FAISS** by Facebook AI Research
- **sentence-transformers** by UKPLab
- **LangChain** for RAG orchestration
- **HuggingFace** for models and APIs

---

**Built as a learning project to understand RAG fundamentals** 🚀
