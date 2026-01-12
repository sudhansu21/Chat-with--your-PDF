# Library Documentation

This document explains every library used in the RAG Foundation project, what it does, and why we chose it.

## Core RAG Libraries

### 1. PyPDF2
**Purpose**: PDF text extraction

**What it does**:
- Reads PDF files
- Extracts text from each page
- Accesses PDF metadata (title, author, etc.)

**Why we use it**:
✅ Pure Python, easy to install  
✅ No system dependencies  
✅ Good for basic PDF extraction  
✅ Free and open-source

**Alternative (Industry)**:
- `pdfplumber`: More robust, better table extraction
- `AWS Textract`: Cloud OCR service, handles scanned PDFs
- `Adobe PDF Services API`: Professional-grade PDF processing

**Example**:
```python
import PyPDF2

with open('document.pdf', 'rb') as file:
    reader = PyPDF2.PdfReader(file)
    text = reader.pages[0].extract_text()
```

**Installation**: `pip install pypdf2`

---

### 2. LangChain
**Purpose**: Text processing and RAG orchestration

**What it does**:
- Smart text splitting (RecursiveCharacterTextSplitter)
- Document loaders for various formats
- Chain multiple operations together
- Integrations with LLMs and vector stores

**Why we use it**:
✅ Industry-standard for RAG applications  
✅ Excellent text chunking algorithms  
✅ Active development and community  
✅ Well-documented

**What we specifically use**:
- `RecursiveCharacterTextSplitter`: Splits text intelligently on natural boundaries

**Alternative (Industry)**:
- `LlamaIndex`: Alternative RAG framework, more opinionated
- Custom implementations: For fine-grained control

**Example**:
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50
)
chunks = splitter.split_text(long_text)
```

**Installation**: `pip install langchain langchain-community`

---

### 3. sentence-transformers (HuggingFace)
**Purpose**: Generate text embeddings

**What it does**:
- Converts text to dense vector representations
- Pre-trained models for semantic similarity
- Fast inference on CPU

**Model we use**: `all-MiniLM-L6-v2`
- Dimensions: 384
- Speed: Very fast (~100 sentences/sec on CPU)
- Quality: Good balance of speed and accuracy
- Size: ~80MB download

**Why we use it**:
✅ State-of-the-art embedding quality  
✅ Easy to use  
✅ Runs locally (no API needed)  
✅ Free and open-source  
✅ Many pre-trained models available

**Alternative (Industry)**:
- `OpenAI Embeddings (text-embedding-3)`: Higher quality, requires API
- `Cohere Embeddings`: Multilingual support
- `Google Vertex AI Embeddings`: Enterprise-grade

**Example**:
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
embedding = model.encode("This is a test sentence")
# Output: numpy array of shape (384,)
```

**Installation**: `pip install sentence-transformers`

---

### 4. FAISS (Facebook AI Similarity Search)
**Purpose**: Vector database for similarity search

**What it does**:
- Stores millions of high-dimensional vectors
- Lightning-fast similarity search
- Multiple index types for different use cases
- Works completely offline

**Index type we use**: `IndexFlatL2`
- Exact search (100% accuracy)
- Good for <1M vectors
- Simple and reliable

**Why we use it**:
✅ Extremely fast (milliseconds for thousands of vectors)  
✅ Battle-tested by Facebook/Meta  
✅ Works locally (no cloud required)  
✅ Free and open-source  
✅ CPU version requires no GPU

**Alternative (Industry)**:
- `Pinecone`: Managed vector database, easier to scale
- `Weaviate`: Open-source with cloud option
- `Qdrant`: Modern vector search engine
- `Milvus`: Distributed vector database

**Example**:
```python
import faiss
import numpy as np

# Create index
dimension = 384
index = faiss.IndexFlatL2(dimension)

# Add vectors
vectors = np.random.randn(1000, dimension).astype('float32')
index.add(vectors)

# Search
query = np.random.randn(1, dimension).astype('float32')
distances, indices = index.search(query, k=5)
```

**Installation**: `pip install faiss-cpu`

---

### 5. HuggingFace Hub
**Purpose**: Access to LLMs via API

**What it does**:
- Provides free API access to open-source models
- Thousands of pre-trained models
- Inference API for text generation

**Model we use**: `mistralai/Mistral-7B-Instruct-v0.2`
- 7 billion parameters
- Good instruction following
- Free tier available

**Why we use it**:
✅ Free tier (limited requests)  
✅ Many model options  
✅ Easy API integration  
✅ No local GPU needed

**Alternative (Industry)**:
- `OpenAI API (GPT-4)`: Best quality, paid
- `Anthropic Claude`: Great for long context
- `Google Gemini`: Multimodal capabilities

**Example**:
```python
from huggingface_hub import InferenceClient

client = InferenceClient(token="your_token")
response = client.text_generation(
    "What is AI?",
    model="mistralai/Mistral-7B-Instruct-v0.2"
)
```

**Installation**: `pip install huggingface-hub`

---

## Supporting Libraries

### 6. Flask
**Purpose**: Web framework

**What it does**:
- Creates web server
- Handles HTTP requests/responses
- Routes URLs to functions

**Why we use it**:
✅ Lightweight and simple  
✅ Perfect for small apps  
✅ Large ecosystem  
✅ Easy to learn

**Alternative**:
- `FastAPI`: Modern, async, great for APIs
- `Django`: Full-featured for large apps
- `Streamlit`: UI-focused, even simpler

**Installation**: `pip install flask`

---

### 7. Python-dotenv
**Purpose**: Environment variable management

**What it does**:
- Loads variables from `.env` file
- Keeps secrets out of code
- Easy configuration management

**Example `.env`**:
```bash
HUGGINGFACE_API_KEY=your_key_here
LLM_PROVIDER=ollama
```

**Installation**: `pip install python-dotenv`

---

### 8. NumPy
**Purpose**: Numerical computing

**What it does**:
- Fast array operations
- Linear algebra
- Required by sentence-transformers and FAISS

**Installation**: `pip install numpy`

---

### 9. Requests
**Purpose**: HTTP client

**What it does**:
- Makes HTTP requests to APIs
- Used for Ollama communication

**Installation**: `pip install requests`

---

## Optional: Ollama (Local LLM)

**Purpose**: Run LLMs locally without API

**What it is**:
- Desktop application for running LLMs
- Similar to Docker hub, but for AI models
- Completely free and offline

**Why use it**:
✅ 100% private, runs locally  
✅ No API limits  
✅ No internet required (after download)  
✅ Free forever

**Models available**:
- Llama 2 (7B, 13B, 70B)
- Mistral
- CodeLlama
- Many others

**Installation**:
```bash
# Install Ollama
curl https://ollama.ai/install.sh | sh

# Download a model
ollama pull llama2

# Run a model
ollama run llama2
```

**API**:
```bash
curl http://localhost:11434/api/generate -d '{
  "model": "llama2",
  "prompt": "What is AI?"
}'
```

---

## Free vs Industry Standard Comparison

### Vector Databases

| Feature | FAISS (Our Choice) | Pinecone (Industry) |
|---------|-------------------|---------------------|
| **Cost** | Free | Paid (~$70/month) |
| **Hosting** | Local | Cloud |
| **Scalability** | Manual | Automatic |
| **Speed** | Very fast | Very fast |
| **Setup** | Simple | Simple |
| **Best for** | Learning, prototypes | Production, scale |

### Embeddings

| Feature | sentence-transformers | OpenAI Embeddings |
|---------|----------------------|-------------------|
| **Cost** | Free | ~$0.0001 per 1K tokens |
| **Quality** | Good | Excellent |
| **Speed** | Fast (local) | Fast (API) |
| **Offline** | Yes | No |
| **Best for** | Learning, budget | Production quality |

### LLMs

| Feature | Ollama (Local) | GPT-4 |
|---------|----------------|-------|
| **Cost** | Free | ~$0.03 per 1K tokens |
| **Quality** | Good | Excellent |
| **Speed** | Medium | Fast |
| **Privacy** | 100% private | Cloud-based |
| **Context** | 4K-8K tokens | 128K tokens |
| **Best for** | Learning, privacy | Production, accuracy |

---

## Installation Guide

### Minimal Installation (Required)
```bash
pip install langchain langchain-community pypdf2 sentence-transformers faiss-cpu flask python-dotenv requests numpy
```

### With HuggingFace (Cloud LLM)
```bash
# Same as above +
pip install huggingface-hub

# Get API key
# 1. Go to https://huggingface.co/settings/tokens
# 2. Create a token
# 3. Add to .env file
```

### With Ollama (Local LLM)
```bash
# Install Ollama
curl https://ollama.ai/install.sh | sh

# Pull a model (choose one)
ollama pull llama2        # Recommended, 3.8GB
ollama pull mistral       # Alternative, 4.1GB
ollama pull llama2:13b    # Larger, better quality, 7.4GB

# Verify
ollama list
```

---

## Library Version Compatibility

**Tested on**:
- Python 3.8, 3.9, 3.10, 3.11
- macOS, Linux, Windows

**Minimum versions** (see requirements.txt):
```
langchain>=0.1.0
pypdf2>=3.0.0  
sentence-transformers>=2.2.0
faiss-cpu>=1.7.4
flask>=3.0.0
huggingface-hub>=0.19.0
python-dotenv>=1.0.0
requests>=2.31.0
numpy>=1.24.0
```

---

## Troubleshooting

### "No module named 'sentence_transformers'"
```bash
pip install sentence-transformers
```

### "ImportError: DLL load failed" (Windows)
```bash
# Install Visual C++ Redistributable
# https://aka.ms/vs/17/release/vc_redist.x64.exe
```

### "FAISS not working"
```bash
# Use CPU version
pip uninstall faiss
pip install faiss-cpu
```

### "Slow embedding generation"
```bash
# This is normal on CPU
# First run downloads model (~80MB)
# Subsequent runs are faster
```

---

## Learning Resources

### Official Documentation
- **LangChain**: https://python.langchain.com/
- **sentence-transformers**: https://www.sbert.net/
- **FAISS**: https://github.com/facebookresearch/faiss/wiki
- **HuggingFace**: https://huggingface.co/docs
- **Ollama**: https://ollama.ai/

### Tutorials
- **RAG from Scratch**: https://www.youtube.com/watch?v=qN_2fnOPY-M
- **Vector Embeddings**: https://www.deeplearning.ai/short-courses/
- **LangChain Crash Course**: https://www.youtube.com/watch?v=lG7Uxts9SXs

---

## Summary

We chose these libraries to create a **100% free, educational RAG system** that:
- ✅ Runs completely locally
- ✅ Requires no paid APIs
- ✅ Uses industry-standard tools
- ✅ Easy to understand and modify
- ✅ Production-ready with minimal changes

The key tradeoff is **simplicity and cost** vs **scale and production features**. For learning RAG concepts, this stack is perfect! 🚀
