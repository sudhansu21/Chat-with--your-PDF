# RAG System Architecture

## Overview

This document explains the architecture of our RAG (Retrieval Augmented Generation) system at a high level.

![Architecture Flow](diagrams/rag_architecture_flow_1767827640464.png)

## What is RAG?

**Retrieval Augmented Generation (RAG)** is a technique that combines:
1. **Information Retrieval**: Finding relevant information from a knowledge base
2. **Language Generation**: Using an LLM to generate natural language answers

### Why RAG?

| Without RAG | With RAG |
|-------------|----------|
| LLM only knows what it was trained on | LLM can access your specific documents |
| Answers based on general knowledge | Answers based on your data |
| May hallucinate or make up facts | Grounded in actual source material |
| No source citations | Provides page numbers and sources |
| Fixed knowledge cutoff | Can be updated with new documents |

## System Architecture

### Two Main Workflows

#### 1. Indexing Workflow (Prepare Documents)

This happens once per document when you upload a PDF:

```
┌─────────────┐
│  PDF File   │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│  PDF Processor  │  ← Extract text from all pages
│    (PyPDF2)     │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  Text Chunker   │  ← Split into 512-char chunks with overlap
│  (LangChain)    │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│    Embedder     │  ← Convert to 384-dim vectors
│ (sentence-trans)│
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  Vector Store   │  ← Index in FAISS for fast search
│     (FAISS)     │
└─────────────────┘
```

**What's happening:**
1. **PDF → Text**: Extract all text from the PDF
2. **Text → Chunks**: Split into small, overlapping pieces
3. **Chunks → Vectors**: Convert each to a numerical representation
4. **Vectors → Index**: Store in searchable database

#### 2. Query Workflow (Answer Questions)

This happens every time you ask a question:

```
┌─────────────────┐
│ User Question   │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│    Embedder     │  ← Convert question to vector
│ (sentence-trans)│
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  Vector Store   │  ← Find top-3 most similar chunks
│  Search (FAISS) │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│   Retriever     │  ← Get chunk text + metadata
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  LLM Handler    │  ← Generate answer from context
│ (HF/Ollama)     │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│     Answer      │  ← Natural language response
│   + Sources     │     with citations
└─────────────────┘
```

**What's happening:**
1. **Question → Vector**: Convert to same embedding space as documents
2. **Search**: Find chunks with similar vectors (cosine similarity)
3. **Retrieve**: Get the actual text from matched chunks
4. **Generate**: LLM creates an answer using the retrieved context
5. **Cite**: Return answer with source page numbers

## Key Concepts

### 1. Embeddings (Vector Representations)

**What**: Numerical representations of text that capture meaning.

**Example**:
```python
Text: "dental insurance coverage"
         ↓
Embedding: [0.12, -0.34, 0.56, ..., 0.89]  # 384 numbers
```

**Why it works**: Similar meanings = similar vectors

```
"dental insurance"  → [0.12, -0.34, ...]
"dental benefits"   → [0.11, -0.35, ...]  # Very similar!
"vacation policy"   → [-0.67, 0.82, ...]  # Very different
```

**How we measure similarity**: Cosine similarity (dot product of normalized vectors)
- Score of 1.0 = identical
- Score of 0.5 = somewhat related  
- Score of 0.0 = unrelated

### 2. Vector Database (FAISS)

**What**: A specialized database for storing and searching vectors.

**Traditional Database** (SQL):
```sql
SELECT * FROM chunks WHERE text LIKE '%dental%'
```
❌ Only finds exact keyword matches

**Vector Database** (FAISS):
```python
vector_db.search(query_vector, k=3)
```
✅ Finds semantically similar content

**How FAISS Works**:
1. Stores millions of vectors efficiently
2. Uses approximate nearest neighbor search
3. Returns top-k most similar vectors in milliseconds

**Our Setup**:
- Index Type: IndexFlatL2 (exact search)
- Dimension: 384
- Distance Metric: L2 (Euclidean)

### 3. Text Chunking

**Why chunk?**
- Embedding models have token limits (~512 tokens)
- Smaller chunks = more precise retrieval
- Overlap prevents context loss at boundaries

**Our Strategy**:
```python
Chunk Size: 512 characters
Overlap: 50 characters

Example:
Chunk 1: "...benefits include dental coverage..."
Chunk 2: "...dental coverage with $50 deductible..."
         └─── Overlap ───┘
```

**Chunking Algorithm** (RecursiveCharacterTextSplitter):
1. Try to split on paragraphs (\n\n)
2. Fall back to sentences (.)
3. Fall back to words ( )
4. Finally split on characters if needed

### 4. LLM (Language Model)

**Role**: Generate natural language answers from retrieved context.

**Input Prompt**:
```
Context from documents:
[Chunk 1: "Dental benefits: $50 deductible per person..."]
[Chunk 2: "Individual deductible: $50, Family: $150..."]

Question: "What is the dental deductible?"

Answer based on context:
```

**Output**:
```
The dental deductible is $50 per person, or $150 for a family plan.
```

**Why not just use the LLM alone?**
- LLMs have knowledge cutoffs
- Can hallucinate incorrect information
- Don't have access to your specific documents
- RAG grounds the answer in actual sources

## Data Flow Example

Let's trace a real example: "How much is the dental deductible?"

### Indexing Phase (done once)

```
1. PDF Upload: "Employee_Benefits_2026.pdf" (25 pages)

2. Text Extraction:
   Page 1: "Welcome to our benefits..."
   Page 5: "Dental Coverage: $50 annual deductible per person..."
   ...

3. Chunking (creates ~50 chunks):
   Chunk #23: "Dental Coverage: Annual deductible is $50 per person..."
   Chunk #24: "Deductible Information: Individual $50, Family $150..."
   ...

4. Embedding:
   Chunk #23 → [0.12, -0.34, 0.56, ..., 0.89]
   Chunk #24 → [0.11, -0.33, 0.58, ..., 0.87]
   ...

5. Storage in FAISS:
   Index: 50 vectors × 384 dimensions
   Metadata: Original text, page numbers, source file
```

### Query Phase (each question)

```
1. Question: "How much is the dental deductible?"

2. Embed Question:
   "How much is the dental deductible?"
   → [0.13, -0.35, 0.54, ..., 0.88]

3. Vector Search in FAISS:
   Compare question vector to all 50 stored vectors
   
   Top 3 matches:
   - Chunk #23: similarity = 0.89 ⭐⭐⭐
   - Chunk #24: similarity = 0.87 ⭐⭐⭐
   - Chunk #12: similarity = 0.65 ⭐⭐

4. Retrieve Context:
   [Chunk #23] "Dental Coverage: Annual deductible is $50..." (Page 5)
   [Chunk #24] "Deductible Information: Individual $50..." (Page 5)
   [Chunk #12] "Our benefits package includes..." (Page 3)

5. Generate Answer (LLM):
   Input: Context + Question
   Output: "The dental deductible is $50 per person annually, 
            or $150 for a family plan. (Source: Page 5)"

6. Return to User:
   Answer: "The dental deductible is $50..."
   Sources: [Page 5 (89%), Page 5 (87%), Page 3 (65%)]
```

## Component Interaction Diagram

```
┌──────────────────────────────────────────────────────────┐
│                      USER INTERFACES                      │
│  ┌──────────────┐              ┌──────────────┐          │
│  │   Web UI     │              │     CLI      │          │
│  │  (Flask)     │              │  (Argparse)  │          │
│  └──────┬───────┘              └──────┬───────┘          │
└─────────┼──────────────────────────────┼─────────────────┘
          │                              │
          └──────────────┬───────────────┘
                         ▼
┌──────────────────────────────────────────────────────────┐
│               RAG PIPELINE ORCHESTRATOR                   │
│         (Coordinates all components)                      │
└─────────┬─────────┬──────────┬──────────┬────────────────┘
          │         │          │          │
    ┌─────▼─────────▼──────────▼──────────▼────────┐
    │          PROCESSING LAYER                     │
    │  ┌──────┐ ┌──────┐ ┌───────┐ ┌─────────┐    │
    │  │ PDF  │ │Chunk │ │Embedder│ │Retriever│    │
    │  │Proc  │ │-er   │ │        │ │         │    │
    │  └───┬──┘ └───┬──┘ └───┬───┘ └───┬─────┘    │
    └──────┼────────┼────────┼─────────┼───────────┘
           │        │        │         │
           └────────┴────┬───┴─────────┘
                         ▼
    ┌──────────────────────────────────────────────┐
    │              DATA LAYER                       │
    │  ┌─────────────┐      ┌──────────────┐      │
    │  │ Vector Store│      │ File Storage │      │
    │  │   (FAISS)   │      │  (PDF files) │      │
    │  └─────────────┘      └──────────────┘      │
    └──────────────────────────────────────────────┘
```

## Scalability Considerations

### Current Setup (Educational)
- FAISS in-memory index
- Single-process Flask server
- Local file storage
- Good for: Learning, prototypes, <100 documents

### Production Setup (Recommended)
- Vector DB: Pinecone, Weaviate, or Qdrant Cloud
- Web Server: Gunicorn with multiple workers
- Storage: S3 or cloud storage
- Caching: Redis for frequently accessed chunks
- Monitoring: Track query latency, accuracy
- Good for: Production apps, thousands of documents

## Performance Characteristics

| Operation | Time | Notes |
|-----------|------|-------|
| Index 10-page PDF | ~30 sec | First run downloads model (~80MB) |
| Index 100-page PDF | ~3 min | Mostly embedding generation |
| Search 1000 vectors | <10ms | FAISS is very fast |
| LLM generation | 2-5 sec | Depends on model and provider |
| End-to-end query | 3-8 sec | Retrieval + LLM |

## Summary

**RAG = Smart Document Search + AI Answer Generation**

1. **Prepare** your documents by converting them to searchable vectors
2. **Search** for relevant information when a question is asked
3. **Generate** natural language answers using an LLM
4. **Cite** sources to ensure accuracy and transparency

This architecture enables you to chat with any PDF as if there's a knowledgeable assistant who has read and understood the entire document! 🚀
