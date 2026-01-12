# Database Inspection Guide

This guide shows you how to inspect and query the FAISS vector database directly. This is useful for understanding how the data is stored and debugging.

## Understanding the Database Structure

### What's Stored

The RAG system stores two types of data:

1. **FAISS Index** (`data/vector_db/index.faiss`)
   - Binary file containing vector embeddings
   - Optimized for fast similarity search
   - Cannot be read as text

2. **Metadata** (`data/vector_db/index.pkl`)
   - Python pickle file
   - Contains original text, page numbers, source files
   - Links to vectors by index position

### File Structure

```
data/vector_db/
├── index.faiss          # Vector index (binary)
└── index.pkl            # Metadata (pickle)
```

## Method 1: Using the CLI (Easiest)

### Basic Inspection

```bash
python cli.py inspect
```

**Output**:
```
🔍 Database Inspection
============================================================
Vector dimension: 384
Total vectors: 152
Metadata items: 152
```

### View Sample Chunks

```bash
python cli.py inspect --show-sample --num-samples 5
```

**Output**:
```
Sample chunks:
------------------------------------------------------------

Chunk 1:
  Text: Dental Coverage: Our comprehensive dental plan includes...
  Metadata: {'filename': 'benefits.pdf', 'page_number': 5, 'doc_title': '...'}

Chunk 2:
  Text: The annual deductible is $50 per person or $150 for families...
  Metadata: {'filename': 'benefits.pdf', 'page_number': 5, 'doc_title': '...'}
...
```

### Get Statistics

```bash
python cli.py stats
```

**Output**:
```
📊 System Statistics
============================================================
Documents indexed: 2
Total chunks: 152
Embedding dimension: 384
LLM provider: ollama
Embedding model: sentence-transformers/all-MiniLM-L6-v2
Top-K retrieval: 3
Similarity threshold: 0.5
```

## Method 2: Python REPL (Interactive)

### Load and Inspect Index

```python
import faiss
import pickle

# Load FAISS index
index = faiss.read_index('data/vector_db/index.faiss')

# Get basic info
print(f"Total vectors: {index.ntotal}")
print(f"Dimension: {index.d}")
print(f"Is trained: {index.is_trained}")
```

### Load and Inspect Metadata

```python
# Load metadata
with open('data/vector_db/index.pkl', 'rb') as f:
    metadata = pickle.load(f)

# View first item
print("First chunk:")
print(metadata[0])

# Count chunks per document
from collections import Counter
filenames = [m['metadata'].get('filename') for m in metadata]
print("\nChunks per document:")
print(Counter(filenames))
```

### Search Directly

```python
import numpy as np

# Create a random query vector (for testing)
query_vector = np.random.randn(1, 384).astype('float32')

# Search
distances, indices = index.search(query_vector, k=5)

print("Top 5 matches:")
for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
    print(f"\n{i+1}. Distance: {dist:.3f}")
    print(f"   Text: {metadata[idx]['text'][:100]}...")
```

## Method 3: Using the VectorStore Class (Pythonic)

### Load and Query

```python
from src.vector_store import VectorStore
from src.embedder import Embedder

# Initialize
store = VectorStore(dimension=384)
store.load('data/vector_db/index.faiss')

# Get stats
stats = store.get_stats()
print(f"Stats: {stats}")

# Search with a real question
embedder = Embedder()
query_embedding = embedder.embed_text("What is the dental deductible?")
results = store.search(query_embedding, k=5)

# View results
for metadata, score in results:
    print(f"\nSimilarity: {score:.3f}")
    print(f"Text: {metadata['text'][:200]}...")
    print(f"Source: {metadata['metadata']}")
```

### Inspect Specific Chunks

```python
# Get all metadata
all_metadata = store.metadata

# Filter by document
benefits_chunks = [
    m for m in all_metadata 
    if m.get('metadata', {}).get('filename') == 'benefits.pdf'
]

print(f"Found {len(benefits_chunks)} chunks from benefits.pdf")

# Filter by page
page_5_chunks = [
    m for m in all_metadata 
    if m.get('metadata', {}).get('page_number') == 5
]

print(f"Found {len(page_5_chunks)} chunks from page 5")
```

## Method 4: Custom Analysis Scripts

### Analyze Chunk Sizes

```python
import pickle
import numpy as np

with open('data/vector_db/index.pkl', 'rb') as f:
    metadata = pickle.load(f)

chunk_sizes = [len(m['text']) for m in metadata]

print(f"Total chunks: {len(chunk_sizes)}")
print(f"Average chunk size: {np.mean(chunk_sizes):.0f} characters")
print(f"Min chunk size: {min(chunk_sizes)}")
print(f"Max chunk size: {max(chunk_sizes)}")
print(f"Median chunk size: {np.median(chunk_sizes):.0f}")
```

### Find Chunks by Keyword

```python
import pickle

with open('data/vector_db/index.pkl', 'rb') as f:
    metadata = pickle.load(f)

keyword = "dental"
matching_chunks = [
    (i, m) for i, m in enumerate(metadata)
    if keyword.lower() in m['text'].lower()
]

print(f"Found {len(matching_chunks)} chunks containing '{keyword}':")
for idx, chunk in matching_chunks[:5]:  # Show first 5
    print(f"\nChunk {idx}:")
    print(f"  {chunk['text'][:150]}...")
    print(f"  Page: {chunk['metadata'].get('page_number')}")
```

### Analyze Document Coverage

```python
import pickle
from collections import defaultdict

with open('data/vector_db/index.pkl', 'rb') as f:
    metadata = pickle.load(f)

# Group by document and page
doc_pages = defaultdict(set)
for m in metadata:
    filename = m['metadata'].get('filename', 'Unknown')
    page = m['metadata'].get('page_number', 0)
    doc_pages[filename].add(page)

print("Document coverage:")
for doc, pages in doc_pages.items():
    print(f"\n{doc}:")
    print(f"  Pages indexed: {sorted(pages)}")
    print(f"  Total pages: {len(pages)}")
```

## Method 5: Export to JSON (Human-Readable)

### Export Entire Database

```python
import pickle
import json

# Load metadata
with open('data/vector_db/index.pkl', 'rb') as f:
    metadata = pickle.load(f)

# Convert to JSON-serializable format
json_data = []
for i, m in enumerate(metadata):
    json_data.append({
        'chunk_id': i,
        'text': m['text'],
        'metadata': m['metadata']
    })

# Save to JSON
with open('database_export.json', 'w') as f:
    json.dump(json_data, f, indent=2)

print(f"Exported {len(json_data)} chunks to database_export.json")
```

### Export Specific Document

```python
import pickle
import json

with open('data/vector_db/index.pkl', 'rb') as f:
    metadata = pickle.load(f)

# Filter for specific document
doc_name = "benefits.pdf"
doc_chunks = [
    {
        'chunk_id': i,
        'text': m['text'],
        'page': m['metadata'].get('page_number'),
        'chunk_size': len(m['text'])
    }
    for i, m in enumerate(metadata)
    if m['metadata'].get('filename') == doc_name
]

# Save
with open(f'{doc_name}_chunks.json', 'w') as f:
    json.dump(doc_chunks, f, indent=2)

print(f"Exported {len(doc_chunks)} chunks from {doc_name}")
```

## Method 6: Visualize Embeddings (Advanced)

### Reduce Dimensions and Plot

```python
import faiss
import pickle
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Load index and metadata
index = faiss.read_index('data/vector_db/index.faiss')
with open('data/vector_db/index.pkl', 'rb') as f:
    metadata = pickle.load(f)

# Get all vectors
num_vectors = index.ntotal
vectors = np.zeros((num_vectors, 384))
for i in range(num_vectors):
    vectors[i] = index.reconstruct(i)

# Reduce to 2D using PCA
pca = PCA(n_components=2)
vectors_2d = pca.fit_transform(vectors)

# Plot
plt.figure(figsize=(12, 8))
plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.5)
plt.title('Vector Embeddings Visualization (PCA)')
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.grid(True, alpha=0.3)
plt.savefig('embeddings_visualization.png')
print("Saved visualization to embeddings_visualization.png")
```

## Common Queries

### Q: How do I see all indexed documents?

```python
python cli.py list
```

### Q: How do I see what's on a specific page?

```python
import pickle

with open('data/vector_db/index.pkl', 'rb') as f:
    metadata = pickle.load(f)

page_num = 5
page_chunks = [
    m['text'] for m in metadata
    if m['metadata'].get('page_number') == page_num
]

print(f"Page {page_num} content:")
for i, chunk in enumerate(page_chunks, 1):
    print(f"\nChunk {i}:")
    print(chunk)
```

### Q: How do I find which page contains specific text?

```python
import pickle

with open('data/vector_db/index.pkl', 'rb') as f:
    metadata = pickle.load(f)

search_text = "dental deductible"
matches = [
    (m['metadata'].get('page_number'), m['metadata'].get('filename'))
    for m in metadata
    if search_text.lower() in m['text'].lower()
]

print(f"'{search_text}' found on pages:")
for page, filename in set(matches):
    print(f"  Page {page} in {filename}")
```

### Q: How do I delete the database and start over?

```bash
# Delete index files
rm -rf data/vector_db/*

# Or use Python
import shutil
shutil.rmtree('data/vector_db/')
os.makedirs('data/vector_db/')
```

### Q: How do I backup the database?

```bash
# Backup
cp -r data/vector_db/ data/vector_db_backup_$(date +%Y%m%d)/

#Restore
cp -r data/vector_db_backup_20240107/ data/vector_db/
```

## Troubleshooting

### "FileNotFoundError: index.faiss not found"

**Cause**: No documents have been indexed yet.

**Solution**:
```bash
python cli.py index your_document.pdf
```

### "Cannot unpickle metadata"

**Cause**: Corrupted metadata file or version mismatch.

**Solution**:
```bash
# Delete and re-index
rm data/vector_db/index.pkl
python cli.py index your_document.pdf
```

### "Index shows 0 vectors"

**Cause**: Index not saved after adding vectors.

**Solution**: Make sure `save=True` when indexing:
```python
pipeline.index_pdf("document.pdf", save=True)
```

## Performance Tips

### Large Databases (>10K vectors)

1. **Use IndexIVFFlat** instead of IndexFlatL2:
   ```python
   nlist = 100  # Number of clusters
   quantizer = faiss.IndexFlatL2(dimension)
   index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
   ```

2. **Enable GPU** (if available):
   ```python
   import faiss
   res = faiss.StandardGpuResources()
   index_gpu = faiss.index_cpu_to_gpu(res, 0, index)
   ```

3. **Batch operations**:
   ```python
   # Don't search one-by-one
   for query in queries:
       results = index.search(query, k=3)  # Slow
   
   # Batch search instead
   results = index.search(queries_batch, k=3)  # Fast
   ```

## Summary

You can inspect the database many ways:

1. **CLI** - Quickest for basic stats
2. **Python REPL** - Interactive exploration
3. **VectorStore class** - Pythonic interface
4. **Raw files** - Direct file access
5. **Export to JSON** - For external tools
6. **Visualization** - Understand clusters

The database is just **vectors + metadata** stored in files that can be easily inspected, backed up, and manipulated! 🔍
