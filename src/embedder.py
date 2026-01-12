"""
Embedder Module

This module generates vector embeddings from text using sentence-transformers.
Embeddings are numerical representations that capture semantic meaning.

Library Used: sentence-transformers (HuggingFace)
Purpose: Convert text to dense vector representations for similarity search
"""

import logging
from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Embedder:
    """
    Generates embeddings from text using sentence-transformers.
    
    What are embeddings?
    - Numerical vectors (arrays of numbers) that represent text
    - Similar text = similar vectors (measured by cosine similarity)
    - Enable semantic search (find meaning, not just keywords)
    
    Model: all-MiniLM-L6-v2
    - Dimensions: 384
    - Fast and efficient
    - Good balance of speed and quality
    """
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize the embedder with a specific model.
        
        Args:
            model_name: Name of the sentence-transformers model
        """
        logger.info(f"Loading embedding model: {model_name}")
        
        # Load the pre-trained model
        # First run will download the model (~80MB)
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"Model loaded successfully. Embedding dimension: {self.dimension}")
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Numpy array of shape (dimension,) representing the text
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def embed_batch(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for multiple texts efficiently.
        
        Args:
            texts: List of texts to embed
            show_progress: Show progress bar during embedding
            
        Returns:
            Numpy array of shape (num_texts, dimension)
        """
        logger.info(f"Embedding {len(texts)} texts")
        
        # Batch encoding is much faster than one-by-one
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
            batch_size=32  # Process 32 texts at a time
        )
        
        logger.info(f"Generated embeddings of shape {embeddings.shape}")
        return embeddings
    
    def embed_chunks(self, chunks: List[dict]) -> List[dict]:
        """
        Embed text chunks and attach embeddings to chunk data.
        
        Args:
            chunks: List of chunk dictionaries with 'text' field
            
        Returns:
            List of chunks with added 'embedding' field
        """
        logger.info(f"Embedding {len(chunks)} chunks")
        
        # Extract just the text
        texts = [chunk['text'] for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.embed_batch(texts)
        
        # Attach embeddings to chunks
        for i, chunk in enumerate(chunks):
            chunk['embedding'] = embeddings[i]
        
        return chunks
    
    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.dimension
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Similarity score between -1 and 1 (1 = identical, 0 = unrelated, -1 = opposite)
        """
        # Cosine similarity: dot product of normalized vectors
        similarity = np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )
        return float(similarity)


if __name__ == "__main__":
    # Simple test
    logging.basicConfig(level=logging.INFO)
    embedder = Embedder()
    
    # Test embedding
    text = "This is a test document about employee benefits."
    embedding = embedder.embed_text(text)
    print(f"Embedding shape: {embedding.shape}")
    print(f"First 10 values: {embedding[:10]}")
    
    # Test similarity
    text1 = "dental insurance coverage"
    text2 = "dental benefits plan"
    text3 = "vacation days policy"
    
    emb1 = embedder.embed_text(text1)
    emb2 = embedder.embed_text(text2)
    emb3 = embedder.embed_text(text3)
    
    print(f"\nSimilarity test:")
    print(f"'dental insurance' vs 'dental benefits': {embedder.compute_similarity(emb1, emb2):.3f}")
    print(f"'dental insurance' vs 'vacation days': {embedder.compute_similarity(emb1, emb3):.3f}")
