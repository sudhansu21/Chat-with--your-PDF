import numpy as np
import pickle
import logging
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, dimension: int = 384):
        """
        Initialize a simple Vector Store using NumPy and Scikit-Learn.
        
        Args:
            dimension (int): Dimension of the embeddings (default 384 for all-MiniLM-L6-v2)
        """
        self.dimension = dimension
        self.embeddings = np.empty((0, dimension), dtype='float32') # Store as numpy array
        self.metadata = [] # List of dicts
        
    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict]):
        """
        Add embeddings and processing metadata to the store.
        
        Args:
            embeddings (np.ndarray): Array of shape (n_samples, dimension)
            metadata (List[Dict]): List of metadata dictionaries corresponding to embeddings
        """
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension {embeddings.shape[1]} doesn't match store dimension {self.dimension}")
        
        if len(metadata) != len(embeddings):
            raise ValueError("Number of metadata items must match number of embeddings")
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype('float32')
        
        # Append to existing embeddings
        if self.embeddings.shape[0] == 0:
            self.embeddings = embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings])
            
        self.metadata.extend(metadata)
        
        logger.info(f"Added {len(embeddings)} embeddings. Total: {len(self.metadata)}")

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[Dict, float]]:
        """
        Search for the top-k most similar vectors using Cosine Similarity.
        
        Args:
            query_embedding (np.ndarray): Query vector of shape (1, dimension)
            k (int): Number of results to return
            
        Returns:
            List[Tuple[Dict, float]]: List of (metadata, score) tuples
        """
        if self.embeddings.shape[0] == 0:
            return []
            
        # Ensure query is 2D
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
            
        # Calculate cosine similarity (returns array of shape (1, n_samples))
        # Range is [-1, 1], where 1 is identical
        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top-k indices (argsort sorts ascending, so we take last k and reverse)
        if k >= len(scores):
            top_k_indices = np.argsort(scores)[::-1]
        else:
            top_k_indices = np.argsort(scores)[-k:][::-1]
            
        results = []
        for idx in top_k_indices:
            score = float(scores[idx])
            meta = self.metadata[idx]
            results.append((meta, score))
            
        return results

    def save(self, directory: str = "data/vector_db"):
        """Save embeddings and metadata to disk."""
        os.makedirs(directory, exist_ok=True)
        
        output_path = Path(directory) / "vector_store.pkl"
        
        data = {
            'embeddings': self.embeddings,
            'metadata': self.metadata,
            'dimension': self.dimension
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(data, f)
            
        logger.info(f"Saved vector store to {output_path}")

    def load(self, directory: str = "data/vector_db"):
        """Load embeddings and metadata from disk."""
        input_path = Path(directory) / "vector_store.pkl"
        
        if not input_path.exists():
            # Try legacy paths (FAISS format) just in case, or just error/log
            logger.warning(f"Vector store file not found at {input_path}")
            # Check for legacy FAISS files and clean them up if they exist to avoid confusion
            legacy_faiss = Path(directory) / "index.faiss"
            if legacy_faiss.exists():
                logger.warning("Found legacy FAISS index. Please re-index your documents.")
            return

        try:
            with open(input_path, 'rb') as f:
                data = pickle.load(f)
                
            self.embeddings = data['embeddings']
            self.metadata = data['metadata']
            self.dimension = data['dimension']
            
            logger.info(f"Loaded vector store with {len(self.metadata)} items")
            
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
            raise

    def get_stats(self) -> Dict:
        """Get statistics about the vector store."""
        return {
            'total_vectors': len(self.metadata),
            'metadata_count': len(self.metadata),
            'dimension': self.dimension
        }
