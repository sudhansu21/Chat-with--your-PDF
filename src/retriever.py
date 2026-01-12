"""
Retriever Module

This module retrieves relevant text chunks from the vector database.
It handles query embedding and result ranking.

Purpose: Find the most relevant chunks for a given question
"""

import logging
from typing import List, Dict, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieves relevant chunks from the vector store.
    
    Workflow:
    1. User asks a question
    2. Embed the question
    3. Search vector store for similar chunks
    4. Filter by similarity threshold
    5. Return top-k results with metadata
    """
    
    def __init__(self, vector_store, embedder, top_k: int = 3, threshold: float = 0.3):
        """
        Initialize the retriever.
        
        Args:
            vector_store: VectorStore instance
            embedder: Embedder instance
            top_k: Number of results to retrieve
            threshold: Minimum similarity score (0-1)
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.threshold = threshold
        
        logger.info(f"Retriever initialized (top_k={top_k}, threshold={threshold})")
    
    def retrieve(self, query: str) -> List[Dict]:
        """
        Retrieve relevant chunks for a query.
        
        Args:
            query: User's question or search query
            
        Returns:
            List of dictionaries containing:
                - 'text': The chunk text
                - 'score': Similarity score
                - 'metadata': Chunk metadata (page, source, etc.)
        """
        logger.info(f"Retrieving chunks for query: '{query[:50]}...'")
        
        # Step 1: Embed the query
        query_embedding = self.embedder.embed_text(query)
        
        # Step 2: Search vector store
        results = self.vector_store.search(query_embedding, k=self.top_k)
        
        # Step 3: Filter by threshold and format
        filtered_results = []
        for metadata, score in results:
            if score >= self.threshold:
                filtered_results.append({
                    'text': metadata.get('text', ''),
                    'score': score,
                    'metadata': metadata.get('metadata', {}),
                    'chunk_id': metadata.get('chunk_id', -1)
                })
        
        logger.info(f"Retrieved {len(filtered_results)} chunks above threshold")
        
        return filtered_results
    
    def retrieve_with_context(self, query: str) -> str:
        """
        Retrieve chunks and format as context string for LLM.
        
        Args:
            query: User's question
            
        Returns:
            Formatted context string with all retrieved chunks
        """
        chunks = self.retrieve(query)
        
        if not chunks:
            return "No relevant information found in the documents."
        
        # Format context
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            page_num = chunk['metadata'].get('page_number', 'Unknown')
            filename = chunk['metadata'].get('filename', 'Unknown')
            text = chunk['text']
            score = chunk['score']
            
            context_parts.append(
                f"[Source {i} - {filename}, Page {page_num}, Relevance: {score:.2f}]\n{text}\n"
            )
        
        context = "\n---\n".join(context_parts)
        return context
    
    def get_citations(self, query: str) -> List[Dict]:
        """
        Get source citations for retrieved chunks.
        
        Args:
            query: User's question
            
        Returns:
            List of citation dictionaries
        """
        chunks = self.retrieve(query)
        
        citations = []
        for chunk in chunks:
            citation = {
                'filename': chunk['metadata'].get('filename', 'Unknown'),
                'page': chunk['metadata'].get('page_number', 'Unknown'),
                'relevance': chunk['score']
            }
            citations.append(citation)
        
        return citations


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Retriever module ready!")
