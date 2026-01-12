"""
RAG Pipeline Module

This is the main orchestration module that ties everything together.
It manages the complete RAG workflow from PDF to answers.

Purpose: Provide a simple interface for:
1. Indexing documents (PDF -> Embeddings -> Vector DB)
2. Querying (Question -> Retrieve -> Generate Answer)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional
import config
from src.pdf_processor import PDFProcessor
from src.chunker import TextChunker
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm_handler import LLMHandler

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Complete RAG pipeline orchestrator.
    
    This class provides a high-level interface for:
    - Indexing PDFs: process, chunk, embed, store
    - Querying: retrieve relevant chunks and generate answers
    """
    
    def __init__(self, llm_provider: str = None):
        """
        Initialize the RAG pipeline.
        
        Args:
            llm_provider: "huggingface" or "ollama" (from config if not specified)
        """
        logger.info("Initializing RAG Pipeline...")
        
        # Initialize components
        self.pdf_processor = PDFProcessor()
        self.chunker = TextChunker(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP
        )
        self.embedder = Embedder(model_name=config.EMBEDDING_MODEL_NAME)
        
        # Initialize vector store
        self.vector_store = VectorStore(
            dimension=config.EMBEDDING_DIMENSION
        )
        
        # Load existing index if available
        if config.VECTOR_DB_PATH.exists():
            try:
                self.vector_store.load()
                logger.info(f"Loaded existing index with {len(self.vector_store.metadata)} vectors")
            except Exception as e:
                logger.warning(f"Could not load existing index: {e}")
        
        # Initialize retriever
        self.retriever = Retriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
            top_k=config.TOP_K_RESULTS,
            threshold=config.SIMILARITY_THRESHOLD
        )
        
        # Initialize LLM
        llm_provider = llm_provider or config.LLM_PROVIDER
        self.llm = LLMHandler(
            provider=llm_provider,
            api_key=config.HUGGINGFACE_API_KEY,
            model=config.HUGGINGFACE_MODEL if llm_provider == "huggingface" else config.OLLAMA_MODEL
        )
        
        logger.info("RAG Pipeline initialized successfully!")
    
    def index_pdf(self, pdf_path: str, save: bool = True) -> Dict:
        """
        Index a PDF document.
        
        This performs the complete indexing pipeline:
        1. Extract text from PDF
        2. Split into chunks
        3. Generate embeddings
        4. Store in vector database
        
        Args:
            pdf_path: Path to PDF file
            save: Whether to save the index to disk
            
        Returns:
            Dictionary with indexing statistics
        """
        logger.info(f"Starting indexing for: {pdf_path}")
        
        # Step 1: Extract text from PDF
        logger.info("Step 1/4: Extracting text from PDF...")
        doc_data = self.pdf_processor.extract_text(pdf_path)
        
        # Step 2: Chunk the text
        logger.info("Step 2/4: Chunking text...")
        chunks = self.chunker.chunk_document(doc_data)
        logger.info(f"Created {len(chunks)} chunks")
        
        # Step 3: Generate embeddings
        logger.info("Step 3/4: Generating embeddings...")
        chunks_with_embeddings = self.embedder.embed_chunks(chunks)
        
        # Step 4: Add to vector store
        logger.info("Step 4/4: Adding to vector database...")
        embeddings = [chunk['embedding'] for chunk in chunks_with_embeddings]
        metadata = [{
            'text': chunk['text'],
            'chunk_id': chunk['chunk_id'],
            'metadata': chunk['metadata']
        } for chunk in chunks_with_embeddings]
        
        import numpy as np
        embeddings_array = np.array(embeddings)
        self.vector_store.add_embeddings(embeddings_array, metadata)
        
        # Save index
        if save:
            self.vector_store.save()
            logger.info("Index saved to disk")
        
        stats = {
            'filename': doc_data['filename'],
            'pages': doc_data['num_pages'],
            'chunks': len(chunks),
            'total_vectors': len(self.vector_store.metadata)
        }
        
        logger.info(f"Indexing complete: {stats}")
        return stats
    
    def query(self, question: str) -> Dict:
        """
        Query the RAG system.
        
        This performs the complete query pipeline:
        1. Retrieve relevant chunks
        2. Format context
        3. Generate answer using LLM
        
        Args:
            question: User's question
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        logger.info(f"Processing query: '{question}'")
        
        # Step 1: Retrieve relevant chunks
        logger.info("Step 1/3: Retrieving relevant chunks...")
        chunks = self.retriever.retrieve(question)
        
        if not chunks:
            return {
                'answer': "I couldn't find any relevant information in the documents to answer your question.",
                'sources': [],
                'num_chunks': 0
            }
        
        # Step 2: Format context
        logger.info("Step 2/3: Formatting context...")
        context = self.retriever.retrieve_with_context(question)
        
        # Step 3: Generate answer
        logger.info("Step 3/3: Generating answer...")
        answer = self.llm.generate_answer(question, context)
        
        # Format sources
        sources = []
        for chunk in chunks:
            sources.append({
                'filename': chunk['metadata'].get('filename', 'Unknown'),
                'page': chunk['metadata'].get('page_number', 'Unknown'),
                'relevance': chunk['score'],
                'preview': chunk['text'][:200] + '...' if len(chunk['text']) > 200 else chunk['text']
            })
        
        result = {
            'answer': answer,
            'sources': sources,
            'num_chunks': len(chunks)
        }
        
        logger.info("Query complete")
        return result
    
    def get_stats(self) -> Dict:
        """Get statistics about the indexed documents."""
        return self.vector_store.get_stats()
    
    def list_documents(self) -> List[str]:
        """List all indexed documents."""
        if not self.vector_store.metadata:
            return []
        
        # Extract unique filenames
        filenames = set()
        for item in self.vector_store.metadata:
            filename = item.get('metadata', {}).get('filename')
            if filename:
                filenames.add(filename)
        
        return sorted(list(filenames))


if __name__ == "__main__":
    # Test the pipeline
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    pipeline = RAGPipeline(llm_provider="ollama")
    print(f"Pipeline initialized. Current stats: {pipeline.get_stats()}")
