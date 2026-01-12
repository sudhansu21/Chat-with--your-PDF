"""
Text Chunker Module

This module splits text into smaller chunks for embedding.
Uses LangChain's RecursiveCharacterTextSplitter for intelligent chunking.

Library Used: LangChain
Purpose: Split text while preserving semantic meaning and context
"""

import logging
from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class TextChunker:
    """
    Splits text into chunks for embedding and retrieval.
    
    Why chunking is important:
    - Embedding models have token limits
    - Smaller chunks = more precise retrieval
    - Overlap ensures context isn't lost at boundaries
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # RecursiveCharacterTextSplitter tries to split on natural boundaries
        # Priority: paragraphs -> sentences -> words -> characters
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        logger.info(f"Text Chunker initialized (chunk_size={chunk_size}, overlap={chunk_overlap})")
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """
        Split text into chunks with metadata.
        
        Args:
            text: Text to split
            metadata: Optional metadata to attach to each chunk (e.g., source, page)
            
        Returns:
            List of dictionaries, each containing:
                - 'text': The chunk text
                - 'chunk_id': Sequential chunk ID
                - 'metadata': Associated metadata
        """
        logger.info(f"Chunking text of length {len(text)}")
        
        # Split the text
        chunks = self.text_splitter.split_text(text)
        
        logger.info(f"Created {len(chunks)} chunks")
        
        # Add metadata to each chunk
        chunked_data = []
        for i, chunk in enumerate(chunks):
            chunk_data = {
                'text': chunk,
                'chunk_id': i,
                'chunk_size': len(chunk),
                'metadata': metadata or {}
            }
            chunked_data.append(chunk_data)
        
        return chunked_data
    
    def chunk_pages(self, pages: List[Dict]) -> List[Dict]:
        """
        Chunk text from multiple pages while preserving page numbers.
        
        Args:
            pages: List of page dictionaries with 'page_number' and 'text'
            
        Returns:
            List of chunks with page number metadata
        """
        all_chunks = []
        
        for page in pages:
            page_num = page['page_number']
            page_text = page['text']
            
            # Chunk this page's text
            page_chunks = self.chunk_text(
                page_text,
                metadata={'page_number': page_num}
            )
            
            all_chunks.extend(page_chunks)
        
        logger.info(f"Created {len(all_chunks)} chunks from {len(pages)} pages")
        return all_chunks
    
    def chunk_document(self, document_data: Dict) -> List[Dict]:
        """
        Chunk an entire document (from PDFProcessor).
        
        Args:
            document_data: Dictionary from PDFProcessor with 'pages', 'metadata', etc.
            
        Returns:
            List of chunks with document and page metadata
        """
        pages = document_data.get('pages', [])
        doc_metadata = document_data.get('metadata', {})
        filename = document_data.get('filename', 'unknown')
        
        # Chunk all pages
        chunks = self.chunk_pages(pages)
        
        # Add document-level metadata to each chunk
        for chunk in chunks:
            chunk['metadata'].update({
                'filename': filename,
                'doc_title': doc_metadata.get('title', ''),
                'doc_author': doc_metadata.get('author', ''),
            })
        
        return chunks


if __name__ == "__main__":
    # Simple test
    logging.basicConfig(level=logging.INFO)
    chunker = TextChunker()
    
    test_text = "This is a test. " * 100
    chunks = chunker.chunk_text(test_text)
    print(f"Created {len(chunks)} chunks from test text")
