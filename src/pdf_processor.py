"""
PDF Processor Module

This module handles PDF text extraction using PyPDF2.
It reads PDF files and extracts text content from all pages.

Library Used: PyPDF2
Purpose: PDF parsing and text extraction
"""

import logging
from pathlib import Path
from typing import Dict, List
import PyPDF2

logger = logging.getLogger(__name__)


class PDFProcessor:
    """
    Processes PDF files and extracts text content.
    
    This class provides methods to:
    - Extract text from all pages of a PDF
    - Handle different PDF formats and encodings
    - Preserve page numbers and metadata
    """
    
    def __init__(self):
        """Initialize the PDF processor."""
        logger.info("PDF Processor initialized")
    
    def extract_text(self, pdf_path: str) -> Dict[str, any]:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary containing:
                - 'text': Full extracted text
                - 'pages': List of text per page
                - 'metadata': PDF metadata (title, author, etc.)
                - 'num_pages': Total number of pages
                
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If PDF is corrupted or unreadable
        """
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        logger.info(f"Processing PDF: {pdf_path.name}")
        
        try:
            # Open and read the PDF
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                num_pages = len(pdf_reader.pages)
                logger.info(f"PDF has {num_pages} pages")
                
                # Extract text from each page
                pages_text = []
                full_text = []
                
                for page_num in range(num_pages):
                    page = pdf_reader.pages[page_num]
                    page_text = page.extract_text()
                    
                    # Store page text separately (useful for citations)
                    pages_text.append({
                        'page_number': page_num + 1,
                        'text': page_text
                    })
                    
                    full_text.append(page_text)
                
                # Get metadata
                metadata = {}
                if pdf_reader.metadata:
                    metadata = {
                        'title': pdf_reader.metadata.get('/Title', ''),
                        'author': pdf_reader.metadata.get('/Author', ''),
                        'subject': pdf_reader.metadata.get('/Subject', ''),
                        'creator': pdf_reader.metadata.get('/Creator', ''),
                    }
                
                result = {
                    'text': '\n\n'.join(full_text),
                    'pages': pages_text,
                    'metadata': metadata,
                    'num_pages': num_pages,
                    'filename': pdf_path.name
                }
                
                logger.info(f"Successfully extracted {len(result['text'])} characters from PDF")
                return result
                
        except Exception as e:
            logger.error(f"Error processing PDF: {str(e)}")
            raise Exception(f"Failed to process PDF: {str(e)}")
    
    def validate_pdf(self, pdf_path: str) -> bool:
        """
        Validate if a file is a readable PDF.
        
        Args:
            pdf_path: Path to the file
            
        Returns:
            True if valid PDF, False otherwise
        """
        try:
            with open(pdf_path, 'rb') as file:
                PyPDF2.PdfReader(file)
            return True
        except Exception:
            return False


if __name__ == "__main__":
    # Simple test
    logging.basicConfig(level=logging.INFO)
    processor = PDFProcessor()
    print("PDF Processor module ready!")
