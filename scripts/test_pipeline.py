"""
End-to-End Test Script for RAG Pipeline

This script tests the complete RAG pipeline from PDF to answer.
It creates a sample PDF and runs through the entire workflow.
"""

import os
import sys
import logging
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import config
from src.rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_sample_pdf():
    """Create a sample PDF for testing."""
    
    pdf_path = Path(__file__).parent.parent / "tests" / "sample_handbook.pdf"
    pdf_path.parent.mkdir(exist_ok=True)
    
    logger.info(f"Creating sample PDF: {pdf_path}")
    
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    width, height = letter
    
    # Page 1: Introduction
    c.setFont("Helvetica-Bold", 16)
    c.drawString(100, height - 100, "Employee Benefits Handbook 2026")
    
    c.setFont("Helvetica", 12)
    c.drawString(100, height - 150, "Welcome to your comprehensive benefits guide.")
    c.drawString(100, height - 170, "This handbook contains information about:")
    c.drawString(120, height - 190, "- Health Insurance")
    c.drawString(120, height - 210, "- Dental Coverage")
    c.drawString(120, height - 230, "- Vision Benefits")
    c.drawString(120, height - 250, "- Retirement Plans")
    c.drawString(120, height - 270, "- Paid Time Off")
    
    c.showPage()
    
    # Page 2: Health Insurance
    c.setFont("Helvetica-Bold", 14)
    c.drawString(100, height - 100, "Health Insurance Coverage")
    
    c.setFont("Helvetica", 11)
    text = [
        "Our health insurance plan provides comprehensive coverage for you and your family.",
        "",
        "Key Features:",
        "- Annual Deductible: $500 per individual, $1,000 per family",
        "- Out-of-pocket Maximum: $5,000 individual, $10,000 family",
        "- Primary Care Visits: $20 copay",
        "- Specialist Visits: $40 copay",
        "- Emergency Room: $200 copay",
        "- Prescription Drugs: $10 generic, $30 brand name",
        "",
        "The plan covers preventive care at 100% with no deductible.",
    ]
    
    y = height - 130
    for line in text:
        c.drawString(100, y, line)
        y -= 15
    
    c.showPage()
    
    # Page 3: Dental Coverage
    c.setFont("Helvetica-Bold", 14)
    c.drawString(100, height - 100, "Dental Benefits")
    
    c.setFont("Helvetica", 11)
    text = [
        "Comprehensive dental coverage is included in your benefits package.",
        "",
        "Coverage Details:",
        "- Annual Deductible: $50 per person, $150 per family",
        "- Annual Maximum: $1,500 per person",
        "",
        "Coverage Levels:",
        "- Preventive Care (cleanings, exams): 100% covered",
        "- Basic Procedures (fillings, extractions): 80% covered after deductible",
        "- Major Procedures (crowns, bridges): 50% covered after deductible",
        "- Orthodontics: 50% covered, $1,000 lifetime maximum",
        "",
        "You must visit in-network dentists to receive full benefits.",
        "Out-of-network coverage is available at reduced rates.",
    ]
    
    y = height - 130
    for line in text:
        c.drawString(100, y, line)
        y -= 15
    
    c.showPage()
    
    # Page 4: Vision Benefits
    c.setFont("Helvetica-Bold", 14)
    c.drawString(100, height - 100, "Vision Coverage")
    
    c.setFont("Helvetica", 11)
    text = [
        "Vision benefits help cover eye care expenses.",
        "",
        "Coverage Includes:",
        "- Eye Exam: Covered once per year, $10 copay",
        "- Lenses: Covered once per year after $25 copay",
        "- Frames: $130 allowance every 2 years",
        "- Contact Lenses: $130 allowance in lieu of glasses",
        "",
        "Additional Discounts:",
        "- 20% discount on additional eyewear purchases",
        "- Special pricing on LASIK and PRK procedures",
    ]
    
    y = height - 130
    for line in text:
        c.drawString(100, y, line)
        y -= 15
    
    c.showPage()
    
    # Page 5: PTO
    c.setFont("Helvetica-Bold", 14)
    c.drawString(100, height - 100, "Paid Time Off (PTO)")
    
    c.setFont("Helvetica", 11)
    text = [
        "Our generous PTO policy provides work-life balance.",
        "",
        "PTO Accrual by Tenure:",
        "- 0-2 years: 15 days per year",
        "- 3-5 years: 20 days per year",
        "- 6-10 years: 25 days per year",
        "- 10+ years: 30 days per year",
        "",
        "Additional Time Off:",
        "- 10 paid holidays per year",
        "- 5 sick days per year (separate from PTO)",
        "- Parental leave: 12 weeks paid",
        "",
        "PTO can be rolled over up to 5 days per year.",
    ]
    
    y = height - 130
    for line in text:
        c.drawString(100, y, line)
        y -= 15
    
    c.save()
    
    logger.info(f"Sample PDF created: {pdf_path}")
    return pdf_path


def test_pipeline():
    """Test the complete RAG pipeline."""
    
    print("\n" + "="*60)
    print("RAG Pipeline End-to-End Test")
    print("="*60 + "\n")
    
    # Create sample PDF
    print("Step 1: Creating sample PDF...")
    pdf_path = create_sample_pdf()
    print(f"✓ Created: {pdf_path}\n")
    
    # Initialize pipeline
    print("Step 2: Initializing RAG pipeline...")
    pipeline = RAGPipeline(llm_provider="ollama")
    print("✓ Pipeline initialized\n")
    
    # Index PDF
    print("Step 3: Indexing PDF...")
    stats = pipeline.index_pdf(str(pdf_path))
    print(f"✓ Indexed successfully:")
    print(f"  - Pages: {stats['pages']}")
    print(f"  - Chunks: {stats['chunks']}")
    print(f"  - Total vectors: {stats['total_vectors']}\n")
    
    # Test questions
    questions = [
        "How much is the dental deductible?",
        "What is the health insurance deductible?",
        "How many vacation days do employees get?",
        "What is covered under vision benefits?",
        "What is the annual maximum for dental coverage?",
    ]
    
    print("Step 4: Testing queries...\n")
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'-'*60}")
        print(f"Question {i}: {question}")
        print(f"{'-'*60}")
        
        result = pipeline.query(question)
        
        print(f"\nAnswer:")
        print(result['answer'])
        
        if result['sources']:
            print(f"\nSources ({len(result['sources'])} chunks):")
            for j, source in enumerate(result['sources'], 1):
                print(f"  {j}. {source['filename']}, Page {source['page']}")
                print(f"     Relevance: {(source['relevance']*100):.0f}%")
        
        print()
    
    # Final stats
    print("\n" + "="*60)
    print("Test Complete - Final Statistics")
    print("="*60)
    final_stats = pipeline.get_stats()
    docs = pipeline.list_documents()
    print(f"Documents indexed: {len(docs)}")
    print(f"Total chunks: {final_stats['total_vectors']}")
    print(f"Vector dimension: {final_stats['dimension']}")
    print("\n✓ All tests passed!\n")


if __name__ == "__main__":
    try:
        test_pipeline()
    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
        sys.exit(1)
