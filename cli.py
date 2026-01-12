"""
Command-Line Interface for RAG PDF Chat

This provides CLI commands for testing and automation:
- index: Index a PDF document
- query: Ask a question
- list: List indexed documents
- inspect: View database contents  
- stats: Show statistics
"""

import sys
import logging
import argparse
from pathlib import Path
import config
from src.rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def cmd_index(args):
    """Index a PDF document."""
    pdf_path = args.pdf_path
    
    if not Path(pdf_path).exists():
        print(f"❌ Error: File not found: {pdf_path}")
        return 1
    
    print(f"📄 Indexing PDF: {pdf_path}")
    print("=" * 60)
    
    pipeline = RAGPipeline(llm_provider=args.llm_provider)
    
    try:
        stats = pipeline.index_pdf(pdf_path)
        
        print("\n✅ Indexing complete!")
        print(f"   Filename: {stats['filename']}")
        print(f"   Pages: {stats['pages']}")
        print(f"   Chunks created: {stats['chunks']}")
        print(f"   Total vectors in DB: {stats['total_vectors']}")
        
        return 0
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1


def cmd_query(args):
    """Ask a question."""
    question = args.question
    
    print(f"❓ Question: {question}")
    print("=" * 60)
    
    pipeline = RAGPipeline(llm_provider=args.llm_provider)
    
    # Check if index is empty
    stats = pipeline.get_stats()
    if stats['total_vectors'] == 0:
        print("❌ No documents indexed yet. Use 'index' command first.")
        return 1
    
    try:
        print("\n🔍 Retrieving relevant information...")
        result = pipeline.query(question)
        
        print("\n💡 Answer:")
        print("-" * 60)
        print(result['answer'])
        print("-" * 60)
        
        if result['sources']:
            print(f"\n📚 Sources ({len(result['sources'])} chunks retrieved):")
            for i, source in enumerate(result['sources'], 1):
                print(f"\n{i}. {source['filename']}, Page {source['page']}")
                print(f"   Relevance: {(source['relevance'] * 100):.0f}%")
                print(f"   Preview: {source['preview'][:100]}...")
        
        return 0
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1


def cmd_list(args):
    """List indexed documents."""
    pipeline = RAGPipeline(llm_provider=args.llm_provider)
    
    docs = pipeline.list_documents()
    stats = pipeline.get_stats()
    
    print("📚 Indexed Documents")
    print("=" * 60)
    print(f"Total documents: {len(docs)}")
    print(f"Total chunks: {stats['total_vectors']}")
    print()
    
    if docs:
        for i, doc in enumerate(docs, 1):
            print(f"{i}. {doc}")
    else:
        print("No documents indexed yet.")
    
    return 0


def cmd_inspect(args):
    """Inspect database contents."""
    pipeline = RAGPipeline(llm_provider=args.llm_provider)
    
    stats = pipeline.get_stats()
    
    print("🔍 Database Inspection")
    print("=" * 60)
    print(f"Vector dimension: {stats['dimension']}")
    print(f"Total vectors: {stats['total_vectors']}")
    print(f"Metadata items: {stats['metadata_count']}")
    print()
    
    if args.show_sample and stats['total_vectors'] > 0:
        print("Sample chunks:")
        print("-" * 60)
        for i, item in enumerate(pipeline.vector_store.metadata[:args.num_samples]):
            print(f"\nChunk {i + 1}:")
            print(f"  Text: {item['text'][:200]}...")
            print(f"  Metadata: {item['metadata']}")
    
    return 0


def cmd_stats(args):
    """Show statistics."""
    pipeline = RAGPipeline(llm_provider=args.llm_provider)
    
    stats = pipeline.get_stats()
    docs = pipeline.list_documents()
    
    print("📊 System Statistics")
    print("=" * 60)
    print(f"Documents indexed: {len(docs)}")
    print(f"Total chunks: {stats['total_vectors']}")
    print(f"Embedding dimension: {stats['dimension']}")
    print(f"LLM provider: {config.LLM_PROVIDER}")
    print(f"Embedding model: {config.EMBEDDING_MODEL_NAME}")
    print(f"Top-K retrieval: {config.TOP_K_RESULTS}")
    print(f"Similarity threshold: {config.SIMILARITY_THRESHOLD}")
    
    return 0


def main():
    parser = argparse.ArgumentParser(
        description='RAG PDF Chat - Command Line Interface',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s index employees.pdf
  %(prog)s query "What is the dental deductible?"
  %(prog)s list
  %(prog)s inspect --show-sample
  %(prog)s stats
        """
    )
    
    parser.add_argument(
        '--llm-provider',
        choices=['huggingface', 'ollama'],
        default=config.LLM_PROVIDER,
        help='LLM provider to use'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # Index command
    parser_index = subparsers.add_parser('index', help='Index a PDF document')
    parser_index.add_argument('pdf_path', help='Path to PDF file')
    parser_index.set_defaults(func=cmd_index)
    
    # Query command
    parser_query = subparsers.add_parser('query', help='Ask a question')
    parser_query.add_argument('question', help='Question to ask')
    parser_query.set_defaults(func=cmd_query)
    
    # List command
    parser_list = subparsers.add_parser('list', help='List indexed documents')
    parser_list.set_defaults(func=cmd_list)
    
    # Inspect command
    parser_inspect = subparsers.add_parser('inspect', help='Inspect database')
    parser_inspect.add_argument('--show-sample', action='store_true', help='Show sample chunks')
    parser_inspect.add_argument('--num-samples', type=int, default=3, help='Number of samples to show')
    parser_inspect.set_defaults(func=cmd_inspect)
    
    # Stats command
    parser_stats = subparsers.add_parser('stats', help='Show statistics')
    parser_stats.set_defaults(func=cmd_stats)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
