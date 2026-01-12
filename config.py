"""
RAG Foundation System - Configuration Management

This module contains all configuration settings for the RAG pipeline.
You can modify these settings based on your needs.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directory
BASE_DIR = Path(__file__).parent.absolute()

# Data directories
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
PROCESSED_DIR = DATA_DIR / "processed"

# Ensure directories exist
for dir_path in [DATA_DIR, UPLOADS_DIR, VECTOR_DB_DIR, PROCESSED_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Vector Database settings
VECTOR_DB_PATH = VECTOR_DB_DIR / "vector_store.pkl"
# METADATA_PATH is now included in vector_store.pkl

# Embedding Model Configuration
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384  # Dimension of all-MiniLM-L6-v2 embeddings

# Text Chunking Configuration
CHUNK_SIZE = 512  # Number of characters per chunk
CHUNK_OVERLAP = 50  # Number of characters to overlap between chunks

# Retrieval Configuration
TOP_K_RESULTS = 3  # Number of chunks to retrieve for each query
SIMILARITY_THRESHOLD = 0.5  # Minimum similarity score (0-1)

# LLM Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "huggingface")  # Options: "huggingface", "ollama"

# HuggingFace Configuration
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "")
HUGGINGFACE_MODEL = "HuggingFaceH4/zephyr-7b-beta"  # Robust free chat model

# Ollama Configuration
OLLAMA_MODEL = "llama2"  # Default Ollama model
OLLAMA_BASE_URL = "http://localhost:11434"  # Default Ollama server

# Flask Configuration
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = True

# Logging
LOG_LEVEL = "DEBUG"

# Maximum file size for PDF uploads (in bytes)
MAX_UPLOAD_SIZE = 100 * 1024 * 1024  # 100 MB
