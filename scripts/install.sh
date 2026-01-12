#!/bin/bash

# Improved Installation Script for RAG Foundation (Mac with Anaconda)

echo "🚀 RAG Foundation - Installation Script for Mac/Anaconda"
echo "========================================================="
echo ""

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "❌ Error: conda not found. Please install Anaconda first."
    exit 1
fi

echo "✓ Found conda: $(conda --version)"
echo ""

# Step 1: Install CRITICAL binaries via conda to avoid conflicts
# It is CRUCIAL to install both PyTorch and FAISS from the same source (conda-forge)
# to avoid OpenMP/MKL runtime conflicts that cause Segmentation Faults.
echo "📦 Step 1/3: Installing PyTorch (CPU) and FAISS via conda..."
echo "This ensures binary compatibility. Please wait..."

conda install -c conda-forge pytorch-cpu faiss-cpu -y

if [ $? -ne 0 ]; then
    echo "❌ Error installing conda packages"
    echo "Trying 'pytorch' instead of 'pytorch-cpu'..."
    conda install -c conda-forge pytorch faiss-cpu -y
fi

echo ""
echo "✓ PyTorch and FAISS installed"
echo ""

# Step 2: Install Python packages
echo "📦 Step 2/3: Installing Python packages via pip..."
# We exclude torch/faiss from requirements to avoid overwriting
pip install -r requirements.txt

# Downgrade numpy if needed (compatibility issue)
pip install "numpy<2.0"

if [ $? -ne 0 ]; then
    echo "❌ Error installing pip packages"
    exit 1
fi

echo ""
echo "✓ Python packages installed"
echo ""

# Step 3: Setup environment
echo "⚙️  Step 3/3: Setting up environment..."

if [ ! -f .env ]; then
    cp .env.example .env
    echo "✓ Created .env file"
else
    echo "✓ .env file already exists"
fi

# Create data directories
mkdir -p data/uploads data/vector_db data/processed
echo "✓ Created data directories"

echo ""
echo "=================================================="
echo "✅ Installation Complete!"
echo "=================================================="
echo ""
echo "Ready to use! Try:"
echo "   python scripts/test_pipeline.py"
echo ""
