#!/bin/bash

# Fraud Detection System Setup Script

echo "Setting up Fraud Detection Environment..."

# Check for conda
if ! command -v conda &> /dev/null; then
    echo "Conda could not be found. Please install Anaconda or Miniconda first."
    exit 1
fi

# Create environment
echo "Creating conda environment 'fraud_detection'..."
conda create -n fraud_detection python=3.10 -y

# Activate environment
# Note: activating in shell script requires source
source $(conda info --base)/etc/profile.d/conda.sh
conda activate fraud_detection

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Run generic tests
echo "Verifying installation..."
python tests/test_imports.py

echo "Setup Complete! Activate with: conda activate fraud_detection"
