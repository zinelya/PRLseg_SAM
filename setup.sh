#!/bin/bash

# Create venv if not exists
# python3 -m venv venv
# source venv/bin/activate

# Install requirements
echo "Installing dependencies..."
pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/segment-anything.git

# Download Weights
echo "Downloading SAM weights..."
mkdir -p weights
wget -P weights https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

echo "Setup complete."
