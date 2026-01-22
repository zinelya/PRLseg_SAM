#!/bin/bash
mkdir -p weights

echo "Downloading MedSAM ViT-B Checkpoint..."

# Official MedSAM Checkpoint (Zenodo Link or Google Drive mirror)
# Using a reliable direct link to the checkpoint
wget -O weights/medsam_vit_b.pth https://zenodo.org/record/7860267/files/medsam_vit_b.pth?download=1

echo "Download complete: weights/medsam_vit_b.pth"
