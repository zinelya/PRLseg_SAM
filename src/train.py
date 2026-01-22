import sys
import os

# Fix import path to allow 'from src.dataset import ...'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import comet_ml
from comet_ml import Experiment
import argparse
import glob
import torch
import json
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from src.dataset import SAMDataset, get_transforms, HDF5Dataset
from src.model import SAMForSemanticSeg
from src.utils import get_loss_function, get_metric, save_checkpoint, load_checkpoint

def setup_dataloaders(args):
    """
    Setup dataloaders. Supports:
    1. Folder structure (images/labels)
    2. HDF5 + JSON Splits (PRL_dataset.h5 + train_annotations.json)
    """
    # PATH 1: HDF5 + JSON
    if args.hdf5_path and os.path.exists(args.hdf5_path):
        print(f"Using HDF5 Dataset: {args.hdf5_path}")
        
        # Load Splits
        if not args.train_json or not os.path.exists(args.train_json):
            raise ValueError("Must provide --train_json when using --hdf5_path")
            
        with open(args.train_json, 'r') as f:
            train_list = json.load(f)
            
        val_list = []
        if args.val_json and os.path.exists(args.val_json):
            with open(args.val_json, 'r') as f:
                val_list = json.load(f)
        else:
            # Split train if no val provided
            print("No val_json provided, splitting train...")
            val_size = int(len(train_list) * 0.2)
            val_list = train_list[:val_size]
            train_list = train_list[val_size:]
            
        print(f"Loaded {len(train_list)} train, {len(val_list)} val samples from JSON.")
        
        train_ds = HDF5Dataset(train_list, h5_path=args.hdf5_path, transform=get_transforms("train"))
        val_ds = HDF5Dataset(val_list, h5_path=args.hdf5_path, transform=get_transforms("val"))
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        
        return train_loader, val_loader

    # PATH 2: Directory Scan (Legacy/NIfTI folder)
    data_dir = args.data_dir
    images_dir = os.path.join(data_dir, "images")
    labels_dir = os.path.join(data_dir, "labels")
    
    # Get all files in images dir
    # We look for files ending in _0000.nii.gz or _0000.h5 to identify cases
    all_files = sorted(glob.glob(os.path.join(images_dir, "*")))
    
    # Filter for FLAIR (_0000)
    # Support .nii.gz and .h5
    flair_files = [f for f in all_files if "_0000.nii.gz" in f or "_0000.h5" in f]
    
    if len(flair_files) == 0:
        # Fallback: Maybe they are not using the suffix convention?
        # But user explicitly asked for this structure.
        # Check if there are just standard files without suffixes?
        # For now, enforce the structure requested.
        raise ValueError(f"No files with '_0000' suffix found in {images_dir}. Expected nnU-Net style: name_0000.nii.gz")

    data_list = []
    
    print(f"Found {len(flair_files)} potential cases (based on _0000 suffix).")
    
    for flair_path in flair_files:
        # Construct expected QSM path
        # Replace _0000 with _0001
        if "_0000.nii.gz" in flair_path:
            qsm_path = flair_path.replace("_0000.nii.gz", "_0001.nii.gz")
            # Construct expected Label path
            # Remove _0000.nii.gz and append .nii.gz to find label
            # e.g. images/PRL_1_0000.nii.gz -> labels/PRL_1.nii.gz
            # We need to handle the directory change too.
            basename = os.path.basename(flair_path).replace("_0000.nii.gz", ".nii.gz")
            label_path = os.path.join(labels_dir, basename)
            
        elif "_0000.h5" in flair_path:
            qsm_path = flair_path.replace("_0000.h5", "_0001.h5")
            basename = os.path.basename(flair_path).replace("_0000.h5", ".h5")
            label_path = os.path.join(labels_dir, basename)
            # Support label being .nii.gz even if input is h5
            if not os.path.exists(label_path):
                 label_path = os.path.join(labels_dir, basename.replace(".h5", ".nii.gz"))
        
        # Verify existence
        if not os.path.exists(qsm_path):
            print(f"Warning: Missing QSM for {flair_path} (Expected: {qsm_path}) - Skipping.")
            continue
            
        if not os.path.exists(label_path):
            print(f"Warning: Missing Label for {flair_path} (Expected: {label_path}) - Skipping.")
            continue
            
        data_list.append({
            "flair": flair_path,
            "qsm": qsm_path,
            "label": label_path
        })
    
    if len(data_list) == 0:
        raise ValueError("No valid matched datasets found.")
    
    # Split
    val_size = int(len(data_list) * val_split)
    train_list = data_list[val_size:]
    val_list = data_list[:val_size]
    
    train_ds = SAMDataset(train_list, transform=get_transforms("train"))
    val_ds = SAMDataset(val_list, transform=get_transforms("val"))
    
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    
    return train_loader, val_loader

def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data_dir", type=str, default="./data", 
                        help="Path to data directory. Must contain 'images' and 'labels' subfolders with nnU-Net style parsing (_0000, _0001).")
    parser.add_argument("--epochs", type=int, default=50, 
                        help="Number of training epochs. Increase if loss is still decreasing.")
    parser.add_argument("--batch_size", type=int, default=2, 
                        help="Batch size (images per step). Tip: SAM is VRAM-heavy. Start with 2. Increase to 4-8 if you have >24GB VRAM.")
    parser.add_argument("--num_workers", type=int, default=4, 
                        help="Number of CPU threads for data loading. Tip: Set equal to your CPU cores (or half). If GPU usage is flickering/low, increase this.")
    parser.add_argument("--lr", type=float, default=1e-4, 
                        help="Learning Rate. 1e-4 is standard for fine-tuning. Reduce to 1e-5 if loss explodes.")
    parser.add_argument("--num_classes", type=int, default=2, 
                        help="Total number of classes including background. E.g., 2 for Binary (Bg + Lesion).")
    parser.add_argument("--sam_type", type=str, default="vit_b", choices=['vit_b', 'vit_l', 'vit_h'],
                        help="SAM Variant. 'vit_b' = Base (Fastest, Smallest). 'vit_h' = Huge (Best accuracy, requires massive VRAM).")
    parser.add_argument("--checkpoint", type=str, default=None, 
                        help="Path to the initial SAM checkpoint (e.g., weights/sam_vit_b_...).")
    parser.add_argument("--output_dir", type=str, default="./weights", 
                        help="Where to save best_model.pth.")
    
    # Model Selection
    parser.add_argument("--model_type", type=str, default="sam", choices=["sam", "medsam"], 
                        help="Choose 'sam' or 'medsam'. Defaults to 'sam'.")
                        
    parser.add_argument("--hdf5_path", type=str, default=None, help="Path to monolithic HDF5 file.")
    parser.add_argument("--train_json", type=str, default=None, help="Path to train_annotations.json")
    parser.add_argument("--val_json", type=str, default=None, help="Path to val_annotations.json")
    
    parser.add_argument("--comet_api_key", type=str, default=None, help="Comet.ml API Key")
    parser.add_argument("--comet_project", type=str, default="prlseg-sam", help="Comet Project Name")
    args = parser.parse_args()
    
    # Check for dataset.json
    dataset_json_path = os.path.join(args.data_dir, "dataset.json")
    if os.path.exists(dataset_json_path):
        print(f"Found dataset.json at {dataset_json_path}. Loading configuration...")
        with open(dataset_json_path, 'r') as f:
            ds_config = json.load(f)
        
        if "labels" in ds_config:
            labels = ds_config["labels"]
            # Labels is dict {"name": int}
            # num_classes should be len(labels) if they are 0..N-1
            # Check maximum index to be safe
            max_idx = max(labels.values())
            # Assuming 0-indexed, num_classes is max_idx + 1
            # But usually len(labels) is enough if they are contiguous.
            # Let's rely on len(labels) but warn if mismatch.
            detected_num_classes = len(labels)
            
            print(f"Detected classes from json: {labels}")
            
            if args.num_classes != detected_num_classes:
                print(f"Overriding --num_classes {args.num_classes} -> {detected_num_classes}")
                args.num_classes = detected_num_classes
    else:
        print("No dataset.json not found. Using command line arguments.")

    # Initialize Comet
    if args.comet_api_key:
        experiment = Experiment(
            api_key=args.comet_api_key,
            project_name=args.comet_project,
            auto_output_logging="simple"
        )
        experiment.log_parameters(vars(args))
    else:
        print("No Comet API Key provided. Logging disabled.")
        experiment = None

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    train_loader, val_loader = setup_dataloaders(args)
    print(f"Train size: {len(train_loader.dataset)}, Val size: {len(val_loader.dataset)}")

    # Determine model checkpoint
    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        if args.model_type == "medsam":
            checkpoint_path = "./weights/medsam_vit_b.pth"
            if not os.path.exists(checkpoint_path):
                 print(f"WARNING: MedSAM weights not found at {checkpoint_path}. Please run ./download_medsam.sh. Falling back to None (random init if not handled).")
        else:
            checkpoint_path = "./weights/sam_vit_b_01ec64.pth" # Default SAM
            
    # Model
    print(f"Initializing {args.model_type} with checkpoint: {checkpoint_path}")
    model = SAMForSemanticSeg(
        num_classes=args.num_classes, 
        model_type=args.sam_type,
        checkpoint_path=checkpoint_path
    ).to(device)
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=args.lr, weight_decay=1e-5)
    
    # Loss
    loss_fn = get_loss_function(softmax=True) 
    dice_metric = get_metric()

    # Loop
    best_dice = 0.0
    
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for batch in pbar:
            images = batch["image"].to(device)
            labels = batch["label"].to(device) # (B, 1024, 1024)
            
            optimizer.zero_grad()
            
            # Forward
            outputs = model(images) # (B, C, 1024, 1024)
            
            # Loss expects (B, C, H, W) logits and (B, 1, H, W) labels usually for monai if to_onehot_y=True
            # Our labels are (B, 1024, 1024). We need to unsqueeze channel dim.
            labels_expanded = labels.unsqueeze(1)
            
            loss = loss_fn(outputs, labels_expanded)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})
            
            # Log batch loss
            if experiment:
                experiment.log_metric("batch_train_loss", loss.item())

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1} Train Loss: {avg_loss:.4f}")
        
        if experiment:
            experiment.log_metric("epoch_train_loss", avg_loss, epoch=epoch)
        
        # Validation
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device).unsqueeze(1)
                
                outputs = model(images)
                # Convert logits to classes
                preds = torch.argmax(outputs, dim=1, keepdim=True)
                
                # Update Metric
                # Note: DiceMetric expects one-hot or just same shape.
                # For multiclass, better pass one-hot.
                dice_metric(y_pred=preds, y=labels)
                
            score = dice_metric.aggregate().item()
            dice_metric.reset()
            print(f"Val Dice: {score:.4f}")
            
            if experiment:
                experiment.log_metric("val_dice", score, epoch=epoch)
                
                # Log a few sample images from the last batch of validation
                # images: (B, 3, 1024, 1024)
                # preds: (B, 1, 1024, 1024)
                # labels: (B, 1, 1024, 1024)
                
                # Convert to numpy for logging
                img_np = images[0].cpu().permute(1, 2, 0).numpy() # (1024, 1024, 3)
                pred_np = preds[0].cpu().squeeze(0).numpy() # (1024, 1024)
                gt_np = labels[0].cpu().squeeze(0).numpy() # (1024, 1024)
                
                # Helper to normalize for display if needed (SAM inputs are usually not 0-1 range if preprocessed? 
                # Our dataset output is float but checking dataset.py... it outputs 0-255 scaled to float...
                # wait, dataset.py: image_tensor = torch.as_tensor(...).float()
                # So it is 0-255 range.
                
                img_np = img_np.astype(np.uint8)
                
                experiment.log_image(img_np, name=f"Img_E{epoch}", image_channels="last")
                experiment.log_image(pred_np, name=f"Pred_E{epoch}", image_channels="last")
                experiment.log_image(gt_np, name=f"GT_E{epoch}", image_channels="last")
            
            if score > best_dice:
                best_dice = score
                save_checkpoint(model, optimizer, epoch, os.path.join(args.output_dir, "best_model.pth"))
                print("Saved Best Model")

if __name__ == "__main__":
    main()
