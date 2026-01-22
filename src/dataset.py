import torch
from torch.utils.data import Dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityd,
    Resized,
    EnsureTyped,
    RandRotate90d,
    RandFlipd,
    RandZoomd,
)
from segment_anything.utils.transforms import ResizeLongestSide
import numpy as np
import h5py
import os

class HDF5Dataset(Dataset):
    """
    Dataset for Monolithic HDF5 file with structure:
    'images': (N, 2, H, W, D)
    'labels': (N, H, W, D)
    'subject_ids': (N,) string
    'sessions': (N,) string
    """
    def __init__(self, data_list, h5_path, transform=None, target_size=1024):
        self.data_list = data_list
        self.h5_path = h5_path
        self.transform = transform
        self.target_size = target_size
        self.sam_transform = ResizeLongestSide(target_size)
    
    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item_info = self.data_list[idx]
        target_sid = item_info['Sid']
        target_sess = item_info['Session']
        
        # Open HDF5
        with h5py.File(self.h5_path, 'r') as f:
            # We need to find the index matching target_sid and target_sess
            # Optimally, we would cache this mapping in __init__, but pickle issues with h5 objects 
            # prevent keeping f open. Reading small string arrays is fast.
            
            # Decode bytes to strings
            sids = [s.decode('utf-8') for s in f['subject_ids'][:]]
            sessions = [s.decode('utf-8') for s in f['sessions'][:]]
            
            # Find match
            match_idx = -1
            for i, (s, sess) in enumerate(zip(sids, sessions)):
                if s == target_sid and sess == target_sess:
                    match_idx = i
                    break
            
            if match_idx == -1:
                raise RuntimeError(f"Could not find {target_sid}/{target_sess} in {self.h5_path}")
            
            # Load Data: (2, H, W, D)
            img_vol = f['images'][match_idx] 
            lbl_vol = f['labels'][match_idx] # (H, W, D)
            
            # Extract FLARI and QSM: (288, 288, 162)
            flair_vol = img_vol[0] 
            qsm_vol = img_vol[1]
            
            # 3D -> 2D Extraction: Smart Sampling
            if flair_vol.ndim == 3:
                depth = flair_vol.shape[-1]
                
                # Smart Sampling with Class Prioritization
                # Class 2 (PRL) is rare. Prioritize it.
                
                # Check for Class 2 (PRL) presence per slice
                # lbl_vol is (H, W, D). We want indices z where 2 is present.
                # Max per slice allows finding value 2 quickly.
                slice_maxes = np.max(lbl_vol, axis=(0, 1)) # (D,) matrix-wise max is expensive? 
                # Alternative: iterate or use specific check if fast enough.
                # Assuming labels are 0, 1, 2.
                
                prl_indices = np.where(slice_maxes == 2)[0]
                lesion_indices = np.where(slice_maxes >= 1)[0] # Contains both 1 and 2
                
                # Sampling Logic:
                # 50% PRL (if available)
                # 30% Any Lesion (Non-PRL fallback)
                # 20% Random (Background context)
                
                rand_val = np.random.rand()
                
                if len(prl_indices) > 0 and rand_val < 0.5:
                    # Pick a PRL slice
                    idx_z = np.random.choice(prl_indices)
                elif len(lesion_indices) > 0 and rand_val < 0.8:
                    # Pick any lesion slice (likely Non-PRL if we skipped PRL above)
                    idx_z = np.random.choice(lesion_indices)
                else:
                    # Random slice (Context)
                    idx_z = np.random.randint(0, depth)
                
                # Extract Slice
                flair = flair_vol[..., idx_z][None, ...] # (1, H, W)
                qsm = qsm_vol[..., idx_z][None, ...]
                label = lbl_vol[..., idx_z][None, ...]
                
            else:
                 # Already 2D? Rare case given user description.
                 flair = flair_vol[None, ...]
                 qsm = qsm_vol[None, ...]
                 label = lbl_vol[None, ...]

            item = {
                'flair': flair,
                'qsm': qsm,
                'label': label,
                'Sid': target_sid,
                'Session': target_sess
            }
            
        # 2. Apply Transforms
        if self.transform:
            item = self.transform(item)
            
        # 3. Stack channels for SAM
        flair = item['flair'][0]
        qsm = item['qsm'][0]
        label = item['label']

        def to_uint8(img):
            if img.max() <= 1.0:
                 return (img * 255).astype(np.uint8)
            return img.astype(np.uint8)

        flair = to_uint8(flair)
        qsm = to_uint8(qsm)
        
        h, w = flair.shape
        image = np.zeros((h, w, 3), dtype=np.uint8)
        image[..., 0] = flair
        image[..., 1] = qsm
        
        image_sam = self.sam_transform.apply_image(image)
        
        # Handle label: Use Nearest Neighbor for masks! 
        # ResizeLongestSide.apply_image uses linear/cubic which corrupts masks (introduces 0.5, 1.2, etc.)
        if isinstance(label, torch.Tensor): label = label.numpy()
        
        # Calculate target size based on SAM's logic
        target_size = self.sam_transform.get_preprocess_shape(h, w, self.sam_transform.target_length)
        # Use Monai or CV2 for nearest neighbor. Let's use Monai Resize if instantiated or just cv2/scipy
        # Since we have ResizeLongestSide, let's replicate its logic but with NN.
        
        # Manual NN Resize
        # Using torch.nn.functional.interpolate which is faster and doesn't require skimage
        
        # Let's use torch.nn.functional.interpolate if we convert to tensor first, to avoid extra deps
        lbl_t = torch.as_tensor(label[0]).float()[None, None, ...] # (1, 1, H, W)
        lbl_resized = torch.nn.functional.interpolate(
            lbl_t, 
            size=target_size, 
            mode='nearest'
        ).squeeze() # (H_new, W_new)
        label_sam = lbl_resized.numpy()
        
        # Pad
        h_sam, w_sam, _ = image_sam.shape
        padh = self.target_size - h_sam
        padw = self.target_size - w_sam
        image_padded = np.pad(image_sam, ((0, padh), (0, padw), (0, 0)), mode='constant')
        label_padded = np.pad(label_sam, ((0, padh), (0, padw)), mode='constant')
        
        return {
            "image": torch.as_tensor(image_padded.transpose(2, 0, 1)).float(),
            "label": torch.as_tensor(label_padded).long(),
            "original_size": (h, w)
        }

class SAMDataset(Dataset):
    """
    Legacy Dataset wrapper for Folder-based training.
    """
    def __init__(self, data_list, transform=None, target_size=1024, class_id_map=None):
        self.data_list = data_list
        self.target_size = target_size
        self.transform = transform
        self.sam_transform = ResizeLongestSide(target_size)
        
        # Internal Loader for NIfTI
        self.nifti_loader = LoadImaged(keys=["flair", "qsm", "label"], ensure_channel_first=True)
    
    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        
        # Load Data
        path = item['flair']
        
        if path.endswith('.h5') or path.endswith('.hdf5'):
             pass
        else:
            try:
                item = self.nifti_loader(item)
            except RuntimeError as e:
                print(f"Error loading {item}: {e}")
                raise e
        
        if self.transform:
            item = self.transform(item)
        
        # item is now (C, H, W)
        flair = item['flair'][0]
        qsm = item['qsm'][0]
        label = item['label']

        # Convert to numpy
        if isinstance(flair, torch.Tensor): flair = flair.numpy()
        if isinstance(qsm, torch.Tensor): qsm = qsm.numpy()
        if isinstance(label, torch.Tensor): label = label.numpy()
            
        def to_uint8(img):
            if img.max() <= 1.0:
                return (img * 255).astype(np.uint8)
            return img.astype(np.uint8)
            
        flair = to_uint8(flair)
        qsm = to_uint8(qsm)
        
        h, w = flair.shape
        image = np.zeros((h, w, 3), dtype=np.uint8)
        image[..., 0] = flair
        image[..., 1] = qsm

        # SAM Transform
        image_sam = self.sam_transform.apply_image(image)
        
        # Manual NN Resize for Label
        target_size = self.sam_transform.get_preprocess_shape(h, w, self.sam_transform.target_length)
        lbl_t = torch.as_tensor(label[0]).float()[None, None, ...]
        lbl_resized = torch.nn.functional.interpolate(
            lbl_t, 
            size=target_size, 
            mode='nearest'
        ).squeeze()
        label_sam = lbl_resized.numpy()
        
        h_sam, w_sam, _ = image_sam.shape
        padh = self.target_size - h_sam
        padw = self.target_size - w_sam
        
        image_padded = np.pad(image_sam, ((0, padh), (0, padw), (0, 0)), mode='constant')
        label_padded = np.pad(label_sam, ((0, padh), (0, padw)), mode='constant')

        return {
            "image": torch.as_tensor(image_padded.transpose(2, 0, 1)).float(),
            "label": torch.as_tensor(label_padded).long(), # (1024, 1024)
            "original_size": (h, w)
        }

def get_transforms(mode="train"):
    """
    Returns MONAI transforms.
    """
    keys = ["flair", "qsm", "label"]
    if mode == "train":
        return Compose([
            # LoadImaged(keys=keys, ensure_channel_first=True),
            ScaleIntensityd(keys=["flair", "qsm"]), # Scale to 0-1
            RandRotate90d(keys=keys, prob=0.5, spatial_axes=[0, 1]),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            RandZoomd(keys=keys, prob=0.3, min_zoom=0.9, max_zoom=1.1, mode=["area", "area", "nearest"]),
            EnsureTyped(keys=keys),
        ])
    else:
        return Compose([
            # LoadImaged(keys=keys, ensure_channel_first=True),
            ScaleIntensityd(keys=["flair", "qsm"]),
            EnsureTyped(keys=keys),
        ])
