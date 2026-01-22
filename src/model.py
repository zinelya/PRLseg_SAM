import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry

class SAMForSemanticSeg(nn.Module):
    def __init__(self, num_classes, model_type="vit_b", checkpoint_path=None, freeze_encoder=True):
        """
        SAM-based Semantic Segmentation Model.
        Args:
            num_classes: Number of output classes (including background).
            model_type: 'vit_b', 'vit_l', 'vit_h'.
            checkpoint_path: Path to SAM checkpoint.
            freeze_encoder: Whether to freeze the SAM image encoder.
        """
        super().__init__()
        
        # Load SAM
        # checkpoint is optional here, can be loaded later or passed
        # We manually load to handle CPU/GPU mapping correctly
        self.sam = sam_model_registry[model_type](checkpoint=None)
        
        if checkpoint_path:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Loading SAM weights from {checkpoint_path} for {device}...")
            state_dict = torch.load(checkpoint_path, map_location=device)
            self.sam.load_state_dict(state_dict, strict=True)
        
        if freeze_encoder:
            for param in self.sam.image_encoder.parameters():
                param.requires_grad = False
            for param in self.sam.prompt_encoder.parameters():
                param.requires_grad = False
        
        # SAM backbone output: (B, 256, 64, 64) for 1024x1024 input
        # We need to upsample to (B, num_classes, 1024, 1024)
        
        self.num_classes = num_classes
        
        # Simple Decoding Head
        # Upsample 64 -> 128 -> 256 -> 512 -> 1024 (16x)
        
        self.decoder = nn.Sequential(
            # 64x64 -> 128x128
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.LayerNorm([128, 128, 128]),
            nn.GELU(),
            
            # 128 -> 256
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.LayerNorm([64, 256, 256]),
            nn.GELU(),
            
            # 256 -> 512
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.LayerNorm([32, 512, 512]),
            nn.GELU(),
            
            # 512 -> 1024
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            nn.LayerNorm([16, 1024, 1024]),
            nn.GELU(),
            
            # Final projection
            nn.Conv2d(16, num_classes, kernel_size=1)
        )

    def forward(self, x):
        """
        x: (B, 3, 1024, 1024) inputs
        """
        # 1. Image Encoder
        # The image encoder expects inputs to be properly normalized/preprocessed
        # SAM implementation usually does per-channel normalization inside, 
        # but the input x should be 0-255 or standardized? 
        # The official SAM assumes x is (B, 3, H, W) and then preprocesses it.
        # However, calling image_encoder directly bypasses `sam.preprocess`.
        
        # Let's use sam.preprocess to be safe, which handles pixel mean/std
        # But sam.preprocess expects (B, 3, H, W) unnormalized.
        # Our dataset outputs tensors. Let's assume dataset gives (B, 3, 1024, 1024).
        
        # Note: self.sam.preprocess adds padding essentially.
        # Since we force-padded to 1024 in dataset, we might just pass to image_encoder directly
        # if we handle mean-std manually. 
        # But image_encoder expects input raw? No, embeddings.
        
        # Let's run preprocess manually to align with SAM training
        # x shape (B, 3, 1024, 1024)
        with torch.no_grad():
             # We need to manually normalize if we don't use sam.preprocess
             # Or we can just use sam.pixel_mean, etc. provided we wrote it.
             # Actually, simpler: call image_encoder directly if we trust our inputs are roughly correct.
             # Better: Use the preprocess method from the sam object.
             x_proc = self.sam.preprocess(x) 
             features = self.sam.image_encoder(x_proc)
        
        # features: (B, 256, 64, 64)
        
        # 2. Decoder
        masks = self.decoder(features)
        
        return masks # (B, num_classes, 1024, 1024)
