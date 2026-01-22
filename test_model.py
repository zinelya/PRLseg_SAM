import torch
import sys
import os

# Add src to path
sys.path.append(os.getcwd())

from src.model import SAMForSemanticSeg

def test_model_forward():
    print("Testing Model Forward Pass...")
    model = SAMForSemanticSeg(num_classes=3, model_type="vit_b", checkpoint_path=None, freeze_encoder=True)
    
    # Dummy input: (B, 3, 1024, 1024)
    # SAM expects float inputs, but usually not normalized to 0-1 range if using raw sam.preprocess?
    # Our model class handles it? 
    # In model.py we call self.sam.preprocess(x). 
    # This expects x to be (B, 3, H, W) 0-255 uint8 transformed to float? 
    # Actually segment-anything preprocess expects input to be unbound float, likely 0-255 range.
    
    x = torch.randn(1, 3, 1024, 1024) * 255
    output = model(x)
    
    print(f"Output shape: {output.shape}")
    assert output.shape == (1, 3, 1024, 1024)
    print("Test Passed!")

if __name__ == "__main__":
    try:
        test_model_forward()
    except Exception as e:
        print(f"Test Failed: {e}")
        # It might fail if no checkpoint is found and we explicitly requested one in __init__
        # but in our test we passed checkpoint_path=None. 
        # But segment-anything might try to load default urls? No.
