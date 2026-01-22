import torch
import monai
from monai.losses import DiceFocalLoss, DiceLoss
from monai.metrics import DiceMetric, MeanIoU
from monai.utils import MetricReduction

def get_loss_function(include_background=True, softmax=True):
    """
    Returns the combined Dice + Focal Loss.
    """
    # sigmoid=True if binary, softmax=True if multiclass
    
    # Define custom weights if needed. For MS lesions:
    # Class 0 (Background): Low weight
    # Class 1 (Non-PRLs): High weight
    # Class 2 (PRLs): Highest weight
    # But pass it as arg? For now, let's hardcode a standard imbalance fix or rely on Focal Loss alpha.
    
    # We will use 'include_background=False' for Dice Loss calculation to ignore the huge background
    # This forces the model to optimize the overlap of lesions.
    
    return DiceFocalLoss(
        softmax=softmax,
        to_onehot_y=True,
        include_background=False, # CHANGED: Don't let background dominate Dice score
        lambda_dice=1.0,
        lambda_focal=1.0,
        batch=True, # Calculate Dice over the batch for stability
    )

def get_metric(include_background=False):
    """
    Returns Dice Metric for validation.
    """
    return DiceMetric(
        include_background=include_background,
        reduction=MetricReduction.MEAN,
        get_not_nans=False
    )

def save_checkpoint(model, optimizer, epoch, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)

def load_checkpoint(model, optimizer, path):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch']
