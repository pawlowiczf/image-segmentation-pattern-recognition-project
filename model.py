"""Pet segmentation with a pretrained DeepLabV3-MobileNetV3 (COCO images, VOC labels)."""

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights,
    deeplabv3_mobilenet_v3_large,
)

WEIGHTS = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
CATEGORIES = WEIGHTS.meta["categories"]
PET_CLASSES = [CATEGORIES.index("cat"), CATEGORIES.index("dog")]

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


def load_model() -> torch.nn.Module:
    """Load the pretrained DeepLabV3-MobileNetV3 model.

    Returns:
        The model in eval mode, moved to DEVICE (CUDA, Apple MPS or CPU).
    """
    return (
        deeplabv3_mobilenet_v3_large(weights=WEIGHTS, progress=False).to(DEVICE).eval()
    )


@torch.inference_mode()
def predict_classes(
    model: torch.nn.Module, image: np.ndarray, original_size: bool = True
) -> np.ndarray:
    """Predict a VOC class index for every pixel.

    Args:
        model: Model returned by load_model().
        image: uint8 RGB array (H, W, 3).
        original_size: If True, resize the output back to (H, W). If False, keep the resolution the model works at (shorter side = 520).

    Returns:
        Array of class indices 0..20, see CATEGORIES.
    """
    x = WEIGHTS.transforms()(torch.from_numpy(image).permute(2, 0, 1))
    logits = model(x.unsqueeze(0).to(DEVICE))["out"]
    if original_size:
        # Resize logits rather than the argmax: it gives smoother mask edges.
        logits = F.interpolate(
            logits, size=image.shape[:2], mode="bilinear", align_corners=False
        )
    return logits.argmax(1)[0].cpu().numpy()


def to_pet_mask(classes: np.ndarray) -> np.ndarray:
    """Convert per-pixel VOC class indices into a binary pet mask.

    Args:
        classes: Array of class indices, as returned by predict_classes().

    Returns:
        bool array of the same shape, True for cat or dog, False for any other class.
    """
    return np.isin(classes, PET_CLASSES)


def predict_pet_mask(model: torch.nn.Module, image: np.ndarray) -> np.ndarray:
    """Predict a binary pet mask at the original image size.

    Args:
        model: Model returned by load_model().
        image: uint8 RGB array (H, W, 3).

    Returns:
        bool array (H, W), True where the model predicts cat or dog.
    """
    return to_pet_mask(predict_classes(model, image))
