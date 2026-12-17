"""Classical postprocessing of binary pet masks, plus IoU and Dice."""

import numpy as np
from scipy import ndimage as ndi


def iou_dice(
    pred: np.ndarray, gt: np.ndarray, valid: np.ndarray
) -> tuple[float, float]:
    """Compute IoU and Dice for the pet class.

    Args:
        pred: bool predicted mask (H, W).
        gt: bool ground-truth mask (H, W).
        valid: bool mask (H, W); pixels where it is False are ignored.

    Returns:
        (IoU, Dice). Both are 1.0 if prediction and ground truth are both empty.
    """
    pred, gt = pred[valid], gt[valid]
    intersection = (pred & gt).sum()
    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0, 1.0
    return intersection / (total - intersection), 2 * intersection / total


def remove_small_components(mask: np.ndarray, min_fraction: float) -> np.ndarray:
    """Remove connected components that are small compared to the largest one.

    Args:
        mask: bool mask (H, W).
        min_fraction: Components smaller than this fraction of the largest component's area are removed. 1.0 keeps only the largest.

    Returns:
        bool mask (H, W).
    """
    labels, n = ndi.label(mask)
    if n == 0:
        return mask
    areas = np.bincount(labels.ravel())
    areas[0] = 0  # label 0 is the background
    keep = areas >= min_fraction * areas.max()
    keep[0] = False
    return keep[labels]


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background regions that are completely enclosed by the mask.

    Args:
        mask: bool mask (H, W).

    Returns:
        bool mask (H, W).
    """
    return ndi.binary_fill_holes(mask)


def morphology(mask: np.ndarray, operation: str, size: int) -> np.ndarray:
    """Apply binary opening or closing with a square kernel.

    Args:
        mask: bool mask (H, W).
        operation: "opening" (removes thin parts) or "closing" (bridges narrow gaps).
        size: Odd side length of the kernel, in pixels.

    Returns:
        bool mask (H, W).
    """
    func = {"opening": ndi.binary_opening, "closing": ndi.binary_closing}[operation]
    # Without padding, scipy treats pixels outside the image as background
    # and eats away pets that touch the image border.
    padded = np.pad(mask, size, mode="edge")
    return func(padded, structure=np.ones((size, size)))[size:-size, size:-size]


def combined(mask: np.ndarray) -> np.ndarray:
    """Apply the best setting of every method, as chosen on val in notebook 03.

    Args:
        mask: bool mask (H, W).

    Returns:
        bool mask (H, W).
    """
    mask = remove_small_components(mask, min_fraction=0.5)
    mask = fill_holes(mask)
    mask = morphology(mask, "closing", size=5)
    return morphology(mask, "opening", size=11)
