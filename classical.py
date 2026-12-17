"""Classical pet segmentation (Lab A): no neural networks, no reference masks at prediction time.

- basic: GrabCut initialised with a fixed central rectangle.
- improved: a classifier of superpixels (colour, texture, position) gives a pet
  probability map, which initialises GrabCut; the result is cleaned with postprocess.py.
"""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from skimage.segmentation import slic
from sklearn.ensemble import HistGradientBoostingClassifier

from postprocess import fill_holes, remove_small_components

WORK_SIZE = 320  # longer side of the image the methods work on, in pixels
N_SEGMENTS = 300  # approximate number of superpixels per image
LBP_POINTS = 8  # neighbours in LBP; the "uniform" variant gives LBP_POINTS + 2 codes


def shrink(image: np.ndarray) -> np.ndarray:
    """Downscale an image so that its longer side is at most WORK_SIZE.

    Args:
        image: uint8 RGB array (H, W, 3).

    Returns:
        uint8 RGB array (h, w, 3). Small images are returned unchanged.
    """
    scale = WORK_SIZE / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def restore_size(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize a binary mask to the original image size.

    Args:
        mask: bool mask (h, w).
        shape: Target (H, W).

    Returns:
        bool mask (H, W).
    """
    resized = cv2.resize(
        mask.astype(np.float32), shape[::-1], interpolation=cv2.INTER_LINEAR
    )
    return resized > 0.5


def otsu_mask(image: np.ndarray) -> np.ndarray:
    """Segment by an Otsu threshold on brightness.

    The threshold does not say which side is the pet, so we assume that the
    class less common on the image border is the pet.

    Args:
        image: uint8 RGB array (H, W, 3).

    Returns:
        bool mask (H, W).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = thresholded > 0
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return ~mask if border.mean() > 0.5 else mask


def central_rectangle(shape: tuple[int, int], margin: float) -> np.ndarray:
    """Mask of a rectangle in the middle of the image.

    Args:
        shape: Image size (H, W).
        margin: Width of the border left outside, as a fraction of each side.

    Returns:
        bool mask (H, W), True inside the rectangle.
    """
    h, w = shape
    dy, dx = max(1, round(margin * h)), max(1, round(margin * w))
    mask = np.zeros(shape, dtype=bool)
    mask[dy : h - dy, dx : w - dx] = True
    return mask


def run_grabcut(image: np.ndarray, labels: np.ndarray, iterations: int) -> np.ndarray:
    """Run GrabCut from an initial labelling.

    Args:
        image: uint8 RGB array (H, W, 3).
        labels: uint8 array (H, W) with cv2.GC_BGD, GC_FGD, GC_PR_BGD or GC_PR_FGD.
        iterations: Number of GrabCut iterations.

    Returns:
        bool mask (H, W). If the labels contain no foreground or no background,
        GrabCut cannot fit its colour models and the initial labelling is returned.
    """
    foreground = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    # Each colour model is a mixture of 5 Gaussians and needs at least 5 pixels.
    if min(foreground.sum(), (~foreground).sum()) < 5:
        return foreground
    cv2.setRNGSeed(0)  # GrabCut starts with k-means, which is random
    labels = labels.copy()
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(
        image[..., ::-1].copy(),
        labels,
        None,
        bgd,
        fgd,
        iterations,
        cv2.GC_INIT_WITH_MASK,
    )
    return (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)


def basic_mask(
    image: np.ndarray, margin: float = 0.05, iterations: int = 5
) -> np.ndarray:
    """Basic method: GrabCut started from a fixed central rectangle.

    Args:
        image: uint8 RGB array (H, W, 3).
        margin: See central_rectangle(); everything outside is certain background.
        iterations: Number of GrabCut iterations.

    Returns:
        bool mask (H, W).
    """
    small = shrink(image)
    inside = central_rectangle(small.shape[:2], margin)
    labels = np.where(inside, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
    return restore_size(run_grabcut(small, labels, iterations), image.shape[:2])


def superpixel_features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split an image into SLIC superpixels and describe each of them.

    Args:
        image: uint8 RGB array (H, W, 3), already downscaled with shrink().

    Returns:
        segments: int array (H, W), superpixel index 0..n-1 of every pixel.
        features: float32 array (n, n_features).
    """
    h, w = image.shape[:2]
    lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    segments = slic(image, n_segments=N_SEGMENTS, compactness=10, start_label=0)
    flat = segments.ravel()
    area = np.bincount(flat).astype(np.float64)
    n = len(area)

    def mean(values):
        return np.bincount(flat, weights=values.ravel(), minlength=n) / area

    def mean_std(values):
        m = mean(values)
        return m, np.sqrt(np.maximum(mean(values.astype(np.float64) ** 2) - m**2, 0))

    # Colour
    stats = [mean_std(lab[..., c]) for c in range(3)]
    color = np.stack([m for m, _ in stats], axis=1)
    color_std = np.stack([s for _, s in stats], axis=1)

    # Texture: LBP histogram and gradient magnitude
    lbp = local_binary_pattern(gray, LBP_POINTS, 1, method="uniform")
    texture = np.stack([mean(lbp == code) for code in range(LBP_POINTS + 2)], axis=1)
    gx, gy = (cv2.Sobel(gray, cv2.CV_32F, dx, 1 - dx) for dx in (1, 0))
    gradient = np.stack(mean_std(np.hypot(gx, gy)), axis=1)

    # Position, 0..1
    yy, xx = np.mgrid[0:h, 0:w]
    y, x = mean(yy) / h, mean(xx) / w
    center_distance = np.hypot(y - 0.5, x - 0.5)
    on_border = np.zeros(n)
    on_border[
        np.unique(
            np.concatenate([segments[0], segments[-1], segments[:, 0], segments[:, -1]])
        )
    ] = 1
    position = np.stack([y, x, np.abs(x - 0.5), center_distance, on_border], axis=1)

    # Contrast: colour distance to the border (likely background), to the centre
    # (likely pet) and to the whole image
    distances = np.linalg.norm(color[:, None] - color[None], axis=2)
    to_border = np.sort(distances[:, on_border == 1], axis=1)
    weights = np.exp(-(center_distance**2) / (2 * 0.15**2)) * area
    to_center = distances @ weights / weights.sum()
    to_image = distances @ area / area.sum()
    near = np.exp(-((y[:, None] - y) ** 2 + (x[:, None] - x) ** 2) / (2 * 0.15**2))
    to_neighbours = (distances * near * area).sum(1) / (near * area).sum(1)
    contrast = np.stack(
        [
            to_border[:, 0],
            to_border[:, : max(1, to_border.shape[1] // 4)].mean(1),
            to_border.mean(1),
            to_center,
            to_image,
            to_neighbours,
        ],
        axis=1,
    )

    # The same for every superpixel: colour of the whole image, centre and border
    context = np.concatenate(
        [
            color.T @ area / area.sum(),
            color.T @ weights / weights.sum(),
            color[on_border == 1].mean(0),
            [h / w],
        ]
    )
    features = np.hstack(
        [
            color,
            color_std,
            texture,
            gradient,
            position,
            contrast,
            np.tile(context, (n, 1)),
        ]
    )
    return segments, features.astype(np.float32)


def training_samples(
    image: np.ndarray, mask: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Superpixel features with labels, for one training image.

    Args:
        image: uint8 RGB array (H, W, 3).
        mask: bool reference mask (H, W).
        valid: bool mask (H, W), False where the trimap is ambiguous.

    Returns:
        (features, labels). A superpixel is a pet if most of its valid pixels are;
        superpixels that are mostly ambiguous are skipped.
    """
    small = shrink(image)
    segments, features = superpixel_features(small)
    size = (small.shape[1], small.shape[0])
    flat = segments.ravel()

    def share(values):
        values = cv2.resize(
            values.astype(np.float32), size, interpolation=cv2.INTER_AREA
        )
        return np.bincount(flat, weights=values.ravel()) / np.bincount(flat)

    pet, known = share(mask), share(valid)
    keep = known > 0.5
    return features[keep], pet[keep] > 0.5 * known[keep]


def train_classifier(
    features: np.ndarray, labels: np.ndarray
) -> HistGradientBoostingClassifier:
    """Fit gradient-boosted trees that tell pet superpixels from background.

    Args:
        features: float array (n, n_features).
        labels: bool array (n,), True = pet.

    Returns:
        The fitted classifier.
    """
    classifier = HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=100,
        l2_regularization=1.0,
        random_state=42,
    )
    return classifier.fit(features, labels)


def probability_map(
    classifier: HistGradientBoostingClassifier, small: np.ndarray, sigma: float = 4
) -> np.ndarray:
    """Pet probability of every pixel.

    Args:
        classifier: Classifier returned by train_classifier().
        small: uint8 RGB array (h, w, 3), already downscaled with shrink().
        sigma: Gaussian blur that smooths the borders between superpixels.

    Returns:
        float32 array (h, w), 0..1.
    """
    segments, features = superpixel_features(small)
    probability = classifier.predict_proba(features)[:, 1][segments]
    return cv2.GaussianBlur(probability.astype(np.float32), (0, 0), sigma)


def grabcut_from_probability(
    small: np.ndarray,
    probability: np.ndarray,
    low: float = 0.05,
    high: float = 0.9,
    iterations: int = 3,
) -> np.ndarray:
    """Refine a probability map with GrabCut.

    Args:
        small: uint8 RGB array (h, w, 3).
        probability: float array (h, w).
        low: Pixels below this probability are certain background.
        high: Pixels above this probability are certain pet.
        iterations: Number of GrabCut iterations.

    Returns:
        bool mask (h, w).
    """
    labels = np.where(probability > 0.5, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[probability < low] = cv2.GC_BGD
    labels[probability > high] = cv2.GC_FGD
    return run_grabcut(small, labels, iterations)


def clean(mask: np.ndarray, min_fraction: float = 0.5) -> np.ndarray:
    """Remove small components and fill holes, as in the hybrid approach of Lab B."""
    return fill_holes(remove_small_components(mask, min_fraction))
