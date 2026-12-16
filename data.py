"""
Download and load Oxford-IIIT Pet.
Requires KAGGLE_API_TOKEN.
"""

import shutil
import tarfile
import tempfile
import urllib.request
from functools import cache
from pathlib import Path

import kagglehub
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent / "data"

# The Kaggle dataset has images only; trimaps and the trainval/test lists are only here.
ANNOTATIONS_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"


@cache  # kagglehub hits the API on every call (429 when looping over the dataset)
def download_data() -> tuple[Path, Path]:
    """Return (images dir, annotations dir); downloads only what is missing."""
    images = (
        Path(kagglehub.dataset_download("tanlikesmath/the-oxfordiiit-pet-dataset"))
        / "images"
    )
    annotations = DATA_DIR / "annotations"

    if not annotations.exists():
        DATA_DIR.mkdir(exist_ok=True)

        # Extract aside, then move, so an interrupted download doesn't leave partial data.
        with tempfile.TemporaryDirectory(dir=DATA_DIR) as tmp:
            archive, _ = urllib.request.urlretrieve(
                ANNOTATIONS_URL, Path(tmp) / "annotations.tar.gz"
            )
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
            shutil.move(Path(tmp) / "annotations", annotations)
    return images, annotations


def get_splits() -> dict[str, list[str]]:
    _, annotations = download_data()

    def read(split):
        lines = (annotations / f"{split}.txt").read_text().splitlines()
        return sorted((name, int(cls)) for name, cls, *_ in map(str.split, lines))

    names, breeds = zip(*read("trainval"))
    train, val = train_test_split(
        list(names), test_size=0.2, random_state=42, stratify=breeds
    )
    return {"train": train, "val": val, "test": [name for name, _ in read("test")]}


def load_image(name: str) -> np.ndarray:
    """Image as uint8 (H, W, 3)."""
    images, _ = download_data()
    with Image.open(images / f"{name}.jpg") as img:
        return np.array(img.convert("RGB"))


def load_trimap(name: str) -> np.ndarray:
    """Load the ground-truth trimap for an image.

    Args:
        name: File name without extension, e.g. "Abyssinian_1".

    Returns:
        uint8 array (H, W) with one label per pixel:
        1 = pet, 2 = background, 3 = ambiguous (usually the pet's outline).
    """
    _, annotations = download_data()
    with Image.open(annotations / "trimaps" / f"{name}.png") as img:
        return np.array(img)


def load_sample(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load an image together with the masks needed for segmentation and evaluation.

    Args:
        name: File name without extension, e.g. "Abyssinian_1".

    Returns:
        image: uint8 RGB array (H, W, 3).
        mask: bool array (H, W), True where the pixel is pet (trimap == 1).
        valid: bool array (H, W), False where the pixel is ambiguous (trimap == 3) and should be ignored when computing IoU/Dice.
    """
    trimap = load_trimap(name)
    return load_image(name), trimap == 1, trimap != 3
