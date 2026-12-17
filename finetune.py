"""Fine-tuning DeepLabV3-MobileNetV3 for two classes: background (0) and pet (1)."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from torchvision.transforms import v2

from data import DATA_DIR, load_image, load_sample, load_trimap
from model import DEVICE, WEIGHTS
from postprocess import iou_dice

CHECKPOINT = DATA_DIR / "finetuned.pt"
IGNORE = 255  # target value of ambiguous pixels (trimap == 3), skipped by the loss

CONFIG = {
    "epochs": 8,
    "batch_size": 16,
    "crop_size": 480,
    "min_size": 400,  # the shorter side is randomly resized to min_size..max_size
    "max_size": 640,
    "lr_backbone": 1e-4,
    "lr_head": 1e-3,
    "weight_decay": 1e-2,
    "seed": 42,
}


class PetDataset(Dataset):
    """Randomly augmented training images with targets 0, 1 or IGNORE."""

    def __init__(self, names: list[str], config: dict):
        self.names = names
        crop = config["crop_size"]
        self.transform = v2.Compose(
            [
                v2.RandomResize(config["min_size"], config["max_size"]),
                v2.RandomCrop(
                    crop,
                    pad_if_needed=True,
                    fill={tv_tensors.Image: 0, tv_tensors.Mask: IGNORE},
                ),
                v2.RandomHorizontalFlip(),
                v2.ColorJitter(0.3, 0.3, 0.3, 0.05),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(WEIGHTS.transforms().mean, WEIGHTS.transforms().std),
            ]
        )

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = self.names[i]
        target = np.array([IGNORE, 1, 0, IGNORE], dtype=np.uint8)[load_trimap(name)]
        image = tv_tensors.Image(torch.from_numpy(load_image(name)).permute(2, 0, 1))
        image, target = self.transform(image, tv_tensors.Mask(torch.from_numpy(target)))
        return image.as_subclass(torch.Tensor), target.as_subclass(torch.Tensor).long()


def build_model() -> torch.nn.Module:
    """Pretrained network with the last layer replaced by a new one for two classes."""
    model = deeplabv3_mobilenet_v3_large(weights=WEIGHTS, progress=False)
    model.classifier[4] = torch.nn.Conv2d(256, 2, 1)
    model.aux_classifier = None
    return model.to(DEVICE)


def load_finetuned() -> torch.nn.Module:
    """Load the model saved by train(), in eval mode."""
    model = build_model()
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    return model.eval()


@torch.inference_mode()
def predict_finetuned(model: torch.nn.Module, image: np.ndarray) -> np.ndarray:
    """Predict a binary pet mask at the original image size.

    Args:
        model: Fine-tuned model in eval mode.
        image: uint8 RGB array (H, W, 3).

    Returns:
        bool array (H, W), True where the model predicts pet.
    """
    x = WEIGHTS.transforms()(torch.from_numpy(image).permute(2, 0, 1))
    logits = model(x.unsqueeze(0).to(DEVICE))["out"]
    logits = F.interpolate(
        logits, size=image.shape[:2], mode="bilinear", align_corners=False
    )
    return logits.argmax(1)[0].cpu().numpy() == 1


def validate(model: torch.nn.Module, names: list[str]) -> tuple[float, float]:
    """Mean per-image (IoU, Dice)."""
    model.eval()
    scores = []
    for name in names:
        image, gt, valid = load_sample(name)
        scores.append(iou_dice(predict_finetuned(model, image), gt, valid))
    iou, dice = np.mean(scores, axis=0)
    return float(iou), float(dice)


def train(train_names: list[str], val_names: list[str], config: dict) -> list[dict]:
    """Fine-tune the whole network and save the epoch with the best val IoU.

    Args:
        train_names: Images to train on.
        val_names: Images used to choose the epoch.
        config: Hyperparameters, see CONFIG.

    Returns:
        One dict per epoch with "loss", "iou" and "dice".
    """
    torch.manual_seed(config["seed"])
    model = build_model()
    loader = DataLoader(
        PetDataset(train_names, config),
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=8,
        persistent_workers=True,
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": config["lr_backbone"]},
            {"params": model.classifier.parameters(), "lr": config["lr_head"]},
        ],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"] * len(loader)
    )

    history = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        losses = []
        for images, targets in loader:
            logits = model(images.to(DEVICE))["out"]
            loss = F.cross_entropy(logits, targets.to(DEVICE), ignore_index=IGNORE)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        iou, dice = validate(model, val_names)
        if all(iou > h["iou"] for h in history):
            torch.save(model.state_dict(), CHECKPOINT)
        history.append({"loss": float(np.mean(losses)), "iou": iou, "dice": dice})
        print(
            f"epoch {epoch}   loss {history[-1]['loss']:.4f}   "
            f"val IoU {iou:.4f}   val Dice {dice:.4f}",
            flush=True,
        )
    return history
