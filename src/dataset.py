"""Dataset, augmentations and DataLoaders (PROJECT_SPEC Section 7).

Images come from the preprocessed cache (`<processed_dir>/384` with Ben Graham,
or `384_raw` without). Augmentations are geometric + mild brightness/contrast
only: hue and strong colour jitter are avoided because colour carries clinical
meaning (yellow exudates, red haemorrhages).
"""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.utils import seed_worker

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transforms() -> A.Compose:
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        # The retina is round, so any rotation is a plausible new view.
        A.Rotate(limit=180, p=0.7, border_mode=cv2.BORDER_CONSTANT, fill=0),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        # Spec's ShiftScaleRotate(shift 0.05, scale 0.1, rotate 0); Affine is its
        # non-deprecated equivalent in albumentations 2.x.
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.9, 1.1), rotate=0, p=0.3,
                 border_mode=cv2.BORDER_CONSTANT, fill=0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def eval_transforms() -> A.Compose:
    return A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


class DRDataset(Dataset):
    """Returns (image_tensor, target). Target is float for regression (the grade
    as a number, so the loss knows 3 is closer to 4 than to 0) and long for
    classification."""

    def __init__(self, df: pd.DataFrame, img_dir: str | Path, transforms: A.Compose,
                 task: str):
        self.ids = df["id_code"].tolist()
        self.labels = df["diagnosis"].to_numpy()
        self.img_dir = Path(img_dir)
        self.transforms = transforms
        self.task = task

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        img = cv2.imread(str(self.img_dir / f"{self.ids[i]}.png"), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"missing image {self.ids[i]} in {self.img_dir}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = self.transforms(image=img)["image"]
        y = self.labels[i]
        y = torch.tensor(y, dtype=torch.float32 if self.task == "regression" else torch.long)
        return x, y


def image_dir(cfg: dict) -> Path:
    size = cfg["data"]["img_size"]
    sub = str(size) if cfg["data"]["ben_graham"] else f"{size}_raw"
    return Path(cfg["paths"]["processed_dir"]) / sub


def load_split(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["paths"]["splits_dir"]) / "split.csv")


def class_weights(labels: np.ndarray, power: float, n_classes: int = 5) -> torch.Tensor:
    """(N / count_c) ** power, normalised to mean 1. power=0.5 -> inverse sqrt."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    w = (counts.sum() / np.maximum(counts, 1)) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def make_loader(df: pd.DataFrame, cfg: dict, train: bool, device: torch.device) -> DataLoader:
    dl = cfg["dataloader"]
    ds = DRDataset(df, image_dir(cfg), train_transforms() if train else eval_transforms(),
                   cfg["model"]["task"])
    sampler = None
    if train and cfg["loss"]["imbalance"] == "weighted_sampler":
        w = class_weights(ds.labels, cfg["loss"]["weight_power"]).numpy()[ds.labels]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(w),
                                        replacement=True)
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    return DataLoader(ds, batch_size=dl["batch_size"] if train else dl["eval_batch_size"],
                      shuffle=train and sampler is None, sampler=sampler,
                      num_workers=dl["num_workers"], pin_memory=device.type == "cuda",
                      drop_last=train and len(ds) > dl["batch_size"],
                      worker_init_fn=seed_worker, generator=g,
                      persistent_workers=dl["num_workers"] > 0)
