"""Image resizing, normalization, and augmentation pipelines.

Provides consistent preprocessing transforms for PyTorch training/evaluation
and standalone PIL -> NumPy preprocessing reusable by ONNX Runtime inference.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
from torchvision import transforms

from src.data.constants import IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for image resizing, normalization, and training augmentations."""

    image_size: int = 224
    mean: Tuple[float, float, float] = IMAGENET_MEAN
    std: Tuple[float, float, float] = IMAGENET_STD
    augment_train: bool = True
    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.5
    brightness_jitter: float = 0.15
    contrast_jitter: float = 0.15


def get_train_transforms(config: Optional[PreprocessingConfig] = None) -> transforms.Compose:
    """Build PyTorch training transform pipeline.

    Uses conservative, morphology-preserving augmentations suitable for steel
    surface inspection (flips + mild illumination/contrast jitter) without
    aggressive crops that could remove small defects.
    """
    cfg = config or PreprocessingConfig()
    ops = [
        transforms.Resize(
            (cfg.image_size, cfg.image_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        )
    ]
    if cfg.augment_train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=cfg.horizontal_flip_prob),
                transforms.RandomVerticalFlip(p=cfg.vertical_flip_prob),
                transforms.ColorJitter(
                    brightness=cfg.brightness_jitter,
                    contrast=cfg.contrast_jitter,
                ),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(cfg.mean), std=list(cfg.std)),
        ]
    )
    return transforms.Compose(ops)


def get_eval_transforms(config: Optional[PreprocessingConfig] = None) -> transforms.Compose:
    """Build deterministic validation/test/inference PyTorch transform pipeline."""
    cfg = config or PreprocessingConfig()
    return transforms.Compose(
        [
            transforms.Resize(
                (cfg.image_size, cfg.image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(cfg.mean), std=list(cfg.std)),
        ]
    )


def preprocess_pil_image(
    image: Image.Image,
    image_size: int = 224,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Deterministically resize and normalize a PIL image to CHW float32 NumPy array.

    Matches ``get_eval_transforms`` so PyTorch and ONNX Runtime inference share
    identical preprocessing semantics.
    """
    rgb = image.convert("RGB").resize(
        (image_size, image_size), resample=Image.Resampling.BILINEAR
    )
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (arr - mean_arr) / std_arr
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1)), dtype=np.float32)


def compute_channel_statistics(
    split_csv: Path,
    data_root: Path,
    image_size: Optional[int] = None,
) -> Dict[str, object]:
    """Compute per-channel RGB mean and std over a split CSV (streaming, low RAM).

    Always run this only on ``train.csv`` to avoid leaking validation/test statistics.
    """
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0
    num_images = 0

    with split_csv.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            img_path = data_root / row["processed_path"]
            with Image.open(img_path) as img:
                rgb = img.convert("RGB")
                if image_size is not None:
                    rgb = rgb.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
                arr = np.asarray(rgb, dtype=np.float64) / 255.0

            channel_sum += arr.sum(axis=(0, 1))
            channel_sq_sum += np.square(arr).sum(axis=(0, 1))
            total_pixels += arr.shape[0] * arr.shape[1]
            num_images += 1

    if total_pixels == 0:
        raise ValueError(f"No images found in split file: {split_csv}")

    mean = channel_sum / total_pixels
    variance = np.maximum(channel_sq_sum / total_pixels - np.square(mean), 0.0)
    std = np.sqrt(variance)

    return {
        "num_images": num_images,
        "image_size": image_size,
        "mean": [round(float(v), 6) for v in mean],
        "std": [round(float(v), 6) for v in std],
    }
