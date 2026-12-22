"""PyTorch Dataset and CPU-friendly DataLoader factory for NEU-DET.

Loads images lazily from disk (never caching the full dataset in RAM) and
defaults to ``batch_size=16`` and ``num_workers=0`` for 16 GB RAM CPU-first
development.

CLI smoke test:
    python -m src.data.dataset --splits data/splits --root data/processed
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.constants import CANONICAL_CLASSES, build_class_mapping
from src.data.preprocessing import (
    PreprocessingConfig,
    get_eval_transforms,
    get_train_transforms,
)


class NEUDefectDataset(Dataset):
    """Lazy-loading PyTorch Dataset backed by a deterministic split CSV."""

    def __init__(
        self,
        split_csv: Path,
        data_root: Path,
        transform: Optional[Callable[[Image.Image], Any]] = None,
        class_mapping_path: Optional[Path] = None,
        return_metadata: bool = False,
    ) -> None:
        self.split_csv = Path(split_csv)
        self.data_root = Path(data_root)
        self.transform = transform
        self.return_metadata = return_metadata

        if not self.split_csv.exists():
            raise FileNotFoundError(f"Split CSV not found: {self.split_csv}")
        if not self.data_root.exists():
            raise FileNotFoundError(f"Processed data root not found: {self.data_root}")

        mapping_file = class_mapping_path or (self.split_csv.parent / "class_mapping.json")
        if mapping_file.exists():
            mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        else:
            mapping = build_class_mapping(CANONICAL_CLASSES)

        self.classes: List[str] = list(mapping["classes"])
        self.class_to_idx: Dict[str, int] = {
            str(k): int(v) for k, v in mapping["label_to_id"].items()
        }
        self.idx_to_class: Dict[int, str] = {
            int(v): str(k) for k, v in self.class_to_idx.items()
        }

        self.samples: List[Dict[str, Any]] = []
        with self.split_csv.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                label = row["label"]
                label_id = int(row["label_id"]) if row.get("label_id") else self.class_to_idx[label]
                self.samples.append(
                    {
                        "image_id": row.get("image_id", ""),
                        "processed_path": row["processed_path"],
                        "label": label,
                        "label_id": label_id,
                        "split": row.get("split", self.split_csv.stem),
                    }
                )

        if not self.samples:
            raise ValueError(f"Split CSV contains zero rows: {self.split_csv}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[Any, ...]:
        sample = self.samples[index]
        image_path = self.data_root / sample["processed_path"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        tensor = self.transform(image) if self.transform is not None else image
        target = sample["label_id"]

        if self.return_metadata:
            return tensor, target, {
                "image_id": sample["image_id"],
                "processed_path": sample["processed_path"],
                "label": sample["label"],
                "split": sample["split"],
            }
        return tensor, target

    def class_counts(self) -> Dict[str, int]:
        """Return per-class sample counts in canonical class order."""
        counts = Counter(sample["label"] for sample in self.samples)
        return {cls_name: counts.get(cls_name, 0) for cls_name in self.classes}

    def get_sample_info(self, index: int) -> Dict[str, Any]:
        """Return metadata dictionary for ``index`` without reading image bytes."""
        return dict(self.samples[index])


def create_dataloaders(
    split_dir: Path,
    data_root: Path,
    image_size: int = 224,
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
    augment_train: bool = True,
    pin_memory: bool = False,
    return_metadata: bool = False,
) -> Dict[str, DataLoader]:
    """Create train, validation, and test PyTorch DataLoaders.

    Defaults respect 16 GB RAM CPU-first rules (``batch_size=16``,
    ``num_workers=0``, ``pin_memory=False``) and use a seeded generator for
    deterministic training epoch ordering.
    """
    split_path = Path(split_dir)
    root_path = Path(data_root)

    preproc_cfg = PreprocessingConfig(
        image_size=image_size,
        augment_train=augment_train,
    )
    train_tf = get_train_transforms(preproc_cfg)
    eval_tf = get_eval_transforms(preproc_cfg)

    mapping_path = split_path / "class_mapping.json"

    datasets = {
        "train": NEUDefectDataset(
            split_csv=split_path / "train.csv",
            data_root=root_path,
            transform=train_tf,
            class_mapping_path=mapping_path,
            return_metadata=return_metadata,
        ),
        "val": NEUDefectDataset(
            split_csv=split_path / "val.csv",
            data_root=root_path,
            transform=eval_tf,
            class_mapping_path=mapping_path,
            return_metadata=return_metadata,
        ),
        "test": NEUDefectDataset(
            split_csv=split_path / "test.csv",
            data_root=root_path,
            transform=eval_tf,
            class_mapping_path=mapping_path,
            return_metadata=return_metadata,
        ),
    }

    generator = torch.Generator()
    generator.manual_seed(seed)

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke-test NEUDefectDataset and PyTorch DataLoaders."
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/splits"),
        help="Directory containing train.csv, val.csv, test.csv.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/processed"),
        help="Processed dataset root directory.",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Target image size.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    loaders = create_dataloaders(
        split_dir=args.splits,
        data_root=args.root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    for split_name, loader in loaders.items():
        images, labels = next(iter(loader))
        if not torch.isfinite(images).all():
            raise RuntimeError(f"Non-finite values encountered in {split_name} batch.")
        print(
            f"[{split_name}] samples={len(loader.dataset)}, batches={len(loader)}, "
            f"batch_shape={tuple(images.shape)}, dtype={images.dtype}, "
            f"range=({images.min().item():.3f}, {images.max().item():.3f}), "
            f"labels_sample={labels[:8].tolist()}"
        )


if __name__ == "__main__":
    main()
