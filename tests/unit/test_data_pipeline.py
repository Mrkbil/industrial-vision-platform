"""Unit and integration tests for Phase 2 data engineering pipeline."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.constants import CANONICAL_CLASSES
from src.data.dataset import NEUDefectDataset, create_dataloaders
from src.data.ingestion import ingest_dataset
from src.data.preprocessing import (
    PreprocessingConfig,
    compute_channel_statistics,
    get_eval_transforms,
    get_train_transforms,
    preprocess_pil_image,
)
from src.data.splitting import create_stratified_splits
from src.data.validation import validate_dataset


def _make_synthetic_image(path: Path, seed_val: int, size: tuple[int, int] = (200, 200)) -> None:
    """Create a deterministic synthetic grayscale-as-RGB JPEG image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_val)
    gray = rng.integers(0, 256, size=(size[1], size[0]), dtype=np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    Image.fromarray(rgb, mode="RGB").save(path, format="JPEG", quality=95)


def _create_synthetic_neu_dataset(
    raw_root: Path,
    images_per_class: int = 20,
    nested_layout: bool = True,
    add_exact_duplicate: bool = False,
    add_corrupt_file: bool = False,
) -> None:
    """Create a small synthetic 6-class NEU-DET-style dataset."""
    counter = 1
    for cls_idx, cls_name in enumerate(CANONICAL_CLASSES):
        for img_idx in range(1, images_per_class + 1):
            if nested_layout:
                partition = "train" if img_idx <= int(images_per_class * 0.8) else "validation"
                img_path = raw_root / partition / "images" / cls_name / f"{cls_name}_{img_idx}.jpg"
            else:
                img_path = raw_root / cls_name / f"{cls_name}_{img_idx}.jpg"
            _make_synthetic_image(img_path, seed_val=cls_idx * 1000 + img_idx)
            counter += 1

        if nested_layout:
            # Add a dummy XML annotation to confirm ingestion ignores non-images.
            ann_dir = raw_root / "train" / "annotations"
            ann_dir.mkdir(parents=True, exist_ok=True)
            (ann_dir / f"{cls_name}_1.xml").write_text("<annotation/>", encoding="utf-8")

    if add_exact_duplicate:
        src = (
            raw_root / "train" / "images" / "patches" / "patches_1.jpg"
            if nested_layout
            else raw_root / "patches" / "patches_1.jpg"
        )
        dst = (
            raw_root / "train" / "images" / "patches" / "patches_2.jpg"
            if nested_layout
            else raw_root / "patches" / "patches_2.jpg"
        )
        shutil.copy2(src, dst)

    if add_corrupt_file:
        corrupt_path = (
            raw_root / "train" / "images" / "crazing" / "crazing_corrupt.jpg"
            if nested_layout
            else raw_root / "crazing" / "crazing_corrupt.jpg"
        )
        corrupt_path.write_bytes(b"not-a-valid-jpeg-file")


def test_ingestion_handles_nested_and_flat_layouts(tmp_path: Path) -> None:
    raw_nested = tmp_path / "raw_nested"
    processed_nested = tmp_path / "processed_nested"
    _create_synthetic_neu_dataset(raw_nested, images_per_class=10, nested_layout=True)

    meta = ingest_dataset(raw_nested, processed_nested)
    assert meta["total_ingested_images"] == 60
    assert meta["unlabeled_skipped_count"] == 0
    assert (processed_nested / "manifest.csv").exists()
    assert (processed_nested / "class_mapping.json").exists()
    assert all(count == 10 for count in meta["class_counts"].values())

    # Flat layout
    raw_flat = tmp_path / "raw_flat"
    processed_flat = tmp_path / "processed_flat"
    _create_synthetic_neu_dataset(raw_flat, images_per_class=10, nested_layout=False)
    meta_flat = ingest_dataset(raw_flat, processed_flat)
    assert meta_flat["total_ingested_images"] == 60
    assert meta_flat["original_partition_counts"] == {"none": 60}


def test_validation_detects_duplicates_and_corrupt_files(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    report_path = tmp_path / "reports" / "data_quality.json"

    _create_synthetic_neu_dataset(
        raw,
        images_per_class=10,
        nested_layout=True,
        add_exact_duplicate=True,
        add_corrupt_file=True,
    )
    ingest_dataset(raw, processed)
    report = validate_dataset(processed, report_path=report_path)

    assert report_path.exists()
    assert report["status"] == "failed"
    assert report["summary"]["total_images"] == 61
    assert report["summary"]["corrupted_image_count"] == 1
    assert report["summary"]["duplicate_image_count"] == 1
    assert report["summary"]["missing_label_count"] == 0
    assert report["image_dimensions"]["distribution"] == {"200x200": 60}


def test_splitting_is_deterministic_stratified_and_leak_free(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    splits_a = tmp_path / "splits_a"
    splits_b = tmp_path / "splits_b"
    splits_drop = tmp_path / "splits_drop"

    _create_synthetic_neu_dataset(
        raw,
        images_per_class=20,
        nested_layout=True,
        add_exact_duplicate=True,
    )
    ingest_dataset(raw, processed)

    summary_a = create_stratified_splits(processed, splits_a, seed=42, duplicate_strategy="group")
    summary_b = create_stratified_splits(processed, splits_b, seed=42, duplicate_strategy="group")

    # Deterministic across runs
    assert summary_a["artifact_sha256"] == summary_b["artifact_sha256"]

    # Exact stratified counts: 20 per class -> 14 train, 3 val, 3 test (84 / 18 / 18 total)
    dist = summary_a["distribution"]
    assert dist["counts"] == {"train": 84, "val": 18, "test": 18}
    assert dist["leakage_checks"]["passed"] is True
    assert all(v == 0 for v in dist["leakage_checks"]["pixel_hash_overlaps"].values())
    assert len(summary_a["duplicate_group_placements"]) == 1

    # Drop duplicate strategy removes the redundant copy cleanly
    summary_drop = create_stratified_splits(
        processed, splits_drop, seed=42, duplicate_strategy="drop"
    )
    assert summary_drop["dropped_duplicate_count"] == 1
    assert summary_drop["distribution"]["total_images_in_splits"] == 119
    assert summary_drop["distribution"]["leakage_checks"]["passed"] is True


def test_preprocessing_and_dataloaders(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    splits = tmp_path / "splits"

    _create_synthetic_neu_dataset(raw, images_per_class=20, nested_layout=True)
    ingest_dataset(raw, processed)
    create_stratified_splits(processed, splits, seed=42)

    # Check eval transform and PIL->NumPy preprocessing parity
    sample_path = processed / "crazing" / "crazing_1.jpg"
    with Image.open(sample_path) as img:
        eval_tf = get_eval_transforms(PreprocessingConfig(image_size=224))
        torch_tensor = eval_tf(img.convert("RGB")).numpy()
        np_array = preprocess_pil_image(img, image_size=224)

    assert torch_tensor.shape == (3, 224, 224)
    assert np_array.shape == (3, 224, 224)
    assert np.allclose(torch_tensor, np_array, atol=1e-5)

    # Check train transforms run cleanly
    train_tf = get_train_transforms(PreprocessingConfig(image_size=224, augment_train=True))
    with Image.open(sample_path) as img:
        aug_tensor = train_tf(img.convert("RGB"))
    assert aug_tensor.shape == (3, 224, 224)
    assert torch.isfinite(aug_tensor).all()

    # Check streaming channel statistics on train split
    stats = compute_channel_statistics(splits / "train.csv", processed, image_size=200)
    assert stats["num_images"] == 84
    assert len(stats["mean"]) == 3
    assert len(stats["std"]) == 3

    # Check Dataset & DataLoaders
    loaders = create_dataloaders(
        split_dir=splits,
        data_root=processed,
        image_size=224,
        batch_size=16,
        num_workers=0,
        seed=42,
    )
    assert len(loaders["train"].dataset) == 84
    assert len(loaders["val"].dataset) == 18
    assert len(loaders["test"].dataset) == 18

    images, labels = next(iter(loaders["train"]))
    assert images.shape == (16, 3, 224, 224)
    assert images.dtype == torch.float32
    assert labels.shape == (16,)
    assert torch.isfinite(images).all()

    # Check return_metadata option
    meta_ds = NEUDefectDataset(
        split_csv=splits / "test.csv",
        data_root=processed,
        transform=get_eval_transforms(),
        return_metadata=True,
    )
    img_t, label_id, meta = meta_ds[0]
    assert img_t.shape == (3, 224, 224)
    assert isinstance(label_id, int)
    assert meta["split"] == "test"
    assert meta["label"] in CANONICAL_CLASSES


def test_real_workspace_artifacts_if_present() -> None:
    """Verify generated Phase 2 artifacts on the real NEU-DET dataset."""
    root = Path(__file__).resolve().parents[2]
    report_path = root / "reports" / "data_quality.json"
    split_summary_path = root / "data" / "splits" / "split_summary.json"
    if not report_path.exists() or not split_summary_path.exists():
        pytest.skip("Real NEU-DET processed artifacts not generated in this environment.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["total_images"] == 1800
    assert report["summary"]["corrupted_image_count"] == 0
    assert report["summary"]["missing_label_count"] == 0
    assert report["split_distribution"]["counts"] == {"train": 1260, "val": 270, "test": 270}
    assert report["split_distribution"]["leakage_checks"]["passed"] is True

    # Confirm every split CSV row count matches
    for name, expected in (("train", 1260), ("val", 270), ("test", 270)):
        with (root / "data" / "splits" / f"{name}.csv").open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == expected
