"""Deterministic, leak-free stratified dataset splitting pipeline.

Creates reproducible train/validation/test splits (default 70/15/15) from the
processed NEU-DET dataset while preventing duplicate image leakage across
splits via pixel-hash group awareness.

CLI usage:
    python -m src.data.splitting \
        --input data/processed \
        --output data/splits \
        --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.data.constants import CANONICAL_CLASSES, build_class_mapping
from src.data.ingestion import compute_file_sha256
from src.data.validation import (
    _load_records_from_processed,
    analyze_split_distribution,
    inspect_image_file,
)

logger = logging.getLogger(__name__)

SPLIT_FIELDNAMES = [
    "image_id",
    "processed_path",
    "label",
    "label_id",
    "split",
    "file_sha256",
    "pixel_sha256",
]


def _compute_target_counts(
    total: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Dict[str, int]:
    """Compute integer per-split targets summing strictly to ``total``."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0 (got {train_ratio} + {val_ratio} + {test_ratio} = {ratio_sum})."
        )
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("All split ratios (train, val, test) must be strictly positive.")

    val_count = round(total * val_ratio)
    test_count = round(total * test_ratio)
    train_count = total - val_count - test_count
    if train_count <= 0 or val_count <= 0 or test_count <= 0:
        raise ValueError(
            f"Class sample size {total} is too small for ratios ({train_ratio}, {val_ratio}, {test_ratio})."
        )
    return {"train": train_count, "val": val_count, "test": test_count}


def _assign_groups_to_splits(
    groups: List[List[Dict[str, Any]]],
    targets: Dict[str, int],
    rng: random.Random,
) -> Dict[str, List[Dict[str, Any]]]:
    """Assign duplicate-safe groups within a single class to train/val/test.

    Multi-image duplicate groups are placed first into the split with the
    largest remaining capacity (typically ``train``), keeping evaluation splits
    100% free of duplicates while preserving exact class stratification.
    """
    assigned: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    remaining = dict(targets)

    multi_groups = [g for g in groups if len(g) > 1]
    single_groups = [g for g in groups if len(g) == 1]

    # Deterministic ordering before shuffling.
    multi_groups.sort(key=lambda g: (-len(g), g[0]["processed_path"]))
    single_groups.sort(key=lambda g: g[0]["processed_path"])

    rng.shuffle(single_groups)
    # Place larger multi-image groups first (preserving deterministic tie-breaking).
    for group in multi_groups:
        # Choose split with highest remaining capacity (tie-break: train > val > test).
        best_split = max(
            ("train", "val", "test"),
            key=lambda s: (remaining[s], 2 if s == "train" else (1 if s == "val" else 0)),
        )
        assigned[best_split].extend(group)
        remaining[best_split] -= len(group)

    split_order = ("train", "val", "test")
    idx = 0
    for split_name in split_order:
        need = max(remaining[split_name], 0)
        if need > 0:
            for group in single_groups[idx : idx + need]:
                assigned[split_name].extend(group)
            idx += need

    # If multi-image groups slightly exceeded a split quota, place any leftovers in train.
    if idx < len(single_groups):
        for group in single_groups[idx:]:
            assigned["train"].extend(group)

    return assigned


def create_stratified_splits(
    input_dir: Path,
    output_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    duplicate_strategy: str = "group",
    report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Create deterministic train/val/test CSV splits with zero leakage.

    Args:
        input_dir: Processed dataset directory (containing ``manifest.csv``).
        output_dir: Destination directory for ``train.csv``, ``val.csv``, ``test.csv``.
        seed: Random seed for reproducible stratified assignment.
        train_ratio: Fraction of samples per class for training (default 0.70).
        val_ratio: Fraction of samples per class for validation (default 0.15).
        test_ratio: Fraction of samples per class for testing (default 0.15).
        duplicate_strategy: ``"group"`` keeps exact pixel duplicate groups in the
            same split (preventing leakage while preserving sample count); ``"drop"``
            drops redundant copies before splitting.
        report_path: Optional path to an existing ``data_quality.json`` report whose
            ``split_distribution`` field should be updated in place.

    Returns:
        Summary metadata dictionary persisted to ``split_summary.json``.
    """
    if duplicate_strategy not in {"group", "drop"}:
        raise ValueError(
            f"Unsupported duplicate_strategy '{duplicate_strategy}'. Expected 'group' or 'drop'."
        )

    input_root = input_dir.resolve()
    output_root = output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    records, missing_label_entries, _ = _load_records_from_processed(input_root)
    if missing_label_entries:
        raise ValueError(
            f"Cannot split dataset with {len(missing_label_entries)} missing/invalid labels. "
            "Inspect validation report first."
        )

    class_mapping = build_class_mapping(CANONICAL_CLASSES)
    label_to_id: Dict[str, int] = class_mapping["label_to_id"]  # type: ignore[assignment]

    valid_records: List[Dict[str, Any]] = []
    skipped_corrupt: List[Dict[str, str]] = []
    pixel_hash_to_labels: Dict[str, set[str]] = defaultdict(set)

    for rec in sorted(records, key=lambda r: (r["label"], r["processed_path"])):
        full_path = input_root / rec["processed_path"]
        if not full_path.exists():
            skipped_corrupt.append(
                {"processed_path": rec["processed_path"], "reason": "file_missing"}
            )
            continue

        info, err = inspect_image_file(full_path)
        if err is not None or info is None:
            skipped_corrupt.append(
                {"processed_path": rec["processed_path"], "reason": err or "corrupt"}
            )
            continue

        file_sha = rec["file_sha256"] or compute_file_sha256(full_path)
        pixel_sha = info["pixel_sha256"]
        pixel_hash_to_labels[pixel_sha].add(rec["label"])

        valid_records.append(
            {
                "image_id": rec["image_id"] or Path(rec["processed_path"]).stem,
                "processed_path": rec["processed_path"],
                "label": rec["label"],
                "label_id": label_to_id[rec["label"]],
                "file_sha256": file_sha,
                "pixel_sha256": pixel_sha,
            }
        )

    # Guard against cross-class exact duplicates.
    cross_class_conflicts = {
        h: sorted(labels) for h, labels in pixel_hash_to_labels.items() if len(labels) > 1
    }
    if cross_class_conflicts:
        raise ValueError(
            f"Found {len(cross_class_conflicts)} cross-class duplicate pixel hash conflicts: "
            f"{cross_class_conflicts}"
        )

    # Group by class and pixel_sha256.
    by_class: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in valid_records:
        by_class[rec["label"]].append(rec)

    rng = random.Random(seed)
    split_rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    duplicate_placements: List[Dict[str, Any]] = []
    dropped_duplicates: List[Dict[str, Any]] = []

    for cls_name in CANONICAL_CLASSES:
        cls_records = by_class.get(cls_name, [])
        if not cls_records:
            raise ValueError(f"Class '{cls_name}' has 0 valid images in {input_dir}.")

        grouped_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in cls_records:
            grouped_map[rec["pixel_sha256"]].append(rec)

        groups: List[List[Dict[str, Any]]] = []
        for px_hash, grp in sorted(grouped_map.items(), key=lambda kv: kv[1][0]["processed_path"]):
            grp_sorted = sorted(grp, key=lambda r: r["processed_path"])
            if len(grp_sorted) > 1 and duplicate_strategy == "drop":
                groups.append([grp_sorted[0]])
                for dup in grp_sorted[1:]:
                    dropped_duplicates.append(
                        {
                            "kept": grp_sorted[0]["processed_path"],
                            "dropped": dup["processed_path"],
                            "label": cls_name,
                            "pixel_sha256": px_hash,
                        }
                    )
            else:
                groups.append(grp_sorted)

        total_cls = sum(len(g) for g in groups)
        targets = _compute_target_counts(total_cls, train_ratio, val_ratio, test_ratio)
        assigned = _assign_groups_to_splits(groups, targets, rng)

        for split_name in ("train", "val", "test"):
            # Track where multi-image duplicate groups landed.
            seen_px = Counter(r["pixel_sha256"] for r in assigned[split_name])
            for px_hash, cnt in sorted(seen_px.items()):
                if cnt > 1:
                    duplicate_placements.append(
                        {
                            "pixel_sha256": px_hash,
                            "label": cls_name,
                            "assigned_split": split_name,
                            "files": [
                                r["processed_path"]
                                for r in assigned[split_name]
                                if r["pixel_sha256"] == px_hash
                            ],
                        }
                    )
            for rec in assigned[split_name]:
                row = dict(rec)
                row["split"] = split_name
                split_rows[split_name].append(row)

    # Sort deterministically inside each split.
    for split_name in ("train", "val", "test"):
        split_rows[split_name].sort(key=lambda r: (r["label_id"], r["processed_path"]))

    # Strict leakage assertions before writing to disk.
    _assert_zero_leakage(split_rows)

    # Write CSV files.
    checksums: Dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        csv_path = output_root / f"{split_name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=SPLIT_FIELDNAMES)
            writer.writeheader()
            writer.writerows(split_rows[split_name])
        checksums[f"{split_name}.csv"] = compute_file_sha256(csv_path)

    all_csv_path = output_root / "all_splits.csv"
    with all_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SPLIT_FIELDNAMES)
        writer.writeheader()
        for split_name in ("train", "val", "test"):
            writer.writerows(split_rows[split_name])
    checksums["all_splits.csv"] = compute_file_sha256(all_csv_path)

    mapping_path = output_root / "class_mapping.json"
    mapping_path.write_text(json.dumps(class_mapping, indent=2) + "\n", encoding="utf-8")

    pixel_hash_lookup = {
        rec["processed_path"]: rec["pixel_sha256"] for rec in valid_records
    }
    split_distribution = analyze_split_distribution(output_root, pixel_hash_lookup)

    summary: Dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "seed": seed,
        "requested_ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "duplicate_strategy": duplicate_strategy,
        "skipped_corrupt_count": len(skipped_corrupt),
        "skipped_corrupt_files": skipped_corrupt,
        "duplicate_group_placements": duplicate_placements,
        "dropped_duplicate_count": len(dropped_duplicates),
        "dropped_duplicates": dropped_duplicates,
        "distribution": split_distribution,
        "artifact_sha256": checksums,
    }

    summary_path = output_root / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Optionally update existing data_quality.json with split distribution.
    if report_path is not None and report_path.exists():
        existing_report = json.loads(report_path.read_text(encoding="utf-8"))
        existing_report["split_distribution"] = split_distribution
        report_path.write_text(json.dumps(existing_report, indent=2) + "\n", encoding="utf-8")
        logger.info("Updated split_distribution in %s.", report_path)

    logger.info(
        "Created deterministic splits (seed=%d): train=%d, val=%d, test=%d -> %s",
        seed,
        len(split_rows["train"]),
        len(split_rows["val"]),
        len(split_rows["test"]),
        output_dir,
    )
    return summary


def _assert_zero_leakage(split_rows: Dict[str, List[Dict[str, Any]]]) -> None:
    """Verify zero overlap in paths, IDs, or pixel hashes across splits."""
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for left, right in pairs:
        left_paths = {r["processed_path"] for r in split_rows[left]}
        right_paths = {r["processed_path"] for r in split_rows[right]}
        if left_paths & right_paths:
            raise AssertionError(f"Path leakage detected between {left} and {right}.")

        left_ids = {r["image_id"] for r in split_rows[left]}
        right_ids = {r["image_id"] for r in split_rows[right]}
        if left_ids & right_ids:
            raise AssertionError(f"Image ID leakage detected between {left} and {right}.")

        left_px = {r["pixel_sha256"] for r in split_rows[left]}
        right_px = {r["pixel_sha256"] for r in split_rows[right]}
        if left_px & right_px:
            raise AssertionError(f"Duplicate pixel leakage detected between {left} and {right}.")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create deterministic, duplicate-safe stratified train/val/test splits."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed"),
        help="Processed dataset directory (default: data/processed).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/splits"),
        help="Destination directory for split CSV files (default: data/splits).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic splitting (default: 42).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Training split ratio (default: 0.70).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Validation split ratio (default: 0.15).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Test split ratio (default: 0.15).",
    )
    parser.add_argument(
        "--duplicate-strategy",
        choices=["group", "drop"],
        default="group",
        help="Handle exact duplicates by keeping groups in one split ('group') or dropping extras ('drop').",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional existing data_quality.json report to update with split distribution.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args(argv)
    summary = create_stratified_splits(
        input_dir=args.input,
        output_dir=args.output,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        duplicate_strategy=args.duplicate_strategy,
        report_path=args.report,
    )
    counts = summary["distribution"]["counts"]
    print(
        f"Splits created (seed={args.seed}, strategy={args.duplicate_strategy}): "
        f"train={counts['train']}, val={counts['val']}, test={counts['test']} -> {args.output}"
    )


if __name__ == "__main__":
    main()
