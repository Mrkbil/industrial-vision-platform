"""Dataset quality validation and reporting pipeline.

Validates processed NEU-DET images for corruption, exact file/pixel duplicates,
dimension consistency, color channels, missing labels, and (when splits exist)
split distribution and cross-split leakage.

CLI usage:
    python -m src.data.validation \
        --input data/processed \
        --report reports/data_quality.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.data.constants import (
    CANONICAL_CLASSES,
    SUPPORTED_IMAGE_EXTENSIONS,
    normalize_label,
)
from src.data.ingestion import compute_file_sha256

logger = logging.getLogger(__name__)


def compute_pixel_sha256(image_array: np.ndarray) -> str:
    """Compute SHA-256 over decoded RGB pixel bytes plus shape/dtype."""
    digest = hashlib.sha256()
    digest.update(str(image_array.shape).encode("utf-8"))
    digest.update(str(image_array.dtype).encode("utf-8"))
    digest.update(np.ascontiguousarray(image_array).tobytes())
    return digest.hexdigest()


def inspect_image_file(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Verify and inspect a single image file.

    Returns ``(metrics_dict, None)`` if valid, or ``(None, error_message)`` if corrupt.
    """
    try:
        with Image.open(path) as img:
            img.verify()

        with Image.open(path) as img:
            width, height = img.size
            mode = img.mode
            rgb_img = img.convert("RGB")
            arr = np.asarray(rgb_img)

        is_grayscale_rgb = bool(
            arr.ndim == 3
            and arr.shape[2] == 3
            and np.array_equal(arr[:, :, 0], arr[:, :, 1])
            and np.array_equal(arr[:, :, 1], arr[:, :, 2])
        )
        pixel_sha256 = compute_pixel_sha256(arr)
        return (
            {
                "width": int(width),
                "height": int(height),
                "mode": mode,
                "is_grayscale_rgb": is_grayscale_rgb,
                "pixel_sha256": pixel_sha256,
            },
            None,
        )
    except Exception as exc:  # pragma: no cover - broad catch for any corrupt codec
        return None, f"{type(exc).__name__}: {exc}"


def _load_records_from_processed(
    input_root: Path,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """Load dataset records from ``manifest.csv`` or fall back to directory scan.

    Returns:
        records: list of dicts with at least ``processed_path`` and ``label``.
        missing_label_entries: entries with missing or invalid labels.
        unregistered_files: files on disk not present in ``manifest.csv``.
    """
    manifest_path = input_root / "manifest.csv"
    records: List[Dict[str, str]] = []
    missing_label_entries: List[Dict[str, str]] = []
    unregistered_files: List[Dict[str, str]] = []

    disk_images = {
        p.relative_to(input_root).as_posix()
        for p in sorted(input_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    }

    if manifest_path.exists():
        with manifest_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            manifest_paths = set()
            for row_idx, row in enumerate(reader, start=1):
                rel_path = (row.get("processed_path") or "").strip()
                raw_label = (row.get("label") or "").strip()
                canonical = normalize_label(raw_label) if raw_label else None
                if not rel_path:
                    missing_label_entries.append(
                        {"row": str(row_idx), "reason": "missing_processed_path"}
                    )
                    continue
                manifest_paths.add(rel_path)
                if canonical is None:
                    missing_label_entries.append(
                        {
                            "processed_path": rel_path,
                            "raw_label": raw_label,
                            "reason": "missing_or_invalid_label",
                        }
                    )
                records.append(
                    {
                        "image_id": (row.get("image_id") or "").strip(),
                        "processed_path": rel_path,
                        "label": canonical or "",
                        "file_sha256": (row.get("file_sha256") or "").strip(),
                    }
                )

        for extra_rel in sorted(disk_images - manifest_paths):
            unregistered_files.append(
                {
                    "processed_path": extra_rel,
                    "reason": "unregistered_file_not_in_manifest",
                }
            )
    else:
        for rel_path in sorted(disk_images):
            parts = Path(rel_path).parts
            raw_label = parts[0] if len(parts) >= 2 else ""
            canonical = normalize_label(raw_label) if raw_label else None
            if canonical is None:
                missing_label_entries.append(
                    {
                        "processed_path": rel_path,
                        "raw_label": raw_label,
                        "reason": "missing_or_invalid_class_directory",
                    }
                )
            records.append(
                {
                    "image_id": "",
                    "processed_path": rel_path,
                    "label": canonical or "",
                    "file_sha256": "",
                }
            )

    return records, missing_label_entries, unregistered_files


def analyze_split_distribution(
    split_dir: Path,
    pixel_hash_lookup: Dict[str, str],
) -> Dict[str, Any]:
    """Validate train/val/test CSV splits for class balance and cross-split leakage."""
    split_names = ("train", "val", "test")
    per_split_counts: Dict[str, int] = {}
    per_split_class_counts: Dict[str, Dict[str, int]] = {}
    split_paths: Dict[str, set[str]] = {}
    split_ids: Dict[str, set[str]] = {}
    split_pixel_hashes: Dict[str, set[str]] = {}
    missing_split_files: List[str] = []

    for name in split_names:
        csv_path = split_dir / f"{name}.csv"
        if not csv_path.exists():
            missing_split_files.append(str(csv_path))
            continue

        cls_counter: Counter[str] = Counter()
        paths: set[str] = set()
        ids: set[str] = set()
        px_hashes: set[str] = set()

        with csv_path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rel_path = row["processed_path"]
                label = row["label"]
                cls_counter[label] += 1
                paths.add(rel_path)
                if row.get("image_id"):
                    ids.add(row["image_id"])
                px_hash = row.get("pixel_sha256") or pixel_hash_lookup.get(rel_path)
                if px_hash:
                    px_hashes.add(px_hash)

        per_split_counts[name] = sum(cls_counter.values())
        per_split_class_counts[name] = {
            cls_name: cls_counter.get(cls_name, 0) for cls_name in CANONICAL_CLASSES
        }
        split_paths[name] = paths
        split_ids[name] = ids
        split_pixel_hashes[name] = px_hashes

    if missing_split_files:
        return {
            "available": False,
            "missing_split_files": missing_split_files,
        }

    total_in_splits = sum(per_split_counts.values())
    ratios = {
        name: round(count / total_in_splits, 4) if total_in_splits else 0.0
        for name, count in per_split_counts.items()
    }

    path_overlaps = {
        "train_val": len(split_paths["train"] & split_paths["val"]),
        "train_test": len(split_paths["train"] & split_paths["test"]),
        "val_test": len(split_paths["val"] & split_paths["test"]),
    }
    id_overlaps = {
        "train_val": len(split_ids["train"] & split_ids["val"]),
        "train_test": len(split_ids["train"] & split_ids["test"]),
        "val_test": len(split_ids["val"] & split_ids["test"]),
    }
    pixel_hash_overlaps = {
        "train_val": len(split_pixel_hashes["train"] & split_pixel_hashes["val"]),
        "train_test": len(split_pixel_hashes["train"] & split_pixel_hashes["test"]),
        "val_test": len(split_pixel_hashes["val"] & split_pixel_hashes["test"]),
    }
    has_leakage = any(
        count > 0
        for mapping in (path_overlaps, id_overlaps, pixel_hash_overlaps)
        for count in mapping.values()
    )

    return {
        "available": True,
        "split_dir": str(split_dir),
        "total_images_in_splits": total_in_splits,
        "counts": per_split_counts,
        "ratios": ratios,
        "class_distribution": per_split_class_counts,
        "leakage_checks": {
            "passed": not has_leakage,
            "path_overlaps": path_overlaps,
            "image_id_overlaps": id_overlaps,
            "pixel_hash_overlaps": pixel_hash_overlaps,
        },
    }


def validate_dataset(
    input_dir: Path,
    report_path: Optional[Path] = None,
    split_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full data quality validation on ``input_dir`` and optionally save JSON report."""
    input_root = input_dir.resolve()
    if not input_root.exists():
        raise FileNotFoundError(f"Processed dataset directory not found: {input_root}")

    records, missing_label_entries, unregistered_files = _load_records_from_processed(input_root)

    class_counts: Counter[str] = Counter()
    dimension_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    widths: List[int] = []
    heights: List[int] = []
    grayscale_rgb_count = 0

    corrupt_files: List[Dict[str, str]] = []
    missing_files_on_disk: List[str] = []

    file_hash_groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    pixel_hash_groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    pixel_hash_lookup: Dict[str, str] = {}

    for rec in records:
        rel_path = rec["processed_path"]
        label = rec["label"]
        if label:
            class_counts[label] += 1

        full_path = input_root / rel_path
        if not full_path.exists():
            missing_files_on_disk.append(rel_path)
            continue

        file_sha = rec["file_sha256"] or compute_file_sha256(full_path)
        file_hash_groups[file_sha].append({"processed_path": rel_path, "label": label})

        info, error = inspect_image_file(full_path)
        if error is not None or info is None:
            corrupt_files.append({"processed_path": rel_path, "label": label, "error": error or "unknown"})
            continue

        widths.append(info["width"])
        heights.append(info["height"])
        dimension_counts[f"{info['width']}x{info['height']}"] += 1
        mode_counts[info["mode"]] += 1
        if info["is_grayscale_rgb"]:
            grayscale_rgb_count += 1

        px_sha = info["pixel_sha256"]
        pixel_hash_lookup[rel_path] = px_sha
        pixel_hash_groups[px_sha].append({"processed_path": rel_path, "label": label})

    exact_file_dup_groups = [
        {"sha256": h, "count": len(items), "files": items}
        for h, items in sorted(file_hash_groups.items())
        if len(items) > 1
    ]
    exact_pixel_dup_groups = [
        {
            "pixel_sha256": h,
            "count": len(items),
            "labels": sorted({item["label"] for item in items}),
            "cross_class_conflict": len({item["label"] for item in items}) > 1,
            "files": items,
        }
        for h, items in sorted(pixel_hash_groups.items())
        if len(items) > 1
    ]

    redundant_file_duplicates = sum(g["count"] - 1 for g in exact_file_dup_groups)
    redundant_pixel_duplicates = sum(g["count"] - 1 for g in exact_pixel_dup_groups)
    cross_class_conflicts = [g for g in exact_pixel_dup_groups if g["cross_class_conflict"]]

    split_distribution: Optional[Dict[str, Any]] = None
    if split_dir is not None and split_dir.exists():
        split_distribution = analyze_split_distribution(split_dir, pixel_hash_lookup)

    has_fatal_issues = (
        len(corrupt_files) > 0
        or len(missing_label_entries) > 0
        or len(missing_files_on_disk) > 0
        or len(unregistered_files) > 0
        or len(cross_class_conflicts) > 0
        or (
            split_distribution is not None
            and split_distribution.get("available")
            and not split_distribution["leakage_checks"]["passed"]
        )
    )
    has_warnings = redundant_pixel_duplicates > 0 or redundant_file_duplicates > 0

    if has_fatal_issues:
        status = "failed"
    elif has_warnings:
        status = "passed_with_warnings"
    else:
        status = "passed"

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(input_dir),
        "status": status,
        "summary": {
            "total_images": len(records),
            "valid_images": len(records) - len(corrupt_files) - len(missing_files_on_disk),
            "corrupted_image_count": len(corrupt_files),
            "missing_file_count": len(missing_files_on_disk),
            "missing_label_count": len(missing_label_entries),
            "unregistered_file_count": len(unregistered_files),
            "duplicate_image_count": redundant_pixel_duplicates,
            "duplicate_file_count": redundant_file_duplicates,
            "duplicate_group_count": len(exact_pixel_dup_groups),
            "cross_class_duplicate_conflicts": len(cross_class_conflicts),
        },
        "images_per_class": {
            cls_name: class_counts.get(cls_name, 0) for cls_name in CANONICAL_CLASSES
        },
        "image_dimensions": {
            "distribution": dict(sorted(dimension_counts.items())),
            "min_width": min(widths) if widths else None,
            "max_width": max(widths) if widths else None,
            "min_height": min(heights) if heights else None,
            "max_height": max(heights) if heights else None,
            "color_modes": dict(sorted(mode_counts.items())),
            "grayscale_stored_as_rgb_count": grayscale_rgb_count,
        },
        "duplicates": {
            "exact_pixel_duplicate_groups": exact_pixel_dup_groups,
            "exact_file_duplicate_groups": exact_file_dup_groups,
        },
        "corrupted_images": corrupt_files,
        "missing_labels": missing_label_entries,
        "missing_files_on_disk": missing_files_on_disk,
        "unregistered_files": unregistered_files,
        "split_distribution": split_distribution,
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logger.info("Data quality report saved to %s (status=%s).", report_path, status)

    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate processed NEU-DET images and generate a data quality report."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed"),
        help="Processed dataset directory (default: data/processed).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/data_quality.json"),
        help="Output JSON report path (default: reports/data_quality.json).",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=None,
        help="Optional splits directory to include train/val/test distribution and leakage checks.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args(argv)
    report = validate_dataset(
        input_dir=args.input,
        report_path=args.report,
        split_dir=args.splits,
    )
    summary = report["summary"]
    print(
        f"Validation complete [{report['status']}]: "
        f"total={summary['total_images']}, valid={summary['valid_images']}, "
        f"corrupt={summary['corrupted_image_count']}, "
        f"duplicates={summary['duplicate_image_count']}, "
        f"missing_labels={summary['missing_label_count']} -> {args.report}"
    )


if __name__ == "__main__":
    main()
