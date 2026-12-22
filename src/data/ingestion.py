"""Dataset discovery, normalization, and registration pipeline.

Normalizes raw NEU-DET image archives (flat class folders or nested
``train/validation/images/<class>`` layouts) into a canonical directory layout
under ``data/processed/<class>/<filename>`` while recording full provenance
in ``manifest.csv`` and ``ingestion_metadata.json``.

CLI usage:
    python -m src.data.ingestion --input data/raw/NEU-DET --output data/processed
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.data.constants import (
    CANONICAL_CLASSES,
    CLASS_CODES,
    SUPPORTED_IMAGE_EXTENSIONS,
    build_class_mapping,
    normalize_label,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestedRecord:
    """Provenance record for a single ingested image."""

    image_id: str
    filename: str
    label: str
    class_code: str
    label_id: int
    original_partition: str
    source_path: str
    processed_path: str
    file_size_bytes: int
    file_sha256: str


def compute_file_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file without loading large files at once."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _detect_original_partition(rel_parts: Tuple[str, ...]) -> str:
    """Infer upstream archive partition (e.g., train/validation) if present."""
    for part in rel_parts[:-1]:
        lowered = part.lower()
        if lowered in {"train", "training", "val", "validation", "test"}:
            return lowered
    return "none"


def _infer_label_from_path(image_path: Path, input_root: Path) -> Optional[str]:
    """Infer canonical class name from parent directory (or filename prefix)."""
    rel_parts = image_path.relative_to(input_root).parts
    # Prefer immediate parent directory name.
    if len(rel_parts) >= 2:
        candidate = normalize_label(rel_parts[-2])
        if candidate is not None:
            return candidate
    # Fallback: check ancestor directories above parent.
    for part in reversed(rel_parts[:-2]):
        candidate = normalize_label(part)
        if candidate is not None:
            return candidate
    return None


def discover_raw_images(input_root: Path) -> Tuple[List[Tuple[Path, str, str]], List[Dict[str, str]]]:
    """Discover supported image files under ``input_root``.

    Returns:
        discovered: list of ``(image_path, canonical_label, original_partition)``.
        unlabeled: list of image paths whose label could not be resolved.
    """
    if not input_root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_root}")
    if not input_root.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_root}")

    discovered: List[Tuple[Path, str, str]] = []
    unlabeled: List[Dict[str, str]] = []

    all_files = sorted(
        p
        for p in input_root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )

    for img_path in all_files:
        rel_parts = img_path.relative_to(input_root).parts
        # Skip non-image annotation directories if any stray image exists there.
        if any(part.lower() == "annotations" for part in rel_parts[:-1]):
            continue

        label = _infer_label_from_path(img_path, input_root)
        partition = _detect_original_partition(rel_parts)
        if label is None:
            unlabeled.append(
                {
                    "source_path": str(img_path.relative_to(input_root).as_posix()),
                    "reason": "unrecognized_class_directory",
                }
            )
            continue

        discovered.append((img_path, label, partition))

    # Deterministic ordering by canonical label, then filename, then full path.
    discovered.sort(key=lambda item: (item[1], item[0].name.lower(), item[0].as_posix()))
    return discovered, unlabeled


def _resolve_unique_filename(
    desired_name: str,
    partition: str,
    existing_names: set[str],
) -> Tuple[str, bool]:
    """Avoid filename collisions inside a class directory while recording renames."""
    if desired_name not in existing_names:
        existing_names.add(desired_name)
        return desired_name, False

    stem = Path(desired_name).stem
    suffix = Path(desired_name).suffix
    prefix = f"{partition}_" if partition != "none" else "dup_"
    candidate = f"{prefix}{stem}{suffix}"
    counter = 1
    while candidate in existing_names:
        candidate = f"{prefix}{stem}_{counter}{suffix}"
        counter += 1
    existing_names.add(candidate)
    return candidate, True


def ingest_dataset(
    input_dir: Path,
    output_dir: Path,
    copy_mode: str = "copy",
    clean_output: bool = True,
) -> Dict[str, object]:
    """Ingest and normalize raw images into ``output_dir``.

    Args:
        input_dir: Path to raw NEU-DET directory.
        output_dir: Destination directory for normalized images and manifest.
        copy_mode: ``"copy"`` (default, portable) or ``"symlink"``.
        clean_output: If True, removes stale class folders in ``output_dir`` before writing.

    Returns:
        Summary metadata dictionary persisted to ``ingestion_metadata.json``.
    """
    if copy_mode not in {"copy", "symlink"}:
        raise ValueError(f"Unsupported copy_mode '{copy_mode}'. Expected 'copy' or 'symlink'.")

    input_root = input_dir.resolve()
    output_root = output_dir.resolve()

    discovered, unlabeled = discover_raw_images(input_root)
    if not discovered:
        raise RuntimeError(f"No labeled images discovered under {input_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    if clean_output:
        for cls_name in CANONICAL_CLASSES:
            cls_dir = output_root / cls_name
            if cls_dir.exists():
                shutil.rmtree(cls_dir)

    class_mapping = build_class_mapping(CANONICAL_CLASSES)
    label_to_id: Dict[str, int] = class_mapping["label_to_id"]  # type: ignore[assignment]

    for cls_name in CANONICAL_CLASSES:
        (output_root / cls_name).mkdir(parents=True, exist_ok=True)

    records: List[IngestedRecord] = []
    seen_names_per_class: Dict[str, set[str]] = {cls_name: set() for cls_name in CANONICAL_CLASSES}
    renamed_files: List[Dict[str, str]] = []
    partition_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()

    for idx, (src_path, label, partition) in enumerate(discovered, start=1):
        target_name, was_renamed = _resolve_unique_filename(
            src_path.name, partition, seen_names_per_class[label]
        )
        dst_path = output_root / label / target_name

        if was_renamed:
            renamed_files.append(
                {
                    "source_path": src_path.relative_to(input_root).as_posix(),
                    "original_filename": src_path.name,
                    "new_filename": target_name,
                    "label": label,
                }
            )

        if copy_mode == "copy":
            shutil.copy2(src_path, dst_path)
        else:
            if dst_path.exists() or dst_path.is_symlink():
                dst_path.unlink()
            dst_path.symlink_to(src_path)

        file_sha256 = compute_file_sha256(src_path)
        file_size = src_path.stat().st_size
        class_code = CLASS_CODES[label]
        image_id = f"{class_code}_{idx:05d}"

        records.append(
            IngestedRecord(
                image_id=image_id,
                filename=target_name,
                label=label,
                class_code=class_code,
                label_id=label_to_id[label],
                original_partition=partition,
                source_path=src_path.relative_to(input_root).as_posix(),
                processed_path=f"{label}/{target_name}",
                file_size_bytes=file_size,
                file_sha256=file_sha256,
            )
        )
        partition_counts[partition] += 1
        class_counts[label] += 1

    # Write manifest.csv
    manifest_path = output_root / "manifest.csv"
    fieldnames = list(IngestedRecord.__dataclass_fields__.keys())
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))

    # Write class_mapping.json
    mapping_path = output_root / "class_mapping.json"
    mapping_path.write_text(json.dumps(class_mapping, indent=2) + "\n", encoding="utf-8")

    metadata: Dict[str, object] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "copy_mode": copy_mode,
        "total_ingested_images": len(records),
        "unlabeled_skipped_count": len(unlabeled),
        "unlabeled_skipped_files": unlabeled,
        "renamed_count": len(renamed_files),
        "renamed_files": renamed_files,
        "class_counts": {cls_name: class_counts.get(cls_name, 0) for cls_name in CANONICAL_CLASSES},
        "original_partition_counts": dict(sorted(partition_counts.items())),
        "manifest_path": "manifest.csv",
        "manifest_sha256": compute_file_sha256(manifest_path),
    }

    metadata_path = output_root / "ingestion_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Ingested %d images across %d classes into %s (unlabeled skipped: %d, renamed: %d).",
        len(records),
        sum(1 for count in class_counts.values() if count > 0),
        output_dir,
        len(unlabeled),
        len(renamed_files),
    )
    return metadata


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Discover, normalize, and register raw NEU-DET surface defect images."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/NEU-DET"),
        help="Path to raw dataset directory (default: data/raw/NEU-DET).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed"),
        help="Destination directory for normalized dataset (default: data/processed).",
    )
    parser.add_argument(
        "--copy-mode",
        choices=["copy", "symlink"],
        default="copy",
        help="Materialize processed images by copy or symlink (default: copy).",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not clean existing canonical class directories before ingestion.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args(argv)
    metadata = ingest_dataset(
        input_dir=args.input,
        output_dir=args.output,
        copy_mode=args.copy_mode,
        clean_output=not args.no_clean,
    )
    print(
        f"Ingestion complete: {metadata['total_ingested_images']} images -> {args.output} "
        f"(classes: {metadata['class_counts']})"
    )


if __name__ == "__main__":
    main()
