"""Canonical constants for the NEU Surface Defect Database."""

from __future__ import annotations

from typing import Dict, List, Tuple

CANONICAL_CLASSES: Tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)

CLASS_CODES: Dict[str, str] = {
    "crazing": "CR",
    "inclusion": "IN",
    "patches": "PA",
    "pitted_surface": "PS",
    "rolled-in_scale": "RS",
    "scratches": "SC",
}

# Maps common directory/label variants to canonical class names.
LABEL_ALIASES: Dict[str, str] = {
    "crazing": "crazing",
    "cr": "crazing",
    "inclusion": "inclusion",
    "in": "inclusion",
    "patches": "patches",
    "pa": "patches",
    "pitted_surface": "pitted_surface",
    "pitted-surface": "pitted_surface",
    "pitted surface": "pitted_surface",
    "ps": "pitted_surface",
    "rolled-in_scale": "rolled-in_scale",
    "rolled_in_scale": "rolled-in_scale",
    "rolled-in-scale": "rolled-in_scale",
    "rolled in scale": "rolled-in_scale",
    "rs": "rolled-in_scale",
    "scratches": "scratches",
    "sc": "scratches",
}

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
)

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def normalize_label(raw_label: str) -> str | None:
    """Return canonical NEU class name for a raw directory or label string."""
    cleaned = raw_label.strip().lower()
    return LABEL_ALIASES.get(cleaned)


def build_class_mapping(classes: List[str] | Tuple[str, ...] = CANONICAL_CLASSES) -> Dict[str, object]:
    """Build deterministic bidirectional class mapping metadata."""
    ordered = list(classes)
    label_to_id = {label: idx for idx, label in enumerate(ordered)}
    id_to_label = {str(idx): label for idx, label in enumerate(ordered)}
    return {
        "num_classes": len(ordered),
        "classes": ordered,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "class_codes": {label: CLASS_CODES.get(label, label[:2].upper()) for label in ordered},
    }

