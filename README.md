# Industrial Vision Intelligence Platform

A CPU-first production computer vision platform for automated steel surface defect classification on the **NEU Surface Defect Database** (6 defect classes, 1,800 images), engineered for constrained hardware (16 GB RAM, CPU-only local development).

---

## Table of Contents

1. [Project Status & Roadmap](#project-status--roadmap)
2. [Repository Structure](#repository-structure)
3. [Data Engineering Architecture (Phase 2)](#data-engineering-architecture-phase-2)
4. [Module-by-Module Implementation Details](#module-by-module-implementation-details)
   - [Constants & Class Mapping (`src/data/constants.py`)](#1-constants--class-mapping-srcdataconstantspy)
   - [Ingestion Pipeline (`src/data/ingestion.py`)](#2-ingestion-pipeline-srcdataingestionpy)
   - [Validation & Quality Reporting (`src/data/validation.py`)](#3-validation--quality-reporting-srcdatavalidationpy)
   - [Leak-Free Stratified Splitting (`src/data/splitting.py`)](#4-leak-free-stratified-splitting-srcdatasplittingpy)
   - [Preprocessing & Augmentations (`src/data/preprocessing.py`)](#5-preprocessing--augmentations-srcdatapreprocessingpy)
   - [PyTorch Dataset & DataLoader (`src/data/dataset.py`)](#6-pytorch-dataset--dataloader-srcdatadatasetpy)
5. [Key Engineering Decisions (Why Things Are Built This Way)](#key-engineering-decisions-why-things-are-built-this-way)
6. [Real NEU-DET Dataset Findings](#real-neu-det-dataset-findings)
7. [Running the Pipeline & Tests](#running-the-pipeline--tests)
8. [Generated Artifacts Reference](#generated-artifacts-reference)

---

## Project Status & Roadmap

| Phase | Scope | Status |
|---|---|---|
| Phase 1 | Environment & project foundations (WSL2, Python venv, PyTorch CPU, deps) | Done |
| Phase 2 | Data engineering (ingestion, validation, leak-free splitting, PyTorch loading, tests) | Done |
| Phase 3 | Model development (Custom CNN, ResNet-18, MobileNetV3-Small, MLflow) | Next |
| Phase 4 | Evaluation, calibration & selective abstention | Planned |
| Phase 5 | ONNX export, INT8 quantization & CPU benchmarking | Planned |
| Phase 6 | FastAPI serving & PostgreSQL persistence | Planned |
| Phase 7 | Docker, Prometheus, Grafana & structured logging | Planned |
| Phase 8 | GitHub Actions CI/CD & Cloud Run staging deployment | Planned |

---

## Repository Structure

```text
industrial-vision-platform/
├── configs/
│   ├── data.yaml                # Data pipeline paths, split ratios, preprocessing & loader defaults
│   └── training.yaml            # Training hyperparameters & MLflow config (for Phase 3+)
├── data/
│   ├── raw/NEU-DET/             # Untouched raw dataset (gitignored)
│   ├── processed/               # Normalized class folders + manifest.csv (gitignored)
│   └── splits/                  # Frozen deterministic CSV splits + checksums (tracked)
│       ├── train.csv            # 1,260 samples (210 per class)
│       ├── val.csv              # 270 samples (45 per class)
│       ├── test.csv             # 270 samples (45 per class) — untouched until final eval
│       ├── all_splits.csv       # Combined view of all 3 splits
│       ├── class_mapping.json   # Canonical label <-> integer ID mapping
│       └── split_summary.json   # Seed, duplicate placement log, leakage checks, SHA-256 hashes
├── reports/
│   └── data_quality.json        # Machine-readable dataset quality & split verification report
├── src/
│   ├── common/                  # Shared cross-module utilities
│   └── data/
│       ├── constants.py         # Canonical classes, codes, aliases, ImageNet stats
│       ├── ingestion.py         # Raw discovery, normalization, provenance manifest
│       ├── validation.py        # Integrity, duplicate, dimension & split leakage checks
│       ├── splitting.py         # Deterministic, group-aware stratified 70/15/15 splitter
│       ├── preprocessing.py     # PyTorch transforms + NumPy parity helper + stats
│       └── dataset.py           # Lazy-loading PyTorch Dataset & CPU DataLoader factory
├── tests/
│   └── unit/
│       └── test_data_pipeline.py # End-to-end synthetic & real-artifact pytest suite
├── pyproject.toml               # Project metadata & pytest pythonpath configuration
├── requirements.txt             # Top-level dependencies
└── requirements-lock.txt        # Frozen environment lockfile
```

---

## Data Engineering Architecture (Phase 2)

The Phase 2 pipeline separates **raw storage**, **normalized storage**, **quality validation**, **frozen split definitions**, and **lazy runtime loading** into independent, deterministic stages:

```mermaid
flowchart LR
    RAW["data/raw/NEU-DET<br/>(Untouched archive)"] --> ING["src/data/ingestion.py<br/>Discover, normalize, hash"]
    ING --> PROC["data/processed/<br/>class folders + manifest.csv"]
    PROC --> VAL["src/data/validation.py<br/>Corrupt, duplicate, dimension checks"]
    PROC --> SPL["src/data/splitting.py<br/>Group-aware stratified 70/15/15"]
    VAL --> REP["reports/data_quality.json"]
    SPL --> CSV["data/splits/<br/>train/val/test.csv + checksums"]
    CSV --> VAL
    CSV --> DS["src/data/dataset.py<br/>Lazy NEUDefectDataset + DataLoaders"]
    PREP["src/data/preprocessing.py<br/>Resize, augment, normalize"] --> DS
```

Every stage is runnable as a standalone CLI module (`python -m src.data.<module>`) and produces auditable JSON/CSV artifacts so downstream training runs can verify exact dataset and split provenance.

---

## Module-by-Module Implementation Details

### 1. Constants & Class Mapping (`src/data/constants.py`)

Defines the single source of truth for NEU defect labels so every downstream module (ingestion, validation, splitting, training, ONNX inference, and FastAPI) uses identical class ordering and IDs.

- **`CANONICAL_CLASSES`** (ordered deterministically `0..5`):
  | `label_id` | Canonical Label | Short Code (`CLASS_CODES`) |
  |---:|---|---|
  | 0 | `crazing` | `CR` |
  | 1 | `inclusion` | `IN` |
  | 2 | `patches` | `PA` |
  | 3 | `pitted_surface` | `PS` |
  | 4 | `rolled-in_scale` | `RS` |
  | 5 | `scratches` | `SC` |
- **`LABEL_ALIASES` & `normalize_label()`**: Normalizes common folder/label variants (e.g., `rolled_in_scale`, `pitted-surface`, or short codes like `CR`) to canonical names without manual renaming.
- **`IMAGENET_MEAN` / `IMAGENET_STD`**: `(0.485, 0.456, 0.406)` and `(0.229, 0.224, 0.225)` for pretrained CNN backbones (ResNet-18, MobileNetV3-Small).
- **`build_class_mapping()`**: Emits the JSON structure stored in `class_mapping.json` (`num_classes`, `classes`, `label_to_id`, `id_to_label`, `class_codes`).

---

### 2. Ingestion Pipeline (`src/data/ingestion.py`)

**Problem solved:** Downloaded NEU-DET archives (e.g., from Kaggle) often come pre-split into `train/images/<class>/` and `validation/images/<class>/` alongside Pascal VOC `annotations/*.xml` files, rather than a flat 6-folder layout. Manually moving files loses provenance and makes experiments non-reproducible.

**How it works:**
1. **`discover_raw_images(input_root)`** recursively scans for supported image extensions (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`), automatically skips `annotations/` directories, infers canonical labels from parent folders, and records any upstream partition (`train`, `validation`, or `none`).
2. **Deterministic sorting**: Images are sorted by `(canonical_label, filename, source_path)` before assigning sequential IDs (`CR_00001`, `IN_00301`, etc.), guaranteeing identical manifests across runs.
3. **Collision protection (`_resolve_unique_filename`)**: If two partitions ever contain identical filenames in the same class, the second file is deterministically prefixed rather than overwritten, and the rename is logged in `ingestion_metadata.json`.
4. **Materialization**: Copies (default `--copy-mode copy`) or symlinks (`--copy-mode symlink`) images into `data/processed/<class>/<filename>`.
5. **Provenance outputs**:
   - `data/processed/manifest.csv`: One row per image with `image_id`, `filename`, `label`, `class_code`, `label_id`, `original_partition`, `source_path`, `processed_path`, `file_size_bytes`, `file_sha256`.
   - `data/processed/class_mapping.json`: Canonical class-to-ID map.
   - `data/processed/ingestion_metadata.json`: Counts per class, upstream partition counts, skipped/renamed file logs, and SHA-256 of `manifest.csv`.

---

### 3. Validation & Quality Reporting (`src/data/validation.py`)

**Problem solved:** Catching silent data bugs (truncated JPEGs, mislabeled/unregistered files, inconsistent resolutions, exact duplicates, or cross-split leakage) *before* model training.

**How it works:**
1. **Manifest & disk reconciliation (`_load_records_from_processed`)**: Loads `manifest.csv` (or falls back to scanning folders if no manifest exists) and cross-checks against all image files on disk to catch:
   - Missing files referenced in the manifest.
   - Unregistered files present on disk but missing from the manifest.
   - Rows with missing or invalid class labels.
2. **Two-stage image integrity check (`inspect_image_file`)**:
   - First runs `PIL.Image.verify()` to detect corrupt headers/bitstreams.
   - Re-opens and decodes pixels to `RGB` via `np.asarray(...)` to catch truncation errors that `verify()` alone can miss.
   - Checks whether `R == G == B` (`is_grayscale_rgb`) so we know when 3-channel RGB images carry single-channel grayscale intensity data.
3. **Dual-level duplicate detection**:
   - **File-level SHA-256 (`file_sha256`)**: Detects byte-for-byte identical files.
   - **Pixel-level SHA-256 (`compute_pixel_sha256`)**: Hashes decoded RGB pixel arrays + shape + dtype, catching duplicates even if JPEG metadata/EXIF differs.
   - Flags `cross_class_conflict: true` if identical pixels ever appear under two different labels.
4. **Split integrity check (`analyze_split_distribution`)**: When `--splits data/splits` is passed (or updated from `splitting.py`), verifies exact per-split & per-class counts and asserts **zero overlap** across `(train, val, test)` on `processed_path`, `image_id`, and `pixel_sha256`.
5. **Status classification**:
   - `"passed"` — zero errors and zero duplicates.
   - `"passed_with_warnings"` — zero fatal errors, but non-conflicting same-class duplicates exist (documented so `splitting.py` keeps them leak-free).
   - `"failed"` — any corrupt file, missing label, missing/unregistered file, cross-class duplicate conflict, or cross-split leakage.

---

### 4. Leak-Free Stratified Splitting (`src/data/splitting.py`)

**Problem solved:** A naive random stratified split (`train_test_split`) does not know about exact duplicates. In NEU-DET, `patches_101.jpg` and `patches_105.jpg` are pixel-identical — a naive split has a ~42% chance of putting one in `train` and the other in `val`/`test`, silently inflating evaluation metrics through data leakage.

**How it works:**
1. **Corrupt & conflict guards**: Inspects every image, skips any corrupt files (logging them), and raises an error immediately if any `pixel_sha256` maps to multiple different classes.
2. **Per-class pixel-hash grouping**: Inside each class, images are grouped by `pixel_sha256`.
   - `--duplicate-strategy group` (default): Keeps every duplicate group intact as an indivisible unit. Multi-image groups are assigned first to the split with the highest remaining quota (`train`), then singletons are deterministically shuffled using `random.Random(seed)` to fill the remaining exact targets (`210 train / 45 val / 45 test` per class). Result: **100% unique `val` and `test` sets, exact 70/15/15 stratification, and zero leakage**.
   - `--duplicate-strategy drop`: Optionally drops redundant duplicate copies before splitting (useful if you want to compare training with strictly deduplicated training data).
3. **Hard leakage assertions (`_assert_zero_leakage`)**: Before writing a single CSV file, asserts empty set intersections across `(train, val)`, `(train, test)`, and `(val, test)` for `processed_path`, `image_id`, and `pixel_sha256`.
4. **Frozen, verifiable outputs**:
   - Writes `train.csv`, `val.csv`, `test.csv`, `all_splits.csv`, `class_mapping.json`, and `split_summary.json`.
   - Records the SHA-256 digest of every generated CSV in `split_summary.json` so Phase 3 training scripts can verify they are training on the exact same frozen split.
   - Optionally updates `split_distribution` in `reports/data_quality.json` via `--report`.

---

### 5. Preprocessing & Augmentations (`src/data/preprocessing.py`)

**Problem solved:** Ensuring consistent image transforms during PyTorch training/evaluation and guaranteeing **exact numerical parity** later when exporting models to ONNX Runtime (Phase 5) and serving via FastAPI (Phase 6).

**Components:**
- **`PreprocessingConfig`**: Frozen dataclass holding `image_size=224`, `mean=IMAGENET_MEAN`, `std=IMAGENET_STD`, `augment_train=True`, flip probabilities (`0.5`), and mild brightness/contrast jitter (`0.15`).
- **`get_train_transforms(config)`**:
  1. `Resize((image_size, image_size), BILINEAR)`
  2. `RandomHorizontalFlip(p=0.5)` and `RandomVerticalFlip(p=0.5)` — valid for steel strip surface inspection because defects remain the same class under horizontal/vertical flips.
  3. `ColorJitter(brightness=0.15, contrast=0.15)` — simulates mild factory lighting variation without distorting defect texture.
  4. `ToTensor()` + `Normalize(mean, std)`.
  - *Note:* Deliberately avoids aggressive `RandomResizedCrop`, which can crop out localized defects like small inclusions or thin scratches.
- **`get_eval_transforms(config)`**: Deterministic `Resize` -> `ToTensor` -> `Normalize` with zero randomness.
- **`preprocess_pil_image(image, ...)`**: Pure PIL + NumPy implementation returning a contiguous `(3, H, W)` `float32` array that matches `get_eval_transforms` within `1e-5` (verified by unit tests). Reused directly by ONNX inference without requiring `torchvision`.
- **`compute_channel_statistics(split_csv, data_root)`**: Streaming (one image at a time, constant RAM) RGB mean/std computation intended strictly for `train.csv`.

---

### 6. PyTorch Dataset & DataLoader (`src/data/dataset.py`)

**Problem solved:** Loading batches reliably on 16 GB RAM CPU-only hardware without memory spikes or non-deterministic epoch ordering.

**Components:**
- **`NEUDefectDataset(torch.utils.data.Dataset)`**:
  - Reads only lightweight string metadata from a split CSV into memory (`processed_path`, `label`, `label_id`, `image_id`, `split`).
  - Opens and decodes each image lazily inside `__getitem__` — **never caches all decoded images in RAM**.
  - Exposes `.classes`, `.class_to_idx`, `.idx_to_class`, `.class_counts()`, and `.get_sample_info(index)`.
  - Optional `return_metadata=True` returns `(tensor, label_id, metadata_dict)` for Phase 4 per-image failure analysis and audit logging.
- **`create_dataloaders(...)`**:
  - Builds `{"train": ..., "val": ..., "test": ...}` DataLoaders.
  - Defaults follow the 16 GB RAM CPU rules: `batch_size=16`, `num_workers=0`, `pin_memory=False`.
  - Uses a seeded `torch.Generator().manual_seed(seed)` for `train` shuffling while keeping `val` and `test` unshuffled (`shuffle=False`).
- **Built-in CLI smoke test**: Running `python -m src.data.dataset` loads one batch from each split and asserts finite values, expected shapes, and `float32` dtype.

---

## Key Engineering Decisions (Why Things Are Built This Way)

| Decision | Rationale |
|---|---|
| **Keep `data/raw/NEU-DET` immutable** | Raw data is never modified in place. Re-running ingestion always rebuilds `data/processed` cleanly from scratch. |
| **Pixel-hash group-aware splitting** | Prevents `patches_101.jpg` / `patches_105.jpg` from leaking across train and val/test while preserving exact 210/45/45 class balance. |
| **Freeze splits once (`seed=42`) with SHA-256 checksums** | Custom CNN, ResNet-18, and MobileNetV3-Small must be compared on the exact same validation and test sets; checksums prove nothing drifted. |
| **Lazy disk loading + `num_workers=0` + `batch_size=16`** | Prevents multiprocessing memory duplication on WSL2 with 16 GB RAM and keeps memory usage predictable on CPU. |
| **Shared PIL/NumPy preprocessing parity** | Prevents subtle train/serve skew when moving from PyTorch (`torchvision`) to ONNX Runtime (`numpy`) in Phase 5. |
| **Gitignore raw/processed binaries, track splits & reports** | Keeps the Git repository lightweight while versioning exact split definitions (`data/splits/`) and quality evidence (`reports/data_quality.json`). |

---

## Real NEU-DET Dataset Findings

Running the pipeline on `data/raw/NEU-DET` surfaced these verified dataset characteristics (recorded in `reports/data_quality.json`):

- **Total images:** 1,800 (exact 300 images per class across all 6 classes).
- **Upstream layout:** Nested Kaggle NEU-DET structure (`train/images/<class>`: 240/class; `validation/images/<class>`: 60/class; plus 1,800 XML annotation files ignored for classification).
- **Dimensions & color mode:** 100% `200×200` `RGB`, and all 1,800 images are grayscale textures stored across 3 identical RGB channels (`R == G == B`).
- **Integrity:** 0 corrupted images, 0 missing labels, 0 unregistered files.
- **Exact duplicate discovered:** 1 byte-identical and pixel-identical pair in `patches`:
  - `patches/patches_101.jpg` and `patches/patches_105.jpg`
  - Pixel SHA-256: `23b7c157de2265ecfefe56b7be6d7135d177c766acdd9758ea386ceae79b6de4`
  - Placed together in `train` (`val` and `test` have 0 duplicates and 0 leakage).
- **Frozen split distribution (`seed=42`):**
  - `train.csv`: **1,260** images (210 per class, 70.0%)
  - `val.csv`: **270** images (45 per class, 15.0%)
  - `test.csv`: **270** images (45 per class, 15.0%)

---

## Running the Pipeline & Tests

Activate the virtual environment (or call `.venv/bin/python` directly):

```bash
source .venv/bin/activate
```

### 1. Run the Full Data Engineering Pipeline

```bash
# Step 1: Discover, normalize, and register raw images
python -m src.data.ingestion \
  --input data/raw/NEU-DET \
  --output data/processed

# Step 2: Validate image integrity, dimensions, duplicates, and labels
python -m src.data.validation \
  --input data/processed \
  --report reports/data_quality.json

# Step 3: Create frozen, leak-free stratified splits (and update quality report)
python -m src.data.splitting \
  --input data/processed \
  --output data/splits \
  --seed 42 \
  --report reports/data_quality.json

# Step 4: Smoke-test PyTorch Dataset & DataLoaders (224x224, batch_size=16)
python -m src.data.dataset \
  --splits data/splits \
  --root data/processed
```

### 2. Run the Automated Test Suite

```bash
pytest -v tests/unit/test_data_pipeline.py
```

The 5 unit/integration tests verify:
1. Ingestion on both nested (`train/validation/images/<class>`) and flat (`<class>/`) layouts while ignoring XML files.
2. Validation detection of corrupted files and exact duplicates.
3. Deterministic splitting reproducibility, exact stratification, zero leakage (`group` mode), and duplicate removal (`drop` mode).
4. Numerical parity (`atol=1e-5`) between `torchvision` eval transforms and `preprocess_pil_image`, streaming channel statistics, and `NEUDefectDataset` / `create_dataloaders` shapes and metadata.
5. Integrity of the generated workspace artifacts (`reports/data_quality.json` and `data/splits/*.csv`).

---

## Generated Artifacts Reference

| Artifact | Purpose |
|---|---|
| `data/processed/manifest.csv` | Row-level provenance mapping every processed image back to its raw source path and file SHA-256 |
| `data/processed/ingestion_metadata.json` | Ingestion summary (counts, partitions, skipped/renamed records, manifest checksum) |
| `data/splits/train.csv`, `val.csv`, `test.csv` | Frozen split tables read by `NEUDefectDataset` |
| `data/splits/class_mapping.json` | Bidirectional class name <-> integer ID mapping shared across training & inference |
| `data/splits/split_summary.json` | Split configuration, seed, duplicate placement audit, leakage checks, and CSV SHA-256 hashes |
| `reports/data_quality.json` | Complete data quality report (totals, class counts, dimensions, duplicates, corruption, split distribution, leakage results) |
