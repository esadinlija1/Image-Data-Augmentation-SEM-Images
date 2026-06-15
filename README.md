# `src/` — SEM Defect Augmentation Thesis · Source Package

Python package containing reusable, notebook-agnostic logic.

Notebooks in `notebooks/` import from here and contain only orchestration
(calling these functions, logging results, plotting). No business logic
lives in notebooks.

---

## File overview

### `utils.py`
Generic helpers with no domain dependency.

| Symbol | Description |
|---|---|
| `set_seed(seed)` | Seeds Python `random`, NumPy, and PyTorch (incl. CUDA) for reproducibility. Call once at the top of every experiment. |

Extend this file with logging wrappers, W&B helpers, path utilities, etc.
as they accumulate. Anything that has no better home and does not belong
to data or training goes here.

---

### `data.py`
Everything related to reading, preparing, and serving the dataset.

| Symbol | Description |
|---|---|
| `IMG_EXT` | Set of accepted image extensions (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`). |
| `create_capped_dataset(src_root, dst_root, max_per_class, ...)` | Copies an ImageFolder-style dataset to `dst_root`, randomly sampling at most `max_per_class` images per class. Classes already below the cap are kept as-is. Accepts `exclude_classes` to drop broken or irrelevant classes. Returns a `{class_name: n_copied}` summary dict. |
| `stratified_split(root, test_frac, seed)` | Stratified per-class train/test split over an ImageFolder root. Guarantees at least 1 sample per class in both splits. Returns `(train_items, test_items, classes, per_class_counts)` where items are `(Path, class_idx)` tuples. |
| `ImgDataset(items, transform)` | Lightweight `torch.utils.data.Dataset` that lazy-loads images from `(Path, label)` tuples. Pass the appropriate transform at construction time. |
| `build_transforms(img_size)` | Returns `(train_tf, test_tf)` — ImageNet-normalised transforms. Train includes random horizontal flip; test is deterministic resize + normalise. |

**Note on `create_capped_dataset` and symlinks:** the capping step builds
a temporary ImageFolder from a CSV-driven flat layout using symlinks
(instant) before calling `create_capped_dataset`, which resolves symlinks
via `shutil.copy2`. The permanent copy on Drive therefore contains real
files, not symlinks.

---

### `training.py`
Model construction, the training loop, and evaluation.

| Symbol | Description |
|---|---|
| `DEVICE` | `"cuda"` if available, otherwise `"cpu"`. Resolved once at import time. |
| `build_model(num_classes)` | Returns EfficientNet-B0 pretrained on ImageNet with the classifier head replaced by a `Linear(1280, num_classes)` layer. Model is moved to `DEVICE`. |
| `evaluate(model, loader, num_classes)` | Runs inference and returns `(macro_acc, micro_acc, per_class_acc)`. **Macro accuracy** (mean of per-class accuracies) is the primary metric because the dataset is heavily class-imbalanced; micro accuracy is reported for completeness. |
| `train_eval_on_dataset(dataset_root, ...)` | End-to-end: stratified split → train EfficientNet-B0 → evaluate. Runs `n_seeds` times with different splits to estimate noise from subset selection. Returns a metrics dict (see below). Prints per-seed results and a final summary if `verbose=True`. |

**`train_eval_on_dataset` return dict keys:**

```
classes               list of class names (sorted)
split_per_class       {class: {train: n, test: n}} from the last seed
n_train / n_test      total train and test counts (last seed)
macro_acc_mean        mean macro accuracy across seeds  ← primary metric
macro_acc_std         std of macro accuracy across seeds
micro_acc_mean / std  same for micro accuracy
per_class_acc_mean    {class: mean per-class acc across seeds}
per_class_acc_std     {class: std of per-class acc across seeds}
raw_macros / micros   list of per-seed values for custom aggregation
```

---

### `__init__.py`
Exposes the public API at the package level so notebooks can use flat
imports without navigating submodules:

```python
from src import (
    create_capped_dataset,
    train_eval_on_dataset,
    build_model,
    evaluate,
    stratified_split,
    ImgDataset,
    build_transforms,
    set_seed,
    DEVICE,
    IMG_EXT,
)
```

---

## Usage in Colab

```python
import sys
from google.colab import drive

drive.mount('/content/drive')

REPO_DIR = '/content/Image-Data-Augmentation-SEM-Images'
# clone or pull the repo first, then:
sys.path.append(REPO_DIR)

from src import create_capped_dataset, train_eval_on_dataset
```

See `notebooks/01_baseline.ipynb` for the full data prep and baseline
evaluation workflow.

---

`transforms.py`). Until then, flat is faster to navigate.
