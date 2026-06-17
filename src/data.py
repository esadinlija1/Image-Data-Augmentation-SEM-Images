"""SEM defect dataset: capping, splitting, transforms, Dataset."""

import random
import shutil
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_IMAGENET_NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


# ─────────────────────────────────────────────────────────────
# Existing functions (unchanged)
# ─────────────────────────────────────────────────────────────

def create_capped_dataset(
    src_root,
    dst_root,
    max_per_class: int,
    exclude_classes=None,
    seed: int = 0,
    overwrite: bool = False,
) -> dict:
    """
    Copy src_root -> dst_root with each class capped at max_per_class images.
    Classes with fewer images are kept as-is. Classes in exclude_classes
    are skipped entirely.

    Returns dict mapping class_name -> n_copied.
    """
    src_root = Path(src_root)
    dst_root = Path(dst_root)
    exclude = set(exclude_classes or [])

    if not src_root.is_dir():
        raise FileNotFoundError(f"src_root not found: {src_root}")
    if dst_root.exists():
        if overwrite:
            shutil.rmtree(dst_root)
        else:
            raise FileExistsError(
                f"{dst_root} already exists. Pass overwrite=True to replace."
            )
    dst_root.mkdir(parents=True)

    rng = random.Random(seed)
    summary = {}
    for cls_dir in sorted(src_root.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name in exclude:
            continue
        imgs = [p for p in sorted(cls_dir.iterdir()) if p.suffix.lower() in IMG_EXT]
        rng.shuffle(imgs)
        take = imgs[:max_per_class]
        out_dir = dst_root / cls_dir.name
        out_dir.mkdir()
        for p in take:
            shutil.copy2(p, out_dir / p.name)
        summary[cls_dir.name] = len(take)
        print(f"  {cls_dir.name}: {len(imgs)} -> {len(take)}")

    print(f"\nCapped dataset saved: {dst_root}")
    print(f"Total: {sum(summary.values())} images across {len(summary)} classes")
    return summary


def stratified_split(root, test_frac: float, seed: int):
    """
    Stratified per-class train/test split over an ImageFolder-style root.

    Returns
    -------
    train_items : list of (Path, class_idx)
    test_items  : list of (Path, class_idx)
    classes     : sorted list of class names
    per_class   : dict {class_name: {"train": n, "test": n}}
    """
    rng = random.Random(seed)
    train_items, test_items, per_class = [], [], {}
    classes = sorted([d.name for d in Path(root).iterdir() if d.is_dir()])
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    for c in classes:
        imgs = [p for p in sorted((Path(root) / c).iterdir())
                if p.suffix.lower() in IMG_EXT]
        rng.shuffle(imgs)
        n_test = max(1, round(test_frac * len(imgs)))
        n_test = min(n_test, len(imgs) - 1)
        test_items.extend([(p, cls_to_idx[c]) for p in imgs[:n_test]])
        train_items.extend([(p, cls_to_idx[c]) for p in imgs[n_test:]])
        per_class[c] = {"train": len(imgs) - n_test, "test": n_test}
    return train_items, test_items, classes, per_class


class ImgDataset(Dataset):
    """Lazy-loading image dataset over (path, label) tuples."""

    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def build_transforms(img_size: int = 224):
    """ImageNet-normalized train (with flip) and test transforms."""
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*_IMAGENET_NORM),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(*_IMAGENET_NORM),
    ])
    return train_tf, test_tf


# ─────────────────────────────────────────────────────────────
# N-shot protocol
# ─────────────────────────────────────────────────────────────

def nshot_split(
    root,
    N: int,
    seed: int = 0,
    min_test: int = 2,
):
    """
    N-shot train/test split over an ImageFolder-style root.

    For each class:
        n_train = min(N, total - min_test)   # saturates for small classes
        n_test  = total - n_train            # everything else goes to test

    A class is "saturated" when it has fewer than N + min_test images, so it
    cannot supply the full N for training without dropping below min_test in
    the test set. In that case all but min_test images go to training.

    Parameters
    ----------
    root     : ImageFolder-style root directory
    N        : target number of training images per class
    seed     : shuffle seed (controls which images are picked)
    min_test : minimum images reserved per class for test (default 2)

    Returns
    -------
    train_items : list of (Path, class_idx)
    test_items  : list of (Path, class_idx)
    classes     : sorted list of class names
    cls_to_idx  : dict {class_name: int}
    split_info  : dict {class_name: {total, train, test, saturated}}
    """
    rng = random.Random(seed)
    classes    = sorted([d.name for d in Path(root).iterdir() if d.is_dir()])
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    train_items, test_items, split_info = [], [], {}

    for c in classes:
        imgs = [p for p in sorted((Path(root) / c).iterdir())
                if p.suffix.lower() in IMG_EXT]
        rng.shuffle(imgs)

        n_train = min(N, len(imgs) - min_test)
        n_train = max(1, n_train)            # always at least 1 for training
        n_test  = len(imgs) - n_train

        train_items.extend([(p, cls_to_idx[c]) for p in imgs[:n_train]])
        test_items.extend( [(p, cls_to_idx[c]) for p in imgs[n_train:]])

        split_info[c] = {
            "total":     len(imgs),
            "train":     n_train,
            "test":      n_test,
            "saturated": n_train < N,
        }

    return train_items, test_items, classes, cls_to_idx, split_info


def save_nshot_split(
    train_items,
    test_items,
    cls_to_idx,
    dst_root,
    overwrite: bool = False,
) -> dict:
    """
    Save an N-shot split to disk as a two-folder ImageFolder structure:

        dst_root/
            train/
                <class>/<image>...
            test/
                <class>/<image>...

    Real image files are copied (not symlinked), so the saved split is
    self-contained and can be reused or pushed to Drive.

    Parameters
    ----------
    train_items : list of (Path, class_idx)
    test_items  : list of (Path, class_idx)
    cls_to_idx  : dict {class_name: int}  (used to map idx back to class name)
    dst_root    : destination root directory
    overwrite   : if True, wipe dst_root first

    Returns
    -------
    summary : dict {split: {class_name: n_images}}
    """
    dst_root = Path(dst_root)
    idx_to_cls = {v: k for k, v in cls_to_idx.items()}

    if dst_root.exists():
        if overwrite:
            shutil.rmtree(dst_root)
        else:
            raise FileExistsError(
                f"{dst_root} already exists. Pass overwrite=True to replace."
            )

    summary = {"train": {}, "test": {}}

    for split_name, items in [("train", train_items), ("test", test_items)]:
        for path, label in items:
            cls = idx_to_cls[label]
            out_dir = dst_root / split_name / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, out_dir / Path(path).name)
            summary[split_name][cls] = summary[split_name].get(cls, 0) + 1

    n_train = sum(summary["train"].values())
    n_test  = sum(summary["test"].values())
    print(f"N-shot split saved: {dst_root}")
    print(f"  train: {n_train} images | per-class: {summary['train']}")
    print(f"  test:  {n_test} images | per-class: {summary['test']}")
    return summary