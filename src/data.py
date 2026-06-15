"""SEM defect dataset: capping, stratified splitting, transforms, Dataset."""

import random
import shutil
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_IMAGENET_NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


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
