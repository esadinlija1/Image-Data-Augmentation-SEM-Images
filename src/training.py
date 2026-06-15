"""Model construction, training loop, evaluation."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .data import ImgDataset, build_transforms, stratified_split
from .utils import set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(num_classes: int) -> nn.Module:
    """EfficientNet-B0 pretrained on ImageNet, with classifier head replaced."""
    m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m.to(DEVICE)


def evaluate(model, loader, num_classes: int):
    """Returns (macro_acc, micro_acc, per_class_acc as np.ndarray)."""
    model.eval()
    correct = np.zeros(num_classes, dtype=int)
    total = np.zeros(num_classes, dtype=int)
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x).argmax(1)
            for c in range(num_classes):
                mask = (y == c)
                total[c] += mask.sum().item()
                correct[c] += ((pred == y) & mask).sum().item()
    per_class = correct / np.maximum(total, 1)
    macro = float(per_class.mean())
    micro = float(correct.sum() / max(total.sum(), 1))
    return macro, micro, per_class


def train_eval_on_dataset(
    dataset_root,
    test_frac: float = 0.25,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    img_size: int = 224,
    n_seeds: int = 3,
    verbose: bool = True,
) -> dict:
    """
    Train EfficientNet-B0 on a (capped) dataset and report downstream metrics.

    Stratified train/test split is done per-class with `test_frac`. Runs
    `n_seeds` times with different splits to estimate noise. Returns a dict
    of metrics; also prints summary if `verbose=True`.
    """
    train_tf, test_tf = build_transforms(img_size)
    macros, micros, pcs = [], [], []
    per_class_meta, classes = None, None

    if verbose:
        print(f"Dataset: {dataset_root}")
        print(f"Device: {DEVICE} | epochs={epochs} | seeds={n_seeds} | "
              f"test_frac={test_frac}\n")

    for seed in range(n_seeds):
        set_seed(seed)
        train_items, test_items, classes, per_class_meta = stratified_split(
            dataset_root, test_frac, seed
        )
        train_loader = DataLoader(ImgDataset(train_items, train_tf),
                                  batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(ImgDataset(test_items, test_tf),
                                 batch_size=batch_size, shuffle=False)
        model = build_model(len(classes))
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        crit = nn.CrossEntropyLoss()
        for _ in range(epochs):
            model.train()
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                crit(model(x), y).backward()
                opt.step()
        macro, micro, pc = evaluate(model, test_loader, len(classes))
        macros.append(macro); micros.append(micro); pcs.append(pc)
        if verbose:
            pc_str = "[" + " ".join(f"{x:.2f}" for x in pc) + "]"
            print(f"  seed={seed}  macro={macro:.3f}  micro={micro:.3f}  "
                  f"per_class={pc_str}")

    macros = np.array(macros); micros = np.array(micros); pcs = np.stack(pcs)
    result = {
        "classes": classes,
        "split_per_class": per_class_meta,
        "n_train": sum(v["train"] for v in per_class_meta.values()),
        "n_test": sum(v["test"] for v in per_class_meta.values()),
        "macro_acc_mean": float(macros.mean()),
        "macro_acc_std":  float(macros.std()),
        "micro_acc_mean": float(micros.mean()),
        "micro_acc_std":  float(micros.std()),
        "per_class_acc_mean": {c: float(pcs[:, i].mean()) for i, c in enumerate(classes)},
        "per_class_acc_std":  {c: float(pcs[:, i].std())  for i, c in enumerate(classes)},
        "raw_macros": macros.tolist(),
        "raw_micros": micros.tolist(),
    }

    if verbose:
        print(f"\nSplit per class (last seed): {per_class_meta}")
        print(f"Train total: {result['n_train']}   Test total: {result['n_test']}")
        print(f"Macro acc: {result['macro_acc_mean']:.3f} "
              f"± {result['macro_acc_std']:.3f}")
        print(f"Micro acc: {result['micro_acc_mean']:.3f} "
              f"± {result['micro_acc_std']:.3f}")
        print("Per-class macro:")
        for c in classes:
            print(f"  {c}: {result['per_class_acc_mean'][c]:.3f} "
                  f"± {result['per_class_acc_std'][c]:.3f}")

    return result
