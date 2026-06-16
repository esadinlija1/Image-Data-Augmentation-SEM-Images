"""Model construction, training loop, evaluation."""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.models import (
    EfficientNet_B0_Weights, efficientnet_b0,
    ResNet50_Weights, resnet50,
)

from .data import IMG_EXT, ImgDataset, build_transforms, stratified_split
from .utils import set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



def build_model(
    num_classes: int,
    arch: str = "efficientnet_b0",
    pretrained: bool = True,
) -> nn.Module:
    
    if arch == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = efficientnet_b0(weights=weights)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        m = resnet50(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch: {arch}")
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


def evaluate_full(model, loader, classes, topk=(1, 5)):
    from sklearn.metrics import (
        f1_score, recall_score, precision_score,
        matthews_corrcoef, cohen_kappa_score, confusion_matrix,
    )

    num_classes = len(classes)
    max_k = min(max(topk), num_classes)   # can't ask for top-5 with <5 classes

    model.eval()
    all_preds, all_labels = [], []
    topk_correct = {k: 0 for k in topk}
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            # top-1 prediction for the sklearn metrics
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            # top-k accuracy
            _, topk_idx = logits.topk(max_k, dim=1)   # (B, max_k)
            correct = topk_idx.eq(y.unsqueeze(1))      # (B, max_k)
            for k in topk:
                kk = min(k, num_classes)
                topk_correct[k] += correct[:, :kk].any(dim=1).sum().item()
            total += y.size(0)

    p = np.array(all_preds)
    t = np.array(all_labels)
    labels = list(range(num_classes))

    out = {
        "classes": classes,
        # ── survey metrics ──
        "top1_acc": float(topk_correct[1] / max(total, 1)),
    }
    if 5 in topk:
        out["top5_acc"] = float(topk_correct[5] / max(total, 1))

    out.update({
        # ── small-class extension ──
        "macro_f1":     float(f1_score(t, p, average="macro", labels=labels, zero_division=0)),
        "macro_recall": float(recall_score(t, p, average="macro", labels=labels, zero_division=0)),
        "macro_prec":   float(precision_score(t, p, average="macro", labels=labels, zero_division=0)),
        "mcc":          float(matthews_corrcoef(t, p)),
        "kappa":        float(cohen_kappa_score(t, p)),
        "per_class_f1":     {c: float(v) for c, v in
                             zip(classes, f1_score(t, p, average=None, labels=labels, zero_division=0))},
        "per_class_recall": {c: float(v) for c, v in
                             zip(classes, recall_score(t, p, average=None, labels=labels, zero_division=0))},
        "per_class_prec":   {c: float(v) for c, v in
                             zip(classes, precision_score(t, p, average=None, labels=labels, zero_division=0))},
        "confusion_matrix": confusion_matrix(t, p, labels=labels).tolist(),
    })
    return out


# ─────────────────────────────────────────────────────────────
# Existing: train + eval with internal stratified split
# ─────────────────────────────────────────────────────────────

def train_eval_on_dataset(
    dataset_root,
    arch: str = "efficientnet_b0",
    pretrained: bool = True,
    test_frac: float = 0.25,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    img_size: int = 224,
    n_seeds: int = 3,
    verbose: bool = True,
) -> dict:
    """
    Train on a single-folder ImageFolder dataset using an INTERNAL stratified
    split (test_frac). Runs n_seeds times. Use this when you do NOT already
    have separate train/ and test/ folders.
    """
    train_tf, test_tf = build_transforms(img_size)
    macros, micros, pcs = [], [], []
    per_class_meta, classes = None, None

    if verbose:
        mode = "pretrained" if pretrained else "from scratch"
        print(f"Dataset: {dataset_root}")
        print(f"Model: {arch} ({mode}) | Device: {DEVICE} | "
              f"epochs={epochs} | seeds={n_seeds} | test_frac={test_frac}\n")

    for seed in range(n_seeds):
        set_seed(seed)
        train_items, test_items, classes, per_class_meta = stratified_split(
            dataset_root, test_frac, seed
        )
        train_loader = DataLoader(ImgDataset(train_items, train_tf),
                                  batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(ImgDataset(test_items, test_tf),
                                 batch_size=batch_size, shuffle=False)
        model = build_model(len(classes), arch=arch, pretrained=pretrained)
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
        print(f"\nMacro acc: {result['macro_acc_mean']:.3f} "
              f"± {result['macro_acc_std']:.3f}")
        print(f"Micro acc: {result['micro_acc_mean']:.3f} "
              f"± {result['micro_acc_std']:.3f}")

    return result


# ─────────────────────────────────────────────────────────────
# N-shot: train + eval on explicit train/ and test/ folders
# ─────────────────────────────────────────────────────────────

def _load_imagefolder_items(folder, cls_to_idx):
    """Load (Path, class_idx) tuples from an ImageFolder-style directory."""
    items = []
    for c, idx in cls_to_idx.items():
        cls_dir = Path(folder) / c
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in IMG_EXT:
                items.append((p, idx))
    return items


def train_eval_split(
    train_root,
    test_root,
    arch: str = "efficientnet_b0",
    pretrained: bool = True,
    train_transform=None,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    img_size: int = 224,
    n_seeds: int = 3,
    verbose: bool = True,
) -> dict:
    """
    Train on an explicit train/ folder and evaluate on an explicit test/ folder.

    Use this for the N-shot protocol: point at the train/ and test/ subfolders
    produced by save_nshot_split. The test set is fixed; only the training-time
    randomness (init, shuffling, augmentation) varies across seeds.

    Parameters
    ----------
    train_root      : path to train/ folder (ImageFolder layout)
    test_root       : path to test/ folder  (ImageFolder layout)
    arch            : "efficientnet_b0" or "resnet50"
    pretrained      : ImageNet weights (True) or from scratch (False)
    train_transform : optional custom train transform (e.g. geometric aug).
                      If None, uses the standard build_transforms train tf.
                      Test transform is always deterministic.
    n_seeds         : number of independent training runs (different init/order)

    Returns
    -------
    dict with macro/micro/per-class accuracy (mean ± std over seeds),
    plus the full extended metrics (F1, MCC, kappa, confusion matrix) from
    the first seed for reference.
    """
    # classes are defined by the train folder
    classes = sorted([d.name for d in Path(train_root).iterdir() if d.is_dir()])
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    default_train_tf, test_tf = build_transforms(img_size)
    train_tf = train_transform if train_transform is not None else default_train_tf

    train_items = _load_imagefolder_items(train_root, cls_to_idx)
    test_items  = _load_imagefolder_items(test_root,  cls_to_idx)

    if verbose:
        mode = "pretrained" if pretrained else "from scratch"
        aug  = "custom" if train_transform is not None else "standard"
        print(f"Train: {train_root}")
        print(f"Test:  {test_root}")
        print(f"Model: {arch} ({mode}) | aug={aug} | Device: {DEVICE} | "
              f"epochs={epochs} | seeds={n_seeds}")
        print(f"n_train={len(train_items)} | n_test={len(test_items)} | "
              f"classes={classes}\n")

    macros, micros, pcs = [], [], []
    full_metrics_first = None

    for seed in range(n_seeds):
        set_seed(seed)
        train_loader = DataLoader(ImgDataset(train_items, train_tf),
                                  batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(ImgDataset(test_items, test_tf),
                                 batch_size=batch_size, shuffle=False)
        model = build_model(len(classes), arch=arch, pretrained=pretrained)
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
        if seed == 0:
            full_metrics_first = evaluate_full(model, test_loader, classes)

        if verbose:
            pc_str = "[" + " ".join(f"{x:.2f}" for x in pc) + "]"
            print(f"  seed={seed}  macro={macro:.3f}  micro={micro:.3f}  "
                  f"per_class={pc_str}")

    macros = np.array(macros); micros = np.array(micros); pcs = np.stack(pcs)
    result = {
        "classes": classes,
        "n_train": len(train_items),
        "n_test":  len(test_items),
        "macro_acc_mean": float(macros.mean()),
        "macro_acc_std":  float(macros.std()),
        "micro_acc_mean": float(micros.mean()),
        "micro_acc_std":  float(micros.std()),
        "per_class_acc_mean": {c: float(pcs[:, i].mean()) for i, c in enumerate(classes)},
        "per_class_acc_std":  {c: float(pcs[:, i].std())  for i, c in enumerate(classes)},
        "raw_macros": macros.tolist(),
        "raw_micros": micros.tolist(),
        # extended metrics from seed 0 (F1, MCC, kappa, confusion matrix)
        "full_metrics_seed0": full_metrics_first,
    }

    if verbose:
        fm = full_metrics_first
        top5 = f"  |  Top-5: {fm['top5_acc']:.3f}" if "top5_acc" in fm else ""
        print(f"\nTop-1 acc: {fm['top1_acc']:.3f}{top5}  (seed 0, survey metric)")
        print(f"Macro acc: {result['macro_acc_mean']:.3f} "
              f"± {result['macro_acc_std']:.3f}")
        print(f"Macro F1:  {fm['macro_f1']:.3f}  |  MCC: {fm['mcc']:.3f}  "
              f"|  Kappa: {fm['kappa']:.3f}  (seed 0)")
        print("Per-class recall (seed 0):")
        for c in classes:
            print(f"  {c}: {fm['per_class_recall'][c]:.3f}")

    return result


def run_nshot_sweep(
    splits_root,
    N_shots,
    seed_label: int = 1,
    arch: str = "efficientnet_b0",
    pretrained: bool = True,
    train_transform=None,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    n_seeds: int = 3,
) -> dict:
    """
    Run train_eval_split across all N values, reading the saved splits.

    Expects the layout produced by save_nshot_split:
        splits_root/N{N}_seed{seed_label}/train/
        splits_root/N{N}_seed{seed_label}/test/

    Parameters
    ----------
    splits_root : directory containing N{N}_seed{seed_label} subdirs
    N_shots     : list of N values to sweep
    seed_label  : the seed used when SAVING splits (folder name suffix)
    train_transform : optional custom train transform (geometric aug etc.)
    n_seeds     : training-time seeds per N (init/order variation)

    Returns
    -------
    dict {N: result_dict}
    """
    results = {}
    for N in N_shots:
        print(f"\n{'='*60}\nN = {N}\n{'='*60}")
        split_dir = Path(splits_root) / f"N{N}_seed{seed_label}"
        results[N] = train_eval_split(
            train_root=split_dir / "train",
            test_root=split_dir / "test",
            arch=arch,
            pretrained=pretrained,
            train_transform=train_transform,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            n_seeds=n_seeds,
        )

    # summary
    print("\n" + "=" * 70)
    print(f"{'N':>4} {'n_train':>8} {'top1':>7} {'top5':>7} "
          f"{'macro_f1':>9} {'mcc':>7}")
    print("-" * 70)
    for N in N_shots:
        r = results[N]
        fm = r["full_metrics_seed0"]
        top5 = fm.get("top5_acc", float("nan"))
        print(f"{N:>4} {r['n_train']:>8} {fm['top1_acc']:>7.3f} "
              f"{top5:>7.3f} {fm['macro_f1']:>9.3f} {fm['mcc']:>7.3f}")
    return results