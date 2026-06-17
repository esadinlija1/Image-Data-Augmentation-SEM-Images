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


# ─────────────────────────────────────────────────────────────
# Model construction
# ─────────────────────────────────────────────────────────────

def build_model(
    num_classes: int,
    arch: str = "efficientnet_b0",
    pretrained: bool = True,
) -> nn.Module:
    """
    Build a classifier with the final layer replaced for `num_classes`.

    Parameters
    ----------
    num_classes : number of output classes
    arch        : "efficientnet_b0" or "resnet50"
    pretrained  : if True, load ImageNet weights (transfer learning);
                  if False, random initialization (train from scratch)
    """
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


# ─────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────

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


def evaluate_full(model, loader, classes):
    """
    Evaluation aligned with the UniDiffDA survey (Li et al. 2026) plus an
    extension for small / imbalanced classes.

    Survey metric:
        - Top-1 accuracy (the survey's primary metric; equals micro accuracy)

    Small-class extension (needed here because our classes are imbalanced,
    unlike the balanced N-per-class subsets in the survey):
        - macro F1 / precision / recall  (each class weighted equally)
        - MCC, Cohen's kappa             (robust single-number imbalance metrics)
        - per-class F1 / recall / precision
        - confusion matrix

    Top-5 is intentionally omitted: with only a handful of classes it is
    always 1.0 and therefore uninformative.

    Requires scikit-learn (preinstalled in Colab).
    """
    from sklearn.metrics import (
        f1_score, recall_score, precision_score,
        matthews_corrcoef, cohen_kappa_score, confusion_matrix,
    )

    num_classes = len(classes)

    model.eval()
    all_preds, all_labels = [], []
    top1_correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            pred = logits.argmax(1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            top1_correct += (pred == y).sum().item()
            total += y.size(0)

    p = np.array(all_preds)
    t = np.array(all_labels)
    labels = list(range(num_classes))

    out = {
        "classes": classes,
        # ── survey metric ──
        "top1_acc": float(top1_correct / max(total, 1)),
    }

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
    dict with:
      - aggregated scalar metrics over seeds, each as <metric>_mean / <metric>_std:
        top1_acc, macro_f1, macro_recall, macro_prec, mcc, kappa
      - per_class: {recall|f1|prec: {class: {mean, std}}}
      - per_seed:  list of full evaluate_full dicts (one per seed)
      - confusion_matrix_sum: confusion matrix summed over seeds
      - classes, n_train, n_test, n_seeds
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

    # accumulate full per-seed metrics
    per_seed = []   # list of dicts from evaluate_full, one per seed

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

        fm = evaluate_full(model, test_loader, classes)
        per_seed.append(fm)

        if verbose:
            pcr = "[" + " ".join(f"{fm['per_class_recall'][c]:.2f}"
                                 for c in classes) + "]"
            print(f"  seed={seed}  top1={fm['top1_acc']:.3f}  "
                  f"macroF1={fm['macro_f1']:.3f}  mcc={fm['mcc']:.3f}  "
                  f"kappa={fm['kappa']:.3f}  recall={pcr}")

    # ── aggregate every scalar metric across seeds (mean ± std) ──
    scalar_keys = ["top1_acc", "macro_f1", "macro_recall", "macro_prec",
                   "mcc", "kappa"]

    agg = {}
    for k in scalar_keys:
        vals = np.array([fm[k] for fm in per_seed])
        agg[k + "_mean"] = float(vals.mean())
        agg[k + "_std"]  = float(vals.std())

    # per-class recall / f1 / precision aggregated across seeds
    per_class_agg = {"recall": {}, "f1": {}, "prec": {}}
    src_keys = {"recall": "per_class_recall",
                "f1": "per_class_f1",
                "prec": "per_class_prec"}
    for short, full_key in src_keys.items():
        for c in classes:
            vals = np.array([fm[full_key][c] for fm in per_seed])
            per_class_agg[short][c] = {
                "mean": float(vals.mean()),
                "std":  float(vals.std()),
            }

    # summed confusion matrix across seeds (useful for inspection)
    cm_sum = np.sum([np.array(fm["confusion_matrix"]) for fm in per_seed],
                    axis=0).tolist()

    result = {
        "classes": classes,
        "n_train": len(train_items),
        "n_test":  len(test_items),
        "n_seeds": n_seeds,
        # aggregated scalar metrics (mean ± std over seeds)
        **agg,
        # aggregated per-class metrics
        "per_class": per_class_agg,
        # raw per-seed dicts (for custom analysis / plotting)
        "per_seed": per_seed,
        # confusion matrix summed over seeds
        "confusion_matrix_sum": cm_sum,
    }

    if verbose:
        print(f"\n--- AGGREGATED over {n_seeds} seeds (mean ± std) ---")
        print(f"Top-1:    {agg['top1_acc_mean']:.3f} "
              f"± {agg['top1_acc_std']:.3f}")
        print(f"Macro F1: {agg['macro_f1_mean']:.3f} "
              f"± {agg['macro_f1_std']:.3f}")
        print(f"MCC:      {agg['mcc_mean']:.3f} ± {agg['mcc_std']:.3f}")
        print(f"Kappa:    {agg['kappa_mean']:.3f} ± {agg['kappa_std']:.3f}")
        print("Per-class recall (mean ± std):")
        for c in classes:
            pc = per_class_agg["recall"][c]
            print(f"  {c}: {pc['mean']:.3f} ± {pc['std']:.3f}")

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

    # summary (mean ± std over seeds)
    print("\n" + "=" * 78)
    print(f"{'N':>4} {'n_train':>8}   {'top1':>13}   {'macro_f1':>13}   {'mcc':>13}")
    print("-" * 78)
    for N in N_shots:
        r = results[N]
        print(f"{N:>4} {r['n_train']:>8}   "
              f"{r['top1_acc_mean']:.3f}±{r['top1_acc_std']:.3f}   "
              f"{r['macro_f1_mean']:.3f}±{r['macro_f1_std']:.3f}   "
              f"{r['mcc_mean']:.3f}±{r['mcc_std']:.3f}")
    return results


# ─────────────────────────────────────────────────────────────
# Augmented N-shot: train on real + synthetic, eval on real test
# ─────────────────────────────────────────────────────────────

def train_eval_augmented(
    train_root,
    synthetic_root,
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
    Train on real N-shot images PLUS saved synthetic images, evaluate on the
    fixed real test set. This is the augmented counterpart of train_eval_split.

    Real images come from train_root/<class>/, synthetic from
    synthetic_root/<class>/ (as produced by generate_synthetic_for_split).
    Both contribute to training; the test set stays purely real and fixed,
    so augmented and baseline results are directly comparable.

    Parameters mirror train_eval_split, with one extra:
    synthetic_root : path to the method/N/seed synthetic folder.

    Returns the same aggregated-metrics dict as train_eval_split.
    """
    classes = sorted([d.name for d in Path(train_root).iterdir() if d.is_dir()])
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    default_train_tf, test_tf = build_transforms(img_size)
    train_tf = train_transform if train_transform is not None else default_train_tf

    real_items = _load_imagefolder_items(train_root, cls_to_idx)
    syn_items  = _load_imagefolder_items(synthetic_root, cls_to_idx)
    train_items = real_items + syn_items
    test_items  = _load_imagefolder_items(test_root, cls_to_idx)

    if verbose:
        mode = "pretrained" if pretrained else "from scratch"
        print(f"Train (real):      {train_root}")
        print(f"Train (synthetic): {synthetic_root}")
        print(f"Test:              {test_root}")
        print(f"Model: {arch} ({mode}) | Device: {DEVICE} | "
              f"epochs={epochs} | seeds={n_seeds}")
        print(f"n_real={len(real_items)} | n_syn={len(syn_items)} | "
              f"n_train={len(train_items)} | n_test={len(test_items)}")
        print(f"classes={classes}\n")

    per_seed = []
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

        fm = evaluate_full(model, test_loader, classes)
        per_seed.append(fm)
        if verbose:
            pcr = "[" + " ".join(f"{fm['per_class_recall'][c]:.2f}"
                                 for c in classes) + "]"
            print(f"  seed={seed}  top1={fm['top1_acc']:.3f}  "
                  f"macroF1={fm['macro_f1']:.3f}  mcc={fm['mcc']:.3f}  "
                  f"kappa={fm['kappa']:.3f}  recall={pcr}")

    scalar_keys = ["top1_acc", "macro_f1", "macro_recall", "macro_prec",
                   "mcc", "kappa"]
    agg = {}
    for k in scalar_keys:
        vals = np.array([fm[k] for fm in per_seed])
        agg[k + "_mean"] = float(vals.mean())
        agg[k + "_std"]  = float(vals.std())

    per_class_agg = {"recall": {}, "f1": {}, "prec": {}}
    src_keys = {"recall": "per_class_recall", "f1": "per_class_f1",
                "prec": "per_class_prec"}
    for short, full_key in src_keys.items():
        for c in classes:
            vals = np.array([fm[full_key][c] for fm in per_seed])
            per_class_agg[short][c] = {"mean": float(vals.mean()),
                                       "std": float(vals.std())}

    cm_sum = np.sum([np.array(fm["confusion_matrix"]) for fm in per_seed],
                    axis=0).tolist()

    result = {
        "classes": classes,
        "n_real": len(real_items),
        "n_syn": len(syn_items),
        "n_train": len(train_items),
        "n_test": len(test_items),
        "n_seeds": n_seeds,
        **agg,
        "per_class": per_class_agg,
        "per_seed": per_seed,
        "confusion_matrix_sum": cm_sum,
    }

    if verbose:
        print(f"\n--- AGGREGATED over {n_seeds} seeds (mean ± std) ---")
        print(f"Top-1:    {agg['top1_acc_mean']:.3f} ± {agg['top1_acc_std']:.3f}")
        print(f"Macro F1: {agg['macro_f1_mean']:.3f} ± {agg['macro_f1_std']:.3f}")
        print(f"MCC:      {agg['mcc_mean']:.3f} ± {agg['mcc_std']:.3f}")
        print("Per-class recall (mean ± std):")
        for c in classes:
            pc = per_class_agg["recall"][c]
            print(f"  {c}: {pc['mean']:.3f} ± {pc['std']:.3f}")

    return result


def run_augmented_sweep(
    splits_root,
    synthetic_root,
    method: str,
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
    Run train_eval_augmented across all N for a given generation method.

    Reads real splits from splits_root/N{N}_seed{seed_label}/{train,test}
    and synthetic images from synthetic_root/{method}/N{N}_seed{seed_label}/.

    Returns dict {N: result}.
    """
    results = {}
    for N in N_shots:
        print(f"\n{'='*60}\n[{method}] N = {N}\n{'='*60}")
        split_dir = Path(splits_root) / f"N{N}_seed{seed_label}"
        syn_dir   = Path(synthetic_root) / method / f"N{N}_seed{seed_label}"
        results[N] = train_eval_augmented(
            train_root=split_dir / "train",
            synthetic_root=syn_dir,
            test_root=split_dir / "test",
            arch=arch,
            pretrained=pretrained,
            train_transform=train_transform,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            n_seeds=n_seeds,
        )

    print("\n" + "=" * 78)
    print(f"[{method}] summary (mean ± std over seeds)")
    print(f"{'N':>4} {'n_train':>8}   {'top1':>13}   {'macro_f1':>13}   {'mcc':>13}")
    print("-" * 78)
    for N in N_shots:
        r = results[N]
        print(f"{N:>4} {r['n_train']:>8}   "
              f"{r['top1_acc_mean']:.3f}±{r['top1_acc_std']:.3f}   "
              f"{r['macro_f1_mean']:.3f}±{r['macro_f1_std']:.3f}   "
              f"{r['mcc_mean']:.3f}±{r['mcc_std']:.3f}")
    return results