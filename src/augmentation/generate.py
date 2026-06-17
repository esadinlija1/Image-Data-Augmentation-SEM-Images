import json
from pathlib import Path

from PIL import Image

from ..data import IMG_EXT


def _list_class_images(train_class_dir):
    return [p for p in sorted(Path(train_class_dir).iterdir())
            if p.suffix.lower() in IMG_EXT]


def generate_synthetic_for_split(
    generator,
    train_root,
    out_root,
    method: str,
    N: int,
    seed: int,
    M_base: int = 5,
    min_test: int = 2,
    class_name_map: dict = None,
    img_format: str = "png",
    overwrite: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Generate synthetic images for one N-shot train folder and save to disk.

    For each class, the number of synthetic images is computed so that
    real + synthetic == N * (1 + M_base):

        n_real = (actual real images in the train folder for this class)
        n_syn  = N * (1 + M_base) - n_real

    The real images are cycled through to produce n_syn synthetic samples
    (each real image is augmented roughly n_syn / n_real times).

    Parameters
    ----------
    generator      : object with .generate(pil_image, class_name, n)
    train_root     : path to an N-shot train/ folder (ImageFolder layout)
    out_root       : root under which synthetic images are written
    method         : method name, used in the output path (e.g. "real_guidance")
    N              : the N of this split (for the N*(1+M) target)
    seed           : the seed label of this split (for the output path)
    M_base         : base synthetic multiplier (default 5)
    min_test       : kept only for bookkeeping/metadata consistency
    class_name_map : optional {folder_class_name: prompt_class_name}. If None,
                     the folder name is used directly in the prompt. For SEM
                     defects you may want e.g. {"class_1": "surface defect"}.
    img_format     : "png" (lossless, recommended) or "jpg"
    overwrite      : wipe the target method/N/seed dir first
    verbose        : print progress

    Returns
    -------
    summary : dict {class_name: {n_real, n_syn_target, n_syn_written}}
    """
    train_root = Path(train_root)
    dst_root = Path(out_root) / method / f"N{N}_seed{seed}"

    if dst_root.exists() and overwrite:
        import shutil
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    classes = sorted([d.name for d in train_root.iterdir() if d.is_dir()])
    summary = {}

    for cls in classes:
        real_imgs = _list_class_images(train_root / cls)
        n_real = len(real_imgs)
        if n_real == 0:
            if verbose:
                print(f"  {cls}: no real images, skipping")
            summary[cls] = {"n_real": 0, "n_syn_target": 0, "n_syn_written": 0}
            continue

        # target: real + synthetic == N * (1 + M_base)
        n_syn_target = max(0, N * (1 + M_base) - n_real)

        out_dir = dst_root / cls
        out_dir.mkdir(parents=True, exist_ok=True)

        prompt_name = (class_name_map or {}).get(cls, cls)

        # distribute n_syn_target across the available real images
        # base per image, with the remainder spread over the first images
        if n_syn_target == 0:
            summary[cls] = {"n_real": n_real, "n_syn_target": 0,
                            "n_syn_written": 0}
            if verbose:
                print(f"  {cls}: n_real={n_real} already >= target, 0 synthetic")
            continue

        per_img = [n_syn_target // n_real] * n_real
        for i in range(n_syn_target % n_real):
            per_img[i] += 1

        written = 0
        for img_path, k in zip(real_imgs, per_img):
            if k == 0:
                continue
            pil = Image.open(img_path).convert("RGB")
            syn_list = generator.generate(pil, prompt_name, k)
            for j, syn in enumerate(syn_list):
                fname = f"{img_path.stem}_syn{j:03d}.{img_format}"
                syn.save(out_dir / fname)
                written += 1

        summary[cls] = {
            "n_real": n_real,
            "n_syn_target": n_syn_target,
            "n_syn_written": written,
        }
        if verbose:
            print(f"  {cls}: n_real={n_real}  target={n_syn_target}  "
                  f"written={written}")

    # write a metadata file next to the synthetic images
    meta = {
        "method": method,
        "N": N,
        "seed": seed,
        "M_base": M_base,
        "min_test": min_test,
        "target_per_class": N * (1 + M_base),
        "per_class": summary,
    }
    with open(dst_root / "_generation_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    if verbose:
        total = sum(v["n_syn_written"] for v in summary.values())
        print(f"  -> {total} synthetic images saved under {dst_root}")
    return summary


def generate_synthetic_sweep(
    generator_factory,
    splits_root,
    out_root,
    method: str,
    N_shots,
    seed_label: int = 1,
    M_base: int = 5,
    class_name_map: dict = None,
    overwrite: bool = False,
) -> dict:
    """
    Run generation across all N values of a saved N-shot sweep.

    Parameters
    ----------
    generator_factory : callable() -> generator.  A factory (not an instance)
                        so a fresh generator with a clean RNG is created per N.
                        Example:
                            lambda: SDEditGenerator(strength=0.3, seed=0)
    splits_root       : dir containing N{N}_seed{seed_label}/train folders
    out_root          : root for synthetic output
    method            : method name for the output path
    N_shots           : list of N values
    seed_label        : seed label of the splits to read
    M_base            : base synthetic multiplier
    class_name_map    : optional folder->prompt class name map
    overwrite         : wipe each target dir first

    Returns
    -------
    dict {N: summary}
    """
    results = {}
    for N in N_shots:
        print(f"\n{'='*60}\nGenerating [{method}] for N = {N}\n{'='*60}")
        train_root = Path(splits_root) / f"N{N}_seed{seed_label}" / "train"
        gen = generator_factory()
        results[N] = generate_synthetic_for_split(
            generator=gen,
            train_root=train_root,
            out_root=out_root,
            method=method,
            N=N,
            seed=seed_label,
            M_base=M_base,
            class_name_map=class_name_map,
            overwrite=overwrite,
        )
        # free GPU memory between N values
        del gen
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    return results