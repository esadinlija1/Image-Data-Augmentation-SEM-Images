"""SEM diffusion augmentation thesis — source package."""

from .data import (
    IMG_EXT,
    create_capped_dataset,
    stratified_split,
    nshot_split,
    save_nshot_split,
    ImgDataset,
    build_transforms,
)
from .training import (
    DEVICE,
    build_model,
    evaluate,
    evaluate_full,
    train_eval_on_dataset,
    train_eval_split,
    run_nshot_sweep,
)
from .utils import set_seed

__all__ = [
    # data
    "IMG_EXT",
    "create_capped_dataset",
    "stratified_split",
    "nshot_split",
    "save_nshot_split",
    "ImgDataset",
    "build_transforms",
    # training
    "DEVICE",
    "build_model",
    "evaluate",
    "evaluate_full",
    "train_eval_on_dataset",
    "train_eval_split",
    "run_nshot_sweep",
    # utils
    "set_seed",
]