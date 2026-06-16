"""SEM diffusion augmentation thesis — source package."""

from .data import (
    IMG_EXT,
    # dataset prep
    create_capped_dataset,
    stratified_split,
    # N-shot protocol
    nshot_split,
    save_nshot_split,
    # dataset + transforms
    ImgDataset,
    build_transforms,
)
from .training import (
    DEVICE,
    build_model,
    evaluate,
    train_eval_on_dataset,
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
    "train_eval_on_dataset",
    # utils
    "set_seed",
]