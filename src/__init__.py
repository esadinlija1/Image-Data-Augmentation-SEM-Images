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
    train_eval_augmented,
    run_augmented_sweep,
)
from .utils import set_seed

# augmentation subpackage
from .augmentation import (
    build_geometric_transforms,
    SDEditGenerator,
    DAFusionGenerator,
    generate_synthetic_for_split,
    generate_synthetic_sweep,
    train_textual_inversion,
    ImageFolderDataset,
)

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
    "train_eval_augmented",
    "run_augmented_sweep",
    # augmentation
    "build_geometric_transforms",
    "SDEditGenerator",
    "DAFusionGenerator",
    "generate_synthetic_for_split",
    "generate_synthetic_sweep",
    "train_textual_inversion",
    "ImageFolderDataset",
    # utils
    "set_seed",
]