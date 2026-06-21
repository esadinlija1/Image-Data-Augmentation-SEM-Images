"""
Augmentation methods for SEM defect images.

Organized following the UniDiffDA decomposition (Li et al. 2026):
  - geometric.py            : production geometric augmentation
  - sdedit.py               : SDEdit / Real Guidance generator (training-free)
  - da_fusion.py            : DA-Fusion generator (SDEdit + Textual Inversion)
  - diff_aug.py             : Diff-Aug generator (DA-Fusion + DreamBooth-LoRA)
  - generate.py             : orchestration to target N*(1+M) + disk saving
  - ti_train.py             : Textual Inversion training on ImageFolder splits
  - dreambooth_lora.py      : DreamBooth-LoRA fine-tuning (Diff-Aug stage 2)
  - imagefolder_dataset.py  : dataset adapter for the TI / DreamBooth scripts
"""

from .geometric import build_geometric_transforms
from .sdedit import SDEditGenerator
from .da_fusion import DAFusionGenerator
from .diff_aug import DiffAugGenerator
from .generate import (
    generate_synthetic_for_split,
    generate_synthetic_sweep,
)
from .textualInversion_train import train_textual_inversion
from .dreambooth_lora import train_dreambooth_lora
from .imagefolder_dataset import ImageFolderDataset

__all__ = [
    "build_geometric_transforms",
    "SDEditGenerator",
    "DAFusionGenerator",
    "DiffAugGenerator",
    "generate_synthetic_for_split",
    "generate_synthetic_sweep",
    "train_textual_inversion",
    "train_dreambooth_lora",
    "ImageFolderDataset",
]