"""
DreamBooth-LoRA fine-tuning for SEM defect classification (Diff-Aug).

"""

import math
import os
import random
from pathlib import Path

import numpy as np
import PIL
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler

from .imagefolder_dataset import ImageFolderDataset

# LoRA support across diffusers versions
try:
    from peft import LoraConfig
    _HAS_PEFT = True
except ImportError:
    _HAS_PEFT = False


PROMPT_TEMPLATE = "a SEM image of defect {}"


class _DBDataset(Dataset):
    """Wraps ImageFolderDataset for DreamBooth-LoRA training."""

    def __init__(self, dset, tokenizer, size=512, repeats=100, flip_p=0.5):
        self.dset = dset
        self.tokenizer = tokenizer
        self.size = size
        self.num_images = len(self.dset)
        self._length = self.num_images * repeats
        self.flip = transforms.RandomHorizontalFlip(p=flip_p)

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        sample = self.dset[i % self.num_images]
        image = sample["x"]
        class_name = sample["class_name"]

        text = PROMPT_TEMPLATE.format(class_name)
        input_ids = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

        img = np.array(image).astype(np.uint8)
        image = Image.fromarray(img).resize(
            (self.size, self.size), resample=PIL.Image.Resampling.BICUBIC)
        image = self.flip(image)
        image = np.array(image).astype(np.uint8)
        image = (image / 127.5 - 1.0).astype(np.float32)
        pixel_values = torch.from_numpy(image).permute(2, 0, 1)

        return {"input_ids": input_ids, "pixel_values": pixel_values}


def _load_ti_into_text_encoder(text_encoder, tokenizer, ti_embeds_path, class_names):
    """Register TI pseudo-tokens and copy in their learned embeddings."""
    from safetensors.torch import load_file
    learned = load_file(ti_embeds_path)["learned_embeds"]

    placeholders = [f"<{c}>" for c in class_names]
    n_added = tokenizer.add_tokens(placeholders)
    if n_added != learned.shape[0]:
        raise ValueError(
            f"TI embeddings ({learned.shape[0]}) do not match class_names "
            f"({len(class_names)})."
        )
    text_encoder.resize_token_embeddings(len(tokenizer))
    token_ids = tokenizer.convert_tokens_to_ids(placeholders)
    embeds = text_encoder.get_input_embeddings().weight.data
    for idx, tid in enumerate(token_ids):
        embeds[tid] = learned[idx].clone()
    return token_ids


def train_dreambooth_lora(
    train_root,
    ti_embeds_path,
    output_dir,
    pretrained_model: str = "runwayml/stable-diffusion-v1-5",
    resolution: int = 512,
    train_batch_size: int = 1,
    max_train_steps: int = 500,
    learning_rate: float = 1e-4,
    lora_rank: int = 4,
    repeats: int = 100,
    seed: int = 0,
    mixed_precision: str = "fp16",
    gradient_checkpointing: bool = True,
    device: str = "cuda",
    verbose: bool = True,
) -> dict:    
    if not _HAS_PEFT:
        raise ImportError(
            "peft is required for LoRA training. Install with: pip install peft"
        )

    os.makedirs(output_dir, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    base_dset = ImageFolderDataset(train_root, transform=None)
    class_names = base_dset.class_names
    if verbose:
        print(f"[DB-LoRA] train_root: {train_root}")
        print(f"[DB-LoRA] classes: {class_names}")
        print(f"[DB-LoRA] n_images: {len(base_dset)}  rank={lora_rank}")

    tokenizer = CLIPTokenizer.from_pretrained(pretrained_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(pretrained_model, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(pretrained_model, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained_model, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(pretrained_model, subfolder="scheduler")

    
    _load_ti_into_text_encoder(text_encoder, tokenizer, ti_embeds_path, class_names)


    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_config)

    if gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    lora_params = [p for p in unet.parameters() if p.requires_grad]
    if verbose:
        n_train = sum(p.numel() for p in lora_params)
        print(f"[DB-LoRA] trainable LoRA params: {n_train:,}")

    optimizer = torch.optim.AdamW(
        lora_params, lr=learning_rate, betas=(0.9, 0.999),
        weight_decay=1e-2, eps=1e-08,
    )

    train_ds = _DBDataset(base_dset, tokenizer, size=resolution, repeats=repeats)
    train_loader = DataLoader(
        train_ds, batch_size=train_batch_size, shuffle=True, num_workers=2)

    lr_scheduler = get_scheduler(
        "constant", optimizer=optimizer,
        num_warmup_steps=0, num_training_steps=max_train_steps)

    weight_dtype = (torch.float16 if mixed_precision == "fp16" and device == "cuda"
                    else torch.float32)
    text_encoder = text_encoder.to(device, dtype=weight_dtype)
    vae = vae.to(device, dtype=weight_dtype)
    unet = unet.to(device)

    unet.train()
    global_step = 0
    final_loss = float("nan")
    pbar = tqdm(total=max_train_steps, disable=not verbose, desc="DB-LoRA steps")

    while global_step < max_train_steps:
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=weight_dtype)

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() \
                            * vae.config.scaling_factor
                encoder_hidden = text_encoder(input_ids)[0].to(dtype=weight_dtype)

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (bsz,), device=latents.device).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # UNet forward in autocast so LoRA (fp32) + base (fp16) mix safely
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                dtype=torch.float16, enabled=(weight_dtype == torch.float16)):
                model_pred = unet(noisy_latents, timesteps, encoder_hidden).sample

            if noise_scheduler.config.prediction_type == "epsilon":
                target = noise
            elif noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError(
                    f"Unknown prediction type {noise_scheduler.config.prediction_type}")

            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            global_step += 1
            final_loss = float(loss.item())
            pbar.update(1)
            pbar.set_postfix(loss=f"{final_loss:.4f}")

            if global_step >= max_train_steps:
                break

    pbar.close()

    # save LoRA weights in the canonical diffusers filename
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    unet_lora_state = convert_state_dict_to_diffusers(
        get_peft_model_state_dict(unet))
    StableDiffusionLoraSaver = _get_lora_saver()
    StableDiffusionLoraSaver.save_lora_weights(
        save_directory=output_dir,
        unet_lora_layers=unet_lora_state,
        safe_serialization=True,
    )

    lora_path = Path(output_dir) / "pytorch_lora_weights.safetensors"
    if verbose:
        print(f"[DB-LoRA] training done. final loss: {final_loss:.4f}")
        print(f"[DB-LoRA] saved: {lora_path}")

    del unet, vae, text_encoder, optimizer, lr_scheduler
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "output_dir": str(output_dir),
        "lora_path": str(lora_path),
        "class_names": class_names,
        "final_loss": final_loss,
    }


def _get_lora_saver():
    """Return the pipeline class that exposes save_lora_weights."""
    from diffusers import StableDiffusionPipeline
    return StableDiffusionPipeline
