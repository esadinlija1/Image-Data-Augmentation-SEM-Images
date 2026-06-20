import math
import os
import random
from pathlib import Path

import numpy as np
import PIL
import safetensors.torch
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


# Prompt templates used during TI training (same as UniDiffDA / HuggingFace TI).
# Each step samples one template at random and inserts the per-class pseudo-token.
TEMPLATES = [
    "a photo of a {}",
    "a rendering of a {}",
    "a cropped photo of the {}",
    "the photo of a {}",
    "a photo of a clean {}",
    "a photo of a dirty {}",
    "a dark photo of the {}",
    "a photo of my {}",
    "a photo of the cool {}",
    "a close-up photo of a {}",
    "a bright photo of the {}",
    "a cropped photo of a {}",
    "a photo of the {}",
    "a good photo of the {}",
    "a photo of one {}",
    "a close-up photo of the {}",
    "a rendition of the {}",
    "a photo of the clean {}",
    "a rendition of a {}",
    "a photo of a nice {}",
    "a good photo of a {}",
    "a photo of the nice {}",
    "a photo of the small {}",
    "a photo of the weird {}",
    "a photo of the large {}",
    "a photo of a cool {}",
    "a photo of a small {}",
]


class _TIDataset(Dataset):
    """
    Wraps an ImageFolderDataset for TI training.

    For each sample, returns tokenized prompt input_ids and the pixel values
    in the [-1, 1] range expected by the VAE. The placeholder token is
    "<{class_name}>" (matching survey convention).
    """

    def __init__(self, dset, tokenizer, size=512, repeats=100,
                 flip_p=0.5, set_name="train",
                 placeholder_token_template="<{}>"):
        self.dset = dset
        self.tokenizer = tokenizer
        self.size = size
        self.placeholder_token_template = placeholder_token_template
        self.flip_p = flip_p

        self.num_images = len(self.dset)
        self._length = self.num_images * repeats if set_name == "train" else self.num_images
        self.flip = transforms.RandomHorizontalFlip(p=self.flip_p)

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        sample = self.dset[i % self.num_images]
        image = sample["x"]
        class_name = sample["class_name"]

        placeholder = self.placeholder_token_template.format(class_name)
        text = random.choice(TEMPLATES).format(placeholder)

        input_ids = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

        # default to score-sde preprocessing
        img = np.array(image).astype(np.uint8)
        image = Image.fromarray(img).resize(
            (self.size, self.size), resample=PIL.Image.Resampling.BICUBIC)
        image = self.flip(image)
        image = np.array(image).astype(np.uint8)
        image = (image / 127.5 - 1.0).astype(np.float32)
        pixel_values = torch.from_numpy(image).permute(2, 0, 1)

        return {"input_ids": input_ids, "pixel_values": pixel_values}


def train_textual_inversion(
    train_root,
    output_dir,
    initializer_token: str = "defect",
    pretrained_model: str = "runwayml/stable-diffusion-v1-5",
    resolution: int = 512,
    train_batch_size: int = 4,
    max_train_steps: int = 500,
    learning_rate: float = 5e-4,
    lr_warmup_steps: int = 0,
    repeats: int = 100,
    save_steps: int = 250,
    seed: int = 0,
    mixed_precision: str = "fp16",
    device: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    Train Textual Inversion pseudo-tokens for all classes in train_root.

    All pseudo-tokens (<class_1>, <class_2>, ...) are trained jointly in one
    run, following the UniDiffDA reimplementation. Outputs a
    learned_embeds.safetensors file under output_dir that SDEditGenerator
    can load to apply DA-Fusion-style generation.

    Parameters
    ----------
    train_root        : ImageFolder dir with one subfolder per class
    output_dir        : where to save learned_embeds.safetensors + final state
    initializer_token : seed word (must tokenize to exactly 1 token)
    pretrained_model  : HuggingFace SD checkpoint
    resolution        : training image size (512 default for SD 1.5)
    train_batch_size  : per-device batch size
    max_train_steps   : total optimizer steps (UniDiffDA: 500 for medical)
    learning_rate     : Adam LR (UniDiffDA: 5e-4)
    lr_warmup_steps   : linear warmup (default 0; UniDiffDA default 500 is large
                        for short 500-step runs, we skip)
    repeats           : virtual dataset multiplier (each image repeated N times
                        per epoch so dataloader iters > num_images)
    save_steps        : save embeddings every N steps in addition to final
    seed              : reproducibility
    mixed_precision   : "fp16" recommended on T4
    device            : "cuda"
    verbose           : print loss periodically

    Returns
    -------
    dict with output_dir, class_names, embed_path, final_loss
    """
    os.makedirs(output_dir, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # --- load dataset (no transform; the TIDataset does its own preprocessing)
    base_dset = ImageFolderDataset(train_root, transform=None)
    class_names = base_dset.class_names
    if verbose:
        print(f"[TI] train_root: {train_root}")
        print(f"[TI] classes: {class_names}")
        print(f"[TI] n_images: {len(base_dset)}")

    # --- load SD components
    tokenizer = CLIPTokenizer.from_pretrained(pretrained_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(pretrained_model, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(pretrained_model, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained_model, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(pretrained_model, subfolder="scheduler")

    # --- add per-class placeholder tokens
    placeholder_tokens = [f"<{c}>" for c in class_names]
    num_added = tokenizer.add_tokens(placeholder_tokens)
    if num_added != len(class_names):
        raise ValueError(
            f"Tokenizer rejected some placeholder tokens. "
            f"added={num_added}, expected={len(class_names)}. "
            "A token with the same name may already exist; pick different class folder names."
        )

    # tokenize the initializer (must be a single token)
    init_ids = tokenizer.encode(initializer_token, add_special_tokens=False)
    if len(init_ids) != 1:
        raise ValueError(
            f"Initializer '{initializer_token}' tokenizes to {len(init_ids)} tokens; "
            "must be exactly 1. Try a shorter / more common word."
        )
    initializer_token_id = init_ids[0]
    placeholder_token_ids = tokenizer.convert_tokens_to_ids(placeholder_tokens)

    text_encoder.resize_token_embeddings(len(tokenizer))
    token_embeds = text_encoder.get_input_embeddings().weight.data
    with torch.no_grad():
        for tid in placeholder_token_ids:
            token_embeds[tid] = token_embeds[initializer_token_id].clone()

    # freeze everything except the per-class token embeddings
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.text_model.encoder.requires_grad_(False)
    text_encoder.text_model.final_layer_norm.requires_grad_(False)
    text_encoder.text_model.embeddings.position_embedding.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        text_encoder.get_input_embeddings().parameters(),
        lr=learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-08,
    )

    # --- dataloader
    train_ds = _TIDataset(
        dset=base_dset,
        tokenizer=tokenizer,
        size=resolution,
        repeats=repeats,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=2,
    )

    lr_scheduler = get_scheduler(
        "constant",
        optimizer=optimizer,
        num_warmup_steps=lr_warmup_steps,
        num_training_steps=max_train_steps,
    )

    # mixed precision setup
    weight_dtype = (torch.float16 if mixed_precision == "fp16" and device == "cuda"
                    else torch.float32)
    text_encoder = text_encoder.to(device)
    vae = vae.to(device, dtype=weight_dtype)
    unet = unet.to(device, dtype=weight_dtype)

    # keep original embeddings as reference (only placeholder rows should change)
    orig_embeds = text_encoder.get_input_embeddings().weight.data.clone()
    index_no_updates = torch.ones((len(tokenizer),), dtype=torch.bool)
    index_no_updates[min(placeholder_token_ids): max(placeholder_token_ids) + 1] = False

    text_encoder.train()
    global_step = 0
    final_loss = float("nan")
    pbar = tqdm(total=max_train_steps, disable=not verbose, desc="TI steps")

    while global_step < max_train_steps:
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=weight_dtype)

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() \
                            * vae.config.scaling_factor

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (bsz,), device=latents.device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            encoder_hidden = text_encoder(input_ids)[0].to(dtype=weight_dtype)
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

            # restore frozen rows; only placeholder embeddings may change
            with torch.no_grad():
                text_encoder.get_input_embeddings().weight[index_no_updates] = \
                    orig_embeds[index_no_updates]

            global_step += 1
            final_loss = float(loss.item())
            pbar.update(1)
            pbar.set_postfix(loss=f"{final_loss:.4f}")

            if global_step % save_steps == 0:
                _save_embeds(text_encoder, placeholder_token_ids,
                             Path(output_dir) / f"learned_embeds-steps-{global_step}.safetensors")

            if global_step >= max_train_steps:
                break

    pbar.close()

    # final save with the canonical filename SDEditGenerator expects
    final_path = Path(output_dir) / "learned_embeds.safetensors"
    _save_embeds(text_encoder, placeholder_token_ids, final_path)

    if verbose:
        print(f"[TI] training done. final loss: {final_loss:.4f}")
        print(f"[TI] saved: {final_path}")

    # cleanup
    del text_encoder, vae, unet, optimizer, lr_scheduler
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "output_dir": str(output_dir),
        "class_names": class_names,
        "embed_path": str(final_path),
        "final_loss": final_loss,
    }


def _save_embeds(text_encoder, placeholder_token_ids, save_path):
    """Save only the learned placeholder embeddings as a safetensors file."""
    learned = (text_encoder.get_input_embeddings()
               .weight[min(placeholder_token_ids): max(placeholder_token_ids) + 1]
               .detach().cpu())
    safetensors.torch.save_file(
        {"learned_embeds": learned},
        str(save_path),
        metadata={"format": "pt"},
    )