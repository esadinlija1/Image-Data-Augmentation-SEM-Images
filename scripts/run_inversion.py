import hydra
from omegaconf import DictConfig
import torch
import os
from torchvision.utils import save_image
from src.classification.dataset import get_target_class_loader
from src.generation.ddim import load_diffusion_system, run_full_class_inversion, reconstruct_images

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    dataset_name = cfg.dataset_name
    target_class = cfg.target_class
    
    print(f"Dataset: [{dataset_name}] | Class: [{target_class}]")
    
    real_data_dir = os.path.join(cfg.data.base_real_path, dataset_name)
    
    latents_dir = os.path.join(cfg.data.base_generated_path, dataset_name, "latents")
    
    images_dir = os.path.join(cfg.data.base_generated_path, dataset_name, "images", target_class, "reconstructed")

    if cfg.smoke_test:
        batch_size = 2
        img_size = 256
        steps = 2
        model_id = "google/ddpm-cat-256"
        print("Regime: SMOKE TEST")
    else:
        batch_size = cfg.training.batch_size
        img_size = 512
        steps = cfg.generation.ddim_steps
        model_id = "google/ddpm-cat-256"
        print("Regime: PRODUCTION")

    try:
        loader, num_images = get_target_class_loader(
            data_dir=real_data_dir,
            target_class_name=target_class,
            batch_size=batch_size,
            img_size=img_size
        )
        print(f"Loaded {num_images} images from {real_data_dir}/{target_class}")
    except Exception as e:
        print(f"Error while loading: {e}")
        print(f"Check if {real_data_dir}/{target_class} exists.")
        return

    model, scheduler = load_diffusion_system(model_id=model_id, device=device)
    
    latents = run_full_class_inversion(
        model=model, scheduler=scheduler, dataloader=loader,
        num_inversion_steps=steps, device=device, smoke_test=cfg.smoke_test
    )
    
    os.makedirs(latents_dir, exist_ok=True)
    latents_path = os.path.join(latents_dir, f"{target_class}_latents.pt")
    torch.save(latents, latents_path)
    print(f"Latents saved to: {latents_path}")
    
    reconstructed_tensors = reconstruct_images(
        model=model, scheduler=scheduler, latents=latents,
        num_inference_steps=steps, device=device
    )
    
    os.makedirs(images_dir, exist_ok=True)
    for idx, img_tensor in enumerate(reconstructed_tensors):
        img_path = os.path.join(images_dir, f"recon_{idx:04d}.png")
        save_image(img_tensor, img_path)
        
    print(f"Reconstructed images saved to: {images_dir}")

if __name__ == "__main__":
    main()