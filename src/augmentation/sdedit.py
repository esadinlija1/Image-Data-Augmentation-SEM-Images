import PIL
import torch
import torchvision.transforms as transforms
from einops import repeat
from diffusers import (
    StableDiffusionImg2ImgPipeline,
    DPMSolverMultistepScheduler,
    DDIMScheduler,
)

_TO_512 = transforms.Compose([
    transforms.Resize((512, 512), interpolation=PIL.Image.BICUBIC),
    transforms.ToTensor(),
])


class SDEditGenerator:
    """
    Training-free SDEdit / Real Guidance image generator.

    Parameters
    ----------
    sd_model            : HuggingFace SD checkpoint id
    strength            : SDEdit strength s in (0, 1]. Lower = closer to original.
                          For domain-far data (SEM) start low (0.3), per the
                          UniDiffDA medical-image finding.
    num_inference_steps : diffusion steps T (survey uses 25)
    scheduler           : "DPMSolver++" (default) or "DDIM"
    prompt_template     : "{}" gets the class name. Real Guidance uses a simple
                          "a photo of {}".
    seed                : RNG seed for reproducible generation
    device              : "cuda" or "cpu"
    max_batch           : max images generated per pipeline call. Large n is
                          split into chunks of this size to avoid CUDA OOM
                          (saturated classes at high N request many synthetics).
    """

    def __init__(
        self,
        sd_model: str = "runwayml/stable-diffusion-v1-5",
        strength: float = 0.3,
        num_inference_steps: int = 25,
        scheduler: str = "DPMSolver++",
        prompt_template: str = "a photo of {}",
        seed: int = 0,
        device: str = "cuda",
        max_batch: int = 8,
    ):
        self.strength = strength
        self.num_inference_steps = num_inference_steps
        self.prompt_template = prompt_template
        self.device = device
        self.max_batch = max_batch

        dtype = torch.float16 if device == "cuda" else torch.float32
        self.pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
            sd_model,
            torch_dtype=dtype,
            safety_checker=None,
            feature_extractor=None,
        ).to(device)
        self.pipeline.set_progress_bar_config(disable=True)

        # memory savings: process attention and VAE in slices.
        # Lets large batches / 512px generation fit on a 16GB T4.
        self.pipeline.enable_attention_slicing()
        try:
            self.pipeline.enable_vae_slicing()
        except Exception:
            pass

        if scheduler == "DPMSolver++":
            self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipeline.scheduler.config)
        elif scheduler == "DDIM":
            self.pipeline.scheduler = DDIMScheduler.from_config(
                self.pipeline.scheduler.config)
        else:
            raise ValueError(f"Scheduler not supported: {scheduler}")

        self.generator = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def generate(self, pil_image, class_name: str, n: int):
        """
        Generate `n` synthetic variants of one real image.

        Parameters
        ----------
        pil_image  : a PIL.Image (will be resized to 512x512)
        class_name : string inserted into the prompt template
        n          : number of synthetic images to produce

        Returns
        -------
        list of n PIL.Image
        """
        if n <= 0:
            return []
        init = _TO_512(pil_image.convert("RGB"))
        prompt = self.prompt_template.format(class_name)

        results = []
        remaining = n
        while remaining > 0:
            b = min(self.max_batch, remaining)
            init_batch = repeat(init.unsqueeze(0), "1 ... -> b ...", b=b)
            prompts = [prompt] * b
            out = self.pipeline(
                prompt=prompts,
                image=init_batch,
                strength=self.strength,
                num_inference_steps=self.num_inference_steps,
                generator=self.generator,
            )[0]
            results.extend(out)
            remaining -= b
        return results   # list of n PIL.Image