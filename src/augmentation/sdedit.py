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

    def format_prompt(self, class_name: str) -> str:
        """
        Build the text prompt for a class. Overridden by subclasses (e.g.
        DA-Fusion wraps the class name in <...> to invoke a learned token).
        """
        return self.prompt_template.format(class_name)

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
        prompt = self.format_prompt(class_name)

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