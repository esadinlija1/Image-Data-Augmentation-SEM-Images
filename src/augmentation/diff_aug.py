

from .da_fusion import DAFusionGenerator


class DiffAugGenerator(DAFusionGenerator):
    
    def __init__(
        self,
        ti_embeds_path: str,
        lora_weights_path: str,
        class_names,
        sd_model: str = "runwayml/stable-diffusion-v1-5",
        strength: float = 0.3,
        num_inference_steps: int = 25,
        scheduler: str = "DPMSolver++",
        prompt_template: str = "a photo of a {}",
        seed: int = 0,
        device: str = "cuda",
        max_batch: int = 8,
    ):
        # DAFusionGenerator.__init__ builds the pipeline + loads TI embeds
        super().__init__(
            ti_embeds_path=ti_embeds_path,
            class_names=class_names,
            sd_model=sd_model,
            strength=strength,
            num_inference_steps=num_inference_steps,
            scheduler=scheduler,
            prompt_template=prompt_template,
            seed=seed,
            device=device,
            max_batch=max_batch,
        )
        # then load the DreamBooth-LoRA weights on top
        self._load_lora(lora_weights_path)

    def _load_lora(self, lora_weights_path: str):
        """Load and fuse DreamBooth-LoRA weights into the UNet."""
        self.pipeline.load_lora_weights(
            lora_weights_path,
            weight_name="pytorch_lora_weights.safetensors",
        )
        print(f"[Diff-Aug] DreamBooth-LoRA weights loaded: {lora_weights_path}")

    # format_prompt is inherited unchanged from DAFusionGenerator:
    # it wraps the class name in <...> to invoke the learned pseudo-token.
