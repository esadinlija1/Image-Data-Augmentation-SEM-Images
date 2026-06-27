from safetensors.torch import load_file

from .sdedit import SDEditGenerator


class DAFusionGenerator(SDEditGenerator):
    def __init__(
        self,
        ti_embeds_path: str,
        class_names,
        all_classes_at_training=None,
        sd_model: str = "runwayml/stable-diffusion-v1-5",
        strength: float = 0.3,
        num_inference_steps: int = 25,
        scheduler: str = "DPMSolver++",
        prompt_template: str = "a photo of a {}",
        seed: int = 0,
        device: str = "cuda",
        max_batch: int = 8,
    ):
        super().__init__(
            sd_model=sd_model,
            strength=strength,
            num_inference_steps=num_inference_steps,
            scheduler=scheduler,
            prompt_template=prompt_template,
            seed=seed,
            device=device,
            max_batch=max_batch,
        )
        self._class_names = list(class_names)
        self._known = set(self._class_names)
        self._load_ti_embeds(ti_embeds_path, all_classes_at_training)

    def _load_ti_embeds(self, ti_embeds_path: str, all_classes_at_training):
        learned = load_file(ti_embeds_path)["learned_embeds"]
        name_to_row = {c: i for i, c in enumerate(all_classes_at_training)}

        tokenizer = self.pipeline.tokenizer
        text_encoder = self.pipeline.text_encoder
        placeholders = [f"<{c}>" for c in self._class_names]
        tokenizer.add_tokens(placeholders)

        text_encoder.resize_token_embeddings(len(tokenizer))
        token_ids = tokenizer.convert_tokens_to_ids(placeholders)
        embeds = text_encoder.get_input_embeddings().weight.data
        for c, tid in zip(self._class_names, token_ids):
            row = name_to_row[c]
            embeds[tid] = learned[row].to(embeds.dtype).to(embeds.device)

        print(f"[DA-Fusion] TI embeddings loaded (subset {self._class_names} "
            f"from {len(all_classes_at_training)}-class training): {ti_embeds_path}")

    def format_prompt(self, class_name: str) -> str:
        if class_name in self._known:
            return self.prompt_template.format(f"<{class_name}>")
        # not a learned token — fall back to plain Real-Guidance behaviour
        return self.prompt_template.format(class_name)