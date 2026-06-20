from safetensors.torch import load_file

from .sdedit import SDEditGenerator


class DAFusionGenerator(SDEditGenerator):
    def __init__(
        self,
        ti_embeds_path: str,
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
        self._load_ti_embeds(ti_embeds_path)

    def _load_ti_embeds(self, ti_embeds_path: str):
        """
        Register the per-class pseudo-tokens with the tokenizer/text encoder
        and copy in the learned embedding values.

        Mirrors the loader in the UniDiffDA da_fusion.py.
        """
        learned = load_file(ti_embeds_path)["learned_embeds"]

        tokenizer = self.pipeline.tokenizer
        text_encoder = self.pipeline.text_encoder
        placeholders = [f"<{c}>" for c in self._class_names]
        n_added = tokenizer.add_tokens(placeholders)
        if n_added != learned.shape[0]:
            raise ValueError(
                f"Embedding rows ({learned.shape[0]}) do not match the "
                f"class_names ({len(self._class_names)}) provided. "
                "Likely a mismatch with the TI training run."
            )

        text_encoder.resize_token_embeddings(len(tokenizer))
        token_ids = tokenizer.convert_tokens_to_ids(placeholders)
        embeds = text_encoder.get_input_embeddings().weight.data
        for idx, tid in enumerate(token_ids):
            embeds[tid] = learned[idx].to(embeds.dtype).to(embeds.device)

        print(f"[DA-Fusion] TI embeddings loaded: {ti_embeds_path}")

    def format_prompt(self, class_name: str) -> str:
        """
        Wrap the class name in <...> so the learned pseudo-token is used
        instead of the literal word. Unknown class names are passed through
        unchanged (useful for ablations / debugging).
        """
        if class_name in self._known:
            return self.prompt_template.format(f"<{class_name}>")
        # not a learned token — fall back to plain Real-Guidance behaviour
        return self.prompt_template.format(class_name)