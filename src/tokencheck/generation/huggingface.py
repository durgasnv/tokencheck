from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from tokencheck.domain import (
    GenerationParameters,
    GenerationResult,
    Message,
    ModelIdentity,
)
from tokencheck.tokenization.base import PromptEncoding
from tokencheck.tokenization.huggingface import HuggingFaceLocalTokenizer


class HuggingFaceLocalGenerator:
    """Offline-only causal-language-model adapter for provisioned assets."""

    def __init__(
        self,
        model_path: Path,
        revision: str,
        context_window: int,
        device: str = "cpu",
    ) -> None:
        resolved = model_path.resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"local model directory not found: {resolved}")
        try:
            import torch
            import transformers
            from transformers import AutoModelForCausalLM
        except ImportError as error:
            raise RuntimeError(
                "local Hugging Face generation requires the 'huggingface' extras"
            ) from error
        self._torch: Any = torch
        self._path = resolved
        self._revision = revision
        self._device = device
        self._runtime_version = transformers.__version__
        self._tokenizer = HuggingFaceLocalTokenizer(
            resolved, revision=revision, context_window=context_window
        )
        self._model: Any = AutoModelForCausalLM.from_pretrained(
            str(resolved),
            local_files_only=True,
            trust_remote_code=False,
        ).to(device)
        self._model.eval()

    @property
    def identity(self) -> ModelIdentity:
        return ModelIdentity(
            name=self._path.name,
            revision=self._revision,
            runtime="transformers",
            runtime_version=self._runtime_version,
            local_path=str(self._path),
        )

    @property
    def tokenizer(self) -> HuggingFaceLocalTokenizer:
        return self._tokenizer

    def generate(
        self,
        messages: tuple[Message, ...],
        prompt: PromptEncoding,
        parameters: GenerationParameters,
    ) -> GenerationResult:
        started = perf_counter()
        input_ids = self._torch.tensor([prompt.token_ids], device=self._device)
        generator = self._torch.Generator(device=self._device).manual_seed(parameters.seed)
        do_sample = parameters.temperature > 0
        kwargs: dict[str, Any] = {
            "max_new_tokens": parameters.max_new_tokens,
            "do_sample": do_sample,
            "generator": generator,
        }
        if do_sample:
            kwargs.update(temperature=parameters.temperature, top_p=parameters.top_p)
        with self._torch.inference_mode():
            generated = self._model.generate(input_ids=input_ids, **kwargs)
        output_ids = tuple(int(value) for value in generated[0, input_ids.shape[1] :].tolist())
        response = self.tokenizer.decode_text(output_ids)
        eos = self._model.generation_config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        finish_reason = "stop" if eos_ids.intersection(output_ids) else "length"
        return GenerationResult(
            response=response,
            finish_reason=finish_reason,
            latency_ms=(perf_counter() - started) * 1000,
            input_token_ids=prompt.token_ids,
            output_token_ids=output_ids,
            metadata={"device": self._device, "deterministic": not do_sample},
        )
