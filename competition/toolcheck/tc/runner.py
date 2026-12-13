"""A loaded model that writes calls and reads out the probability of each answer letter.

Loads the base model once through transformers and Halo's post-load repair, and an optional LoRA adapter
on top of it, so one process can score the base model and the tuned one on the same calls.
"""

import contextlib
import json
import logging
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.model_loading.finalization import finalize_loaded_model

logger = logging.getLogger(__name__)

# Prompt characters per unit of batch size: a batch holds fewer prompts when they are longer than this.
BATCH_CHARACTERS = 6000


def resolve_base_model(model_id: str) -> tuple[str, str | None]:
    """`(base model, adapter)`: a repository or folder holding `adapter_config.json` is an adapter on its base."""
    local = Path(model_id) / "adapter_config.json"
    try:
        path = local if Path(model_id).is_dir() else hf_hub_download(model_id, "adapter_config.json")
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)["base_model_name_or_path"], model_id
    except (EntryNotFoundError, FileNotFoundError):
        return model_id, None


class Runner:
    def __init__(self, model_id: str, batch_size: int):
        self.base_id, self.adapter_id = resolve_base_model(model_id)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(self.base_id, dtype=torch.bfloat16).to("cuda")
        finalize_loaded_model(model)
        if self.adapter_id is not None:
            model = PeftModel.from_pretrained(model, self.adapter_id)
        self.model = model.eval()
        # The decoder without the output layer: letter probabilities need the vocabulary at one position only.
        core = model.get_base_model() if self.adapter_id is not None else model
        self.decoder, self.head = core.get_decoder(), core.get_output_embeddings()
        self.generated_tokens = 0

    def base_weights(self):
        """Context in which the adapter, if any, is switched off."""
        return self.model.disable_adapter() if self.adapter_id is not None else contextlib.nullcontext()

    def render(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def letter_ids(self, letters: tuple[str, ...]) -> list[int]:
        ids = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in letters]
        if any(len(tokens) != 1 for tokens in ids):
            raise ValueError(f"each of {letters} must be one token for this tokenizer, got {ids}")
        return [tokens[0] for tokens in ids]

    def _batches(self, prompts: list[str], padding_side: str, width: int = 1):
        """Batches of prompts of similar length; long prompts and `width` copies per prompt make smaller batches."""
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        start = 0
        while start < len(order):
            size = 1
            while (
                size < self.batch_size
                and start + size < len(order)
                and (size + 1) * width * len(prompts[order[start + size]]) <= self.batch_size * BATCH_CHARACTERS
            ):
                size += 1
            index = order[start : start + size]
            start += size
            encoded = self.tokenizer(
                [prompts[i] for i in index],
                return_tensors="pt",
                padding=True,
                padding_side=padding_side,
                add_special_tokens=False,
            )
            yield index, encoded.to("cuda")

    @torch.no_grad()
    def letter_probabilities(self, prompts: list[str], letters: tuple[str, ...]) -> list[list[float]]:
        """Next-token probability of each letter, renormalized over the letters."""
        ids, out = self.letter_ids(letters), [None] * len(prompts)
        # Padding on the right leaves every position before it untouched in a causal model, Mamba layers included.
        for index, encoded in self._batches(prompts, "right"):
            last = encoded.attention_mask.sum(1) - 1
            hidden = self.decoder(**encoded).last_hidden_state[torch.arange(len(index)), last]
            logits = self.head(hidden)[:, ids].float()
            for i, row in zip(index, torch.softmax(logits, dim=-1).tolist(), strict=True):
                out[i] = row
        return out

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int, samples: int = 0, temperature: float = 1.0):
        """Greedy text and its mean token log-probability per prompt; with `samples`, that many sampled texts."""
        out = [None] * len(prompts)
        sampling = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0}
        for index, encoded in self._batches(prompts, "left", max(samples, 1)):
            result = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                num_return_sequences=max(samples, 1),
                pad_token_id=self.tokenizer.pad_token_id,
                output_scores=True,
                return_dict_in_generate=True,
                **(sampling if samples else {"do_sample": False}),
            )
            new_tokens = result.sequences[:, encoded.input_ids.shape[1] :]
            scores = self.model.compute_transition_scores(result.sequences, result.scores, normalize_logits=True)
            kept = new_tokens != self.tokenizer.pad_token_id
            self.generated_tokens += int(kept.sum())
            means = (scores.float().masked_fill(~kept, 0).sum(1) / kept.sum(1).clamp(min=1)).tolist()
            texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            width = max(samples, 1)
            for position, i in enumerate(index):
                chunk = slice(position * width, (position + 1) * width)
                out[i] = texts[chunk] if samples else (texts[chunk][0], means[chunk][0])
        return out
