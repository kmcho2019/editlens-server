"""Load a local EditLens adapter and score token-budgeted batches."""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    LlamaForSequenceClassification,
    PreTrainedTokenizerFast,
)

from .preprocess import clean_text, count_words

MAX_LENGTH = 1024
TOKEN_BUDGET = 4096


class Precision(StrEnum):
    NF4 = "nf4"
    BF16 = "bf16"


class NormedLinear(nn.Module):
    """EditLens classification head from scripts/train.py (CC BY-NC-SA 4.0)."""

    def __init__(self, hidden_size: int, labels: int, device: torch.device) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, device=device)
        self.linear = nn.Linear(hidden_size, labels, bias=False, device=device)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.linear(self.norm(hidden))


@dataclass(frozen=True)
class Result:
    score: float
    bucket: int
    probabilities: list[float]
    word_count: int
    truncated: bool


def batches(ids: list[list[int]]) -> Iterator[list[int]]:
    """Start each batch with its longest row. Charge for padding too."""
    indices = sorted(range(len(ids)), key=lambda i: len(ids[i]), reverse=True)
    start = 0
    while start < len(indices):
        width = min(len(ids[indices[start]]), MAX_LENGTH)
        assert 0 < width <= MAX_LENGTH <= TOKEN_BUDGET
        stop = min(start + TOKEN_BUDGET // width, len(indices))
        # Never spend more tokens on padding a row than on its content.
        while 2 * len(ids[indices[stop - 1]]) < width:
            stop -= 1
        yield indices[start:stop]
        start = stop


@dataclass(frozen=True)
class Scorer:
    model: nn.Module
    tokenizer: PreTrainedTokenizerFast
    device: torch.device

    @torch.inference_mode()
    def score(self, texts: list[str]) -> list[Result]:
        # One extra token detects truncation. Llama prepends BOS and adds no EOS.
        encoded = self.tokenizer(
            [clean_text(text) for text in texts],
            truncation=True,
            max_length=MAX_LENGTH + 1,
            return_attention_mask=False,
        )
        ids: list[list[int]] = encoded["input_ids"]
        results: dict[int, Result] = {}
        for batch in batches(ids):
            inputs = self.tokenizer.pad(
                {"input_ids": [ids[i][:MAX_LENGTH] for i in batch]},
                return_tensors="pt",
            ).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                logits = self.model(**inputs).logits
            probs = logits.cpu().double().softmax(dim=1)
            n = probs.shape[1]
            scores = (probs @ torch.arange(n, dtype=probs.dtype)) / (n - 1)
            for row, i in enumerate(batch):
                results[i] = Result(
                    score=scores[row].item(),
                    bucket=probs[row].argmax().item(),
                    probabilities=probs[row].tolist(),
                    word_count=count_words(texts[i]),
                    truncated=len(ids[i]) > MAX_LENGTH,
                )
        return [results[i] for i in range(len(texts))]


def load(
    base: Path, adapter: Path, precision: Precision, device: torch.device
) -> Scorer:
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    assert isinstance(tokenizer, PreTrainedTokenizerFast)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

    weights = load_file(adapter / "adapter_model.safetensors")
    head = {
        name.split(".score.")[1]: tensor
        for name, tensor in weights.items()
        if ".score." in name
    }
    labels, hidden_size = head["linear.weight"].shape
    assert labels > 1

    quantization = None
    if precision is Precision.NF4:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["score"],
        )
    device_map = {"": str(device)}
    llama = LlamaForSequenceClassification.from_pretrained(
        base,
        local_files_only=True,
        num_labels=labels,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=False,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        device_map=device_map,
        quantization_config=quantization,
    )
    assert hidden_size == llama.config.hidden_size
    llama.score = NormedLinear(hidden_size, labels, device)
    model = PeftModel.from_pretrained(
        llama,
        str(adapter),
        local_files_only=True,
        torch_device=str(device),
        device_map=device_map,
    )
    if precision is Precision.BF16:
        model = model.merge_and_unload()
        active = model.score
    else:
        active = llama.score.get_submodule("modules_to_save.default")
    # The base classifier starts random. Fail startup if PEFT left it that way.
    assert isinstance(active, NormedLinear)
    for name, parameter in active.named_parameters():
        assert torch.equal(parameter.detach().cpu(), head[name]), name
    return Scorer(model.eval(), tokenizer, device)
