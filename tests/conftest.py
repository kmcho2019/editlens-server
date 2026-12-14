"""Build a real, local Llama checkpoint and a nonzero sequence-classification adapter."""

import os
from pathlib import Path

# GPU tests run only on an explicitly chosen nvidia-smi index. Nodes are shared.
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("EDITLENS_TEST_GPU", "")
os.environ["HF_HUB_OFFLINE"] = "1"

import pytest
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    LlamaForSequenceClassification,
    PreTrainedTokenizerFast,
)

from editlens.model import NormedLinear, Precision, Scorer, load

CPU = torch.device("cpu")
torch.set_num_threads(1)


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    torch.manual_seed(42)
    base = tmp_path_factory.mktemp("base")
    adapter = tmp_path_factory.mktemp("adapter")
    vocab = ["<unk>", "<bos>", "<eos>", "red", "blue", "green", "yellow"]
    tokenizer = Tokenizer(WordLevel({t: i for i, t in enumerate(vocab)}, "<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    ).save_pretrained(base)
    config = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    LlamaForCausalLM(config).save_pretrained(base, max_shard_size="100kB")
    classifier = LlamaForSequenceClassification.from_pretrained(base, num_labels=4)
    classifier.score = NormedLinear(
        config.hidden_size, classifier.config.num_labels, CPU
    )
    model = get_peft_model(
        classifier,
        LoraConfig(
            task_type="SEQ_CLS",
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            modules_to_save=["score"],
        ),
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name or "modules_to_save" in name:
                param.normal_(mean=0.9 if "norm.weight" in name else 0.0, std=0.08)
    model.save_pretrained(str(adapter))
    return base, adapter


@pytest.fixture(scope="session")
def scorer(checkpoint: tuple[Path, Path]) -> Scorer:
    return load(*checkpoint, Precision.BF16, CPU)
