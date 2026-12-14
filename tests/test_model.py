import json
from pathlib import Path

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from peft import PeftModel
from safetensors.torch import load_file, save_file

from editlens.bench import benchmark
from editlens.model import MAX_LENGTH, TOKEN_BUDGET, Precision, Scorer, batches, load


def check_model(scorer: Scorer, adapter: Path, precision: Precision) -> None:
    assert {p.device for p in scorer.model.parameters()} == {scorer.device}
    assert not scorer.model.training
    weights = load_file(adapter / "adapter_model.safetensors")
    if precision is Precision.NF4:
        assert isinstance(scorer.model, PeftModel)
        assert scorer.model.is_loaded_in_4bit
        head = scorer.model.get_submodule(
            "base_model.model.score.modules_to_save.default"
        )
    else:
        assert not isinstance(scorer.model, PeftModel)
        head = scorer.model.get_submodule("score")
        assert (
            scorer.model.get_parameter("model.layers.0.self_attn.q_proj.weight").dtype
            == torch.bfloat16
        )
    for name, tensor in head.named_parameters():
        torch.testing.assert_close(
            tensor.cpu(), weights[f"base_model.model.score.{name}"], rtol=0, atol=0
        )

    texts = ["BLUE", "red blue green", "yellow red", "green", "blue red yellow blue"]
    together = scorer.score(texts)
    assert len({result.score for result in together}) >= 3
    for text, result in zip(texts, together, strict=True):
        (single,) = scorer.score([text])
        assert result.score == pytest.approx(single.score, abs=0.002)
        assert result.probabilities == pytest.approx(single.probabilities, abs=0.005)
        assert result.bucket == single.bucket
        assert result.word_count == len(text.split())
        assert not result.truncated
        p = result.probabilities
        assert len(p) == 4 and sum(p) == pytest.approx(1)
        assert result.bucket == p.index(max(p))
        assert result.score == pytest.approx(sum(i * x for i, x in enumerate(p)) / 3)
        assert 0 <= result.score <= 1


@pytest.mark.parametrize("precision", list(Precision))
def test_cpu(checkpoint: tuple[Path, Path], precision: Precision) -> None:
    check_model(
        load(*checkpoint, precision, torch.device("cpu")), checkpoint[1], precision
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Set EDITLENS_TEST_GPU")
@pytest.mark.parametrize("precision", list(Precision))
def test_gpu(checkpoint: tuple[Path, Path], precision: Precision) -> None:
    check_model(
        load(*checkpoint, precision, torch.device("cuda:0")), checkpoint[1], precision
    )


def test_max_length_and_order(scorer: Scorer) -> None:
    # The tokenizer adds one BOS token.
    limit = "red " * (MAX_LENGTH - 1)
    results = scorer.score(["Sure!\nBlue", limit, "green", limit + "yellow", "blue"])
    assert [r.word_count for r in results] == [2, 1023, 1, 1024, 1]
    assert [r.truncated for r in results] == [False, False, False, True, False]
    assert results[0].score == results[4].score
    assert results[1].score == results[3].score


@given(st.lists(st.integers(1, MAX_LENGTH), min_size=1, max_size=100))
def test_batches(lengths: list[int]) -> None:
    groups = list(batches([[0] * n for n in lengths]))
    order = [i for group in groups for i in group]
    assert sorted(order) == list(range(len(lengths)))
    assert [lengths[i] for i in order] == sorted(lengths, reverse=True)
    for group in groups:
        width = max(lengths[i] for i in group)
        assert width * len(group) <= TOKEN_BUDGET
        assert all(2 * lengths[i] >= width for i in group)


def test_incomplete_head(checkpoint: tuple[Path, Path], tmp_path: Path) -> None:
    base, adapter = checkpoint
    config = "adapter_config.json"
    (tmp_path / config).write_bytes((adapter / config).read_bytes())
    filename = "adapter_model.safetensors"
    weights = load_file(adapter / filename)
    del weights["base_model.model.score.norm.bias"]
    save_file(weights, tmp_path / filename)
    with pytest.raises(KeyError, match="norm.bias"):
        load(base, tmp_path, Precision.BF16, torch.device("cpu"))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Set EDITLENS_TEST_GPU")
def test_bench(
    checkpoint: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    benchmark(*checkpoint, torch.device("cuda:0"))
    nf4, bf16, diff = map(json.loads, capsys.readouterr().out.splitlines())
    assert nf4["precision"] == "nf4" and bf16["precision"] == "bf16"
    for metrics in (nf4, bf16):
        assert metrics["texts_per_second"] > 0
        assert metrics["peak_allocated_gib"] > 0
    assert 0 <= diff["max_abs_score_difference"] <= 1
