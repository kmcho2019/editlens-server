"""Compare the two inference modes on identical synthetic documents."""

import gc
import json
from pathlib import Path
from time import perf_counter

import torch

from .model import Precision, load


def benchmark(base: Path, adapter: Path, device: torch.device) -> None:
    sentence = "The study compares observations from several sites over three seasons. "
    texts: list[str] = [sentence * size for size in (8, 16, 32, 64) for _ in range(8)]
    scores: dict[Precision, list[float]] = {}
    repeats = 3
    for precision in Precision:
        scorer = load(base, adapter, precision, device)
        scorer.score(texts)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for _ in range(repeats):
            results = scorer.score(texts)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        print(
            json.dumps(
                {
                    "precision": precision,
                    "texts_per_second": repeats * len(texts) / elapsed,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
            )
        )
        scores[precision] = [result.score for result in results]
        del scorer
        gc.collect()
        torch.cuda.empty_cache()

    pairs = zip(scores[Precision.NF4], scores[Precision.BF16], strict=True)
    print(json.dumps({"max_abs_score_difference": max(abs(a - b) for a, b in pairs)}))
