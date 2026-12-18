"""Define one score result and explain it to people. Keep this free of Torch."""

from dataclasses import asdict, dataclass

MIN_WORDS = 75  # Shortest text in the upstream training data.

BUCKETS = (
    "little or no AI editing",
    "lighter AI editing",
    "heavier AI editing",
    "fully AI-generated",
)

ABOUT = (
    "Score: estimated extent of AI editing, from 0 (human) to 1 (fully AI). "
    "It is not proof of authorship. GET / explains the scores and their limits."
)

# Reference values: scores that Pangram published for this checkpoint in EditLens
# 05a588f, data/{test,nonnative_english}.csv. Ranges are the
# 5th to 95th percentiles.
GUIDE = """\
EditLens: what the scores mean

The score estimates how much AI changed a text, from 0 (human) to 1 (fully AI).
It is not the probability that AI was used or a percentage of AI-written words.

How known texts scored in Pangram's test set (about 2,000 of each):

  Text                        Middle 90% of scores    Median
  Human-written               0.002 - 0.070           0.010
  Human, then edited by AI    0.015 - 0.920           0.356
  AI-generated                0.938 - 1.000           1.000

Cautions

  - A score is not proof. Do not use it alone to accuse or penalize a person.
  - The ranges overlap. Lightly edited text can score like human text.
  - Human text can score high. 24% of 91 human texts by non-native English
    writers scored 0.1 or more, against 3% in the test set above.
  - Scores are less reliable under 75 words and for languages other than English.
  - The model reads only the first 1,024 tokens (very roughly 750 words).

Score files with the client in this server's repository:

  uv run editlens score --url http://NODE:PORT FILE...

It needs the server's .editlens-key in the checkout or in ~/.editlens-key.

Model: pangram/editlens_Llama-3.2-3B, non-commercial use only.
Paper: https://arxiv.org/abs/2510.03154
"""


@dataclass(frozen=True)
class Result:
    score: float
    bucket: int
    probabilities: list[float]
    word_count: int
    truncated: bool


@dataclass(frozen=True)
class Explained(Result):
    meaning: str
    cautions: list[str]


@dataclass(frozen=True)
class Response:
    about: str
    results: list[Explained]


def explain(results: list[Result]) -> Response:
    """Add plain-language context, but never a verdict."""
    explained: list[Explained] = []
    for result in results:
        cautions: list[str] = []
        if result.word_count < MIN_WORDS:
            cautions.append(f"Under {MIN_WORDS} words. The score is less reliable.")
        if result.truncated:
            cautions.append("Text too long. Only the first 1,024 tokens were read.")
        explained.append(
            Explained(
                **asdict(result), meaning=BUCKETS[result.bucket], cautions=cautions
            )
        )
    return Response(ABOUT, explained)
