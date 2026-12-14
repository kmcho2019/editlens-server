import pytest

from editlens.results import BUCKETS, Result, explain


@pytest.mark.parametrize("bucket", range(4))
@pytest.mark.parametrize(("words", "short"), [(74, True), (75, False)])
@pytest.mark.parametrize("truncated", [True, False])
def test_explain(bucket: int, words: int, short: bool, truncated: bool) -> None:
    response = explain([Result(0.34, bucket, [0.25] * 4, words, truncated)])
    (result,) = response.results
    assert "not proof" in response.about
    assert result.score == 0.34
    assert result.meaning == BUCKETS[bucket]
    assert any("75 words" in caution for caution in result.cautions) is short
    assert any("1,024 tokens" in caution for caution in result.cautions) is truncated
