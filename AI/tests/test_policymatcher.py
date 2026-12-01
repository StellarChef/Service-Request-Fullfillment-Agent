"""Offline tests for PolicyMatcher.reasoning (no API key or Chroma needed).

Run from the repo root:
    python -m pytest AI/tests/test_policymatcher.py
    python -m AI.tests.test_policymatcher
"""
from AI.openaiclient import AIRefusalError
from AI.policymatcher import PolicyMatcher
from models.schemas import (
    ChunkRelevance,
    InputClassificationModel,
    Policychunk,
    RelevanceAssessment,
)


class FakeAIClient:
    """Returns a prepared assessment from parse() and records the prompts."""

    def __init__(self, *verdicts: tuple[int, int], refuse: bool = False):
        self.verdicts = verdicts
        self.refuse = refuse
        self.calls: list[list[dict]] = []

    def parse(self, messages, schema):
        assert schema is RelevanceAssessment
        self.calls.append(messages)
        if self.refuse:
            raise AIRefusalError("refused")
        return RelevanceAssessment(assessments=[
            ChunkRelevance(fragment=n, relevance=r, reason=f"reason {n}") for n, r in self.verdicts
        ])


CLS = InputClassificationModel(category="COMPLAINT", confidence=0.9, language="pl", flagged=False)
REQUEST = "Zapłaciłem dwa razy za to samo zamówienie, proszę o zwrot."


def chunk(chunk_id: str, similarity: float) -> Policychunk:
    return Policychunk(
        id=chunk_id, text=f"tekst {chunk_id}", similarity=similarity,
        category="COMPLAINT", collection="company-policies",
    )


def matcher(client) -> PolicyMatcher:
    return PolicyMatcher(client, db=None)


def test_keeps_relevant_and_sorts_by_relevance():
    chunks = [chunk("a", 0.50), chunk("b", 0.45), chunk("c", 0.40)]
    client = FakeAIClient((1, 60), (2, 95), (3, 10))

    result = matcher(client).reasoning(REQUEST, CLS, chunks)

    assert [c.id for c in result] == ["b", "a"]
    assert [c.reason_percentage for c in result] == [95, 60]
    assert result[0].reason == "reason 2"
    # the input chunks are not modified
    assert chunks[0].reason_percentage is None


def test_low_similarity_is_dropped_before_the_llm():
    chunks = [chunk("a", 0.50), chunk("noise", 0.05)]
    client = FakeAIClient((1, 80))

    result = matcher(client).reasoning(REQUEST, CLS, chunks)

    assert [c.id for c in result] == ["a"]
    prompt = client.calls[0][1]["content"]
    assert "tekst a" in prompt and "tekst noise" not in prompt


def test_no_llm_call_when_nothing_passes_the_prefilter():
    client = FakeAIClient()

    assert matcher(client).reasoning(REQUEST, CLS, [chunk("noise", 0.1)]) == []
    assert matcher(client).reasoning(REQUEST, CLS, []) == []
    assert client.calls == []


def test_skipped_or_unknown_fragments_count_as_irrelevant():
    chunks = [chunk("a", 0.5), chunk("b", 0.5)]
    # fragment 2 missing, fragment 7 does not exist
    client = FakeAIClient((1, 70), (7, 100))

    result = matcher(client).reasoning(REQUEST, CLS, chunks)

    assert [c.id for c in result] == ["a"]


def test_out_of_range_scores_are_clamped():
    client = FakeAIClient((1, 150))

    result = matcher(client).reasoning(REQUEST, CLS, [chunk("a", 0.5)])

    assert result[0].reason_percentage == 100


def test_refusal_falls_back_to_similarity_order():
    chunks = [chunk("a", 0.30), chunk("b", 0.60), chunk("noise", 0.05)]
    client = FakeAIClient(refuse=True)

    result = matcher(client).reasoning(REQUEST, CLS, chunks)

    assert [c.id for c in result] == ["b", "a"]
    assert all(c.reason_percentage is None for c in result)


def test_prompt_contains_request_category_and_numbered_fragments():
    client = FakeAIClient((1, 80), (2, 80))

    matcher(client).reasoning(REQUEST, CLS, [chunk("a", 0.5), chunk("b", 0.5)])

    system, user = client.calls[0][0]["content"], client.calls[0][1]["content"]
    assert "classified as: COMPLAINT" in system
    assert '"company-policies"' in system
    assert f"<user_input>\n{REQUEST}\n</user_input>" in user
    assert '<fragment n="1">\ntekst a\n</fragment>' in user
    assert '<fragment n="2">\ntekst b\n</fragment>' in user


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
