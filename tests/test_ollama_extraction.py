"""Tests for the optional local extraction backend. Ollama is always mocked."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
import respx

from medical_research_agent.agents.paper_reader import PaperReaderAgent
from medical_research_agent.config import Settings
from medical_research_agent.models.state import ResearchState
from medical_research_agent.models.study import ExtractedStudy, Study
from medical_research_agent.services.ollama_extraction import (
    LocalExtractionError,
    OllamaExtractor,
    build_messages,
    parse_answer,
)

_URL = "http://localhost:11434"
_MODULE = "medical_research_agent.agents.paper_reader"
_ANSWER: dict[str, Any] = {
    "population": ["40 adults", "asthma"],
    "intervention": ["drug A"],
    "control": ["placebo"],
    "outcomes": ["symptoms", "adverse events"],
    "sample_size": 40,
}


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, extraction_backend="ollama", **overrides)


def _state(*pmids: str) -> ResearchState:
    studies = [Study(pmid=p, title="T", abstract=f"Synthetic abstract {p}.") for p in pmids]
    return ResearchState(question="Q", studies=studies)


def _reply(content: str, tokens: int = 272, reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "message": {"role": "assistant", "content": content},
            "done_reason": reason,
            "prompt_eval_count": tokens,
        },
    )


class FakeOllama:
    """Answers the probe correctly and hands out the given replies to real abstracts."""

    def __init__(self, router: respx.Router, replies: list[httpx.Response] | None) -> None:
        self.replies = replies
        self.chats: list[dict[str, Any]] = []
        self.unloads = 0
        router.post(f"{_URL}/api/chat").mock(side_effect=self._chat)
        router.post(f"{_URL}/api/generate").mock(side_effect=self._generate)

    def _chat(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["options"]["num_predict"] == 1:
            return _reply("{", reason="length")
        self.chats.append(body)
        return self.replies.pop(0) if self.replies is not None else _reply(json.dumps(_ANSWER))

    def _generate(self, request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["keep_alive"] == 0
        self.unloads += 1
        return httpx.Response(200, json={"done": True})


@pytest.fixture
def ollama(respx_mock: respx.Router) -> Callable[..., FakeOllama]:
    def _make(*replies: httpx.Response) -> FakeOllama:
        return FakeOllama(respx_mock, list(replies) or None)

    return _make


@pytest.fixture
def no_hosted_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the hosted model must not be used")

    monkeypatch.setattr(f"{_MODULE}.get_chat_model", _fail)


def test_prompt_is_the_one_the_model_was_trained_on() -> None:
    blob = json.dumps(build_messages("{abstract}"), ensure_ascii=False, sort_keys=True)
    assert hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16] == "ce013ecae631b7db"


def test_hosted_backend_without_fallback_is_the_default() -> None:
    fields = Settings.model_fields
    assert fields["extraction_backend"].default == "hosted"
    assert fields["extraction_hosted_fallback"].default is False


async def test_local_answer_is_mapped_and_no_hosted_model_is_used(
    ollama: Callable[..., FakeOllama], no_hosted_model: None
) -> None:
    fake = ollama()

    delta = await PaperReaderAgent(_settings()).run(_state("1"))

    assert delta == {
        "extracted": [
            ExtractedStudy(
                pmid="1",
                sample_size=40,
                population="40 adults; asthma",
                intervention="drug A",
                comparator="placebo",
                outcomes=["symptoms", "adverse events"],
            )
        ]
    }
    request = fake.chats[0]
    assert request["think"] is False
    assert request["options"]["temperature"] == 0
    assert request["options"]["repeat_penalty"] == 1.0
    assert request["messages"][1]["content"] == "Abstract:\nSynthetic abstract 1."


async def test_model_is_unloaded_every_ten_abstracts_and_at_the_end(
    ollama: Callable[..., FakeOllama], no_hosted_model: None
) -> None:
    fake = ollama()

    await PaperReaderAgent(_settings()).run(_state(*map(str, range(21))))

    assert len(fake.chats) == 21
    assert fake.unloads == 3  # before the 11th and the 21st, and when finished


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (_reply("not json"), "not valid JSON"),
        (_reply(json.dumps(_ANSWER | {"extra": 1})), "does not match the schema"),
        (_reply(json.dumps(_ANSWER | {"sample_size": "40"})), "does not match the schema"),
        (_reply(json.dumps(_ANSWER | {"sample_size": 0})), "does not match the schema"),
        (_reply(json.dumps(_ANSWER | {"outcomes": [" "]})), "does not match the schema"),
        (_reply(json.dumps(_ANSWER), reason="length"), "cut off"),
        (httpx.Response(500, json={"error": "x"}), "HTTP 500"),
    ],
)
async def test_bad_answer_is_an_error_and_keeps_the_other_studies(
    ollama: Callable[..., FakeOllama],
    no_hosted_model: None,
    reply: httpx.Response,
    message: str,
) -> None:
    ollama(reply, _reply(json.dumps(_ANSWER)))

    delta = await PaperReaderAgent(_settings()).run(_state("1", "2"))

    assert [item.pmid for item in delta["extracted"]] == ["2"]
    assert len(delta["errors"]) == 1
    assert "PMID 1" in delta["errors"][0] and message in delta["errors"][0]


def test_error_does_not_quote_the_answer() -> None:
    with pytest.raises(LocalExtractionError) as error:
        parse_answer(json.dumps(_ANSWER | {"sample_size": "secret text"}))
    assert "secret" not in str(error.value)
    with pytest.raises(LocalExtractionError, match="not valid JSON"):
        parse_answer('{"sample_size": 1, "sample_size": 2}')


async def test_ollama_not_running_is_a_clear_error(
    respx_mock: respx.Router, no_hosted_model: None
) -> None:
    respx_mock.route(host="localhost").mock(side_effect=httpx.ConnectError("refused"))

    # Through __call__, as in the graph: the failure ends up in the report's warnings.
    delta = await PaperReaderAgent(_settings())(_state("1", "2"))

    assert "extracted" not in delta
    assert delta["errors"] == [f"paper_reader: Ollama is not reachable at {_URL}. Is it running?"]


async def test_missing_model_and_other_chat_format_are_refused(respx_mock: respx.Router) -> None:
    respx_mock.post(f"{_URL}/api/generate").respond(200, json={})
    chat = respx_mock.post(f"{_URL}/api/chat")
    chat.side_effect = [httpx.Response(404, json={"error": "x"}), _reply("{", tokens=268)]
    extractor = OllamaExtractor(_settings())

    with pytest.raises(LocalExtractionError, match="no model 'pico-extract'"):
        await extractor.check()
    with pytest.raises(LocalExtractionError, match="268 tokens instead of 272"):
        await extractor.check()
    await extractor.aclose()


async def test_too_long_abstract_is_refused_before_it_is_sent(
    ollama: Callable[..., FakeOllama],
) -> None:
    fake = ollama()
    extractor = OllamaExtractor(_settings())

    with pytest.raises(LocalExtractionError, match="at most 8000"):
        await extractor.extract("1", "a" * 8001)

    assert fake.chats == []
    await extractor.aclose()


async def test_studies_without_abstract_do_not_need_ollama(no_hosted_model: None) -> None:
    state = ResearchState(question="Q", studies=[Study(pmid="1", title="T")])

    delta = await PaperReaderAgent(_settings()).run(state)

    assert delta == {"extracted": [ExtractedStudy(pmid="1")]}


async def test_allowed_fallback_covers_only_the_failed_study_and_is_reported(
    ollama: Callable[..., FakeOllama], fake_chat_model: Any
) -> None:
    ollama(_reply("not json"), _reply(json.dumps(_ANSWER)))
    fake_chat_model(_MODULE, ExtractedStudy(pmid="x", objective="hosted"))

    agent = PaperReaderAgent(_settings(extraction_hosted_fallback=True))
    delta = await agent.run(_state("1", "2"))

    first, second = delta["extracted"]
    assert (first.pmid, first.objective) == ("1", "hosted")
    assert (second.pmid, second.sample_size) == ("2", 40)
    assert len(delta["errors"]) == 1
    assert "PMID 1, sent to the hosted model instead" in delta["errors"][0]


async def test_allowed_fallback_when_ollama_is_down(
    respx_mock: respx.Router, fake_chat_model: Any
) -> None:
    respx_mock.route(host="localhost").mock(side_effect=httpx.ConnectError("refused"))
    fake_chat_model(_MODULE, ExtractedStudy(pmid="x", objective="hosted"))

    agent = PaperReaderAgent(_settings(extraction_hosted_fallback=True))
    delta = await agent.run(_state("1"))

    assert delta["extracted"][0].objective == "hosted"
    assert "all studies, sent to the hosted model instead" in delta["errors"][0]


async def test_failed_fallback_keeps_the_local_answers(
    ollama: Callable[..., FakeOllama], monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama(_reply("not json"), _reply(json.dumps(_ANSWER)))

    def _no_key(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("no API key")

    monkeypatch.setattr(f"{_MODULE}.get_chat_model", _no_key)
    agent = PaperReaderAgent(_settings(extraction_hosted_fallback=True))
    delta = await agent.run(_state("1", "2"))

    assert [item.pmid for item in delta["extracted"]] == ["2"]
    assert "hosted fallback failed: no API key" in delta["errors"][1]
