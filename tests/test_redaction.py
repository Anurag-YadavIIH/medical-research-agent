"""Keys must not reach warnings, API errors or logs. Every key here is made up."""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator

import httpx
import pytest
import structlog

from medical_research_agent import logging_config, redaction
from medical_research_agent.agents.base import BaseAgent
from medical_research_agent.config import Settings
from medical_research_agent.models.state import ResearchState
from medical_research_agent.redaction import HIDDEN, hide_secrets

KEYS = {
    "openai_api_key": "made-up-openai-0001",
    "groq_api_key": "made-up-groq-0002",
    "gemini_api_key": "made-up-gemini-0003",
    "ncbi_api_key": "made+up/ncbi=0004",
    "langchain_api_key": "made-up-langchain-0005",
}


@pytest.fixture(autouse=True)
def _made_up_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, app_env="production", **KEYS)  # type: ignore[arg-type]
    monkeypatch.setattr(redaction, "get_settings", lambda: settings)
    monkeypatch.setattr(logging_config, "get_settings", lambda: settings)


@pytest.fixture
def _restore_logging() -> Iterator[None]:
    names = ("", "uvicorn", "uvicorn.error", "uvicorn.access")
    loggers = [logging.getLogger(name) for name in names]
    before = [(logger, logger.level, list(logger.handlers)) for logger in loggers]
    formatters = [(handler, handler.formatter) for _, _, kept in before for handler in kept]
    yield
    for logger, level, handlers in before:
        logger.setLevel(level)
        logger.handlers[:] = handlers
    for handler, formatter in formatters:
        handler.setFormatter(formatter)
    structlog.reset_defaults()


@pytest.mark.parametrize("key", KEYS.values(), ids=KEYS.keys())
def test_every_configured_key_is_hidden(key: str) -> None:
    assert hide_secrets(f"rejected {key} today") == f"rejected {HIDDEN} today"


def test_a_key_inside_a_web_address_is_hidden() -> None:
    url = httpx.URL(
        "https://example.org/esearch.fcgi",
        params={"db": "pubmed", "api_key": KEYS["ncbi_api_key"], "term": "falls"},
    )
    hidden = hide_secrets(f"Client error '429' for url '{url}'")
    assert "0004" not in hidden
    assert "db=pubmed" in hidden
    assert "term=falls" in hidden


@pytest.mark.parametrize(
    "text",
    [
        "Incorrect API key provided: sk-pro**********WXYZ. Find yours online.",
        "Incorrect API key provided: another********WXYZ.",
        "bad key gsk_" + "a1" * 10 + "WXYZ",
        "bad key AIza" + "b2" * 10 + "WXYZ",
        "bad key lsv2_pt_" + "c3" * 10 + "WXYZ",
        "https://example.org/v1/models?key=unknown-WXYZ&alt=json",
        "{'x-goog-api-key': 'unknown-WXYZ'}",
        "Authorization: Bearer unknown-key-WXYZ",
    ],
)
def test_unknown_and_shortened_keys_are_hidden(text: str) -> None:
    hidden = hide_secrets(text)
    assert "WXYZ" not in hidden
    assert HIDDEN in hidden


@pytest.mark.parametrize(
    "text",
    [
        "No API key configured for the default LLM provider 'groq'. Set GROQ_API_KEY.",
        "risk-adjusted mortality, task-based care, 12 of 40 patients (PMID 12345678)",
        "evidence_evaluator: failed to appraise PMID 1: tool_use_failed",
    ],
)
def test_ordinary_text_is_unchanged(text: str) -> None:
    assert hide_secrets(text) == text


class _Agent(BaseAgent):
    name = "made_up_agent"

    def __init__(self, crash: bool) -> None:
        super().__init__(Settings(_env_file=None))  # type: ignore[call-arg]
        self.crash = crash

    async def run(self, state: ResearchState) -> dict[str, object]:
        message = f"401: wrong key {KEYS['groq_api_key']}"
        if self.crash:
            raise RuntimeError(message)
        return {"errors": [message]}


@pytest.mark.parametrize("crash", [True, False])
async def test_agent_warnings_and_logs_hide_keys(
    crash: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    update = await _Agent(crash)(ResearchState(question="q"))
    assert update["errors"] and HIDDEN in str(update["errors"])
    assert KEYS["groq_api_key"] not in str(update) + capsys.readouterr().out


@pytest.mark.usefixtures("_restore_logging")
@pytest.mark.parametrize("name", ["", "uvicorn.error"])
def test_standard_logs_and_tracebacks_hide_keys(name: str) -> None:
    output = io.StringIO()
    logger = logging.getLogger(name)
    logger.addHandler(logging.StreamHandler(output))
    logging_config.configure_logging()
    logging_config.configure_logging()  # a second start must not wrap twice or fail
    try:
        raise RuntimeError(f"no access with {KEYS['openai_api_key']}")
    except RuntimeError:
        logger.exception("GET /x?api_key=%s", KEYS["ncbi_api_key"])
    written = output.getvalue()
    assert "Traceback" in written
    assert "0001" not in written
    assert "0004" not in written


@pytest.mark.usefixtures("_restore_logging")
def test_app_logs_and_tracebacks_hide_keys(capsys: pytest.CaptureFixture[str]) -> None:
    logging_config.configure_logging()
    error = RuntimeError(f"no access with {KEYS['gemini_api_key']}")
    try:
        raise error
    except RuntimeError:
        structlog.get_logger("t").error(
            "failed", exc_info=True, error=error, details={"tried": [KEYS["groq_api_key"]]}, count=2
        )
    written = capsys.readouterr().out
    assert "Traceback" in written
    assert '"count": 2' in written
    assert "0003" not in written
    assert "0002" not in written
