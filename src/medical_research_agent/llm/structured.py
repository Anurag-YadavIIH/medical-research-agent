"""Ask a hosted model for a structured answer, and ask again if it does not give one."""

from __future__ import annotations

from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from medical_research_agent.logging_config import get_logger

MAX_ATTEMPTS = 3

log = get_logger("structured_output")


class NoStructuredAnswerError(RuntimeError):
    """Raised when the model answered without filling in the form."""


def _worth_a_retry(exc: Exception) -> bool:
    """Only answers in a wrong form. The client itself retries rate limits and server errors,
    and other errors, such as a wrong key or model name, would fail again.
    """
    if isinstance(exc, NoStructuredAnswerError | OutputParserException | ValidationError):
        return True
    return "tool_use_failed" in str(exc)  # Groq: the model did not call the tool, or wrongly


async def ask_structured(model: Runnable[Any, Any], messages: list[BaseMessage]) -> Any:
    """One structured answer. Raises the last error if no attempt gives one."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            answer = await model.ainvoke(messages)
            if answer is None:
                raise NoStructuredAnswerError("the model gave no structured answer")
            return answer
        except Exception as exc:  # noqa: BLE001 - sorted by _worth_a_retry
            if attempt == MAX_ATTEMPTS or not _worth_a_retry(exc):
                raise
            log.warning("structured_output.retry", attempt=attempt, error=type(exc).__name__)
    raise AssertionError("unreachable")
