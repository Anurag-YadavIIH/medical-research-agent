"""Structured logging via structlog, configured once at startup."""

from __future__ import annotations

import logging
from typing import Any, cast

import structlog

from medical_research_agent.config import get_settings
from medical_research_agent.redaction import hide_secrets

# Uvicorn gives its loggers their own handlers, and logs crashes with a full traceback.
_LOGGERS_WITH_HANDLERS = ("", "uvicorn", "uvicorn.error", "uvicorn.access")


class _HidingFormatter(logging.Formatter):
    """Format as before, then hide keys in the finished text, traceback included."""

    def __init__(self, original: logging.Formatter) -> None:
        super().__init__()
        self._original = original

    def format(self, record: logging.LogRecord) -> str:
        return hide_secrets(self._original.format(record))


def _hide_in_standard_logs() -> None:
    for name in _LOGGERS_WITH_HANDLERS:
        for handler in logging.getLogger(name).handlers:
            if not isinstance(handler.formatter, _HidingFormatter):
                handler.setFormatter(_HidingFormatter(handler.formatter or logging.Formatter()))


def _hide_value(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, dict):
        return {key: _hide_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_hide_value(item) for item in value]
    return hide_secrets(value if isinstance(value, str) else repr(value))


def _hide_in_event(
    _logger: Any, _method: str, event: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    """Structlog step: runs last before the output, so it also sees the traceback text."""
    return {key: _hide_value(value) for key, value in event.items()}


def configure_logging() -> None:
    """Configure stdlib + structlog for JSON-friendly structured output."""
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", level=level)
    _hide_in_standard_logs()

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(level),
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            _hide_in_event,
            (
                structlog.dev.ConsoleRenderer()
                if settings.app_env == "development"
                else structlog.processors.JSONRenderer()
            ),
        ],
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger."""
    return cast(structlog.stdlib.BoundLogger, structlog.get_logger(name))
