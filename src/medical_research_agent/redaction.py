"""Hide API keys in text that leaves the app: warnings, API errors and logs.

Providers sometimes repeat a rejected key in their error message, and an error about an
NCBI request contains the whole address, key included.
"""

from __future__ import annotations

import re
from urllib.parse import quote

from medical_research_agent.config import get_settings

HIDDEN = "[hidden]"
_MIN_KEY_LENGTH = 8  # a shorter "key" is a placeholder and could match ordinary words

# Known key shapes. "*" and "." are allowed because providers shorten keys: sk-ab***yz.
_KEY_SHAPES = re.compile(
    r"\b(?:sk-|gsk_|AIza|lsv2_)[\w\-*.]{6,}",
)
# Whatever follows a name such as api_key=, x-goog-api-key: or "API key provided:".
_NAMED_KEYS = re.compile(
    r"(api[ _-]?key(?: provided)?[\"']?\s*[:=]\s*b?[\"']?|[?&](?:key|token)=)[^\s\"'&,)}\]]+",
    re.IGNORECASE,
)
_BEARER = re.compile(r"(\bBearer\s+)[\w\-*.~+/=]{8,}", re.IGNORECASE)


def hide_secrets(text: str) -> str:
    """Return ``text`` with the configured keys, and anything shaped like a key, hidden."""
    settings = get_settings()
    configured = (
        settings.openai_api_key,
        settings.groq_api_key,
        settings.gemini_api_key,
        settings.ncbi_api_key,
        settings.langchain_api_key,
    )
    for key in configured:
        if key and len(key) >= _MIN_KEY_LENGTH:
            text = text.replace(key, HIDDEN).replace(quote(key, safe=""), HIDDEN)
    text = _KEY_SHAPES.sub(HIDDEN, text)
    text = _NAMED_KEYS.sub(rf"\g<1>{HIDDEN}", text)
    return _BEARER.sub(rf"\g<1>{HIDDEN}", text)
