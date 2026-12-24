"""Extract study facts from an abstract with a local fine-tuned model in Ollama.

The model (Qwen3-1.7B, fine-tuned in the separate project ``pico-extract-llm``)
answers in its own small schema: four lists of phrases and a sample size. It was
trained on one exact prompt with thinking turned off, so the prompt, the options
and the thinking switch below must not be changed.

Every problem raises :class:`LocalExtractionError`. Nothing here ever falls back
to a hosted model; that decision belongs to the caller.
"""

from __future__ import annotations

import json
from typing import Annotated, Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from medical_research_agent.config import Settings, get_settings
from medical_research_agent.logging_config import get_logger
from medical_research_agent.models.study import ExtractedStudy

# Copied from pico-extract-llm (prompt hash ce013ecae631b7db; checked in the tests).
SYSTEM_PROMPT = """You extract facts from abstracts of clinical trials. Reply with one JSON \
object and nothing else: no explanation and no Markdown code fence.

The object has exactly these five keys:
- "population": list of phrases that say who took part, including their number, age, sex and \
condition.
- "intervention": list of phrases that name what was tested. If a treatment is compared with \
another active treatment, both belong here.
- "control": list of phrases that name a comparison without active treatment, such as placebo, \
usual care or no treatment. Use [] if there is none.
- "outcomes": list of phrases that name what was measured.
- "sample_size": the total number of participants as a whole number, or null if the abstract \
does not state it.

Rules for the four lists:
- Copy each phrase from the abstract word for word. Do not reword, shorten or join phrases.
- List every distinct mention, also when a later mention is a shorter or longer form of an \
earlier one.
- If exactly the same phrase appears again, list it once.
- Use [] when the abstract has nothing for a list."""

_NUM_CTX = 4096
_MAX_ANSWER_TOKENS = 1024
# Greedy decoding without a repeat penalty: a phrase may belong in two fields.
_OPTIONS: dict[str, Any] = {
    "temperature": 0,
    "top_k": 1,
    "repeat_penalty": 1.0,
    "seed": 0,
    "num_ctx": _NUM_CTX,
    "num_predict": _MAX_ANSWER_TOKENS,
}

# A longer text might not fit in the context, and Ollama could then cut it silently.
_MAX_ABSTRACT_CHARS = 8000

# Ollama keeps earlier prompts in RAM (up to 8 GB), which crashed the model on a
# laptop with 8 GB. Unloading it now and then clears them.
_UNLOAD_EVERY = 10

# A made-up abstract and the length of its full prompt with the tokenizer used in
# training. Another number means another chat format, e.g. thinking turned on.
_PROBE_ABSTRACT = (
    "Forty patients with asthma were randomised to drug A or placebo. "
    "Symptoms were measured after 4 weeks."
)
_PROBE_TOKENS = 272

log = get_logger("ollama_extraction")


class LocalExtractionError(RuntimeError):
    """Raised when the local model cannot give a complete, valid answer."""


Phrase = Annotated[str, StringConstraints(pattern=r"\S")]


class LocalAnswer(BaseModel):
    """The schema the model was trained on. Anything else is an invalid answer."""

    model_config = ConfigDict(extra="forbid", strict=True)

    population: list[Phrase]
    intervention: list[Phrase]
    control: list[Phrase]
    outcomes: list[Phrase]
    sample_size: int | None = Field(ge=1)


def build_messages(abstract: str) -> list[dict[str, str]]:
    """The exact chat messages the model was trained on."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Abstract:\n{abstract.strip()}"},
    ]


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def parse_answer(text: str) -> LocalAnswer:
    """The answer, or :class:`LocalExtractionError`. Nothing is repaired.

    The error names only the kind of problem, because the answer quotes the abstract.
    """
    try:
        data = json.loads(text, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        raise LocalExtractionError("The local model's answer is not valid JSON.") from None
    try:
        return LocalAnswer.model_validate(data)
    except ValidationError as exc:
        kinds = ", ".join(sorted({error["type"] for error in exc.errors()}))
        raise LocalExtractionError(
            f"The local model's answer does not match the schema ({kinds})."
        ) from None


def to_extracted_study(pmid: str, answer: LocalAnswer) -> ExtractedStudy:
    """Map the answer to the shared model. Fields the model does not know stay empty."""
    return ExtractedStudy(
        pmid=pmid,
        sample_size=answer.sample_size,
        population="; ".join(answer.population),
        intervention="; ".join(answer.intervention),
        comparator="; ".join(answer.control),
        outcomes=answer.outcomes,
    )


class OllamaExtractor:
    """Client for the local extraction model."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = self.settings.ollama_extraction_model
        self._answered = 0
        # trust_env=False: a proxy from the environment must never see the text.
        self._client = httpx.AsyncClient(
            base_url=self.settings.ollama_base_url,
            timeout=float(self.settings.ollama_timeout_seconds),
            trust_env=False,
        )

    async def check(self) -> None:
        """Stop early if Ollama or the model is missing, or the chat format differs."""
        data = await self._chat(_PROBE_ABSTRACT, {**_OPTIONS, "num_predict": 1})
        tokens = data.get("prompt_eval_count")
        if tokens != _PROBE_TOKENS:
            raise LocalExtractionError(
                f"The prompt has {tokens} tokens instead of {_PROBE_TOKENS}, so model "
                f"'{self._model}' would not see the format it was trained on."
            )

    async def extract(self, pmid: str, abstract: str) -> ExtractedStudy:
        """Extract one abstract, or raise :class:`LocalExtractionError`."""
        if len(abstract) > _MAX_ABSTRACT_CHARS:
            raise LocalExtractionError(
                f"The abstract has {len(abstract)} characters; the local model accepts "
                f"at most {_MAX_ABSTRACT_CHARS}."
            )
        if self._answered and self._answered % _UNLOAD_EVERY == 0:
            await self._unload()
        self._answered += 1

        data = await self._chat(abstract, _OPTIONS)
        if data.get("done_reason") != "stop":
            raise LocalExtractionError(
                f"The local model's answer was cut off (reason: {data.get('done_reason')})."
            )
        return to_extracted_study(pmid, parse_answer(data["message"]["content"]))

    async def aclose(self) -> None:
        """Free the memory used by the model and close the connection. Never raises."""
        try:
            await self._unload()
        except LocalExtractionError as exc:
            log.warning("ollama.unload_failed", error=str(exc))
        await self._client.aclose()

    async def _chat(self, abstract: str, options: dict[str, Any]) -> dict[str, Any]:
        data = await self._post(
            "/api/chat",
            {
                "model": self._model,
                "messages": build_messages(abstract),
                "stream": False,
                "think": False,  # on by default for this model, off in training
                "options": options,
            },
        )
        if not isinstance(data.get("message"), dict) or "content" not in data["message"]:
            raise LocalExtractionError("Ollama sent an answer without a message.")
        return data

    async def _unload(self) -> None:
        await self._post("/api/generate", {"model": self._model, "keep_alive": 0})

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        url = self.settings.ollama_base_url
        try:
            response = await self._client.post(path, json=body)
        except httpx.TimeoutException as exc:
            raise LocalExtractionError(f"Ollama at {url} did not answer in time.") from exc
        except httpx.HTTPError as exc:
            raise LocalExtractionError(f"Ollama is not reachable at {url}. Is it running?") from exc
        if response.status_code == httpx.codes.NOT_FOUND:
            raise LocalExtractionError(f"Ollama has no model '{self._model}'. See the README.")
        if response.is_error:
            raise LocalExtractionError(f"Ollama failed with HTTP {response.status_code}.")
        try:
            data = response.json()
        except ValueError as exc:
            raise LocalExtractionError("Ollama sent an answer that is not JSON.") from exc
        if not isinstance(data, dict):
            raise LocalExtractionError("Ollama sent an answer in an unknown format.")
        return data
