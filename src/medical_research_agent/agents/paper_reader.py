"""Extract structured clinical content from each study abstract."""

from __future__ import annotations

from typing import cast

from langchain_core.messages import HumanMessage, SystemMessage

from medical_research_agent.agents.base import BaseAgent
from medical_research_agent.llm.factory import get_chat_model
from medical_research_agent.llm.structured import ask_structured
from medical_research_agent.models.state import ResearchState
from medical_research_agent.models.study import ExtractedStudy, Study
from medical_research_agent.services.ollama_extraction import (
    LocalExtractionError,
    OllamaExtractor,
)

_SYSTEM_PROMPT = (
    "You are extracting structured clinical information strictly from the abstract "
    "text provided. Use ONLY information explicitly stated in the abstract. If a "
    "field is not stated, leave it empty — never infer, estimate, or guess values "
    "(including sample sizes or findings) that are not present in the text.\n\n"
    "For sample_size: put a number ONLY if the abstract reports a single participant/"
    "patient headcount (e.g. 50 patients, 140 eyes). If it instead reports a count of "
    "studies, trials, or any other non-participant quantity (e.g. '36 studies', "
    "'12 RCTs'), or several different counts with no single headcount, leave "
    "sample_size null and put the verbatim text in sample_size_description instead."
)


class PaperReaderAgent(BaseAgent):
    """Extract structured clinical content from each study abstract.

    ``EXTRACTION_BACKEND`` selects the hosted model (default) or a local one. A
    local failure is an error unless ``EXTRACTION_HOSTED_FALLBACK`` is on, and a
    fallback is always reported: it must never happen unnoticed.
    """

    name = "paper_reader"

    async def run(self, state: ResearchState) -> dict[str, object]:
        if self.settings.extraction_backend == "ollama":
            return await self._run_local(state.studies)
        return await self._run_hosted(state.studies)

    async def _run_hosted(self, studies: list[Study]) -> dict[str, object]:
        model = get_chat_model().with_structured_output(ExtractedStudy)
        extracted: list[ExtractedStudy] = []
        errors: list[str] = []

        for study in studies:
            if not study.abstract.strip():
                extracted.append(ExtractedStudy(pmid=study.pmid))
                continue
            try:
                result = cast(
                    ExtractedStudy,
                    await ask_structured(
                        model,
                        [
                            SystemMessage(content=_SYSTEM_PROMPT),
                            HumanMessage(
                                content=f"Abstract (PMID {study.pmid}):\n{study.abstract}"
                            ),
                        ],
                    ),
                )
                extracted.append(result.model_copy(update={"pmid": study.pmid}))
                self.log.info("extraction.done", pmid=study.pmid, backend="hosted")
            except Exception as exc:  # noqa: BLE001 - per-study failure shouldn't drop the rest
                errors.append(f"{self.name}: failed to extract PMID {study.pmid}: {exc}")

        update: dict[str, object] = {"extracted": extracted}
        if errors:
            update["errors"] = errors
        return update

    async def _run_local(self, studies: list[Study]) -> dict[str, object]:
        extracted: list[ExtractedStudy] = []
        failed: list[Study] = []
        errors: list[str] = []
        if not any(study.abstract.strip() for study in studies):
            return {"extracted": [ExtractedStudy(pmid=study.pmid) for study in studies]}

        extractor = OllamaExtractor(self.settings)
        try:
            try:
                await extractor.check()
            except LocalExtractionError as exc:
                if not self.settings.extraction_hosted_fallback:
                    raise
                errors.append(self._fallback_note("all studies", exc))
                failed = studies
            else:
                for study in studies:
                    if not study.abstract.strip():
                        extracted.append(ExtractedStudy(pmid=study.pmid))
                        continue
                    try:
                        extracted.append(await extractor.extract(study.pmid, study.abstract))
                        self.log.info("extraction.done", pmid=study.pmid, backend="ollama")
                    except LocalExtractionError as exc:
                        if self.settings.extraction_hosted_fallback:
                            errors.append(self._fallback_note(f"PMID {study.pmid}", exc))
                            failed.append(study)
                        else:
                            errors.append(
                                f"{self.name}: failed to extract PMID {study.pmid}: {exc}"
                            )
        finally:
            await extractor.aclose()

        if failed:
            try:
                hosted = await self._run_hosted(failed)
                extracted.extend(cast(list[ExtractedStudy], hosted["extracted"]))
                errors.extend(cast(list[str], hosted.get("errors", [])))
            except Exception as exc:  # noqa: BLE001 - keep what the local model did extract
                errors.append(f"{self.name}: the hosted fallback failed: {exc}")
            order = {study.pmid: i for i, study in enumerate(studies)}
            extracted.sort(key=lambda item: order[item.pmid])

        update: dict[str, object] = {"extracted": extracted}
        if errors:
            update["errors"] = errors
        return update

    def _fallback_note(self, what: str, exc: LocalExtractionError) -> str:
        self.log.warning("extraction.hosted_fallback", studies=what, reason=str(exc))
        return (
            f"{self.name}: local extraction failed for {what}, "
            f"sent to the hosted model instead: {exc}"
        )
