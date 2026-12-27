"""Tests for asking a hosted model again when it gives no structured answer."""

from __future__ import annotations

import pytest

from medical_research_agent.agents.evidence_evaluator import (
    EvidenceEvaluatorAgent,
    _LLMJudgment,
)
from medical_research_agent.agents.paper_reader import PaperReaderAgent
from medical_research_agent.agents.summary import SummaryAgent
from medical_research_agent.models.state import ResearchState
from medical_research_agent.models.study import ExtractedStudy, Study

EVALUATOR = "medical_research_agent.agents.evidence_evaluator"
READER = "medical_research_agent.agents.paper_reader"
STUDIES = [Study(pmid=f"9000000{i}", title="A", abstract="Synthetic text.") for i in (1, 2)]
GOOD = _LLMJudgment(strength="moderate", bias_risk="low")


def groq_error() -> RuntimeError:
    # The text Groq sent in a real run.
    return RuntimeError(
        "Error code: 400 - {'error': {'message': 'Tool choice is required, but model did not "
        "call a tool', 'type': 'invalid_request_error', 'code': 'tool_use_failed'}}"
    )


@pytest.mark.parametrize("failures", [[groq_error()], [None], [groq_error(), None]])
async def test_appraisal_is_asked_again(fake_chat_model, failures) -> None:
    fake_chat_model(EVALUATOR, *failures, GOOD, GOOD)

    delta = await EvidenceEvaluatorAgent().run(ResearchState(question="Q", studies=STUDIES))

    assert [a.strength for a in delta["assessments"]] == ["moderate", "moderate"]
    assert "errors" not in delta


async def test_a_study_that_keeps_failing_is_reported_and_the_others_go_on(
    fake_chat_model,
) -> None:
    fake_chat_model(EVALUATOR, *[groq_error() for _ in range(3)], GOOD)

    state = ResearchState(question="Q", studies=STUDIES)
    delta = await EvidenceEvaluatorAgent().run(state)

    assert [a.strength for a in delta["assessments"]] == ["", "moderate"]
    assert len(delta["errors"]) == 1
    assert "failed to appraise PMID 90000001" in delta["errors"][0]


async def test_other_errors_are_not_repeated(fake_chat_model) -> None:
    fake_chat_model(EVALUATOR, RuntimeError("Error code: 404 - model_not_found"), GOOD)

    delta = await EvidenceEvaluatorAgent().run(ResearchState(question="Q", studies=STUDIES))

    assert [a.strength for a in delta["assessments"]] == ["", "moderate"]
    assert "model_not_found" in delta["errors"][0]


async def test_hosted_extraction_is_asked_again(fake_chat_model) -> None:
    fake_chat_model(READER, groq_error(), ExtractedStudy(pmid="x", objective="Aim"))

    delta = await PaperReaderAgent().run(ResearchState(question="Q", studies=STUDIES[:1]))

    assert delta["extracted"] == [ExtractedStudy(pmid="90000001", objective="Aim")]
    assert "errors" not in delta


@pytest.mark.parametrize(("errors", "shown"), [(["evidence_evaluator: failed"], True), ([], False)])
async def test_the_report_says_that_an_earlier_step_failed(errors, shown) -> None:
    delta = await SummaryAgent().run(ResearchState(question="Q", errors=errors))

    assert ("an earlier step did not fully work" in delta["report"].markdown) == shown
