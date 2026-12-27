"""Tests for the Summary agent — citation safety is enforced in code, not just prompting."""

from __future__ import annotations

import pytest

from medical_research_agent.agents.summary import SummaryAgent, _NarrativeSections
from medical_research_agent.models.comparison import StudyComparison
from medical_research_agent.models.state import ResearchState
from medical_research_agent.models.study import Study


def _studies(n: int) -> list[Study]:
    return [
        Study(
            pmid=f"9000000{i}",
            title=f"Synthetic Study {i}",
            authors=[f"Author{i} A"],
            journal="Journal of Synthetic Testing",
            publication_year=2023,
        )
        for i in range(1, n + 1)
    ]


def _full(**fields: str) -> _NarrativeSections:
    texts = {
        "evidence_summary": "Summary.",
        "clinical_implications": "Implications.",
        "limitations": "Limits.",
        "future_directions": "Next steps.",
    }
    return _NarrativeSections(**(texts | fields))


async def test_builds_vancouver_references_from_retrieved_metadata(fake_chat_model) -> None:
    fake_chat_model(
        "medical_research_agent.agents.summary",
        _full(evidence_summary="Some synthesized evidence [PMID: 90000001]."),
    )

    agent = SummaryAgent()
    state = ResearchState(question="Q", studies=_studies(3))

    delta = await agent.run(state)

    report = delta["report"]
    assert len(report.references) == 3
    assert report.references[0].pmid == "90000001"
    assert "Author1 A" in report.references[0].vancouver
    assert "Journal of Synthetic Testing" in report.references[0].vancouver
    assert "PMID: 90000001" in report.references[0].vancouver
    assert report.DISCLAIMER in report.markdown


async def test_strips_fabricated_pmid_citation_and_records_error(fake_chat_model) -> None:
    fake_chat_model(
        "medical_research_agent.agents.summary",
        _full(
            evidence_summary=(
                "Treatment A improved outcomes [PMID: 90000001], and so did an "
                "unrelated study [PMID: 12345678] that was never retrieved."
            )
        ),
    )

    agent = SummaryAgent()
    state = ResearchState(question="Q", studies=_studies(3))

    delta = await agent.run(state)

    report = delta["report"]
    assert "[PMID: 90000001]" in report.evidence_summary
    assert "12345678" not in report.evidence_summary
    assert any("12345678" in e for e in delta["errors"])


async def test_states_uncertainty_when_evidence_is_thin(fake_chat_model) -> None:
    fake_chat_model(
        "medical_research_agent.agents.summary",
        _full(evidence_summary="Limited findings observed."),
    )

    agent = SummaryAgent()
    state = ResearchState(question="Q", studies=_studies(1))

    delta = await agent.run(state)

    report = delta["report"]
    assert "only 1 study(ies) were retrieved" in report.evidence_summary
    assert "preliminary" in report.evidence_summary


async def test_no_studies_skips_llm_call_and_preserves_disclaimer(fake_chat_model) -> None:
    fake_chat_model("medical_research_agent.agents.summary")

    agent = SummaryAgent()
    state = ResearchState(question="Q")

    delta = await agent.run(state)

    report = delta["report"]
    assert report.references == []
    assert report.DISCLAIMER in report.markdown
    assert "preliminary" in report.markdown


async def test_llm_failure_still_produces_report_with_error(fake_chat_model) -> None:
    fake_chat_model("medical_research_agent.agents.summary", RuntimeError("llm down"))

    agent = SummaryAgent()
    state = ResearchState(question="Q", studies=_studies(3))

    delta = await agent.run(state)

    report = delta["report"]
    assert len(report.references) == 3
    assert any("llm down" in e for e in delta["errors"])


async def test_asks_again_when_a_section_is_empty(fake_chat_model) -> None:
    fake_chat_model(
        "medical_research_agent.agents.summary",
        _NarrativeSections(evidence_summary="Everything in one field."),
        _full(evidence_summary="Second answer."),
    )

    delta = await SummaryAgent().run(ResearchState(question="Q", studies=_studies(3)))

    report = delta["report"]
    assert report.evidence_summary == "Second answer."
    assert report.limitations == "Limits."
    assert "errors" not in delta
    assert "Missing" not in report.markdown


@pytest.mark.parametrize("last", [_NarrativeSections(), RuntimeError("llm down"), None])
async def test_sections_that_stay_empty_are_reported_and_the_best_answer_is_kept(
    fake_chat_model, last
) -> None:
    fake_chat_model(
        "medical_research_agent.agents.summary",
        _NarrativeSections(evidence_summary="Only a summary."),
        _full(limitations=" "),
        last,
    )

    delta = await SummaryAgent().run(ResearchState(question="Q", studies=_studies(3)))

    report = delta["report"]
    assert report.evidence_summary == "Summary."
    assert delta["errors"] == ["summary: the model left these sections empty: limitations"]
    assert report.markdown.count("the model did not write this section") == 1


async def test_invented_study_in_round_brackets_is_removed_with_a_visible_warning(
    fake_chat_model,
) -> None:
    fake_chat_model(
        "medical_research_agent.agents.summary",
        _full(evidence_summary="It worked (PMID 90000001). It also helped here (PMID 12345678)."),
    )

    delta = await SummaryAgent().run(
        ResearchState(
            question="Q",
            studies=_studies(3),
            comparison=StudyComparison(agreements=["Both agree (PMID 90000002, 87654321)."]),
        )
    )

    report = delta["report"]
    assert report.evidence_summary == "It worked [PMID: 90000001]. It also helped here ."
    assert report.comparison.agreements == ["Both agree [PMID: 90000002]."]
    assert "were removed from this report" in report.markdown
    assert [("12345678" in e, "87654321" in e) for e in delta["errors"]] == [
        (True, False),
        (False, True),
    ]
