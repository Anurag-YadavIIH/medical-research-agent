"""Tests for the shared anti-fabrication citation utility."""

from __future__ import annotations

import pytest

from medical_research_agent.citation_utils import (
    strip_fabricated_citations,
    strip_fabricated_doc_citations,
)


def test_keeps_citations_for_valid_pmids() -> None:
    text = "Symptoms improved [PMID: 123] and recurred [PMID: 456]."
    cleaned, fabricated = strip_fabricated_citations(text, {"123", "456"})

    assert cleaned == text
    assert fabricated == []


def test_strips_citations_for_unknown_pmids() -> None:
    text = "Symptoms improved [PMID: 123] and recurred [PMID: 999]."
    cleaned, fabricated = strip_fabricated_citations(text, {"123"})

    assert cleaned == "Symptoms improved [PMID: 123] and recurred ."
    assert fabricated == ["999"]


def test_no_citations_is_a_no_op() -> None:
    cleaned, fabricated = strip_fabricated_citations("No citations here.", {"123"})

    assert cleaned == "No citations here."
    assert fabricated == []


def test_doc_citations_keeps_valid_and_strips_unknown() -> None:
    text = "Per the abstract [DOC: abc-123], outcomes improved [DOC: zzz-999]."
    cleaned, fabricated = strip_fabricated_doc_citations(text, {"abc-123"})

    assert cleaned == "Per the abstract [DOC: abc-123], outcomes improved ."
    assert fabricated == ["zzz-999"]


REAL, OTHER, FAKE = "41531181", "9706722", "42704868"


@pytest.mark.parametrize(
    "form",
    [
        "[PMID: {}]", "[PMID:{}]", "[PMID {}]", "(PMID {})", "(PMID: {})", "(pmid:{})",
        "[{}]", "({})", "PMID {}", "PMID: {}", "PMID#{}", "PMID-{}", "PMID: [{}]", "PMID ({})",
        "**PMID:** {}", "PubMed ID {}", "PubMed ID: {}", "\u3010PMID: {}\u3011",
        "\uFF08PMID {}\uFF09",
        "PMID\u00a0{}", "(PMID\u202f{})", "PMID\u2011{}", "https://pubmed.ncbi.nlm.nih.gov/{}/",
    ],
)  # fmt: skip
def test_every_form_is_checked_and_rewritten(form) -> None:
    text = "Falls did not change " + form + " in this trial."

    kept, fabricated = strip_fabricated_citations(text.format(REAL), {REAL})
    assert (kept.count(f"[PMID: {REAL}]"), kept.count(REAL), fabricated) == (1, 1, [])
    assert kept.endswith(" in this trial.")

    cleaned, fabricated = strip_fabricated_citations(text.format(FAKE), {REAL})
    assert FAKE not in cleaned
    assert fabricated == [FAKE]


@pytest.mark.parametrize(
    "text",
    [
        "[PMID: {}, {}, {}]", "(PMIDs {}, {} and {})", "[PMID: {}; PMID: {}; PMID: {}]",
        "PMIDs {}, {}, and {}", "({}; {}; {})", "[PMID: {}][PMID: {}][PMID: {}]",
        "(PMID {} / {} / {})",
    ],
)  # fmt: skip
def test_lists_keep_the_real_studies_only(text) -> None:
    cleaned, fabricated = strip_fabricated_citations(text.format(REAL, FAKE, OTHER), {REAL, OTHER})

    assert f"[PMID: {REAL}]" in cleaned
    assert f"[PMID: {OTHER}]" in cleaned
    assert FAKE not in cleaned
    assert fabricated == [FAKE]


def test_citation_next_to_other_text_in_brackets() -> None:
    text = f"No effect (Smith et al., 2023; PMID {REAL}) or harm (Lee, 2020; PMID {FAKE})."
    cleaned, fabricated = strip_fabricated_citations(text, {REAL})

    assert cleaned == f"No effect (Smith et al., 2023; [PMID: {REAL}]) or harm (Lee, 2020; )."
    assert fabricated == [FAKE]


def test_unlabelled_eight_digit_number_is_checked() -> None:
    cleaned, fabricated = strip_fabricated_citations(f"Trial {REAL} and trial {FAKE}.", {REAL})

    assert cleaned == f"Trial [PMID: {REAL}] and trial ."
    assert fabricated == [FAKE]


@pytest.mark.parametrize(
    "text",
    [
        "In 2020 (2019-2021), 2495 participants took 1600 IU/day (n = 2,495).",
        "A cohort of 12,345,678 adults and 12345678 patients took 24000 IU (10\u202f000 IU).",
        "HR 1.07 (0.72-1.58), p=0.00012345, NCT01463813, doi 10.1000/12345678.",
        "PMID [PMID: 41531181], 2023, 216 patients.",
        "Per PubMed 2023, 1234567 people were screened (2023).",
    ],
)
def test_other_numbers_are_left_alone(text) -> None:
    assert strip_fabricated_citations(text, {REAL}) == (text, [])


@pytest.mark.parametrize("unit", ["12345678 ", "PMID", "PMID: ", " and ", ", ", "[PMID 1, "])
def test_odd_long_text_does_not_hang(unit) -> None:
    # Took exponential time with a simpler pattern.
    strip_fabricated_citations("[" + unit * 1000, {REAL})
