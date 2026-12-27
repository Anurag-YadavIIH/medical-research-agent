"""Shared anti-fabrication citation handling.

Used by both the Summary Agent (narrative report, cites ``[PMID: <id>]``) and
the project chat service (NotebookLM-style Q&A, cites ``[DOC: <id>]`` since
not every source has a PMID — an uploaded PDF doesn't). In both cases the LLM
is told to cite only ids explicitly given in its context, and anything it
writes outside that allowed set is stripped before it ever reaches a user —
citation safety is enforced in code, not just by prompting.
"""

from __future__ import annotations

import re

PMID_CITATION = re.compile(r"\[PMID:\s*([\w.-]+)\]")
DOC_CITATION = re.compile(r"\[DOC:\s*([\w.-]+)\]")

# Models do not always keep to "[PMID: 123]". Every form below is recognised, checked
# and rewritten to it, because a form that is not recognised would escape the check.
_LABEL = r"(?:PMIDs?|PubMed\s+IDs?)"
_OPEN, _CLOSE = r"[\[(\uFF08\u3010]", r"[\])\uFF09\u3011]"
# "*+" and "?+" never give characters back. Without them, a long list with no closing
# bracket would take exponential time.
_SEP = r"\s*+(?:[,;/&|\u3001]\s*+)?+(?:\b(?:and|or)\b\s*+)?+"
# With a label any number is an ID. Later numbers in a list and numbers without a label
# must look like a current PMID, so that years, sample sizes and doses are left alone.
_LABELLED = rf"{_LABEL}[\s:#*_=.\-\u2010-\u2014]*+\d++"
_LISTED = rf"(?:{_LABELLED}|(?<!\d)\d{{7,8}})(?!\d)"
_UNIT = (
    r"(?:%|[mk\u00B5]?g\b|IU\b|(?:adults|children|cases|participants|patients|people|persons)\b)"
)
_ANY_PMID = re.compile(
    "|".join(
        (
            r"\[PMID:\s*(?P<exact>[\w.-]+)\]",
            rf"(?P<group>{_OPEN}\s*+{_LISTED}(?:{_SEP}{_LISTED})*+\s*+{_CLOSE})",
            rf"(?P<nested>{_LABEL}[\s:]*+{_OPEN}\s*+\d++(?:{_SEP}\d{{7,8}})*+\s*+{_CLOSE})",
            rf"(?P<inline>\b{_LABELLED}(?:{_SEP}{_LISTED})*+)",
            rf"(?P<bare>(?<![\w.,/:\-])\d{{8}}(?![\w/\-]|[.,]\d|\s*{_UNIT}))",
        )
    ),
    re.IGNORECASE,
)
_PUBMED_URL = re.compile(
    r"(?:https?://)?(?:www\.)?(?:pubmed\.ncbi\.nlm\.nih\.gov|ncbi\.nlm\.nih\.gov/pubmed)/(\d+)/?",
    re.IGNORECASE,
)


def _strip_citations(
    text: str, valid_ids: set[str], pattern: re.Pattern[str]
) -> tuple[str, list[str]]:
    fabricated: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        cited_id = match.group(1)
        if cited_id in valid_ids:
            return match.group(0)
        fabricated.append(cited_id)
        return ""

    return pattern.sub(_replace, text), fabricated


def strip_fabricated_citations(text: str, valid_pmids: set[str]) -> tuple[str, list[str]]:
    """Remove every PMID that isn't in ``valid_pmids``, however it is written.

    The others are rewritten to ``[PMID: x]``. An unlabelled number counts as a PMID if it
    has 8 digits, or 7 to 8 digits alone in brackets. Returns the cleaned text and the list
    of fabricated ids that were dropped.
    """
    fabricated: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        exact = match.group("exact")
        ids = [exact] if exact else re.findall(r"\d+", match.group(0))
        fabricated.extend(pmid for pmid in ids if pmid not in valid_pmids)
        kept = " ".join(f"[PMID: {pmid}]" for pmid in ids if pmid in valid_pmids)
        # A list without brackets can end in the space before the next word.
        return kept + match.group(0)[len(match.group(0).rstrip()) :]

    text = _PUBMED_URL.sub(r"PMID \1", text)
    return _ANY_PMID.sub(_replace, text), fabricated


def strip_fabricated_doc_citations(text: str, valid_doc_ids: set[str]) -> tuple[str, list[str]]:
    """Remove any ``[DOC: x]`` citation whose id isn't in ``valid_doc_ids``.

    Returns the cleaned text and the list of fabricated ids that were dropped.
    """
    return _strip_citations(text, valid_doc_ids, DOC_CITATION)
