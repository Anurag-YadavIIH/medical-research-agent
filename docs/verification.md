# Verification

## Evaluation methodology

`evaluations/` (Phase 7) implements four metrics as pure functions over a
run's `machine_json`, each against either real recorded fixtures or crafted
unit-test inputs — never live calls by default:

- **citation_completeness** — every PMID/DOI cited in the narrative or listed
  as a reference must exist in the retrieved set. A fabricated citation is a
  named hard failure; scoring 1.0 while citing one is structurally impossible.
- **extraction_accuracy** — extracted fields vs. a labelled gold set: exact
  match for `study_design`/`sample_size`, fuzzy (`difflib` ratio ≥ 0.6) for
  free text.
- **evidence_consistency** — the assigned evidence level must agree with the
  real `deterministic_level()` mapping (reused, not re-implemented) from
  `publication_types`. An unclassifiable publication type is surfaced as a
  gap, not silently passed.
- **hallucination_check** — every PMID/DOI anywhere in the output, plus every
  sample-size/p-value-shaped numeric claim in the narrative, must trace back
  to retrieved data.

```bash
make eval                      # fixtures only — no network, no LLM key needed
make eval ARGS="--live"        # real NCBI/CrossRef + a real configured LLM key
```

Reports land in `evaluations/reports/<timestamp>.{json,md}`. Full detail,
matching rules, and the fixture/gold-case layout: see
[`evaluations/README.md`](../evaluations/README.md).

## Verification status

What's actually been exercised, versus what is still open:

| Claim | Status | How it's verified |
|---|---|---|
| Pipeline wiring (7 agents → graph → API → DB) | ✅ Verified | More than 300 automated tests, real `build_research_graph()` run against fixtures (`tests/test_evaluation_runner.py`, `evaluations/`) |
| Anti-fabrication: no citation survives outside the retrieved set | ✅ Verified | Enforced in code (`citation_utils.py`, shared by `agents/summary.py` and the project chat service; `study_comparator.py`'s PMID filtering), tested directly with adversarial inputs |
| Deterministic evidence-level mapping | ✅ Verified | Reused (not duplicated) across the agent and the evaluator; parametrized tests covering every level + edge cases (bare "Review", empty/unmapped types) |
| Persistence transaction + rollback on failure | ✅ Verified | Direct repository-level test forces a commit failure and asserts rollback + no partial data survives |
| 503 pre-flight on missing LLM key, 500 on pipeline/DB failure, 200-with-warnings on partial success | ✅ Verified | API-level tests against all four states |
| Docker Compose stack (5 services, migration-on-start, healthchecks) | ✅ Verified | Brought up for real in June 2026; `/health`, `/docs`, the 503 path, and frontend↔backend connectivity all checked against running containers Started again on 30 December 2026 after the ports were limited to this computer: all services became healthy, and the pages, migrations, Redis and the 503 path were checked. No report was made in it. |
| Real PubMed/CrossRef HTTP integration | ✅ Verified | `services/pubmed.py` and `services/crossref.py` tested against respx-mocked *and* genuinely recorded real responses (`evaluations/fixtures/`) |
| **End-to-end run with a real LLM** (query understanding, abstract extraction, evidence evaluation, study comparison, narrative summary) | ✅ Verified | Two live `POST /research` calls on Groq/llama-3.3-70b-versatile (shut down by Groq in August 2026) across 2 real clinical questions, 20 total real PubMed studies retrieved and extracted. 0 fabricated citations (every cited PMID traced to the retrieved set), 0 hallucinated numeric claims, `warnings: []` on both runs. `sample_size` schema fix confirmed on 3 separate review-type studies (correctly left `sample_size` null with verbatim text in `sample_size_description`) with zero Groq 400s. This proves Groq narrative generation works end-to-end — it does not exercise Gemini (requires a billing-enabled project; free tier returns `limit: 0`, confirmed on two separate keys). With the current default, `openai/gpt-oss-120b`, one full run with hosted extraction passed on 27 December 2026; the runs with local extraction are listed [below](#full-runs-with-the-local-model). OpenAI models were run live on 27 and 28 December 2026, 15 reports in all: [token-thrift results](https://github.com/Anurag-YadavIIH/token-thrift/blob/main/docs/results.md). |
| Live NCBI rate-limit behavior under sustained real traffic | ⏳ **Pending sustained live use** | The pacing logic is implemented and unit-tested in isolation; it hasn't been observed under real multi-request load. |

## Full runs with the local model

On 27 December 2026 I asked the whole app one question nine times ("Does vitamin D supplementation reduce the
risk of falls in older adults?", 4 studies, `openai/gpt-oss-120b` on Groq for the other steps, SQLite instead of
Postgres, no Redis). The pass criteria were written down before each round.

| Round | Passed | What went wrong |
|---|---|---|
| 1 | 0 of 3 | Run 1: Groq had shut down the default model, `llama-3.3-70b-versatile`. Run 2: not scored, my test client hung up too early. Run 3: three report sections were empty. |
| 2 | 1 of 3 | Run 1: the report cited a study number with one wrong digit; the app removed it. Run 3: citations in round brackets, which the citation check did not recognise. |
| 3 | 2 of 3 | Run 3: Groq gave no structured answer for one study, so its appraisal was missing. |

- **The local extraction worked in all nine runs**, 4 of 4 studies each time, without the hosted model.
- **Each problem was fixed after it was found:** a current default model, asking again when a section is empty,
  a citation check for every bracket style, and asking again when a study gets no structured answer. A wrong
  citation that the app removes with a warning counted as a pass in round 3, but not in round 2.
- **The last fix came after round 3.** It is covered by automated tests, not by another full run.
- This is one question. It shows that the parts work together, not how good the answers are.
