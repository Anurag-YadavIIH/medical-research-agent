# 🔬 Medical Research Agent

A multi-agent **evidence synthesis** system for clinicians and researchers. Ask a
clinical question and receive an evidence-based, **fully cited** summary generated
from biomedical literature.

> **⚠️ For research and educational purposes only. Clinical decisions should rely
> on professional judgment and full-text evidence review.** This system is an
> evidence-synthesis assistant, **not** a diagnosis or treatment engine. It never
> fabricates citations and explicitly states uncertainty when evidence is thin.

---

## Problem statement

Clinicians and researchers cannot keep pace with the volume of published
literature. Answering even a focused question ("What is the evidence for corneal
cross-linking in pediatric keratoconus?") requires searching PubMed, screening
abstracts, appraising study design and bias, reconciling conflicting findings,
and assembling references. This project automates that workflow with a transparent,
auditable pipeline of specialised agents — surfacing **levels of evidence**,
**study comparisons**, and **Vancouver-formatted references** rather than a single
opaque answer.

## Architecture

```mermaid
flowchart TD
    START([Clinical question]) --> QU[Query Understanding Agent]
    QU --> PS[PubMed Search Agent]
    PS --> CR[CrossRef Enrichment Agent]
    CR --> PR[Paper Reader Agent]
    PR --> EE[Evidence Evaluator Agent]
    EE --> SC[Study Comparator Agent]
    SC --> SU[Summary Agent]
    SU --> END([Report + machine JSON])

    PS -. NCBI E-utilities .-> EXT1[(PubMed)]
    CR -. REST .-> EXT2[(CrossRef)]
    subgraph Infra
      API[FastAPI] --- DB[(PostgreSQL)]
      API --- CACHE[(Redis)]
      UI[Streamlit] --- API
    end
```

**Stack:** Python 3.11 · FastAPI · LangGraph · OpenAI/Groq (provider abstraction)
· Streamlit · PostgreSQL · Redis · Docker Compose · pytest · ruff/black/mypy ·
optional LangSmith tracing.

## Agents

| Agent | Responsibility | Output |
|---|---|---|
| Query Understanding | Parse question into PICO + search strategy | `QueryUnderstanding` |
| PubMed Search | Retrieve studies via NCBI E-utilities | `list[Study]` |
| CrossRef Enrichment | Add DOI, citations, publisher, URL (best-effort) | enriched `Study` |
| Paper Reader | Extract design, sample, findings, limitations from abstracts | `ExtractedStudy` |
| Evidence Evaluator | Assign level-of-evidence + bias appraisal | `EvidenceAssessment` |
| Study Comparator | Reconcile agreement/conflict; identify strongest evidence | `StudyComparison` |
| Summary | Synthesise final report + Vancouver references + caveats | `EvidenceReport` |

## Installation

```bash
# 1. Clone and enter
git clone <repo-url> && cd medical-research-agent

# 2. Configure
cp .env.example .env        # fill in OPENAI_API_KEY / GROQ_API_KEY and NCBI_EMAIL

# 3a. Local dev (uv preferred)
uv sync --extra dev --extra frontend   # or: pip install -e ".[dev,frontend]"
make dev                               # API at http://localhost:8000/docs
make frontend                          # Streamlit at http://localhost:8501 (separate shell)

# 3b. Full stack
docker compose up --build   # API :8001 · Streamlit :8501 · Postgres · Redis
```

## Environment variables

See [`.env.example`](.env.example). Key ones: `DEFAULT_LLM_PROVIDER`,
`OPENAI_API_KEY`/`GROQ_API_KEY`, `NCBI_EMAIL` (required by NCBI) and `NCBI_API_KEY`
(higher rate limit), `CROSSREF_MAILTO`, `DATABASE_URL`, `REDIS_URL`, and the
`LANGCHAIN_*` LangSmith tracing toggles.

**Which hosted model?** Groq is the default because its free plan is enough to try the app: 100 requests a day, about
7 reports with 5 studies. For better reports set `DEFAULT_LLM_PROVIDER=openai`, which uses `gpt-6-luna` at about 0.3 cents
per report. In a small blind test (5 questions for `gpt-6-luna`, 4 for Groq, read by an AI model and not by a clinician), the
Groq reports had 29 statements that the abstracts do not support, and those of `gpt-6-luna` had 3.

## Optional: local extraction with Ollama

The Paper Reader can use a small local model instead of the hosted one. The hosted
model stays the default, and without these settings nothing changes.

> **⚠️ This does not keep the abstracts on your computer.** Only the extraction step
> becomes local. The Evidence Evaluator, Study Comparator and Summary agents still
> send the abstracts to `DEFAULT_LLM_PROVIDER`.

The model is Qwen3-1.7B, fine-tuned in the separate project
[`pico-extract-llm`](https://github.com/Anurag-YadavIIH/clinical-trial-llm-finetuning) and
stored as a 4-bit GGUF file. It is not published, so you need that project's
`serving/Modelfile` and model file:

```bash
ollama create pico-extract -f serving/Modelfile   # in the pico-extract-llm folder
```

Then set in `.env`:

```bash
EXTRACTION_BACKEND=ollama            # default: hosted
EXTRACTION_HOSTED_FALLBACK=false     # true: send a study to the hosted model if the local one fails
```

- **No silent switch.** If Ollama is not running, or an answer is cut off or does not
  match the schema, the study is reported under `warnings`. With the fallback on, the
  warning says which studies went to the hosted model. The log names the backend for
  every study (`extraction.done backend=ollama`).
- **Format check.** Before each run, a made-up abstract is sent and its token count is
  compared with the one from training. Another chat format is refused.
- **Memory.** The model is unloaded after every 10 abstracts and at the end, because
  Ollama keeps earlier prompts in RAM.
- With the API in Docker, `OLLAMA_BASE_URL` must point to the host, for example
  `http://host.docker.internal:11434` (not tested).

**Full runs with the local model**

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

**Known limits**

- **Fewer fields.** It fills population, intervention, comparator, outcomes and sample
  size. Objective, study design, main findings, statistical significance and
  limitations stay empty. The comparison and the summary then read the abstract itself.
- **Quality of the full model.** In the final test of `pico-extract-llm`, on 183 abstracts
  labelled by medical experts, the fine-tuned model scored a mean F1 of 0.602 over the four
  text fields, against 0.478 for the same model with a few-shot prompt (difference +0.124,
  95% interval 0.083 to 0.162).
- **The 4-bit version used here was scored on validation only**, on 464 abstracts with crowd
  labels: 0.608, against 0.619 for the full model. 3 of its answers were not valid JSON. It
  was not run on the final test, and not compared with the hosted model used here.
- **Weak on control groups:** in the final test the full model scored F1 0.398 and missed 20
  of the 53 labelled controls. No gain over prompting is shown for this field.
- **It often gives a sample size when it should give none.** Where the experts gave no clear
  total, the full model left it empty in only 15 of 37 abstracts. Check this number.
- It was trained on abstracts of randomised trials, so other study types are untested.
- **Speed:** about 5 s per abstract on a GTX 1050 (4 GB), plus the time to load the model.
- Abstracts over 8,000 characters are refused.

## Docker setup

```bash
# 1. Configure (once)
cp .env.example .env        # fill in OPENAI_API_KEY / GROQ_API_KEY and NCBI_EMAIL

# 2. Bring the stack up
docker compose up --build

# 3. Tear down (add -v to also drop the Postgres volume)
docker compose down [-v]
```

`docker compose up --build` runs five services:

| Service | Role |
|---|---|
| `postgres` | Database. Has a healthcheck (`pg_isready`). |
| `redis` | Cache. Has a healthcheck (`redis-cli ping`). |
| `migrate` | One-shot: runs `alembic upgrade head` once Postgres is healthy, then exits. Re-running the stack re-runs this — it's a no-op if the schema is already current. |
| `backend` | FastAPI app. Only starts once `migrate` has exited successfully (`depends_on: migrate: condition: service_completed_successfully`) and `postgres`/`redis` are healthy. Has its own healthcheck against `GET /health`. |
| `frontend` | Streamlit UI. Only starts once `backend` is healthy. Reaches the API via `BACKEND_URL=http://backend:8000`. |

Tables are created exclusively through this `migrate` step (`alembic upgrade
head`) — the containerized path never relies on `Base.metadata.create_all`.
Migrations are not baked into the image at build time; `docker/backend.Dockerfile`
only copies `alembic.ini` and `alembic/` into the image, and the actual
`alembic upgrade head` only runs at container start, as the `migrate` service's
command.

Once up: API at `http://localhost:8001` (`/docs` for Swagger), Streamlit at
`http://localhost:8501`. `GET /health` reports `"redis": "ok"` once the stack
is running (it shows `"unavailable"` if you run the API standalone with `make
dev` and no local Redis). `POST /research` returns a `503` with an actionable
message if no LLM provider key is set in `.env`.

### Opening the app to your network

By default the app can only be reached from the computer it runs on, with Docker or
without it.

> **⚠️ The app has no login.** If you open it to a network, everyone on that network can
> use it, spend your API credit, and read, change or delete your projects. Do this only on
> a network you trust, and put a proxy with a login in front of it for anything more.

With Docker, set `PUBLISH_ADDRESS=0.0.0.0` in `.env` and run `docker compose up` again.
This opens the API and the web page. Postgres and Redis stay on this computer only.
Without Docker, start `uvicorn` with `--host 0.0.0.0` or `streamlit run` with
`--server.address 0.0.0.0`.

To generate a new migration after changing the SQLAlchemy models:

```bash
docker compose up -d postgres   # or point DATABASE_URL at any reachable Postgres
DATABASE_URL=postgresql+asyncpg://mra:mra@localhost:5432/mra \
  uv run alembic revision --autogenerate -m "describe the change"
DATABASE_URL=postgresql+asyncpg://mra:mra@localhost:5432/mra \
  uv run alembic upgrade head   # verify it applies cleanly
```

## API

| Method | Path | Description |
|---|---|---|
| POST | `/research` | Run the synthesis pipeline for a question (normal, ungrouped search) |
| GET | `/studies/{query_id}` | Retrieve persisted studies for a prior query |
| POST | `/projects` | Create a project |
| GET | `/projects` | List projects |
| GET | `/projects/{id}` | Project detail: scoped search history + paper corpus |
| DELETE | `/projects/{id}` | Delete a project (cascades to its history/corpus/chat) |
| POST | `/projects/{id}/research` | Same pipeline as `/research`, scoped to a project |
| POST | `/projects/{id}/documents` | Upload a paper PDF into a project's chat corpus |
| POST | `/projects/{id}/chat` | Ask a question grounded only in that project's papers |
| GET | `/projects/{id}/chat` | Retrieve a project's chat history |
| GET | `/health` | Liveness + dependency checks |
| GET | `/docs` | OpenAPI / Swagger UI |

## Projects: scoped search, PDF upload, and grounded chat

A Claude-Projects/NotebookLM-style workspace layered on top of the same
pipeline, with **normal search left completely untouched**:

- **Scoped search** — searching inside a project tags the results with that
  project and accumulates them into its history, instead of the anonymous,
  ungrouped history that `/research` always produces.
- **PDF upload** — add a paper that isn't on PubMed (or a full-text PDF you
  already have); it's chunked and embedded alongside PubMed results.
- **Chat** — ask questions answered only from that project's accumulated
  papers (PubMed abstracts/findings + uploaded PDF chunks), via real
  embedding-based retrieval (cosine similarity over per-project chunks — see
  `services/embeddings.py`), not the LLM's general knowledge. The same
  anti-fabrication discipline as the narrative report applies: the model may
  cite only `[DOC: <id>]` for ids actually present in its retrieved context;
  anything else is stripped before the reply is returned
  (`citation_utils.py`, shared with `agents/summary.py`).

No vector database: per-project corpora are small (tens to low hundreds of
chunks), so each chunk's embedding is stored as a plain JSON float array
(reusing the existing dialect-portable `_JSONType`) and ranked with a
pure-Python cosine similarity scan — real retrieval, without the
infrastructure weight of a Postgres `vector` extension at this scale.

Chat requires `EMBEDDING_PROVIDER`'s key to be configured (`OPENAI_API_KEY`
by default) — see [Environment variables](#environment-variables) and the
[Security notes](#security-notes) below for the PDF upload bound.

## Screenshots

> **Note:** the screenshots below predate a frontend UX refresh (light theme,
> reading links per study, an at-a-glance evidence summary, the Raw JSON tab
> removed, free-text search keywords). They still reflect real pipeline output
> shape; new screenshots are pending a retake against the refreshed UI.

These are real renders of the live Streamlit UI, driven against a genuine run
of the LangGraph pipeline (real PubMed/CrossRef data for 3 actual randomized
trials on corneal cross-linking, recorded as fixtures — see
[`evaluations/README.md`](evaluations/README.md)). The LLM steps in this
particular run used the evaluation harness's deterministic stub rather than a
live model call, since no LLM key is provisioned in the environment that
generated these — see [Verification status](#verification-status) below for
exactly what that does and doesn't prove.

| Evidence Summary | Study Comparison |
|---|---|
| ![Evidence Summary](docs/screenshots/01_evidence_summary.png) | ![Study Comparison](docs/screenshots/02_study_comparison.png) |

| Study Details | References |
|---|---|
| ![Study Details](docs/screenshots/03_study_details.png) | ![References](docs/screenshots/04_references.png) |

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
[`evaluations/README.md`](evaluations/README.md).

## Verification status

What's actually been exercised, versus what's still pending a real LLM key:

| Claim | Status | How it's verified |
|---|---|---|
| Pipeline wiring (7 agents → graph → API → DB) | ✅ Verified | 309 automated tests, real `build_research_graph()` run against fixtures (`tests/test_evaluation_runner.py`, `evaluations/`) |
| Anti-fabrication: no citation survives outside the retrieved set | ✅ Verified | Enforced in code (`citation_utils.py`, shared by `agents/summary.py` and the project chat service; `study_comparator.py`'s PMID filtering), tested directly with adversarial inputs |
| Deterministic evidence-level mapping | ✅ Verified | Reused (not duplicated) across the agent and the evaluator; parametrized tests covering every level + edge cases (bare "Review", empty/unmapped types) |
| Persistence transaction + rollback on failure | ✅ Verified | Direct repository-level test forces a commit failure and asserts rollback + no partial data survives |
| 503 pre-flight on missing LLM key, 500 on pipeline/DB failure, 200-with-warnings on partial success | ✅ Verified | API-level tests against all four states |
| Docker Compose stack (5 services, migration-on-start, healthchecks) | ✅ Verified | Brought up for real this session; `/health`, `/docs`, the 503 path, and frontend↔backend connectivity all checked against running containers |
| Real PubMed/CrossRef HTTP integration | ✅ Verified | `services/pubmed.py` and `services/crossref.py` tested against respx-mocked *and* genuinely recorded real responses (`evaluations/fixtures/`) |
| **End-to-end run with a real LLM** (query understanding, abstract extraction, evidence evaluation, study comparison, narrative summary) | ✅ Verified | Two live `POST /research` calls on Groq/llama-3.3-70b-versatile (shut down by Groq in August 2026) across 2 real clinical questions, 20 total real PubMed studies retrieved and extracted. 0 fabricated citations (every cited PMID traced to the retrieved set), 0 hallucinated numeric claims, `warnings: []` on both runs. `sample_size` schema fix confirmed on 3 separate review-type studies (correctly left `sample_size` null with verbatim text in `sample_size_description`) with zero Groq 400s. This proves Groq narrative generation works end-to-end — it does not exercise OpenAI (held in reserve, not run live) or Gemini (requires a billing-enabled project; free tier returns `limit: 0`, confirmed on two separate keys). With the current default, `openai/gpt-oss-120b`, one full run with hosted extraction passed on 27 December 2026; the runs with local extraction are listed [above](#optional-local-extraction-with-ollama). |
| Live NCBI rate-limit behavior under sustained real traffic | ⏳ **Pending sustained live use** | The pacing logic is implemented and unit-tested in isolation; it hasn't been observed under real multi-request load. |

## Security notes

A self-audit (secret scanning across full git history, dependency CVE scan,
API/Docker hardening review) was run before publishing. Conscious, documented
trade-offs rather than oversights:

- **CORS allows only the local web page** (`http://localhost:8501` and
  `http://127.0.0.1:8501`, in `api/main.py`), so another website open in your browser
  cannot read the API's answers. The Streamlit page calls the API from its own server and
  does not need CORS. This is not a login.
- **`POST /research` has a minimal in-process rate limiter**
  (`api/rate_limit.py`): 10 requests/minute per client IP, returning 429 once
  exceeded. It's a local, in-memory sliding window — state resets on process
  restart and is **not** shared across replicas. It's enough to stop a single
  client from trivially burning LLM/NCBI quota against this single-instance
  deployment; it is **not** a substitute for real infra-level rate limiting
  (an API gateway or a Redis-backed limiter) in a multi-replica production
  deployment.
- **Only this computer can reach the app by default.** All published Docker ports are bound
  to `127.0.0.1`, and so are `make dev` and `make frontend`. There is no login, so opening
  it is a [deliberate step](#opening-the-app-to-your-network).
- **Keys are hidden in errors and logs** (`redaction.py`). Provider keys and the NCBI key
  are replaced with `[hidden]` in warnings, API error messages, log lines and tracebacks,
  also inside a web address. It covers the keys in your settings and common key shapes, so
  a key of an unknown kind that is not in the settings could still get through.
- **Postgres/Redis host port mappings in `docker-compose.yml`**
  (`127.0.0.1:5432:5432`, `127.0.0.1:6380:6379`) are a local-dev convenience only — neither
  `backend` nor `migrate` need them; both talk to `postgres:5432`/`redis:6379`
  over the internal Compose network. Drop these `ports:` entries in any real
  deployment.
- **Base-image CVEs**: Docker Scout flags a handful of HIGH/CRITICAL CVEs
  (`perl`, `wheel`, `quinn-proto`) that come from the `python:3.11-slim`
  (Debian) base image and its build toolchain, not from this project's own
  dependencies (`pip-audit` against the resolved `uv.lock` set reports zero
  known vulnerabilities). These are tracked for resolution on the next
  `python:3.11-slim` base image bump rather than worked around here.
- **No real secret has ever been committed** to this repo, on any branch, at
  any point in its history (verified by a full `git log --all -p` history
  scan plus a tree-walk for any `.env` file ever existing). `.env.example`
  ships only blank placeholders for every provider key.
- **PDF uploads are bounded** (`api/routes/projects.py`): only
  `application/pdf` is accepted, capped at 15 MB, 200 pages, and 200k
  extracted characters (`services/pdf_extraction.py`) — all three **reject**
  the upload outright rather than silently truncating it, so a corpus entry
  is never silently incomplete. Filenames are capped at 255 chars, and each
  project's chat corpus is capped at 200 documents total (`MAX_DOCUMENTS_PER_PROJECT`)
  — a project-scoped search that would push past the cap skips the overflow
  and surfaces a warning rather than failing the search itself. The
  per-project `keywords` search field is similarly bounded (max 20 items,
  100 chars each) against the same class of LLM-cost-amplification risk.
  `/projects` endpoints sit behind the same per-IP rate limiter as
  `/research`.
- **Upload size checking is bounded-streaming, not zero-buffering.** The
  upload route fast-rejects on a declared `Content-Length` header before
  reading anything, then reads the body in 1 MB chunks and aborts as soon as
  the running total exceeds 15 MB (`_read_upload_bounded` in
  `api/routes/projects.py`) — memory use is capped at roughly
  `15 MB + 1 MB` regardless of what a client sends, rather than the previous
  behavior of buffering the entire body before checking its size. This is
  **not** a true zero-buffering streaming guarantee (a client can still force
  up to ~16 MB of buffering per request before rejection), and there is no
  request-body-size cap at the ASGI/uvicorn layer itself — for a genuinely
  multi-tenant or internet-facing deployment, terminate uploads at a reverse
  proxy with its own body-size limit (e.g. nginx `client_max_body_size`)
  ahead of this app, the same way the in-process rate limiter above is
  documented as not a substitute for infra-level rate limiting.
- **Project chat won't answer from nothing.** Before calling the chat model
  at all, retrieved chunks are filtered to those scoring at least 0.3 cosine
  similarity to the question (`MIN_RELEVANCE_SCORE` in `services/embeddings.py`)
  — if nothing clears that bar, the project returns a fixed "nothing relevant
  found" response without ever invoking the LLM. This is a structural
  decline, not reliance on the model choosing to say "I don't know."

## Future improvements

- Automatic full-text retrieval (PMC/Unpaywall) beyond abstracts — Projects
  partially addresses this today via manual PDF upload, but auto-fetching
  full text for PubMed results themselves is still future work.
- GRADE-based grading and risk-of-bias tooling (RoB 2 / ROBINS-I cues).
- Parallel fan-out for per-study extraction with LangGraph map-reduce.
- Human-in-the-loop review checkpoints and exportable PRISMA-style flow.
- Proper ANN-indexed vector retrieval (e.g. pgvector) if per-project corpora
  ever grow large enough that the current pure-Python cosine scan stops
  being the right trade-off.

## Build phases

✅ 1. Scaffolding · ✅ 2. PubMed + CrossRef · ✅ 3. LangGraph agents ·
✅ 4. FastAPI · ✅ 5. Streamlit · ✅ 6. Docker · ✅ 7. Evaluation ·
✅ 8. Testing + docs.

## License

MIT.
