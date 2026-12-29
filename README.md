# Medical Research Agent

Ask a medical research question and get a report on what published studies say, with a source for every claim it cites.

> **For research and education only.** It is not a tool for diagnosis or treatment. Clinical decisions need professional judgment and the full text of the studies.

## At a glance

- **What:** a web app and API that search PubMed, read the study abstracts, grade the evidence and write a cited report.
- **Problem:** answering one focused question by hand means searching, reading many abstracts, comparing them and collecting references.
- **Result:** a report with 5 studies costs about 0.3 US cents with gpt-6-luna. In 5 test reports, 3 statements were not supported by the abstracts, so a person still has to check the sources.
- **How:** seven agents work in a fixed order. Citations to studies that were not found are removed by code, not left to the model.
- **Built with:** Python, LangGraph, LangChain, FastAPI, Streamlit, PostgreSQL, Redis, Docker Compose, OpenAI and Groq APIs, Ollama, pytest, GitHub Actions.

![The web page with a report on corneal cross-linking for keratoconus: 5 studies, the evidence summary and PubMed numbers after the findings.](docs/screenshots/evidence_summary.png)

*A real report, made by gpt-6-luna on 27 December 2026 from 5 PubMed studies and opened in the web page for this picture. I picked it because it read best in a small test. It does not say clearly that none of these abstracts mentions an untreated control group, which limits what they can prove. "Strongest evidence" is empty because PubMed gives none of the five a type that the app can grade.*

## In plain words

Doctors and researchers cannot read every new study. This app does the first round of reading for them. It finds studies on PubMed, a public library of medical papers, and notes who was studied, what was tested and what came out. It then says how strong each kind of study is, where the studies agree, and where they do not. Each finding links back to its study, so you can check it. The app reads only the abstracts, the short summaries at the start of a paper, so it can miss details that are in the full text.

## How it works

![Diagram of eight steps: understand the question, search PubMed, add details from CrossRef, read, grade, compare, write and check, and show the report. It runs on FastAPI, Streamlit, PostgreSQL, Redis and Docker Compose.](docs/figures/pipeline.png)

| Agent | What it does |
| --- | --- |
| Query Understanding | Splits the question into population, treatment, comparison and outcome, and plans the search |
| PubMed Search | Finds studies through the official NCBI interface |
| CrossRef Enrichment | Adds the DOI, citation count, publisher and link where it can |
| Paper Reader | Takes design, size, findings and limits from each abstract |
| Evidence Evaluator | Sets the evidence level with fixed rules, and asks the model for the risk of bias |
| Study Comparator | Shows where the studies agree and disagree |
| Summary | Writes the report with references in Vancouver style, and checks the citations |

## What it does

| Where studies agree and disagree | References with links to PubMed |
| --- | --- |
| ![Study Comparison tab with lists of agreements and disagreements between the studies.](docs/screenshots/study_comparison.png) | ![References tab with five numbered references, each with a PubMed link.](docs/screenshots/references.png) |

- **Cited reports.** Every report has a summary, clinical implications, limitations and references, and is also returned as JSON.
- **Projects.** Group your searches, upload PDFs, and chat with only the papers in that project. If nothing relevant is found, the app says so without asking the model. See [docs/projects.md](docs/projects.md).
- **Your choice of model.** OpenAI, Groq or Gemini, set in one file. Extraction can also run on your own computer, see [below](#optional-local-extraction-with-ollama).

## What I found

### A cheap model can be good enough, but not every free one is

![Bar charts for four setups. Cost per report in US cents: gpt-6.2-sol 5.7, gpt-6-luna with the final report by gpt-6.2-sol 1.0, gpt-6-luna 0.3, gpt-oss-120b on Groq 0.8. Unsupported statements: 0, 2 and 3 in 5 reports, and 29 in 4 reports.](docs/figures/models.png)

I made 19 real reports with four model setups. gpt-6-luna cost 95% less than gpt-6.2-sol. gpt-oss-120b on Groq has a free plan, but it made far more statements that the abstracts do not support. This was a small test, and an AI model read the reports, not a clinician. The three OpenAI setups are too close to rank with 5 questions. Method and limits: [token-thrift results](https://github.com/Anurag-YadavIIH/token-thrift/blob/main/docs/results.md).

### Testing the whole app found problems that unit tests did not

![Grid of nine full runs in three rounds. Round 1: two failed and one was not scored. Round 2: one passed and two failed. Round 3: two passed and one failed. Each box names the reason.](docs/figures/full_runs.png)

The automated tests passed, but the first full runs did not. I fixed each problem after it was found: a retired model, empty report sections, citations that the check did not recognise, and missing answers from the provider. The last fix came after round 3 and is covered by automated tests, not by another full run. This is one question, so it shows that the parts work together, not how good the answers are. Details: [docs/verification.md](docs/verification.md#full-runs-with-the-local-model).

## Why you can trust it, and where to be careful

- **Citations are checked by code.** The app removes any PubMed number that is not among the studies it found, and warns you.
- **Evidence levels follow fixed rules.** They come from the publication type that PubMed gives, not from the model.
- **Problems are shown.** If a step fails, the report carries a warning instead of hiding it.
- **More than 300 automated tests** run on every push, together with style and type checks. An [evaluation set](evaluations/README.md) replays recorded PubMed and CrossRef answers.
- **Private by default.** Only your computer can reach the app, and API keys are hidden in errors and logs. See [docs/security.md](docs/security.md).

**A real citation does not prove that the sentence is right.** One later report said that a review found no benefit from vitamin C, but that review was about other vitamins and zinc. Always open the source.

## Quick start

You need Git, [uv](https://docs.astral.sh/uv/), Python 3.11 or newer, and an API key from OpenAI, Groq or Gemini.

```bash
git clone https://github.com/Anurag-YadavIIH/medical-research-agent.git
cd medical-research-agent
cp .env.example .env
uv sync --extra dev --extra frontend
```

In `.env`, add your API key and your email address in `NCBI_EMAIL`, which PubMed requires. Then choose how to run it:

**With Docker**, which brings its own database and cache:

```bash
docker compose up --build
```

The web page is at http://localhost:8501 and the API at http://localhost:8001/docs.

**For development**, run only the database and cache in Docker. In `.env`, set `DATABASE_URL=postgresql+asyncpg://mra:mra@localhost:5432/mra` and `REDIS_URL=redis://localhost:6380/0`. Then use two terminals:

```bash
docker compose up -d postgres redis
uv run alembic upgrade head
uv run make dev        # API at http://localhost:8000/docs
uv run make frontend   # web page at http://localhost:8501
```

To run the tests, which need no key: `uv run pytest`.

**Which model?** Groq is the default because its free plan is enough to try the app, with about 7 reports a day. For better reports, set `DEFAULT_LLM_PROVIDER=openai`, which uses gpt-6-luna.

All settings, Docker details and opening the app to a network: [docs/setup.md](docs/setup.md).

## API

| Method | Path | What it does |
| --- | --- | --- |
| POST | `/research` | Answer a question with a report |
| GET | `/studies/{query_id}` | Get the studies of an earlier question |
| POST, GET | `/projects` | Create a project, or list all |
| GET, DELETE | `/projects/{id}` | Show or delete a project |
| POST | `/projects/{id}/research` | Ask a question inside a project |
| POST | `/projects/{id}/documents` | Upload a PDF |
| POST, GET | `/projects/{id}/chat` | Chat with the project's papers, or get the history |
| GET | `/health` | Check that the app and its services run |

## Optional: local extraction with Ollama

The Paper Reader can use a small model on your own computer: Qwen3-1.7B, which I fine-tuned in [clinical-trial-llm-finetuning](https://github.com/Anurag-YadavIIH/clinical-trial-llm-finetuning). It is off by default. On 183 abstracts labelled by experts, fine-tuning raised its mean F1 from 0.478 to 0.602.

- **Only extraction becomes local.** The other agents still send the abstracts to the hosted model.
- **It worked in all nine full runs**, with 4 of 4 studies each time.
- **It has weak spots.** It often misses control groups, and it does not extract the main findings.
- **The model is not published**, so you need to train it yourself first.

Setup, limits and scores: [docs/local-extraction.md](docs/local-extraction.md).

## Repository map

| Folder | What it holds |
| --- | --- |
| [src/medical_research_agent](src/medical_research_agent) | Agents, workflow, API, database and services |
| [frontend](frontend) | Streamlit web page |
| [evaluations](evaluations) | Evaluation set, recorded answers and metrics |
| [tests](tests) | Automated tests |
| [docs](docs) | Setup, projects, verification, security and local extraction |
| [docker](docker), [alembic](alembic) | Container images and database migrations |

## Status and limitations

The app works from question to report. These limits are known:

- **Abstracts only.** It does not fetch full texts. You can upload PDFs into a project.
- **Small tests.** The model comparison used 5 questions, and no clinician has reviewed the reports.
- **Bias ratings are a model's opinion.** They do not use a formal tool such as RoB 2 or GRADE.
- **No login.** Do not open the app to a network that you do not trust.
- **Docker:** I started all services on 30 December 2026 and checked the pages, the database and the cache. I have not yet made a report inside Docker.
- **Gemini** is supported in the code but has not been run live.

Next ideas: fetching free full texts, reading studies in parallel, and a review step for a person.

## How this was built

Built by Anurag Yadav, with help from Claude Code, an AI coding assistant.

## Data and licence

Study data comes from [PubMed](https://pubmed.ncbi.nlm.nih.gov/) through NCBI E-utilities and from [CrossRef](https://www.crossref.org/). The code is under the MIT licence.

## Contact

Anurag Yadav, [GitHub](https://github.com/Anurag-YadavIIH)
