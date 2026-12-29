# Security notes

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
  it is a [deliberate step](setup.md#opening-the-app-to-your-network).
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
