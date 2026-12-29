# Setup

## Environment variables

See [`.env.example`](../.env.example). Key ones: `DEFAULT_LLM_PROVIDER`,
`OPENAI_API_KEY`/`GROQ_API_KEY`, `NCBI_EMAIL` (required by NCBI) and `NCBI_API_KEY`
(higher rate limit), `CROSSREF_MAILTO`, `DATABASE_URL`, `REDIS_URL`, and the
`LANGCHAIN_*` LangSmith tracing toggles.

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
