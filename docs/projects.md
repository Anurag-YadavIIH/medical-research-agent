# Projects: scoped search, PDF upload and chat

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
by default) — see [Environment variables](setup.md#environment-variables) and the
[Security notes](security.md) for the PDF upload bound.
