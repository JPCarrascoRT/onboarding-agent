# onboarding-rag

Local RAG service that answers new-hire questions grounded in Confluence content. Exposes a REST API (and SSE streaming) that takes a natural-language question and returns a cited answer with links back to the source Confluence pages.

---

## Architecture

```
INGESTION (offline)
  Confluence REST API
       │
  ConfluenceClient (retry + backoff)
       │
  Parser (XHTML → Markdown, macro dispatch)
       │
  ImageCaptioner (Haiku 4.5 vision, SHA-256 cache)
       │
  Chunker (MarkdownHeaderTextSplitter + atomic overrides)
       │
  BGE-M3 embeddings ──► Chroma (local disk)

QUERY PATH (online, per request)
  User question ──► BGE-M3 embed ──► Chroma top-50
       ──► BGE cross-encoder reranker top-5
       ──► Claude Haiku 4.5 (cached system prompt, inline [N] citations)
       ──► FastAPI response  {answer, sources, latency_ms}
```

See [`TDD.md`](TDD.md) for the full Technical Design Document including trade-off analysis and production readiness plan.

---

## Prerequisites

- Python 3.12
- [`uv`](https://github.com/astral-sh/uv) — install via `curl -LsSf https://astral.sh/uv/install.sh | sh`
- A Confluence Cloud account with an [API token](https://id.atlassian.com/manage-profile/security/api-tokens)
- An [Anthropic API key](https://console.anthropic.com/)

---

## Setup

```bash
# 1. Clone and enter the repo
git clone <repo-url> onboarding-agent
cd onboarding-agent

# 2. Install dependencies into .venv/
uv sync --dev

# 3. Configure environment
cp .env.example .env
$EDITOR .env
```

Minimum `.env` for ingestion + query:

```env
CONFLUENCE_URL=https://yourorg.atlassian.net/wiki
CONFLUENCE_USERNAME=you@yourorg.com
CONFLUENCE_API_TOKEN=your_token_here
ANTHROPIC_API_KEY=sk-ant-...
```

Optional settings (all have defaults):

```env
CONFLUENCE_EXCLUDE_SPACES=ARCHIVE,TEMP   # comma-separated space keys to skip
CONFLUENCE_MAX_PAGES=2000                # hard safety cap on ingestion
ANTHROPIC_MODEL=claude-haiku-4-5         # LLM model
LOG_LEVEL=INFO
CHROMA_PERSIST_DIR=./chroma_db
ADMIN_TOKEN=change-me                    # required to call POST /admin/ingest
```

---

## Running the project

### Step 1 — Verify Confluence connectivity

```bash
uv run python scripts/test_confluence.py
```

Expected output:
```
Confluence base URL: https://yourorg.atlassian.net/wiki
Confluence user:     you@yourorg.com

  1. list_spaces — auth + URL reachable
  OK   Found 4 global space(s): ENG, HR, ONBOARD, SALES

  2. count_pages — CQL search works
  OK   341 page(s) in ENG.

  3. get_page — body.storage readable
  OK   Page id='12345' title='Welcome to Engineering'
```

### Step 2 — Discover spaces before ingesting

```bash
uv run python scripts/ingest.py --list-spaces
```

Prints a table of all discovered spaces and estimated page counts. Use this to decide what to add to `CONFLUENCE_EXCLUDE_SPACES`.

### Step 3 — Dry run (enumerate without embedding)

```bash
uv run python scripts/ingest.py --dry-run
```

Logs every page that would be ingested. Stops at `CONFLUENCE_MAX_PAGES`.

### Step 4 — Full ingest

```bash
uv run python scripts/ingest.py
```

Progress logs per page:
```
[ENG 1/5] [page 1/341] Welcome to Engineering — OK
[ENG 1/5] [page 2/341] GitHub Access Guide — OK
...
Ingestion complete. 341 pages, 1,203 chunks, 12 errors.
```

First run downloads BGE-M3 (~2.3 GB) and the cross-encoder model. Subsequent runs use the Hugging Face cache.

### Step 5 — Start the API

```bash
uv run uvicorn onboarding_rag.api.main:app --reload --port 8000
```

### Step 6 — Ask a question

```bash
curl -X POST http://localhost:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"query": "How do I request access to GitHub?"}'
```

Response:
```json
{
  "answer": "To request GitHub access, submit a ticket to the IT help desk [1]. Access is typically provisioned within one business day [2].",
  "sources": [
    {"title": "GitHub Access Guide", "url": "https://yourorg.atlassian.net/wiki/...", "section": "Requesting Access"},
    {"title": "IT Onboarding Checklist", "url": "https://yourorg.atlassian.net/wiki/...", "section": "Day 1 Setup"}
  ],
  "latency_ms": 1243
}
```

### Step 7 — Incremental ingest (after updates)

```bash
uv run python scripts/ingest.py --incremental
```

Uses CQL `lastmodified > <last_run_ts>` to re-embed only changed pages.

---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/chat` | Synchronous Q&A. Body: `{query, conversation_id?}` |
| `POST` | `/chat/stream` | SSE-streamed answer tokens + final `sources` event |
| `GET` | `/health` | Liveness check + Chroma collection size |
| `POST` | `/admin/ingest` | Trigger ingestion. Requires `Authorization: Bearer <ADMIN_TOKEN>` |

---

## Streaming example

```bash
curl -N -X POST http://localhost:8000/chat/stream \
     -H "Content-Type: application/json" \
     -d '{"query": "What is the PTO policy?"}'
```

Events:
```
data: {"type":"token","content":"The"}
data: {"type":"token","content":" PTO"}
...
data: {"type":"sources","sources":[{"title":"HR Policies","url":"...","section":"Time Off"}]}
data: [DONE]
```

---

## Quality gates

All four must pass before committing:

```bash
uv run ruff check src/ tests/ scripts/    # lint
uv run ruff format src/ tests/ scripts/   # format check
uv run mypy src/                          # strict type checking
uv run pytest                             # unit tests + coverage
```

Run a single test:
```bash
uv run pytest tests/test_config.py
uv run pytest tests/test_confluence_client.py::TestRetry::test_retries_on_429
```

---

## Project layout

```
src/onboarding_rag/
├── config.py              # Pydantic BaseSettings; .env loader; singleton
├── logging.py             # stdlib logging; idempotent
├── ingestion/
│   ├── confluence.py      # ConfluenceClient: pagination, retry, discovery
│   ├── parser.py          # body.storage XHTML → Markdown + macro dispatch
│   ├── image_captioner.py # Haiku 4.5 vision captions + SHA-256 disk cache
│   ├── chunker.py         # MarkdownHeaderTextSplitter + atomic overrides
│   └── pipeline.py        # End-to-end ingest orchestration
├── retrieval/
│   ├── embeddings.py      # BGE-M3 via HuggingFaceEmbeddings; factory
│   ├── vectorstore.py     # Chroma persistent store; get_retriever(k=50)
│   └── reranker.py        # CrossEncoderReranker (bge-reranker-v2-m3); top-5
├── graph/
│   ├── state.py           # RagState TypedDict
│   ├── nodes.py           # retrieve(), rerank(), generate() — pure functions
│   └── graph.py           # LangGraph compile; module-level app singleton
├── prompts/
│   └── rag_prompt.py      # System prompt (>1024 tokens, cached) + user template
├── api/
│   ├── main.py            # FastAPI app + routes
│   ├── schemas.py         # ChatRequest / ChatResponse / Source models
│   └── dependencies.py    # Lifespan-managed singletons
└── eval/
    ├── dataset.py         # 30–50 (question, expected_answer, source_urls) tuples
    └── runner.py          # retrieval@5 + faithfulness LLM-judge scoring

scripts/
├── test_confluence.py     # Confluence connectivity acceptance test
├── ingest.py              # Ingest CLI: --list-spaces, --dry-run, --incremental
└── eval.py                # Print aggregate eval scores

tests/                     # All external services mocked; no real network calls
```

---

## Phase status

| Phase | Status | Output |
|-------|--------|--------|
| P1: Scaffold | done | Config, Confluence client with retry, acceptance test |
| P2: Parser | done | XHTML → Markdown, all macro types handled, image captioner |
| P3: Ingestion | done | Chunker, BGE-M3 embeddings, Chroma, ingest CLI |
| P4: Graph | done | LangGraph pipeline, prompt with citation rules, prompt caching |
| P5: API | done | FastAPI + SSE streaming, lifespan singletons, admin endpoint |
| P6: Eval | next | 30-question dataset, retrieval@5 + faithfulness baseline |
| P7: Iterate | — | Improve based on eval scores |

---

## End-to-end smoke test

```bash
# 1. Ingest
uv run python scripts/ingest.py

# 2. Start API
uv run uvicorn onboarding_rag.api.main:app --port 8000

# 3. Query
curl -s -X POST http://localhost:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"query": "How do I request access to GitHub?"}' | python -m json.tool

# 4. Health check
curl http://localhost:8000/health

# 5. Eval baseline (target: retrieval@5 ≥ 0.7, faithfulness ≥ 0.85)
uv run python scripts/eval.py
```
# onboarding-agent
