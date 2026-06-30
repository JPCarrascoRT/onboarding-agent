# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

Local RAG service that answers new-hire questions grounded in Confluence content. Exposes a REST API (a UI already exists consuming it). Takes a natural-language question and returns a cited answer.

**Scope decisions locked in design:**
- RAG chatbot, not a true agent — linear `retrieve → rerank → generate` flow
- No ACL enforcement in MVP — bot uses the operator's Confluence API token, inherits those permissions
- <1,000 Confluence pages in scope
- Local-first — outbound calls only to Confluence API (ingestion) and Anthropic API (generation)

---

## Tech stack (locked)

| Layer | Choice | Reason |
|---|---|---|
| Language / env | Python 3.12, `uv` | **Hard constraint:** `BAAI/bge-m3` embeddings and `BAAI/bge-reranker-v2-m3` cross-encoder run via `sentence-transformers`, which is Python-only. No viable JS path for local cross-encoder inference. All other library choices (LangGraph, `atlassian-python-api`, `beautifulsoup4`) follow from this. |
| Confluence client | `atlassian-python-api` | Mature, handles pagination |
| HTML→Markdown | `beautifulsoup4` + custom macro post-processor | LangChain's `ConfluenceLoader` strips tags but mishandles `<ac:structured-macro>` |
| Chunking | `MarkdownHeaderTextSplitter` + parent-doc retrieval | Section-aware; preserves hierarchy |
| Embeddings | **BGE-M3** (`BAAI/bge-m3`) via `langchain-huggingface` | 8192-token context, multilingual, hybrid-ready |
| Vector DB | **Chroma** (persistent, local disk) | Fine at <1K pages; persists to `./chroma_db` |
| Reranker | `BAAI/bge-reranker-v2-m3` via `CrossEncoderReranker` | Local SOTA cross-encoder; top-50 → top-5 |
| LLM | **Haiku 4.5** (`claude-haiku-4-5`) via `langchain-anthropic` | Prompt caching enabled via Anthropic SDK |
| Orchestration | **LangGraph** | Stateful nodes, easy to extend with conditional branches later |
| API | FastAPI + Uvicorn + SSE for streaming | Standard, async-native |
| Config | `pydantic-settings` + `.env` | Typed config, env-var override |

---

## Commands

All commands use `uv`. Python 3.12 is pinned via `.python-version`.

```bash
uv sync --dev                           # install / sync deps
uv run ruff check src/ tests/ scripts/  # lint
uv run ruff format src/ tests/ scripts/ # format
uv run mypy src/                        # type check (strict)
uv run pytest                           # tests + coverage
uv run pytest tests/test_config.py                                     # single file
uv run pytest tests/test_confluence_client.py::TestRetry::test_retries_on_429  # single test

# P1 acceptance test (requires a real .env)
uv run python scripts/test_confluence.py
uv run python scripts/test_confluence.py --page-id <id>

# P3+ ingestion CLI (not yet built)
uv run python scripts/ingest.py --list-spaces   # discover before ingesting
uv run python scripts/ingest.py --dry-run        # count pages, no embedding
uv run python scripts/ingest.py                  # full ingest
uv run python scripts/ingest.py --incremental    # re-embed only changed pages
```

All four quality gates (lint, format, type check, tests) must pass before committing.

---

## Project layout

```
src/onboarding_rag/
├── config.py              # Pydantic BaseSettings; loads .env; singleton via get_settings()
├── logging.py             # stdlib logging; idempotent; respects LOG_LEVEL env var
├── ingestion/
│   ├── confluence.py      # ✅ P1: ConfluenceClient with pagination + retry
│   ├── parser.py          # P2: body.storage XHTML → Markdown (BeautifulSoup + macro dispatch)
│   ├── image_captioner.py # P2: Haiku vision captions; SHA-256 cache to avoid re-paying
│   ├── chunker.py         # P3: MarkdownHeaderTextSplitter + atomic-chunk overrides
│   └── pipeline.py        # P3: End-to-end orchestration; auto-discovery; progress logging
├── retrieval/
│   ├── embeddings.py      # P3: HuggingFaceEmbeddings(BGE-M3); get_embedder() factory
│   ├── vectorstore.py     # P3: Chroma factory; get_retriever(k=50)
│   └── reranker.py        # P3: CrossEncoderReranker(bge-reranker-v2-m3); top-50→top-5
├── graph/
│   ├── state.py           # P4: RagState TypedDict
│   ├── nodes.py           # P4: retrieve(), rerank(), generate() — thin; logic lives in retrieval/
│   └── graph.py           # P4: LangGraph assembly + compile(); module-level app singleton
├── prompts/
│   └── rag_prompt.py      # P4: system + user templates; inline citations [1][2]; prompt cached
├── api/
│   ├── main.py            # P5: FastAPI app + routes
│   ├── schemas.py         # P5: ChatRequest / ChatResponse / Source Pydantic models
│   └── dependencies.py    # P5: lifespan-managed singletons (graph, vectorstore, reranker)
└── eval/
    ├── dataset.py         # P6: 30–50 (question, expected_answer, expected_source_urls) tuples
    └── runner.py          # P6: retrieval@5 + faithfulness LLM-judge scoring

scripts/
├── test_confluence.py     # ✅ P1 acceptance test
├── ingest.py              # P3: CLI for full/incremental ingest + --list-spaces/--dry-run
└── eval.py                # P6: aggregate score printer

tests/                     # mirrors src/; all external services mocked; no real network calls
```

---

## Phase status

| Phase | Status | Output |
|---|---|---|
| **P1: Scaffold** | ✅ Done | Config, Confluence client with retry, acceptance test |
| **P2: Parser** | **Next** | `body.storage` XHTML → clean Markdown; macro handlers; image captioner |
| **P3: Ingestion** | — | Chunker, embeddings, Chroma, `scripts/ingest.py` CLI |
| **P4: Graph** | — | LangGraph pipeline, prompt with citation rules |
| **P5: API** | — | FastAPI + SSE streaming, lifespan singletons |
| **P6: Eval** | — | 30-question dataset, retrieval@5 + faithfulness baseline |
| **P7: Iterate** | — | Improve based on eval scores |

---

## Architecture decisions that matter

### ConfluenceClient (`ingestion/confluence.py`) — already built

- **Lazy init**: SDK created on first API call, not in `__init__`. Credentials fail at use site.
- **Retry**: exponential backoff (base 1s, 2× per attempt, up to 5 attempts) on 429 and 5xx. Immediate raise on 401/404.
- **Cloud detection**: `.atlassian.net` domain heuristic sets `cloud=True` on the SDK.
- **`discover()`**: walks all global+current spaces, returns `DiscoveryResult(space, page_count)`. Drives `--list-spaces` and dry-run.

### Parser (`ingestion/parser.py`) — P2, hardest layer

**Build with fixtures first**: drop 10–15 real pages into `tests/fixtures/` and assert clean conversion before moving on. Macro parsing is the #1 quality lever — garbled tables and code blocks cannot be fixed by reranker tuning.

| Content type | Source element | Handling |
|---|---|---|
| Text / headings / lists | native HTML | `markdownify` defaults |
| Tables | `<table>` | `markdownify` → Markdown; mark atomic for chunker |
| Code blocks | `<ac:structured-macro ac:name="code">` | Fenced Markdown with language hint; mark atomic if >100 tokens |
| Images | `<ac:image>` / `<ri:attachment>` | Vision-caption at ingest; inline as `[Image: <caption>]` |
| Info/warning/note panels | `<ac:structured-macro ac:name="info|note|warning|panel">` | Markdown blockquote with `> [INFO] ` prefix |
| Expand/collapse | `<ac:structured-macro ac:name="expand">` | Inline the body (never drop) |
| Jira issue embed | `<ac:structured-macro ac:name="jira">` | Placeholder: `[Jira: PROJ-123]` — no live fetch |
| Table of contents | `<ac:structured-macro ac:name="toc">` | Strip entirely (retrieval noise) |
| Page links | `<ac:link>`, `<a>` | Markdown `[title](url)` — no recursive crawl |
| Attachments (PDF/docx) | `<ri:attachment>` | Deferred. Log + emit `[Attachment: filename.pdf]` placeholder |
| Diagrams (Lucidchart, draw.io, Gliffy) | macro → embedded image | Treat as images via the captioner |

### Image captioner (`ingestion/image_captioner.py`) — P2

- Skip images <100×100 px (likely icons) → emit alt text only.
- For all others: call Haiku 4.5 vision. Prompt: "Describe this image in 1–2 sentences for retrieval. Be concrete; mention any visible text, UI elements, names, or diagram structure."
- Cache key = SHA-256 of image bytes. Persist to `./cache/image_captions.json`. Re-ingestion never re-pays for unchanged images.

### Chunker (`ingestion/chunker.py`) — P3

- `MarkdownHeaderTextSplitter` on `#`, `##`, `###`.
- **Atomic-chunk overrides**: any block marked `content_type=table` or `content_type=code` (>100 tokens) becomes one chunk regardless of token count. Splitting destroys table semantics and code executability cues.
- Each chunk stores `parent_section_text` for surrounding context.
- Each chunk gets a `content_type` metadata field: `text | table | code | image_caption | mixed`.

### Metadata schema (stored on every Chroma chunk)

```python
{
  "page_id": str,
  "page_title": str,
  "space_key": str,
  "url": str,               # canonical Confluence URL
  "section_heading": str,   # nearest H1/H2/H3
  "section_anchor": str,    # for deep-linking
  "last_modified": str,     # ISO 8601
  "author": str,
  "labels": list[str],
  "parent_id": str | None,  # for parent-doc retrieval
  "chunk_index": int,
  "content_type": str,      # text|table|code|image_caption|mixed
  "is_atomic": bool,
}
```

### LangGraph pipeline (`graph/`) — P4

```
START → retrieve → rerank → generate → END
```

```python
class RagState(TypedDict):
    query: str
    candidates: list[Document]   # top-50 from dense retrieval
    reranked: list[Document]     # top-5 after cross-encoder
    answer: str
    sources: list[dict]          # [{title, url, section}]
```

Nodes in `nodes.py` are thin pure functions. All retrieval logic lives in `retrieval/` modules. `graph.py` assembles and compiles; exports a module-level `app` called as `app.invoke({"query": ...})`.

### Prompt + citations (`prompts/rag_prompt.py`) — P4

Non-negotiables:
- Inline citations as `[1]`, `[2]` keyed to the `sources` list.
- "If the context does not contain the answer, say so explicitly. Do not invent."
- System prompt is **cached** via `cache_control={"type": "ephemeral"}` — must be >1024 tokens to qualify.
- Each retrieved chunk passed to the LLM includes its `section_heading` and `url`.

### API endpoints (`api/`) — P5

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/chat` | Synchronous Q&A. Body: `{query, conversation_id?}`. Response: `{answer, sources, latency_ms}` |
| `POST` | `/chat/stream` | SSE-streamed answer tokens + final `sources` event |
| `GET` | `/health` | Liveness + Chroma collection size |
| `POST` | `/admin/ingest` | Trigger ingestion (full or incremental). Bearer-token protected via `ADMIN_TOKEN`. |

Singletons (compiled LangGraph app, vectorstore, reranker) are instantiated in a **FastAPI lifespan event** in `dependencies.py`. Never per-request.

### Pipeline auto-discovery (`ingestion/pipeline.py`) — P3

`ingest(include_spaces=None, exclude_spaces=None, incremental=False, max_pages=None)`:
- Default: discovers all global+current spaces, ingests every page.
- `include_spaces` / `exclude_spaces`: applied after discovery.
- `max_pages`: hard cap; aborts with clear error if exceeded. Default 2000.
- Incremental: uses CQL `lastmodified > <last_run_ts>` across same discovered spaces.
- Always emits progress: `[space X/Y] [page N/M] title — status`.

---

## Testing conventions

- All tests mock `atlassian.Confluence` SDK — no real network calls, ever.
- `conftest.py` autouse fixture clears all Settings env vars + `get_settings()` cache before each test. Keeps local `.env` from leaking.
- Coverage is always reported; branch coverage enabled; target: `onboarding_rag`.
- New phases add test files that mirror `src/` structure (e.g., `tests/test_parser.py`).

---

## Known risks to watch

1. **Macro parsing is the #1 quality lever.** If tables and code blocks are garbled, no reranker tuning saves you. Validate visually on fixtures before declaring P2 done.
2. **Auto-discovery can surface huge unexpected spaces.** Run `--list-spaces` first, use `CONFLUENCE_MAX_PAGES` as the safety net, add known noise to `CONFLUENCE_EXCLUDE_SPACES`.
3. **Confluence Cloud rate limits.** ~10 req/s sustained. Retry is already in `ConfluenceClient`; keep ingestion serial or at very low concurrency (≤4 workers).
4. **Chunk boundaries through tables.** Atomic-chunk policy in `chunker.py` is the fix; verify on table-heavy fixtures during P2/P3.
5. **BGE-M3 first-load.** ~2.3 GB download. Cache the HF model directory so CI / fresh boxes don't re-download.
6. **Prompt cache effectiveness.** System prompt must be >1024 tokens to hit Anthropic's cache threshold; otherwise caching is a no-op.

---

## MVP non-goals

- ❌ ACL enforcement
- ❌ Conversation memory beyond what's passed in the request
- ❌ Multi-step agentic behavior — the graph is intentionally linear
- ❌ Custom fine-tuning of embeddings or reranker
- ❌ Hybrid (dense+sparse) search — BGE-M3 supports it natively; enable if eval shows dense is insufficient
- ❌ Web UI — already exists, consuming `/chat`
- ❌ Attachment extraction (PDFs, Word docs) — logged + placeholder-only; post-MVP

---

## End-to-end verification (when all phases are built)

```bash
# 1. Discover structure before ingesting anything
python scripts/ingest.py --list-spaces

# 2. Dry-run — enumerate pages, no embedding
python scripts/ingest.py --dry-run

# 3. Full ingest
python scripts/ingest.py

# 4. Start API
uvicorn onboarding_rag.api.main:app --reload --port 8000

# 5. Smoke test
curl -X POST http://localhost:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"query": "How do I request access to GitHub?"}'
# Expect: answer, sources array with valid Confluence URLs, latency_ms < 5000

# 6. Eval baseline (target: retrieval@5 ≥ 0.7, faithfulness ≥ 0.85)
python scripts/eval.py

# 7. Incremental ingest
python scripts/ingest.py --incremental
```
