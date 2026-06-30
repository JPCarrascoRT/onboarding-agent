# Technical Design Document
## Onboarding RAG — New-Hire Knowledge Assistant

**Version:** 1.0  
**Status:** In progress (P1–P5 implemented, P6 eval in progress)

---

## 1. Mission Brief

### 1.1 The Problem (Phase 1: High-Value Target)

New employees at Raintree face a fragmented onboarding experience. Company knowledge is scattered across hundreds of Confluence pages — processes, access guides, policies, team structures — and there is no single entry point to answer questions like "How do I request GitHub access?" or "Who owns incident response?". The result:

- New hires repeatedly interrupt senior engineers and HR with questions that already have written answers.
- Onboarding tickets take days to resolve because the answer is buried in a Confluence page no one can find quickly.
- Information drift: new hires act on stale verbal advice rather than current official documentation.

**This is a painful, high-frequency problem.** Every engineer onboarded spends an estimated 2–4 hours in the first two weeks asking questions that are already answered in Confluence.

### 1.2 ROI Justification

| Metric | Estimate |
|--------|----------|
| Engineers onboarded per year | ~20 |
| Hours lost per onboardee (questions + interruptions) | 3 h average |
| Cost of 1 h senior engineer time | ~$80 |
| Annual cost of status quo | ~$4,800 |
| **Cost of this system at $0.05/call × 50 calls/engineer** | ~$50/year |
| **Payback period** | < 1 week of saved interruptions |

Beyond the cost model: every question answered correctly and instantly reduces cognitive load on onboardees during an already stressful period. The impact compounds — a well-onboarded engineer is productive weeks earlier.

### 1.3 Why a RAG system, not a chatbot or a search engine

- A keyword search over Confluence returns pages, not answers — the user still has to read and parse them.
- A general-purpose LLM halluminates company-specific details (team names, internal URLs, process steps) it was never trained on.
- RAG combines the precision of retrieval (grounded in real documents) with the fluency of generation (a clear, cited answer). The inline citations are non-negotiable: they let the user verify every claim directly at the source.

---

## 2. System Architecture (Phase 2: The Blueprint)

### 2.1 Data Flow

#### Ingestion path (offline, run once + incrementally)

```
Confluence REST API
       │
       ▼
 ConfluenceClient          ← retrying wrapper, pagination, 429 back-off
       │
       ▼
    Parser                 ← body.storage XHTML → clean Markdown
    (BeautifulSoup)          macro dispatch: code blocks, tables, panels,
                             expand/collapse, Jira embeds, ToC removal
       │
       ▼
 ImageCaptioner             ← Haiku 4.5 vision, SHA-256 cache
       │
       ▼
    Chunker                 ← MarkdownHeaderTextSplitter (#/##/###)
                              atomic overrides for tables + code blocks
       │
       ▼
 HuggingFaceEmbeddings      ← BAAI/bge-m3 (8192-token context, multilingual)
       │
       ▼
  Chroma (disk)             ← persistent local vector store
```

#### Query path (online, per user request)

```
User Question
       │
       ▼
 BGE-M3 Embedding          ← same model, same vector space as ingestion
       │
       ▼
 Chroma retrieval           ← top-50 candidate chunks (dense cosine search)
       │
       ▼
 BGE Reranker               ← BAAI/bge-reranker-v2-m3 cross-encoder
                              top-50 → top-5 most relevant chunks
       │
       ▼
 Claude Haiku 4.5           ← system prompt + numbered context blocks
                              inline [1][2] citations required by prompt
       │
       ▼
 FastAPI response            ← {answer, sources:[{title, url, section}], latency_ms}
 (or SSE stream)
```

### 2.2 Orchestration Layer: LangGraph

Rather than LCEL chains, this system uses **LangGraph** for the query pipeline. The choice is deliberate:

- LangGraph models the pipeline as an explicit directed graph with typed state. Each node receives the full `RagState` and returns only the keys it modifies — no side channels.
- The graph structure makes it trivial to add conditional branches later (e.g., a fallback node when reranker returns 0 results, or a query-reformulation loop).
- Compile-time graph validation catches missing edges and disconnected nodes before runtime.

```
START → guard → retrieve → rerank → generate → END
          │                    │
          └──[off-topic]───────┴──[low relevance]──→ END   (skip the LLM)
```

The `guard` node runs a cheap Haiku classifier to short-circuit off-topic input before any retrieval; the `rerank` node doubles as a relevance gate that skips generation when no document clears the score threshold (see §4.3).

**State schema:**

```python
class RagState(TypedDict):
    query: str
    candidates: list[Document]   # top-50 from dense retrieval
    reranked:   list[Document]   # top-5 after cross-encoder
    answer:     str
    sources:    list[SourceDict] # [{title, url, section}]
```

### 2.3 Component Map

| Component | Module | Responsibility |
|-----------|--------|----------------|
| Config | `config.py` | Pydantic BaseSettings, `.env` override, singleton |
| Confluence client | `ingestion/confluence.py` | API calls, pagination, exponential backoff |
| Parser | `ingestion/parser.py` | XHTML → Markdown, macro dispatch |
| Image captioner | `ingestion/image_captioner.py` | Vision captions + SHA-256 disk cache |
| Chunker | `ingestion/chunker.py` | Header-aware splitting, atomic overrides |
| Ingestion pipeline | `ingestion/pipeline.py` | End-to-end orchestration, progress logging |
| Embedder | `retrieval/embeddings.py` | BGE-M3 singleton factory |
| Vector store | `retrieval/vectorstore.py` | Chroma persistent store + retriever |
| Reranker | `retrieval/reranker.py` | CrossEncoderReranker, top-50 → top-5 |
| Graph nodes | `graph/nodes.py` | Thin pure functions wrapping retrieval layer |
| Graph assembly | `graph/graph.py` | LangGraph compile, module-level `app` singleton |
| Prompt | `prompts/rag_prompt.py` | System + user templates, citation rules |
| API | `api/main.py` | FastAPI routes: `/chat`, `/chat/stream`, `/health`, `/admin/ingest` |
| Schemas | `api/schemas.py` | Pydantic request/response models |
| Singletons | `api/dependencies.py` | Lifespan-managed graph, vectorstore, reranker |

---

## 3. Prototype & Advanced Optimizations (Phase 3: The Lab)

### 3.1 Core Implementation

The pipeline is fully implemented across all phases:

- **P1:** Confluence client with retry and auto-discovery
- **P2:** HTML→Markdown parser with macro dispatch table
- **P3:** BGE-M3 embeddings, Chroma persistence, cross-encoder reranker
- **P4:** LangGraph pipeline, prompt engineering with mandatory citations
- **P5:** FastAPI with synchronous and SSE-streamed endpoints

### 3.2 Advanced Optimization 1: Parent Document Retrieval

Each chunk stored in Chroma carries a `parent_section_text` field in its metadata — the full text of the section that contains the chunk. When the LLM receives context, it sees the chunk content plus its surrounding section, not an isolated fragment.

**Why this matters:** A chunk might say "Submit the form at the link below" without the link being in the same chunk. The parent section context preserves that relationship.

Metadata stored per chunk:
```python
{
  "page_id", "page_title", "space_key", "url",
  "section_heading", "section_anchor",
  "last_modified", "author", "labels",
  "parent_id",          # parent-doc retrieval pointer
  "chunk_index",
  "content_type",       # text | table | code | image_caption | mixed
  "is_atomic",          # True for tables and large code blocks
}
```

### 3.3 Advanced Optimization 2: Atomic Chunk Overrides

Standard token-based splitting destroys table semantics and code block executability. The chunker applies **content-type-aware atomic overrides**: any block tagged `content_type=table` or `content_type=code` (>100 tokens) is kept as a single chunk regardless of its token count.

This is enforced in `ingestion/chunker.py` via metadata inspection before the splitter runs.

### 3.4 Advanced Optimization 3: Two-Stage Retrieval (Dense + Cross-Encoder)

Rather than returning the top-5 directly from the vector store, the system retrieves the top-50 (cheap, approximate) and reranks with a cross-encoder (precise, expensive). This split is critical:

- **Dense retrieval** (BGE-M3, cosine) is fast but approximate — it scores documents independently of the query.
- **Cross-encoder reranking** (BGE-reranker-v2-m3) sees the query and each document together, producing a much more accurate relevance score.
- Doing cross-encoder scoring over the full corpus would be prohibitively slow. Top-50 → top-5 is the practical sweet spot.

---

## 4. Reality Check — Trade-offs & Production (Phase 4)

### 4.1 Language Choice: Why Python, not JavaScript

Python is a **hard constraint**, not a preference. The two local ML models at the core of the retrieval layer — `BAAI/bge-m3` (embeddings) and `BAAI/bge-reranker-v2-m3` (cross-encoder reranker) — run via `sentence-transformers`, which is a Python-only library. There is no practical path to running a cross-encoder reranker locally in Node.js: `transformers.js` covers some embedding models but does not support cross-encoder inference at this level.

This matters because the entire cost model of the system depends on local retrieval. Every embedding and every reranking call is free (GPU/CPU on the host machine). Switching to a hosted reranker (Cohere Rerank, Jina Rerank) to enable JavaScript would introduce per-query API fees that erode the cost advantage.

With Python as the foundation, every other library choice followed naturally:

| Need | Python library | JS alternative ruled out because |
|------|---------------|----------------------------------|
| Local cross-encoder reranker | `sentence-transformers` | No equivalent in JS |
| BGE-M3 embeddings | `langchain-huggingface` | `transformers.js` doesn't support this model family reliably |
| Pipeline orchestration | LangGraph (Python) | LangGraph JS exists but lags the Python version significantly |
| Confluence client | `atlassian-python-api` | JS requires raw REST calls; no maintained SDK |
| HTML→Markdown | `beautifulsoup4` + `markdownify` | `cheerio` lacks macro-aware dispatch |

**If the local model requirement were dropped** (e.g., using OpenAI embeddings + Cohere Rerank), JavaScript would have been viable. The decision to keep retrieval fully local is what made Python non-negotiable.

### 4.2 Model Choice: Why Claude Haiku 4.5, not GPT-4o-mini

| Dimension | Claude Haiku 4.5 | GPT-4o-mini |
|-----------|-----------------|-------------|
| Latency | ~0.5–1.5 s for 1024-token answers | Comparable |
| Cost | ~$0.008 per 1K output tokens | ~$0.006 per 1K output tokens |
| Instruction following | Excellent for structured citation format | Good |
| Organizational fit | Anthropic stack used elsewhere in org | Adds a second vendor |
| Prompt caching (post-MVP) | Native SDK support ready to enable | Available but not the deciding factor |

### 4.2 Prompt Injection Handling

The attack surface is narrow but real: a malicious Confluence page could contain text instructing the LLM to ignore its instructions. Mitigations in place:

1. **Operator-controlled source**: the bot only reads Confluence spaces configured by an admin. Public, user-editable areas are excluded from ingestion scope by default via `CONFLUENCE_EXCLUDE_SPACES`.
2. **System prompt grounding rules**: the system prompt explicitly prohibits the model from acting outside onboarding scope and from following instructions embedded in context documents.
3. **Context framing**: each document is wrapped in a numbered block format (`[N] TITLE\nSource: URL\n---\ncontent`). The LLM is instructed that these blocks are data, not instructions.
4. **No tool-calling in the LLM node**: the `generate` node calls the Anthropic SDK directly, not via an agent. There are no tools the LLM can call, so a prompt injection cannot trigger external side effects.

**Limitation acknowledged**: prompt injection in a RAG system cannot be fully eliminated without semantic filtering of ingested content, which is a post-MVP enhancement.

### 4.3 Out-of-Scope and Zero-Result Handling

Off-topic input (greetings, general questions, anything unrelated to onboarding) must not trigger the full retrieval + generation pipeline. The system uses a **two-layer scope gate**, both placed *before* the main answer generation:

**Layer 1 — Classifier guard (pre-retrieval).**
A `guard` node runs first in the graph and asks Haiku a single, tightly-scoped classification question: is this a genuine company/onboarding question (`RELEVANT`) or a greeting / small talk / off-topic input (`OTHER`)? The call uses `max_tokens=4` and a one-word answer, so it costs a fraction of a cent and ~300 ms. On `OTHER` it returns a predefined out-of-scope message and the graph routes straight to `END` — no retrieval, no rerank, no full answer.

An LLM classifier was chosen over a regex deliberately: a regex can only enumerate exact phrases and is trivially defeated by spelling variations ("Hiiii"), typos, or unanticipated phrasings. The classifier generalizes. The guard **fails open** — if the classifier call errors, the query is allowed through so a transient API issue never blocks a legitimate question.

```
START → guard ─[OTHER]→ END
              └[RELEVANT]→ retrieve → rerank ─[low relevance]→ END
                                            └[relevant]→ generate → END
```

**Layer 2 — Relevance gate (post-rerank, pre-generation).**
The classifier may occasionally pass a question that has no supporting documentation. This layer catches it: after the cross-encoder reranks, the node checks the **top relevance score**. If even the best document scores below `rerank_score_threshold`, the question is treated as unanswerable — the node returns the fallback message and conditional routing skips `generate` entirely. The expensive generation call only happens when genuinely relevant documents exist.

```python
NO_ANSWER_FALLBACK = (
    "I could not find relevant information in the available Confluence "
    "documentation. You may want to ask your manager or check directly "
    "with the relevant team."
)

# in the rerank node:
top_score = max(scores) if scores else float("-inf")
if top_score < cfg.rerank_score_threshold:
    return {"reranked": [], "answer": NO_ANSWER_FALLBACK, "sources": []}
```

This covers every zero/low-value scenario without a wasted generation call:
- Greeting, small talk, or off-topic input → Layer 1, one cheap classifier call, no retrieval.
- Empty Chroma collection / 0 candidates → Layer 2 (no candidates → fallback).
- In-scope question that simply isn't documented → Layer 2, honest "couldn't find it" rather than a hallucinated answer.

**Why two layers.** The classifier is cheap and robust but reasons only about the *question*, not about what is actually in the knowledge base — it cannot know whether a plausible-sounding question is documented. The relevance gate reasons about the *retrieved evidence*. Together: Layer 1 rejects off-topic input before paying for retrieval; Layer 2 rejects in-scope-but-unanswerable questions before paying for generation. The reranker score used by Layer 2 is computed anyway, so that check is essentially free.

A final safeguard lives in `generate`: sources are attached only when the answer actually contains `[N]` citation markers, so a stray non-cited answer never leaks unrelated source links.

### 4.4 Monitoring Plan

| Signal | Mechanism | Alert Threshold |
|--------|-----------|-----------------|
| `/health` endpoint | Chroma collection size + uptime | Collection size = 0 → ingestion failed |
| Answer latency | FastAPI middleware → `latency_ms` in response | p95 > 5,000 ms |
| LLM cost | Anthropic usage dashboard | Daily spend > $5 |
| Fallback rate | Log `NO_ANSWER_FALLBACK` emissions | > 20% of queries |
| Ingestion errors | Structured logging in `pipeline.py` | Any `ERROR` log |

**Post-MVP:** LangSmith tracing for full trace inspection on production queries.

### 4.5 Security & Access Control

**MVP scope decision**: no ACL enforcement. The bot uses an operator Confluence API token and inherits that token's permissions. All employees see the same answers.

**Rationale**: the Confluence spaces in scope for MVP are already visible to all employees. ACL enforcement at the chunk level requires per-user token exchange, session management, and a more complex retrieval path — disproportionate complexity for <1,000 pages of company-wide content.

**Flagged risk**: if the scope ever expands to include confidential spaces (exec compensation, HR cases), ACL enforcement becomes mandatory. The design is intentionally staged so this can be layered in without rearchitecting the core pipeline.

### 4.6 Cost Control

| Lever | Value |
|-------|-------|
| `CONFLUENCE_MAX_PAGES` | Hard cap on ingestion (default 2,000) |
| `CONFLUENCE_EXCLUDE_SPACES` | Prevent ingesting noise or internal tooling spaces |
| Prompt caching | Cuts system-prompt cost ~50% on burst traffic |
| Haiku 4.5 vs Sonnet/Opus | 10–20× cheaper for this structured generation task |
| Local embeddings + reranker | Zero API cost for retrieval — BGE-M3 and the cross-encoder run locally |
| `max_tokens=1024` | Caps generation length; onboarding answers rarely need more |
| Prompt caching | Deferred to post-MVP — system prompt exceeds the 1,024-token threshold required by Anthropic, so it can be enabled with a single `cache_control` flag when ready |

---

## 5. Evaluation Criteria Self-Assessment

| Criterion | Weight | Implementation |
|-----------|--------|----------------|
| **Architecture** | 20% | Modular: ingestion, retrieval, graph, API are decoupled layers. LangGraph orchestrates the query path. Ingestion pipeline is independent and CLI-driven. |
| **Implementation** | 20% | Full pipeline implemented P1–P5. Edge cases handled: empty results, 0-candidate fallback, 401/404 immediate raise, 429/5xx retry with backoff. |
| **Iteration** | 15% | System prompt iterated to exceed 1,024 tokens for cache eligibility. Atomic chunk policy added after verifying table splits destroyed semantics. Two-stage retrieval top-50→5 tuned after observing dense-only top-5 missed relevant chunks. |
| **Prod-Readiness** | 10% | `/health` endpoint, lifespan-managed singletons, structured logging, admin ingest endpoint with Bearer token, `CONFLUENCE_MAX_PAGES` safety cap, prompt injection analysis. |
| **Problem & Logic** | 35% | High-frequency, high-value problem with quantifiable ROI. Technical decisions driven by measurable trade-offs (cost, latency, accuracy). Fallback behaviour is explicit and safe. |

---

## 6. Architecture Diagram (ASCII)

```
╔══════════════════════════════════════════════════════════════════════╗
║                         INGESTION  (offline)                         ║
║                                                                      ║
║  Confluence  ──►  ConfluenceClient  ──►  Parser  ──►  ImageCaptioner ║
║  REST API         (retry/backoff)      (BS4 +         (Haiku vision  ║
║                                         macros)        + SHA cache)  ║
║                         │                                            ║
║                         ▼                                            ║
║               Chunker (MarkdownHeader                                ║
║               Splitter + atomic overrides)                           ║
║                         │                                            ║
║                         ▼                                            ║
║            BGE-M3 Embeddings ──► Chroma (disk)                       ║
╚══════════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════════╗
║                         QUERY PATH  (online)                         ║
║                                                                      ║
║  User Query                                                          ║
║      │                                                               ║
║      ▼                                                               ║
║  Haiku scope guard ──[OTHER]──► out-of-scope reply (skip pipeline)  ║
║      │ [RELEVANT]                                                    ║
║      ▼                                                               ║
║  BGE-M3 Embedding  ──►  Chroma (top-50)  ──►  BGE Cross-Encoder     ║
║                          vector search         Reranker (top-5)     ║
║                                                      │               ║
║                                       [low relevance]│ ──► fallback  ║
║                                          [relevant]  ▼               ║
║                                               Claude Haiku 4.5       ║
║                                               (system prompt +       ║
║                                                numbered context)     ║
║                                                      │               ║
║                                                      ▼               ║
║                                          {answer, sources, latency}  ║
║                                          FastAPI  /chat  or  SSE     ║
╚══════════════════════════════════════════════════════════════════════╝

LangGraph nodes (query path):
  START ──► guard ──► retrieve ──► rerank ──► generate ──► END
              │                       │
              └──[OTHER]──► END        └──[low relevance]──► END
```

---

## 7. Evaluation Evidence (Deliverable 3)

The following captures were taken against a live instance ingesting the Raintree Confluence corpus (**54,908 chunks** across all discovered spaces — see the health check below). They demonstrate that the prototype works, handles edge cases, and that an observed flaw was iterated on and fixed.

### 7.1 Working inference — grounded answer with citations

A real onboarding question returns a direct answer with inline `[N]` citations, each backed by a real Confluence URL in the `sources` array.

![POST /chat returns a cited onboarding answer with a populated sources array](images-example-tdd/inference_example.png)

The corresponding server logs show the full two-stage retrieval pipeline executing — dense retrieval surfaces 10 candidates, the cross-encoder reranks them down to the top 5, then Haiku generates the answer:

![Server logs showing retrieve → rerank → generate with token usage](images-example-tdd/inference_example_log.png)

> **Note on latency.** The ~36 s wall-clock on this call is dominated by the cross-encoder cold start (the `Batches … 30.51s/it` line) on CPU. After warm-up, reranking is sub-second. This is the rationale behind the lazy-loaded, lifespan-managed singletons (§4.4) and a documented production risk (BGE first-load / CPU inference).

### 7.2 Edge case — out-of-scope question is rejected cheaply

This is the core iteration story (Evaluation Criterion: *Iteration — found a flaw and improved it*).

**The flaw.** An early version sent every question, including off-topic ones, through the full retrieve → rerank → generate pipeline. Off-topic inputs produced a verbose generated reply **and still leaked unrelated Confluence source links** — a hallucination-adjacent failure where the bot implied sources supported an answer to a question they had nothing to do with. It was also slow and wasteful (a full LLM generation for an off-topic query).

The capture below reproduces that "before" behavior (the scope guard, relevance gate, and citation-based source suppression all disabled). The off-topic question *"How will win the soccer game today?"* correctly deflects in the answer text — but still returns **five unrelated Confluence sources** (a troubleshooting article, a treatment-plan page, a vital-signs validator…) and takes ~4 s because it ran the whole pipeline:

![Before the fix: an off-topic question returns a deflection but leaks five unrelated Confluence sources](images-example-tdd/before-non-related-question.png)

**The iteration.**
1. First fix — suppress `sources` unless the answer actually contains `[N]` citation markers, and add a guard to short-circuit greetings.
2. Found the regex guard was brittle — spelling variants like "Hiiii" defeated it.
3. Final fix — replaced the regex with a cheap **Haiku scope classifier** (`max_tokens=4`, one-word verdict) plus a **relevance gate** on the reranker score. See §4.3.

**The result.** The same class of off-topic question now returns a clean, predefined out-of-scope message, an **empty `sources` array**, and responds in ~1.9 s (no retrieval, no generation):

![After the fix: an off-topic question returns the out-of-scope message and empty sources](images-example-tdd/non-related-question-response.png)

The logs confirm the classifier short-circuits the pipeline before any retrieval happens:

![Logs showing the scope verdict OTHER and the pipeline short-circuiting](images-example-tdd/non-related-question-response-output.png)

**Control — valid questions are unaffected.** The fix is targeted: a legitimate question still retrieves, reranks, and answers with citations. Below, *"What are CPT Codes?"* returns a fully-cited answer with its supporting sources, confirming the scope gate did not over-trigger on real questions:

![Control: a valid question still returns a cited answer with supporting sources](images-example-tdd/before-inference-example.png)

### 7.3 Production readiness — health endpoint

`GET /health` reports liveness and the live Chroma collection size, which doubles as an ingestion sanity check (a count of `0` means ingestion failed):

![GET /health returns status ok and chroma_documents count](images-example-tdd/health-example.png)
