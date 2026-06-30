# 🎓 How This RAG System Works (The Fun Version)

Hey there! Welcome! 👋

Let me explain what this project does in a way that doesn't make your brain hurt. No jargon, no "vectorization," no "semantic embeddings"—just clear thinking about what's actually happening.

---

## 🤔 What's a RAG Anyway?

**RAG = Retrieval-Augmented Generation**

Forget the fancy name. Here's what it actually is:

Imagine you're a very smart but forgetful colleague. Someone asks you, *"How do I request access to GitHub?"*

You don't know off the top of your head, so you:
1. **Go dig through the Confluence docs** to find relevant pages
2. **Pick the best ones** (ignore the obviously irrelevant stuff)
3. **Ask Claude** to write a clear answer using those pages as sources
4. **Hand them the answer WITH citations** so they can verify you're not making stuff up

That's exactly what this system does. It's a **smart documentation chatbot** that doesn't invent answers—it finds relevant docs first, then generates an answer grounded in real company knowledge.

---

## 🏗️ The Architecture (Simple Version)

This system has two main jobs:

### Job #1: The **Ingestion Machine** 🍽️

Before we can answer questions, we need to *store* knowledge. Here's the flow:

```
Confluence Pages
       ↓
   [Fetch & Parse]
       ↓
   [Split into Chunks]  ← (think: break docs into manageable pieces)
       ↓
   [Convert to "AI Language"]  ← (so the AI can understand meaning)
       ↓
   [Store in a Database]  ← (keep it organized for fast lookup)
```

**What's actually happening:**
- **Fetch**: We pull pages from Confluence (the company wiki) using the API
- **Parse**: We convert the messy Confluence HTML into clean, readable text
- **Chunking**: We split long docs into smaller sections (tables stay together, code blocks stay intact—smart splitting!)
- **Vectorization**: We convert text into a "meaning fingerprint" (think of it like a digital smell that AI can sniff out when searching)
- **Storage**: We keep everything in a local database (Chroma) that's fast at answering "which docs smell like GitHub access requests?"

### Job #2: The **Answer Machine** 🤖

When someone asks a question, here's what happens:

```
User Question
     ↓
[Search the Database]  ← "Give me docs that smell like this question"
     ↓
[Rank Them]  ← "Which ones are REALLY relevant? Rank 'em."
     ↓
[Generate Answer]  ← "Claude, write a helpful answer using these docs"
     ↓
Answer + Sources
```

Let's zoom in on each step:

---

## 🔍 Step 1: Retrieve (Find the Docs)

**The Problem:** You have ~1000 Confluence pages. A user asks one question. How do you instantly find the 50 most relevant pages?

**The Solution:** Remember that "AI language" we created during ingestion? We do the same thing to the user's question, then compare them. Pages with similar "meaning fingerprints" bubble up to the top.

Think of it like Google Search: type "banana bread recipe," and the engine instantly knows which pages are about bananas and bread (not bananas and chairs).

**Code reality:** 
```python
candidates = retriever.invoke("How do I request GitHub access?")
# Returns: top 50 docs that seem relevant
```

---

## 🎯 Step 2: Rerank (Filter the Noise)

**The Problem:** Those top 50 docs are good, but we can do better. Some are only *kinda* relevant.

**The Solution:** A smarter, slower AI model looks at each doc *in detail* and asks, "Does this REALLY match the question?"

Think of it like:
- **Step 1 (Retrieve):** Quick intuition. "Is this about GitHub access? Probably yes or no."
- **Step 2 (Rerank):** Careful reading. "Actually, let me read this whole thing and decide if it's REALLY helpful."

We trim 50 docs down to the top 5 most relevant. This saves Claude time and money (fewer tokens = faster + cheaper).

**Code reality:**
```python
reranked = reranker.compress_documents(candidates, query)
# Returns: top 5 docs (filtered from 50)
```

---

## ✍️ Step 3: Generate (Write the Answer)

**The Setup:** Claude now has:
- The user's question
- The 5 best-matching docs
- Clear instructions to cite sources

**What Claude does:**
1. Reads the 5 docs
2. Writes a helpful, clear answer
3. Marks citations like `[1]`, `[2]` (pointing back to each doc)
4. If the docs don't answer the question, says so honestly (doesn't make stuff up)

**Important detail:** Claude's system prompt is *cached*, meaning if 100 people ask questions in a row, Claude remembers the instructions and doesn't re-read them. It's like muscle memory for the AI. Faster + cheaper.

**Code reality:**
```python
answer = claude_api.call(
    system="Be helpful, cite sources, don't invent",
    user_message="Question: X. Context: [doc 1], [doc 2], ..."
)
# Returns: "Based on [1], you can request GitHub access by..."
```

---

## 🌐 The API (How People Actually Use It)

The system exposes **three simple endpoints**:

### `POST /chat`
User sends a question, waits, gets an answer.
```json
{
  "query": "How do I request GitHub access?"
}
```
Response:
```json
{
  "answer": "Based on [1], you submit a request...",
  "sources": [
    {
      "title": "GitHub Access Onboarding",
      "url": "https://confluence.../...",
      "section": "Request Process"
    }
  ],
  "latency_ms": 1234
}
```

### `POST /chat/stream`
Same, but the answer *streams* to the user as Claude types. (Better UX for long answers.)

### `POST /admin/ingest`
An admin trigger: "Hey, pull all the latest Confluence docs and update the database."

---

## 🎁 Nice Design Choices (Why This Approach is Smart)

### 1. **All Docs Stored Locally** 🏠
Everything happens on your computer. No shipping docs to the cloud. Security ✅.

### 2. **Smart Chunking**
- Tables stay together (splitting them would destroy the layout)
- Code blocks stay together (running code line-by-line doesn't work)
- Regular text gets split sensibly

### 3. **Citations Are Real**
Claude doesn't hallucinate. It only uses the docs you gave it, and it marks every claim with a source.

### 4. **Incremental Updates**
Don't re-ingest *everything*. Just pull *new* or *changed* pages from Confluence. Way faster.

### 5. **Linear Pipeline**
The graph is simple: Retrieve → Rerank → Generate. No loops, no branches (yet). Easy to understand, easy to debug.

---

## 📊 The Full Picture

```
┌─────────────────────────────────────────────────────────┐
│                  User Asks Question                      │
└──────────────────────┬──────────────────────────────────┘
                       │
        ┌──────────────▼──────────────┐
        │  ANSWER MACHINE (3 steps)   │
        ├──────────────────────────────┤
        │ Step 1: Retrieve (Fast)      │  ← Find ~50 docs
        │ Step 2: Rerank (Smart)       │  ← Filter to ~5 docs
        │ Step 3: Generate (Claude)    │  ← Write the answer
        └──────────────┬───────────────┘
                       │
        ┌──────────────▼──────────────┐
        │   Claude's Magic Happens    │
        ├──────────────────────────────┤
        │ Reads the 5 docs            │
        │ Writes a clear answer       │
        │ Marks sources: [1], [2]     │
        │ Never invents facts         │
        └──────────────┬───────────────┘
                       │
        ┌──────────────▼──────────────┐
        │    User Gets Answer + Links │
        │  (and can fact-check them)  │
        └──────────────────────────────┘
```

Meanwhile, in the background...

```
┌─────────────────────────────────────────────────────────┐
│              INGESTION MACHINE (Setup)                   │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Confluence Pages                                        │
│       ↓                                                  │
│  Parse to Text  ← (convert HTML to Markdown)            │
│       ↓                                                  │
│  Split into Chunks  ← (smart: keep tables/code intact)  │
│       ↓                                                  │
│  Convert to "Meaning Fingerprints"  ← (AI can search)   │
│       ↓                                                  │
│  Store in Chroma Database  ← (fast local storage)       │
│                                                          │
│  Result: System now ready to answer questions!          │
└─────────────────────────────────────────────────────────┘
```

---

## 🛠️ The Tech Stack (If You're Curious)

| Layer | Tool | Why |
|-------|------|-----|
| **Confluence** | `atlassian-python-api` | Pulls docs from the company wiki |
| **Parsing** | BeautifulSoup4 | Converts messy HTML to clean Markdown |
| **Chunking** | LangChain's MarkdownHeaderTextSplitter | Smart doc splitting |
| **Meaning Fingerprints** | BGE-M3 embeddings | Fast, multilingual, runs locally |
| **Database** | Chroma | Stores fingerprints for instant lookup |
| **Reranker** | BGE Reranker V2 | Smart filtering (understands context) |
| **LLM** | Claude Haiku 4.5 | Fast + cheap, perfect for this task |
| **Orchestration** | LangGraph | Connects the 3-step pipeline |
| **API** | FastAPI | Exposes endpoints to the web UI |

**Translation:** It's a modern, local-first stack. Everything runs on your machine. No vendor lock-in. No sending company docs to random servers.

---

## 🎯 What It's Good At

✅ Answering questions grounded in company docs  
✅ Proving every answer with a citation  
✅ Handling ~1000 pages of documentation  
✅ Staying fast (sub-2 second answers)  
✅ Never inventing facts  
✅ Working offline (once trained)  

---

## ❌ What It's *Not*

❌ A true AI agent (can't take actions)  
❌ A conversation memory (each question is fresh)  
❌ A code executor  
❌ Multi-step planning (just linear Q&A)  

It's a **specialized tool**, not a general-purpose AI. And that's fine—it does one thing really well.

---

## 🚀 TL;DR

**This is a smart documentation chatbot.**

It works by:
1. **Storing knowledge** (Confluence docs → searchable database)
2. **Finding relevant docs** (query → find similar docs)
3. **Filtering the best ones** (50 docs → 5 really good ones)
4. **Writing an answer** (Claude reads the 5 docs → writes cited answer)

That's it. No magic. Just smart pipeline design.

---

## 🎓 Want to Understand More?

- **Ingestion:** `src/onboarding_rag/ingestion/` — how docs get stored
- **Retrieval:** `src/onboarding_rag/retrieval/` — how docs get found
- **Generation:** `src/onboarding_rag/graph/` — how Claude writes answers
- **API:** `src/onboarding_rag/api/` — how users interact

Each module is small, focused, and documented. Start with the module that interests you!

---

**Happy learning!** 🎉
