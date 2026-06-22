# Standard RAG (Naive RAG)

## What It Is

The baseline RAG architecture. A straight, one-pass pipeline with no
decision-making, no self-correction, and no loops:

```
Question → Retrieve top-K chunks → Stuff into prompt → LLM generates answer
```

It's called "naive" because it blindly trusts whatever the retriever returns.
If retrieval finds irrelevant chunks, the LLM still tries to answer from them.
There is no mechanism to detect or correct bad retrieval.

## Architecture Diagram

```
┌─────────────┐
│   Question   │
└──────┬───────┘
       │
       ▼
┌─────────────────────┐      ┌──────────────────┐
│  Embed the question  │ ───▶ │  Vector Store      │
│  (embeddings.py)     │      │  search() top-K    │
└──────────────────────┘      └────────┬───────────┘
                                        │
                                        ▼
                          ┌──────────────────────────┐
                          │  Build prompt:             │
                          │  context + question        │
                          └────────────┬────────────────┘
                                        │
                                        ▼
                          ┌──────────────────────────┐
                          │      LLM (Ollama)          │
                          │      generates answer      │
                          └────────────┬────────────────┘
                                        │
                                        ▼
                                  ┌──────────┐
                                  │  Answer   │
                                  └──────────┘
```

## Two-Phase Design

**Indexing phase** (`index()`) — runs once, when documents are loaded:
1. Read raw text files
2. Split into overlapping chunks (`chunk_by_words`)
3. Embed and store each chunk in the vector store

**Query phase** (`query()`) — runs every time a user asks a question:
1. Embed the question
2. Retrieve the top-K most similar chunks
3. Build a prompt combining context + question
4. Send to LLM, return the answer

## Why Two Phases?

Indexing is expensive (embedding hundreds of chunks) but only needs to
happen once per document set. Querying is cheap and happens repeatedly.
Separating them means you don't re-embed your entire knowledge base every
time someone asks a question.

## Strengths

- Extremely simple to implement and debug
- Fast — only one retrieval call and one LLM call per question
- Good baseline to compare every other RAG type against

## Weaknesses

- No quality check on retrieved chunks — garbage in, garbage out
- Fixed top-K regardless of question complexity (a simple question and a
  multi-part question get the same amount of context)
- Cannot handle questions that need information not in any single chunk
- No memory — every question is independent, no conversation context
- If retrieval fails (e.g. wrong chunk returned), there's no recovery

## When to Use in Production

Good for: FAQ bots, documentation search, single-turn Q&A over a stable,
well-structured knowledge base where retrieval is usually reliable.

Not good for: conversational assistants, multi-hop reasoning questions,
or any case where retrieval quality varies and needs to be checked.

## How to Run

```bash
python3 rags/01_standard/main.py
```

Expected: indexes `data/ml_basics.txt` and `data/ai_history.txt`, then
answers 3 sample questions, printing both the retrieved chunks and the
final answer for each.