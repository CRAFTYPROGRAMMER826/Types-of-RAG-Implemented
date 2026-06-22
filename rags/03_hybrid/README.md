# Hybrid RAG

## What It Is

Standard RAG only does vector (semantic) search. Hybrid RAG runs vector
search AND keyword search (BM25) in parallel, then merges both ranked
lists into one using Reciprocal Rank Fusion (RRF).

## Why

Vector search is good at MEANING, weak at EXACT terms. A query for a rare
proper noun, code, or specific number can score low in vector search even
though it appears verbatim in a chunk — because embeddings encode meaning,
not exact tokens. BM25 (classic keyword search, pre-dates embeddings) is
the opposite: strong on exact words, blind to synonyms or paraphrasing.

## Why RRF Instead of Averaging Scores

Cosine similarity is bounded [0,1]. BM25 is unbounded and varies wildly by
query. Averaging the two directly lets BM25 dominate. RRF ignores raw
scores entirely and uses RANK POSITION instead:

```
rrf_score = 1/(k + rank_in_vector_list) + 1/(k + rank_in_keyword_list)
```

A chunk ranking well in both lists wins. A chunk in only one list still
counts, just with a smaller contribution. k=60 is the standard constant
from the original RRF paper, softening the gap between rank 1 and rank 2.

## Architecture Diagram

```
                    Question
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
  Vector Search                Keyword Search (BM25)
  (embeddings.py +             (hybrid_search.py)
   vector_store.py)
          │                         │
          └────────────┬────────────┘
                        ▼
              Reciprocal Rank Fusion
              (hybrid_search.py)
                        │
                        ▼
              Top-K merged chunks
                        │
                        ▼
                   LLM (Ollama)
                        │
                        ▼
                     Answer
```

## What's New vs. Standard RAG

- `index()`: identical, except chunks are added to TWO stores instead of one
- `query()`: runs two searches instead of one, merges with RRF, then the
  prompt-building and LLM call are identical to Standard RAG

## Strengths

- Catches exact keyword matches that vector search misses
- Still benefits from semantic understanding for conceptual questions
- More robust than either method alone — this is the actual industry
  default in most production RAG systems (Elasticsearch hybrid search,
  Azure AI Search, etc.)

## Weaknesses

- Two searches instead of one — roughly 2x retrieval cost
- BM25 needs to rebuild its index whenever new documents are added (can
  get slow at large scale, vector indexes handle incremental adds better)
- Still has the core Standard RAG weakness: no quality check on what's
  retrieved before generating an answer

## How to Run

```bash
uv run python3.12 rags/02_hybrid/main.py
```

Try a query with a rare proper noun (e.g. "AlphaGo", "MYCIN") and compare
the vector-only ranking vs. keyword-only ranking vs. the final merged
result — you'll see BM25 surface the exact match higher than vector search
does.
