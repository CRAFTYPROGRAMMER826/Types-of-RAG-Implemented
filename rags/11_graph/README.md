# Graph RAG

## What It Is

Every prior RAG type (Standard, Hybrid, CRAG, Agentic) stores text as a
FLAT LIST of independent chunks — no chunk has any structural relationship
to any other chunk. Graph RAG instead builds a KNOWLEDGE GRAPH:

- **Nodes** = entities (people, concepts, things) — e.g. "AlphaGo", "Lee Sedol"
- **Edges** = relationships between entities, with a direction and a label
  — e.g. `AlphaGo --defeated--> Lee Sedol`

Retrieval doesn't just find chunks that mention a topic — it finds
relevant entities, then **walks the graph outward** to their connected
neighbors, surfacing relationship context flat chunk retrieval cannot
represent.

## Why This Matters

Vector search answers "what chunks are semantically similar to this
question" well. It cannot represent "how is X connected to Y" — it might
find a chunk mentioning both X and Y, but has no concept of the
relationship path between them. A graph makes that connection explicit
and traversable.

## The Two New Functions

**`_extract_triples()`** — same `call_llm_json()` structured-output pattern
used by CRAG's grader and Agentic RAG's decision step, here extracting
`(subject, relation, object)` triples from a chunk of text. Example:
"AlphaGo defeated Lee Sedol in 2016" → `{"subject": "AlphaGo", "relation":
"defeated", "object": "Lee Sedol"}`

**`_find_relevant_nodes()`** — finds which existing graph nodes match the
question. This implementation uses simple substring matching, deliberately
kept simple so the new concept stays the GRAPH STRUCTURE itself, not
another embedding layer. Documented honestly below as a simplification.

## Architecture Diagram

```
Indexing (once):
  Text chunks → LLM extracts (subject, relation, object) triples
             → networkx.DiGraph: subject/object become nodes,
                                   relation becomes a labeled edge

Querying (per question):
  Question → find relevant existing nodes (substring match)
           → walk outward N "hops" to connected neighbors via graph edges
           → collect all relationship triples + original source text touched
           → build context from triples + source text
           → LLM generates answer
```

## What's New vs. Every Previous RAG Type

- Storage is no longer a flat list — it's a `networkx.DiGraph`
- Indexing extracts STRUCTURE (relationships) from text, not just chunks
- Retrieval is graph TRAVERSAL (hops to neighbors), not similarity ranking

## Strengths

- Can answer relationship/connection questions flat retrieval structurally
  cannot ("how is X related to Y") by literally walking the path between them
- Relationships are explicit and inspectable — you can print the exact
  triples that led to an answer
- Multi-hop reasoning emerges naturally from graph traversal (hops > 1)

## Weaknesses (Including a Deliberate Simplification)

- **Node matching is substring-based here, not embedding-based.** A
  question phrased very differently from how an entity is named in the
  graph may fail to match at all. Production Graph RAG (e.g. Microsoft's
  GraphRAG) typically embeds node names too, so questions can match
  semantically, not just by literal substring. This is the clear next
  upgrade, documented honestly rather than hidden.
- Triple extraction quality depends entirely on the LLM — it can miss
  relationships, extract vague ones, or extract incorrect ones with no
  grading step (unlike CRAG) to catch errors
- Indexing is the slowest of all 4 types: one LLM call per chunk, just to
  build the graph, BEFORE any question is ever asked
- Works best on text rich with named entities and clear relationships;
  weak on abstract/conceptual text with few proper nouns

## When to Use in Production

Good for: domains with rich, well-defined entity relationships —
organizational charts, product/component hierarchies, biomedical
literature (gene-protein-disease relationships), legal case citation
networks.

Not good for: loosely structured prose with few clear entities, or
domains where relationships matter less than overall semantic similarity.

## How to Run

```bash
uv run python3.12 rags/05_graph/main.py
```

Indexing takes several minutes (one LLM call per chunk to extract
triples) — this is a real, worth-mentioning cost tradeoff vs. flat vector
RAG. Once indexed, ask about a specific named entity from the docs (e.g.
"AlphaGo", "GPT-3", "Lee Sedol") to see graph traversal produce relevant
relationship context.