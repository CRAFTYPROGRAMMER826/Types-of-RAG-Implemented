# utils/vector_store.py
#
# SINGLE RESPONSIBILITY: Store vectors and retrieve the most similar ones.
# Knows nothing about LLMs, RAG logic, or chunking strategies.
#
# We build SimpleVectorStore by hand so you understand what
# ChromaDB / FAISS / Pinecone are doing internally.
# After this, those tools are not magic — they're this + optimizations.

import numpy as np
import uuid
from utils.embeddings import embed, embed_batch, top_k_similar


class SimpleVectorStore:
    """
    An in-memory vector database. Built from scratch.

    Internally it maintains parallel lists — think of it as a table:

    | id (uuid)  | text           | vector (384 floats) | metadata        |
    |------------|----------------|---------------------|-----------------|
    | "a3f2..."  | "Dogs are..."  | [0.21, -0.45, ...]  | {source: "doc1"}|
    | "b8c1..."  | "Cats sleep..."| [0.18, -0.41, ...]  | {source: "doc1"}|

    Search = embed the query → compare to all vectors → return top K rows.

    Limitation: Linear scan — it checks EVERY vector for similarity.
    This is fine up to ~10,000 chunks. 
    FAISS uses approximate nearest neighbor (ANN) indexing to handle millions.
    ChromaDB wraps HNSW indexing for the same reason.
    For this POC, linear scan is perfect — and more educational.
    """

    def __init__(self):
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._vectors: list[np.ndarray] = []
        self._metadata: list[dict] = []

    # ── WRITE OPERATIONS ─────────────────────────────────────────────────────

    def add(self, text: str, metadata: dict = None) -> str:
        """
        Embed and store a single text chunk.

        Returns the auto-generated UUID for this chunk.
        The UUID lets you reference or delete specific chunks later.
        """
        chunk_id = str(uuid.uuid4())
        self._ids.append(chunk_id)
        self._texts.append(text)
        self._vectors.append(embed(text))
        self._metadata.append(metadata or {})
        return chunk_id

    def add_batch(self, texts: list[str],
                  metadatas: list[dict] = None) -> list[str]:
        """
        Embed and store multiple chunks at once.

        Always use this instead of calling add() in a loop.
        embed_batch() processes all texts in one model forward pass.
        """
        if metadatas is None:
            metadatas = [{} for _ in texts]

        if len(texts) != len(metadatas):
            raise ValueError(
                f"texts ({len(texts)}) and metadatas ({len(metadatas)}) "
                f"must have the same length."
            )

        ids = [str(uuid.uuid4()) for _ in texts]
        vectors = embed_batch(texts)  # shape: (N, 384)

        self._ids.extend(ids)
        self._texts.extend(texts)
        self._vectors.extend(vectors)  # list of 1D arrays
        self._metadata.extend(metadatas)

        return ids

    def delete(self, chunk_id: str) -> bool:
        """
        Remove a chunk by its UUID.
        Used by Corrective RAG when it decides a chunk is irrelevant.
        Returns True if found and deleted, False if not found.
        """
        if chunk_id not in self._ids:
            return False

        idx = self._ids.index(chunk_id)
        self._ids.pop(idx)
        self._texts.pop(idx)
        self._vectors.pop(idx)
        self._metadata.pop(idx)
        return True

    # ── READ OPERATIONS ───────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Find the top_k chunks most semantically similar to the query.

        This is the core operation every RAG type calls.

        Returns a list of dicts sorted by similarity score (descending):
            [
                {
                    "id": "a3f2...",
                    "text": "The chunk text",
                    "score": 0.847,
                    "rank": 1,
                    "metadata": {"source": "ml_basics.txt", "chunk_index": 3}
                },
                ...
            ]
        """
        if not self._texts:
            return []

        top_k = min(top_k, len(self._texts))  # can't return more than we have

        # Stack individual vectors into a 2D matrix: shape (N, 384)
        stored_matrix = np.stack(self._vectors)

        query_vec = embed(query)

        # top_k_similar returns [(index, score), ...]
        ranked = top_k_similar(query_vec, stored_matrix, top_k)

        return [
            {
                "id": self._ids[idx],
                "text": self._texts[idx],
                "score": score,
                "rank": rank + 1,
                "metadata": self._metadata[idx]
            }
            for rank, (idx, score) in enumerate(ranked)
        ]

    def search_by_vector(self, query_vec: np.ndarray,
                         top_k: int = 3) -> list[dict]:
        """
        Search using a pre-computed vector instead of a text query.

        Used by HyDE RAG: the query vector is the embedding of a
        *hypothetical* answer, not the original question.
        """
        if not self._texts:
            return []

        top_k = min(top_k, len(self._texts))
        stored_matrix = np.stack(self._vectors)
        ranked = top_k_similar(query_vec, stored_matrix, top_k)

        return [
            {
                "id": self._ids[idx],
                "text": self._texts[idx],
                "score": score,
                "rank": rank + 1,
                "metadata": self._metadata[idx]
            }
            for rank, (idx, score) in enumerate(ranked)
        ]

    def get_by_id(self, chunk_id: str) -> dict | None:
        """Retrieve a specific chunk by its UUID."""
        if chunk_id not in self._ids:
            return None
        idx = self._ids.index(chunk_id)
        return {
            "id": self._ids[idx],
            "text": self._texts[idx],
            "metadata": self._metadata[idx]
        }

    # ── INTROSPECTION ─────────────────────────────────────────────────────────

    def __len__(self) -> int:
        """Number of chunks stored. Lets you use len(store)."""
        return len(self._texts)

    def __repr__(self) -> str:
        return f"SimpleVectorStore({len(self)} chunks)"

    def stats(self) -> dict:
        """Summary info — useful for debugging."""
        sources = list(set(
            m.get("source", "unknown") for m in self._metadata
        ))
        return {
            "total_chunks": len(self._texts),
            "sources": sources,
            "vector_dim": self._vectors[0].shape[0] if self._vectors else 0
        }