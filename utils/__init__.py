# utils/__init__.py
#
# This file makes 'utils' a Python package.
# Without it, `from utils.embeddings import embed` would fail.
#
# We keep it minimal — just expose the most commonly used names
# so each RAG file can do clean imports.

from utils.embeddings import embed, embed_batch, cosine_similarity
from utils.llm import call_llm, call_llm_with_history, call_llm_json
from utils.vector_store import SimpleVectorStore
from utils.chunking import (
    chunk_by_words,
    chunk_by_sentence,
    chunk_by_paragraph,
    chunk_hierarchical,
    add_metadata
)

__all__ = [
    "embed", "embed_batch", "cosine_similarity",
    "call_llm", "call_llm_with_history", "call_llm_json",
    "SimpleVectorStore",
    "chunk_by_words", "chunk_by_sentence", "chunk_by_paragraph",
    "chunk_hierarchical", "add_metadata"
]