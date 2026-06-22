# utils/embeddings.py
#
# SINGLE RESPONSIBILITY: Convert text to vectors and measure similarity.
# This file knows nothing about LLMs, RAG logic, or vector databases.
# It only knows how to turn words into numbers.
#
# MODEL CHOICE: all-MiniLM-L6-v2
#   - Size: ~80MB
#   - Max tokens: 256 word-pieces (~180-200 actual words)
#   - Output: 384-dimensional vector
#   - Good balance of speed and quality for a local M1 setup

from sentence_transformers import SentenceTransformer
import numpy as np

# Load once at module level.
# Why? Loading a model takes ~1-2 seconds. If you loaded it inside
# embed() it would reload on every single function call — catastrophic
# for performance. Module-level = loaded once, reused forever.
_MODEL = SentenceTransformer('all-MiniLM-L6-v2')

# This is the contract between chunking.py and embeddings.py.
# Any chunk larger than this risks silent truncation.
MAX_WORDS = 180


def embed(text: str) -> np.ndarray:
    """
    Convert a single string into a 384-dimensional vector.

    normalize_embeddings=True means every vector has length 1.0 (unit vector).
    This lets us compute cosine similarity with just a dot product,
    which is faster than the full cosine formula:
        full formula:  dot(a, b) / (||a|| * ||b||)
        normalized:    dot(a, b)   ← ||a|| and ||b|| are both 1.0
    """
    return _MODEL.encode(text, normalize_embeddings=True)


def embed_batch(texts: list[str]) -> np.ndarray:
    """
    Convert a list of strings into a 2D array of vectors.

    Shape: (len(texts), 384)

    Always prefer this over calling embed() in a loop.
    sentence-transformers processes batches in parallel on the model,
    so 100 texts batched ≈ 5x faster than 100 individual embed() calls.
    """
    return _MODEL.encode(texts, normalize_embeddings=True)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Measure similarity between two vectors. Returns 0.0 to 1.0.

    0.0 = completely unrelated (or opposite)
    0.5 = somewhat related
    1.0 = identical meaning

    Because vectors are normalized (unit length), this is just a dot product.
    np.dot sums the element-wise products of the two vectors.
    """
    return float(np.dot(vec_a, vec_b))


def top_k_similar(query_vec: np.ndarray,
                  stored_vecs: np.ndarray,
                  top_k: int = 3) -> list[tuple[int, float]]:
    """
    Given a query vector and a 2D array of stored vectors,
    return the top_k most similar (index, score) pairs.

    This is vectorized: instead of a Python for-loop computing one similarity
    at a time, np.dot computes ALL similarities in one C-level operation.
    On M1 this uses the Neural Engine — very fast.

    Args:
        query_vec:   shape (384,)
        stored_vecs: shape (N, 384) — N stored chunk vectors
        top_k:       how many results to return

    Returns:
        List of (index, score) sorted by score descending
    """
    # Matrix multiply: (384,) dot (N, 384).T → (N,) of similarity scores
    scores = np.dot(stored_vecs, query_vec)

    # argsort gives indices that would sort ascending; [::-1] reverses to descending
    ranked_indices = np.argsort(scores)[::-1][:top_k]

    return [(int(i), float(scores[i])) for i in ranked_indices]


def embedding_dim() -> int:
    """Return the vector dimension for this model. Useful for debugging."""
    return _MODEL.get_sentence_embedding_dimension()