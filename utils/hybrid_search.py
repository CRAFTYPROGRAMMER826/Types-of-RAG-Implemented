# utils/hybrid_search.py
#
# SINGLE RESPONSIBILITY: keyword search (BM25) + merging two rankings (RRF)
# Used by Hybrid RAG. Knows nothing about LLMs or embeddings directly.

from rank_bm25 import BM25Okapi


class KeywordSearch:
    """
    Wraps BM25 with the same shape as SimpleVectorStore.search()
    so Hybrid RAG can call both stores the same way.
    """

    def __init__(self):
        self._texts: list[str] = []
        self._metadata: list[dict] = []
        self._bm25 = None  # built lazily, after all texts are added

    def add_batch(self, texts: list[str], metadatas: list[dict] = None):
        if metadatas is None:
            metadatas = [{} for _ in texts]
        self._texts.extend(texts)
        self._metadata.extend(metadatas)
        # Rebuild the BM25 index — required every time documents change,
        # since BM25 needs the full document set upfront to compute word rarity.
        tokenized = [t.lower().split() for t in self._texts]
        self._bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if self._bm25 is None:
            return []

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        # argsort ascending, reverse for descending, take top_k
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        return [
            {
                "text": self._texts[i],
                "score": float(scores[i]),
                "rank": rank + 1,
                "metadata": self._metadata[i]
            }
            for rank, i in enumerate(ranked_indices)
        ]


def reciprocal_rank_fusion(vector_results: list[dict],
                            keyword_results: list[dict],
                            k: int = 60,
                            top_k: int = 3) -> list[dict]:
    """
    Merge two ranked lists into one, using RANK POSITION not raw scores.
    This avoids the scale mismatch problem: cosine similarity is [0,1],
    BM25 is unbounded — so we ignore both raw scores and use rank instead.

    Formula per chunk:  rrf_score = 1/(k + rank_in_vector) + 1/(k + rank_in_keyword)
    A chunk that ranks well in BOTH lists gets the highest combined score.
    A chunk appearing in only ONE list still gets counted, just with less boost.

    k=60 is the standard constant from the original RRF paper — it softens
    the gap between rank 1 and rank 2 so one list doesn't dominate.
    """
    # We key by TEXT (not id) since the two searches are separate objects.
    # In production you'd key by a shared chunk_id instead.
    combined_scores: dict[str, float] = {}
    combined_meta: dict[str, dict] = {}

    for r in vector_results:
        combined_scores[r["text"]] = combined_scores.get(r["text"], 0.0) + 1.0 / (k + r["rank"])
        combined_meta[r["text"]] = r["metadata"]

    for r in keyword_results:
        combined_scores[r["text"]] = combined_scores.get(r["text"], 0.0) + 1.0 / (k + r["rank"])
        combined_meta[r["text"]] = r["metadata"]

    ranked = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    return [
        {
            "text": text,
            "score": score,
            "rank": rank + 1,
            "metadata": combined_meta[text]
        }
        for rank, (text, score) in enumerate(ranked)
    ]