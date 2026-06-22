# rags/02_hybrid/rag.py
#
# HYBRID RAG
#
# Same as Standard RAG, EXCEPT: instead of only vector search,
# we run BOTH vector search AND keyword search (BM25), then merge
# the two ranked lists using Reciprocal Rank Fusion (RRF).
#
# Everything else (indexing, prompt building, LLM call) is IDENTICAL
# to Standard RAG. Only query()'s retrieval step changes.

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../"))

from utils import SimpleVectorStore, chunk_by_words, add_metadata, call_llm
from utils.hybrid_search import KeywordSearch, reciprocal_rank_fusion


class HybridRAG:

    def __init__(self, chunk_size: int = 100, overlap: int = 20):
        self.vector_store = SimpleVectorStore()
        self.keyword_store = KeywordSearch()
        self.chunk_size = chunk_size
        self.overlap = overlap

    def index(self, file_paths: list[str]):
        """
        Identical to Standard RAG's index(), EXCEPT we now add each chunk
        to BOTH stores — vector_store (for meaning-based search) and
        keyword_store (for exact word matching).
        """
        for path in file_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Cannot index '{path}' — does not exist.")

            with open(path, "r") as f:
                raw_text = f.read()

            if not raw_text.strip():
                raise ValueError(f"File '{path}' is empty.")

            chunks = chunk_by_words(raw_text, self.chunk_size, self.overlap)
            if not chunks:
                raise ValueError(f"No chunks produced from '{path}'.")

            source_name = os.path.basename(path)
            chunks_with_meta = add_metadata(chunks, source=source_name)

            texts = [c["text"] for c in chunks_with_meta]
            metas = [{"source": c["source"], "chunk_index": c["chunk_index"]}
                     for c in chunks_with_meta]

            # The only NEW line compared to Standard RAG: add to BOTH stores
            self.vector_store.add_batch(texts, metas)
            self.keyword_store.add_batch(texts, metas)

    def query(self, question: str, top_k: int = 3) -> dict:
        """
        THE NEW PART. Everything below the RRF merge line is identical
        to Standard RAG's query().
        """
        # Run BOTH searches independently. We ask each for MORE than top_k
        # (top_k * 2) so RRF has more candidates to choose from before
        # narrowing down to the final top_k.
        vector_results = self.vector_store.search(question, top_k=top_k * 2)
        keyword_results = self.keyword_store.search(question, top_k=top_k * 2)

        # Merge the two ranked lists into one, using rank position not raw scores
        retrieved = reciprocal_rank_fusion(
            vector_results, keyword_results, k=60, top_k=top_k
        )

        if not retrieved:
            return {"answer": "No documents have been indexed yet.",
                    "retrieved": [], "vector_only": [], "keyword_only": []}

        # Everything from here is IDENTICAL to Standard RAG
        context = "\n\n---\n\n".join([r["text"] for r in retrieved])

        prompt = f"""Answer the question using ONLY the context below.
If the context doesn't contain the answer, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""

        answer = call_llm(
            prompt,
            system="You are a precise assistant. Only use the provided context.",
            temperature=0.2
        )

        return {
            "answer": answer.strip(),
            "retrieved": retrieved,
            # We also return the individual lists so you can SEE
            # what each search found independently, before merging.
            "vector_only": vector_results,
            "keyword_only": keyword_results
        }