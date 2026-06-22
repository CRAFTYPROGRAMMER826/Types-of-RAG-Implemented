# rags/01_standard/rag.py
#
# STANDARD RAG (also called "Naive RAG")
#
# This is the simplest possible RAG pipeline. No decision-making,
# no loops, no self-checking. Just: retrieve, then generate.
#
# This file is the "BRAIN" — pure logic, no print statements.
# main.py is the "RUNNER" — it calls this and displays results.

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../"))

from utils import SimpleVectorStore, chunk_by_words, add_metadata, call_llm


class StandardRAG:
    """
    The simplest RAG architecture:

        index()  → load documents once, chunk + embed + store them
        query()  → take a question, retrieve relevant chunks, ask LLM

    Two public methods. That's the entire interface.
    """

    def __init__(self, chunk_size: int = 100, overlap: int = 20):
        # The vector store is created empty. index() will fill it.
        self.store = SimpleVectorStore()
        self.chunk_size = chunk_size
        self.overlap = overlap

    def index(self, file_paths: list[str]):
        """
        STEP 1 of the pipeline — runs ONCE, before any questions are asked.

        For each file:
            1. Read its raw text
            2. Split it into chunks (chunking.py)
            3. Store each chunk + its embedding (vector_store.py does the embedding)

        After this runs, self.store contains every chunk from every file,
        ready to be searched.
        """
        for path in file_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Cannot index '{path}' — file does not exist. "
                    f"Check the path is correct relative to where you're running this from."
                )

            with open(path, "r") as f:
                raw_text = f.read()

            if not raw_text.strip():
                raise ValueError(f"File '{path}' is empty — nothing to index.")

            # Split the long document into smaller pieces
            chunks = chunk_by_words(raw_text, self.chunk_size, self.overlap)

            if not chunks:
                raise ValueError(
                    f"chunk_by_words() produced 0 chunks from '{path}'. "
                    f"File had {len(raw_text.split())} words — check chunk_size settings."
                )

            # Attach metadata (which file each chunk came from)
            source_name = os.path.basename(path)
            chunks_with_meta = add_metadata(chunks, source=source_name)

            # Store them — add_batch() embeds + saves in one call
            texts = [c["text"] for c in chunks_with_meta]
            metas = [{"source": c["source"], "chunk_index": c["chunk_index"]}
                     for c in chunks_with_meta]

            self.store.add_batch(texts, metas)

    def query(self, question: str, top_k: int = 3) -> dict:
        """
        STEP 2 of the pipeline — runs EVERY TIME a user asks something.

        1. Search the vector store for the top_k most relevant chunks
        2. Build a prompt: "Here's some context. Answer the question."
        3. Send to the LLM
        4. Return both the answer AND what was retrieved (for transparency)

        Returning the retrieved chunks alongside the answer matters —
        in production you ALWAYS want to know what context the LLM used,
        both for debugging and for showing citations to the user.
        """
        # 1. RETRIEVAL
        retrieved = self.store.search(question, top_k=top_k)

        if not retrieved:
            return {
                "answer": "No documents have been indexed yet.",
                "retrieved": [],
                "prompt_used": None
            }

        # 2. BUILD THE PROMPT
        # We join retrieved chunks with separators so the LLM can tell
        # them apart, and explicitly tell it to ONLY use this context.
        context = "\n\n---\n\n".join([r["text"] for r in retrieved])

        prompt = f"""Answer the question using ONLY the context below.
If the context doesn't contain the answer, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""

        # 3. GENERATION
        answer = call_llm(
            prompt,
            system="You are a precise assistant. Only use the provided context. Do not use outside knowledge.",
            temperature=0.2  # low temperature = more factual, less creative
        )

        # 4. RETURN EVERYTHING (transparency matters for debugging + trust)
        return {
            "answer": answer.strip(),
            "retrieved": retrieved,
            "prompt_used": prompt
        }