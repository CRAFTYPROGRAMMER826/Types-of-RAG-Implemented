# rags/04_agentic/rag.py
#
# AGENTIC RAG
#
# Every previous RAG type follows a FIXED path: retrieve once, answer once.
# Agentic RAG puts an LLM in a LOOP that decides, at each step, what to do:
#
#   - "search"  -> retrieve more info with a (possibly new) query, then loop again
#   - "answer"  -> the LLM believes it has enough info; stop and generate
#
# This is the first RAG type where the LLM controls the CONTROL FLOW,
# not just the final answer. That's what "agentic" means here.
#
# We reuse the exact same retrieval (SimpleVectorStore) and grading-style
# JSON decision pattern (call_llm_json) that CRAG already taught you.

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../"))

from utils import SimpleVectorStore, chunk_by_words, add_metadata, call_llm, call_llm_json


class AgenticRAG:

    def __init__(self, chunk_size: int = 100, overlap: int = 20, max_steps: int = 4):
        self.store = SimpleVectorStore()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.max_steps = max_steps  # safety cap so the loop can't run forever

    def index(self, file_paths: list[str]):
        """Identical to Standard RAG. No new logic here."""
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
            self.store.add_batch(texts, metas)

    def _decide_next_action(self, question: str, gathered_context: str, step: int) -> dict:
        """
        THE NEW FUNCTION. Shows the LLM what's been gathered SO FAR and asks
        it to decide: search again (with what query?) or answer now?

        Same call_llm_json() pattern as CRAG's _grade_chunk() — structured
        decision instead of free text, so we can act on it in code.
        """
        prompt = f"""You are answering this question: {question}

Information gathered so far (step {step}):
{gathered_context if gathered_context else "(nothing gathered yet)"}

Decide what to do next. Respond with this exact JSON shape:
{{"action": "search" | "answer", "search_query": "query to search for if action is search, else empty string", "reasoning": "one short sentence"}}

If the gathered information is already enough to answer the question well, choose "answer".
If you need more or different information, choose "search" with a specific, focused query."""

        result = call_llm_json(prompt)

        if result is None or "action" not in result:
            # If the agent's decision step fails, default to answering with
            # whatever we have rather than crashing or looping blindly.
            return {"action": "answer", "search_query": "", "reasoning": "decision failed, defaulting to answer"}

        return result

    def query(self, question: str, top_k: int = 2) -> dict:
        """
        THE LOOP. This is the core difference from every previous RAG type:
        retrieval happens 0 to max_steps times, decided dynamically by the LLM,
        instead of exactly once.
        """
        gathered_chunks = []   # all chunks retrieved across all steps
        trace = []              # human-readable log of what the agent did, for debugging

        for step in range(1, self.max_steps + 1):
            gathered_context = "\n\n".join([c["text"] for c in gathered_chunks])

            decision = self._decide_next_action(question, gathered_context, step)
            trace.append({"step": step, "decision": decision})

            if decision["action"] == "answer":
                break

            # action == "search": retrieve using the LLM's chosen query
            search_query = decision.get("search_query", "").strip() or question
            new_chunks = self.store.search(search_query, top_k=top_k)

            # Avoid storing exact duplicate chunks across steps
            existing_texts = {c["text"] for c in gathered_chunks}
            new_unique = [c for c in new_chunks if c["text"] not in existing_texts]
            gathered_chunks.extend(new_unique)

        else:
            # Loop ran out of steps without the LLM choosing "answer" —
            # force a stop so we never run unbounded.
            trace.append({"step": self.max_steps + 1, "decision":
                          {"action": "answer", "reasoning": "max_steps reached, forcing answer"}})

        if not gathered_chunks:
            return {"answer": "No documents have been indexed yet, or no relevant info was found.",
                    "trace": trace, "chunks_used": []}

        context = "\n\n---\n\n".join([c["text"] for c in gathered_chunks])

        prompt = f"""Answer the question using ONLY the context below, which was
gathered across {len(trace)} reasoning step(s).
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
            "trace": trace,
            "chunks_used": gathered_chunks
        }