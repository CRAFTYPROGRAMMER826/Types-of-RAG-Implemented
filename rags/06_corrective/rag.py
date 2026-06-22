# rags/03_crag/rag.py
#
# CORRECTIVE RAG (CRAG)
#
# Same retrieval as Standard RAG, but adds ONE new step BEFORE generation:
# grade each retrieved chunk as CORRECT / AMBIGUOUS / INCORRECT relative
# to the question. Then react based on the overall verdict:
#
#   mostly CORRECT     -> answer normally using the good chunks
#   mostly INCORRECT    -> retrieval failed; rephrase query and retry once
#   AMBIGUOUS / mixed   -> answer, but warn the user confidence is low
#
# This is the "self-check before trusting retrieval" idea that Standard
# RAG and Hybrid RAG are both missing.

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../"))

from utils import SimpleVectorStore, chunk_by_words, add_metadata, call_llm, call_llm_json


class CorrectiveRAG:

    def __init__(self, chunk_size: int = 100, overlap: int = 20):
        self.store = SimpleVectorStore()
        self.chunk_size = chunk_size
        self.overlap = overlap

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

    def _grade_chunk(self, question: str, chunk_text: str) -> str:
        """
        THE NEW FUNCTION. Asks the LLM to classify ONE chunk against
        the question. Returns one of: "correct", "ambiguous", "incorrect".

        We use call_llm_json() (already built in llm.py) so the model
        returns structured output we can act on programmatically,
        instead of a free-text response we'd have to parse with regex.
        """
        prompt = f"""Question: {question}

Retrieved text: "{chunk_text}"

Does this retrieved text contain information that helps answer the question?
Respond with this exact JSON shape:
{{"verdict": "correct" | "ambiguous" | "incorrect", "reason": "one short sentence"}}"""

        result = call_llm_json(prompt)

        if result is None or "verdict" not in result:
            # If grading itself fails (bad JSON etc.), default to ambiguous
            # rather than crashing — fail safe, not fail loud, for this step.
            return "ambiguous"

        verdict = result["verdict"].lower().strip()
        if verdict not in ("correct", "ambiguous", "incorrect"):
            return "ambiguous"
        return verdict

    def query(self, question: str, top_k: int = 3, _retry: bool = False) -> dict:
        """
        Retrieval is identical to Standard RAG. What's NEW is the grading
        loop right after retrieval, before the prompt is ever built.
        """
        retrieved = self.store.search(question, top_k=top_k)

        if not retrieved:
            return {"answer": "No documents have been indexed yet.",
                    "retrieved": [], "grades": [], "action_taken": "none"}

        # GRADE every retrieved chunk
        grades = []
        for r in retrieved:
            verdict = self._grade_chunk(question, r["text"])
            grades.append({**r, "verdict": verdict})

        correct_chunks = [g for g in grades if g["verdict"] == "correct"]
        incorrect_count = sum(1 for g in grades if g["verdict"] == "incorrect")

        # DECISION LOGIC based on grades — this is the "corrective" part
        if len(correct_chunks) >= 1:
            # At least one good chunk — answer using ONLY the correct ones
            action = "answered_with_correct_chunks"
            usable_chunks = correct_chunks

        elif incorrect_count == len(grades) and not _retry:
            # ALL chunks graded incorrect, and we haven't retried yet —
            # rephrase the query and try retrieval ONE more time.
            action = "rephrased_and_retried"
            rephrased = call_llm(
                f"Rewrite this question to be clearer and more specific "
                f"for a document search engine. Return ONLY the rewritten "
                f"question, nothing else.\n\nOriginal: {question}",
                temperature=0.3
            ).strip()

            retry_result = self.query(rephrased, top_k=top_k, _retry=True)
            retry_result["action_taken"] = action
            retry_result["rephrased_query"] = rephrased
            return retry_result

        else:
            # Mixed/ambiguous, or already retried once and still bad —
            # answer anyway but flag low confidence instead of looping forever.
            action = "answered_with_low_confidence"
            usable_chunks = retrieved  # use what we have, but we'll warn the user

        context = "\n\n---\n\n".join([c["text"] for c in usable_chunks])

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

        if action == "answered_with_low_confidence":
            answer = ("[LOW CONFIDENCE — retrieved context may not be relevant]\n"
                      + answer.strip())

        return {
            "answer": answer.strip(),
            "retrieved": retrieved,
            "grades": grades,
            "action_taken": action
        }