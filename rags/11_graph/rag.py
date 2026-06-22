# rags/05_graph/rag.py
#
# GRAPH RAG
#
# Every previous RAG type stores chunks as a FLAT LIST — no chunk knows
# anything about any other chunk. Graph RAG instead builds a KNOWLEDGE
# GRAPH: nodes are entities (people, concepts, things), edges are
# relationships between them (e.g. "AlphaGo" --defeated--> "Lee Sedol").
#
# This matters for questions about CONNECTIONS between things, which
# vector search structurally cannot represent — it can find chunks that
# MENTION two entities, but has no concept of HOW they relate.
#
# We build the graph by asking the LLM to extract (subject, relation, object)
# triples from each chunk, then store those triples in a networkx graph.
# Retrieval finds the most relevant NODES for a query, then expands outward
# to their connected NEIGHBORS, giving the LLM relationship context that
# flat chunk retrieval would miss.

import sys
import os
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../"))

from utils import chunk_by_sentence, call_llm, call_llm_json


class GraphRAG:

    def __init__(self):
        # networkx.DiGraph = directed graph: edges have a direction,
        # since "AlphaGo defeated Lee Sedol" is not the same as
        # "Lee Sedol defeated AlphaGo".
        self.graph = nx.DiGraph()

    def _extract_triples(self, chunk_text: str) -> list[dict]:
        """
        THE NEW FUNCTION. Asks the LLM to read a chunk and pull out
        (subject, relation, object) triples — the building blocks of a
        knowledge graph. Same call_llm_json() pattern as CRAG's grader
        and Agentic RAG's decision step, just extracting different data.

        Example output for "AlphaGo defeated Lee Sedol in 2016":
            [{"subject": "AlphaGo", "relation": "defeated", "object": "Lee Sedol"}]
        """
        prompt = f"""Extract key entity relationships from this text as
(subject, relation, object) triples. Keep entities short (1-4 words).
Only extract clear, factual relationships actually stated in the text.
Extract at most 3 triples.

Text: "{chunk_text}"

Respond with this exact JSON shape:
{{"triples": [{{"subject": "...", "relation": "...", "object": "..."}}]}}
If no clear relationships exist, return {{"triples": []}}"""

        result = call_llm_json(prompt)

        if result is None or "triples" not in result:
            return []

        return result["triples"]

    def index(self, file_paths: list[str]):
        """
        Builds the graph instead of a flat vector store.

        Steps per file:
          1. Split into sentence-level chunks (sentences give cleaner,
             more extractable relationships than arbitrary word chunks)
          2. For each chunk, extract triples via the LLM
          3. Add each triple to the graph: subject and object become NODES,
             the relation becomes an EDGE label connecting them
        """
        for path in file_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Cannot index '{path}' — does not exist.")
            with open(path, "r") as f:
                raw_text = f.read()
            if not raw_text.strip():
                raise ValueError(f"File '{path}' is empty.")

            source_name = os.path.basename(path)
            chunks = chunk_by_sentence(raw_text, max_sentences=2, overlap_sentences=0)

            for chunk in chunks:
                triples = self._extract_triples(chunk)

                for t in triples:
                    # The 'or ""' trick: If get() returns None, 'None or ""' evaluates to '""'
                #   Then we wrap it in str() just in case the LLM returned an integer like 2016
                    subj = str(t.get("subject") or "").strip()
                    rel = str(t.get("relation") or "").strip()
                    obj = str(t.get("object") or "").strip()
                    

                    if not subj or not rel or not obj:
                        continue  # skip malformed triples rather than crash

                    # add_node is safe to call even if the node already
                    # exists — networkx just updates/keeps it, no duplicate.
                    self.graph.add_node(subj, source=source_name)
                    self.graph.add_node(obj, source=source_name)

                    # The edge itself carries the relation AND the original
                    # chunk text, so we can show real context later, not
                    # just the bare (subject, relation, object) triple.
                    self.graph.add_edge(subj, obj, relation=rel, source_text=chunk)

    def _find_relevant_nodes(self, question: str, top_n: int = 3) -> list[str]:
        """
        Finds which existing graph nodes are most relevant to the question,
        using simple substring matching against the question text.

        This is intentionally simple (not embedding-based) so the new
        concept here stays the GRAPH STRUCTURE, not another embedding step.
        Production Graph RAG systems often DO use embeddings for this step —
        documented as the natural next upgrade in the README.
        """
        question_lower = question.lower()
        matches = []

        for node in self.graph.nodes():
            if node.lower() in question_lower or any(
                word in node.lower() for word in question_lower.split() if len(word) > 3
            ):
                matches.append(node)

        return matches[:top_n]

    def query(self, question: str, hops: int = 1) -> dict:
        """
        1. Find graph nodes relevant to the question
        2. Expand outward to their direct neighbors (this is the "hop") —
           neighbors carry relationship context flat retrieval would miss
        3. Collect the edge data (relation + source_text) along the way
        4. Build a prompt from this graph-derived context, ask the LLM
        """
        relevant_nodes = self._find_relevant_nodes(question)

        if not relevant_nodes:
            return {
                "answer": "I don't have enough information to answer that — "
                          "no matching entities found in the knowledge graph.",
                "relevant_nodes": [], "context_edges": []
            }

        context_edges = []
        visited_nodes = set(relevant_nodes)

        # Walk outward 'hops' steps from each relevant node, collecting
        # every edge (relationship) touched along the way.
        frontier = set(relevant_nodes)
        for _ in range(hops):
            next_frontier = set()
            for node in frontier:
                # Outgoing edges: node --relation--> something
                for _, target, data in self.graph.out_edges(node, data=True):
                    context_edges.append({
                        "subject": node, "relation": data["relation"],
                        "object": target, "source_text": data["source_text"]
                    })
                    next_frontier.add(target)
                # Incoming edges: something --relation--> node
                for source, _, data in self.graph.in_edges(node, data=True):
                    context_edges.append({
                        "subject": source, "relation": data["relation"],
                        "object": node, "source_text": data["source_text"]
                    })
                    next_frontier.add(source)
            frontier = next_frontier - visited_nodes
            visited_nodes |= next_frontier

        if not context_edges:
            return {
                "answer": "Found matching entities but no relationships connected to them.",
                "relevant_nodes": relevant_nodes, "context_edges": []
            }

        # Build context from both the structured triples AND original text,
        # so the LLM gets the relationship explicitly, not just raw prose.
        triple_lines = [f"{e['subject']} --{e['relation']}--> {e['object']}"
                         for e in context_edges]
        source_texts = list({e["source_text"] for e in context_edges})  # dedupe

        context = ("Relationships found:\n" + "\n".join(triple_lines) +
                   "\n\nOriginal text these came from:\n" + "\n".join(source_texts))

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
            "relevant_nodes": relevant_nodes,
            "context_edges": context_edges
        }