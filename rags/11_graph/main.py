# rags/05_graph/main.py
#
# Run with: uv run python3.12 rags/05_graph/main.py
#
# WARNING: indexing is slow — one LLM call PER chunk to extract triples.
# With ~25-30 sentence-pair chunks across both files, expect indexing
# alone to take several minutes on llama3.2:3b. This is real and worth
# mentioning to your mentor: graph construction cost is a genuine
# production tradeoff of Graph RAG vs. flat vector RAG.

import sys
import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(THIS_DIR, "../../")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, THIS_DIR)

from rag import GraphRAG


def main():
    print("="*60)
    print("GRAPH RAG — Demo")
    print("="*60)

    rag = GraphRAG()

    data_dir = os.path.join(PROJECT_ROOT, "data")
    files = [
        os.path.join(data_dir, "ml_basics.txt"),
        os.path.join(data_dir, "ai_history.txt"),
    ]

    print(f"\nIndexing {len(files)} files (extracting entities + relationships)...")
    print("This will take a few minutes — one LLM call per chunk.\n")
    rag.index(files)

    print(f"Graph built: {rag.graph.number_of_nodes()} entities, "
          f"{rag.graph.number_of_edges()} relationships.")
    print(f"\nSample entities found: {list(rag.graph.nodes())[:15]}")

    print("\n" + "="*60)
    print("Ask anything. Type 'quit' to exit.")
    print("Try a question about a SPECIFIC named entity from the docs")
    print("(e.g. 'AlphaGo', 'GPT-3', 'Lee Sedol') to see graph traversal.")
    print("="*60)

    while True:
        q = input("\nYour question: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue

        result = rag.query(q, hops=1)

        print(f"\n--- Relevant entities matched ---")
        print(f"  {result['relevant_nodes']}")

        print(f"\n--- Relationships traversed (graph edges) ---")
        for e in result["context_edges"][:8]:
            print(f"  {e['subject']} --{e['relation']}--> {e['object']}")

        print(f"\nANSWER:\n{result['answer']}")


if __name__ == "__main__":
    main()