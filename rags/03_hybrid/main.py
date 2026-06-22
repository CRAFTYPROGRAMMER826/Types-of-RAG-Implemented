# rags/02_hybrid/main.py
#
# Run with: uv run python3.12 rags/02_hybrid/main.py

import sys
import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(THIS_DIR, "../../")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, THIS_DIR)

from rag import HybridRAG


def main():
    print("="*60)
    print("HYBRID RAG — Demo (Vector + Keyword search, merged via RRF)")
    print("="*60)

    rag = HybridRAG(chunk_size=100, overlap=20)

    data_dir = os.path.join(PROJECT_ROOT, "data")
    files = [
        os.path.join(data_dir, "ml_basics.txt"),
        os.path.join(data_dir, "ai_history.txt"),
    ]

    print(f"\nIndexing {len(files)} files...")
    rag.index(files)
    print(f"Done. {len(rag.vector_store)} chunks in vector store, "
          f"{len(rag.keyword_store._texts)} in keyword store.")

    print("\n" + "="*60)
    print("Ask anything. Type 'quit' to exit.")
    print("Try a question with a specific rare keyword (e.g. 'AlphaGo' or")
    print("'MYCIN') vs. a conceptual question — compare the two rankings.")
    print("="*60)

    while True:
        q = input("\nYour question: ").strip()

        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue

        result = rag.query(q, top_k=3)

        print(f"\n--- Vector search alone found: ---")
        for r in result["vector_only"][:3]:
            print(f"  rank={r['rank']} score={r['score']:.3f} | {r['text'][:70]}...")

        print(f"\n--- Keyword (BM25) search alone found: ---")
        for r in result["keyword_only"][:3]:
            print(f"  rank={r['rank']} score={r['score']:.3f} | {r['text'][:70]}...")

        print(f"\n--- FINAL merged result (RRF), used for the answer: ---")
        for r in result["retrieved"]:
            print(f"  rank={r['rank']} rrf_score={r['score']:.4f} | {r['text'][:70]}...")

        print(f"\nANSWER:\n{result['answer']}")


if __name__ == "__main__":
    main()