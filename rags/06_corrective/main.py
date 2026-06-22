# rags/03_crag/main.py
#
# Run with: uv run python3.12 rags/03_crag/main.py

import sys
import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(THIS_DIR, "../../")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, THIS_DIR)

from rag import CorrectiveRAG


def main():
    print("="*60)
    print("CORRECTIVE RAG (CRAG) — Demo")
    print("="*60)

    rag = CorrectiveRAG(chunk_size=100, overlap=20)

    data_dir = os.path.join(PROJECT_ROOT, "data")
    files = [
        os.path.join(data_dir, "ml_basics.txt"),
        os.path.join(data_dir, "ai_history.txt"),
    ]

    print(f"\nIndexing {len(files)} files...")
    rag.index(files)
    print(f"Done. {len(rag.store)} chunks stored.")

    print("\n" + "="*60)
    print("Ask anything. Type 'quit' to exit.")
    print("Try a question NOT covered by the docs (e.g. 'capital of France')")
    print("to see the grading + retry/low-confidence behavior trigger.")
    print("="*60)

    while True:
        q = input("\nYour question: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue

        result = rag.query(q, top_k=3)

        print(f"\n--- Grades for retrieved chunks ---")
        for g in result.get("grades", []):
            print(f"  [{g['verdict'].upper():10s}] score={g['score']:.3f} | {g['text'][:70]}...")

        print(f"\nAction taken: {result['action_taken']}")
        if "rephrased_query" in result:
            print(f"Rephrased query used: {result['rephrased_query']}")

        print(f"\nANSWER:\n{result['answer']}")


if __name__ == "__main__":
    main()