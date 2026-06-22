# rags/01_standard/main.py
#
# This is the "RUNNER" — it imports the brain (rag.py) and runs it.
# This is the file you actually execute.
#
# Run with: python3 rags/01_standard/main.py

import sys
import os

# Add project root (for 'utils') AND this folder (for 'rag.py') to the path
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(THIS_DIR, "../../")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, THIS_DIR)

from rag import StandardRAG


def main():
    print("="*60)
    print("STANDARD RAG — Demo")
    print("="*60)

    # ── STEP 1: Build the pipeline ──────────────────────────
    rag = StandardRAG(chunk_size=100, overlap=20)

    # ── STEP 2: Index documents (runs once) ─────────────────
    data_dir = os.path.join(os.path.dirname(__file__), "../../data")
    files = [
        os.path.join(data_dir, "ml_basics.txt"),
        os.path.join(data_dir, "ai_history.txt"),
    ]

    print(f"\nIndexing {len(files)} files...")
    rag.index(files)
    print(f"Done. {len(rag.store)} chunks stored in vector store.")

    # ── STEP 3: Ask questions — INTERACTIVE ─────────────────
    print("\n" + "="*60)
    print("Ask anything. Type 'quit' to exit.")
    print("Try questions the documents DON'T cover — watch what happens.")
    print("="*60)

    while True:
        q = input("\nYour question: ").strip()

        if q.lower() in ("quit", "exit", "q"):
            print("Exiting.")
            break

        if not q:
            continue

        result = rag.query(q, top_k=3)

        print(f"\nRetrieved {len(result['retrieved'])} chunks:")
        for r in result["retrieved"]:
            print(f"  [{r['rank']}] score={r['score']:.3f} "
                  f"source={r['metadata']['source']} "
                  f"| {r['text'][:80]}...")

        print(f"\nANSWER:\n{result['answer']}")

    print("\n" + "="*60)
    print("Demo complete.")
    print("="*60)


if __name__ == "__main__":
    main()