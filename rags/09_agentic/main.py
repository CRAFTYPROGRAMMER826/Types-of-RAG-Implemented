# rags/04_agentic/main.py
#
# Run with: uv run python3.12 rags/04_agentic/main.py

import sys
import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(THIS_DIR, "../../")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, THIS_DIR)

from rag import AgenticRAG


def main():
    print("="*60)
    print("AGENTIC RAG — Demo")
    print("="*60)

    rag = AgenticRAG(chunk_size=100, overlap=20, max_steps=4)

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
    print("Try a question needing info from BOTH files (e.g. comparing")
    print("a historical AI event to a modern ML concept) to see multiple")
    print("search steps happen.")
    print("="*60)

    while True:
        q = input("\nYour question: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue

        result = rag.query(q)

        print(f"\n--- Agent's decision trace ---")
        for entry in result["trace"]:
            d = entry["decision"]
            print(f"  Step {entry['step']}: action={d.get('action')} "
                  f"| query='{d.get('search_query', '')}' "
                  f"| reasoning: {d.get('reasoning', '')}")

        print(f"\n--- Chunks used in final answer ({len(result['chunks_used'])}) ---")
        for c in result["chunks_used"]:
            print(f"  source={c['metadata'].get('source')} | {c['text'][:70]}...")

        print(f"\nANSWER:\n{result['answer']}")


if __name__ == "__main__":
    main()