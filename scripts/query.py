import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.pipeline import RagPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the local RAG index (no LLM by default).")
    parser.add_argument("question", help="Question to search for")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--answer", action="store_true", help="Generate an answer via configured LLM API")
    args = parser.parse_args()

    pipeline = RagPipeline()
    if args.answer:
        answer = pipeline.answer(args.question, top_k=args.top_k)
        print("Answer:")
        print(answer)
        print("-" * 40)

    results = pipeline.query(args.question, top_k=args.top_k)
    for i, item in enumerate(results, start=1):
        print(f"[{i}] score={item.score:.4f} source={item.chunk.document_id}")
        print(item.chunk.content[:300])
        print("-" * 40)


if __name__ == "__main__":
    main()
