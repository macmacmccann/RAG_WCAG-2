from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.pipeline import RagPipeline


def main() -> None:
    pipeline = RagPipeline()
    count = pipeline.build_index()
    print(f"Indexed chunks: {count}")


if __name__ == "__main__":
    main()
