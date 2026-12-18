import json
from pathlib import Path

from .models import Chunk


class LocalVectorStore:
    """Simple JSON-backed store for chunks + vectors (boilerplate)."""

    def __init__(self, index_dir: str | Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_path = self.index_dir / "chunks.json"
        self.vectors_path = self.index_dir / "vectors.json"

    def save(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        chunk_payload = [
            {
                "id": c.id,
                "document_id": c.document_id,
                "content": c.content,
                "index": c.index,
                "metadata": c.metadata,
            }
            for c in chunks
        ]
        self.chunks_path.write_text(json.dumps(chunk_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.vectors_path.write_text(json.dumps(vectors), encoding="utf-8")

    def load(self) -> tuple[list[Chunk], list[list[float]]]:
        if not self.chunks_path.exists() or not self.vectors_path.exists():
            return [], []
        chunk_payload = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        vectors = json.loads(self.vectors_path.read_text(encoding="utf-8"))
        chunks = [
            Chunk(
                id=item["id"],
                document_id=item["document_id"],
                content=item["content"],
                index=item["index"],
                metadata=item.get("metadata", {}),
            )
            for item in chunk_payload
        ]
        return chunks, vectors
