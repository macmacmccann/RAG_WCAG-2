from pathlib import Path

from .chunking import chunk_documents
from .config import load_settings
from .embeddings import LocalTfidfEmbedder
from .generation import build_generator
from .ingest import load_documents
from .retriever import retrieve_top_k
from .vector_store import LocalVectorStore


class RagPipeline:
    """Simple no-LLM RAG pipeline scaffold (ingest -> chunk -> embed -> retrieve)."""

    def __init__(self, settings_path: str | Path = "config/settings.yaml") -> None:
        self.settings = load_settings(settings_path)
        self.embedder = LocalTfidfEmbedder()
        self.store = LocalVectorStore(self.settings.paths.get("index_dir", ".vector_store"))
        self.generator = build_generator(self.settings.generation)
        self._chunks = []
        self._vectors = []

    def build_index(self) -> int:
        docs = load_documents(
            self.settings.paths.get("raw_data_dir", "data/raw"),
            self.settings.ingestion.get("allowed_extensions", [".txt", ".md"]),
        )
        chunks = chunk_documents(
            docs,
            chunk_size=int(self.settings.chunking.get("chunk_size", 500)),
            chunk_overlap=int(self.settings.chunking.get("chunk_overlap", 50)),
        )
        texts = [c.content for c in chunks]
        if not texts:
            self.store.save([], [])
            self._chunks, self._vectors = [], []
            return 0
        self.embedder.fit(texts)
        vectors = self.embedder.embed_texts(texts)
        self.store.save(chunks, vectors)
        self._chunks, self._vectors = chunks, vectors
        return len(chunks)

    def load_index(self) -> None:
        self._chunks, self._vectors = self.store.load()
        if self._chunks:
            self.embedder.fit([c.content for c in self._chunks])

    def query(self, question: str, top_k: int | None = None):
        if not self._chunks or not self._vectors:
            self.load_index()
        if not self._chunks:
            return []
        k = int(top_k or self.settings.retrieval.get("top_k", 5))
        q_vec = self.embedder.embed_texts([question])[0]
        return retrieve_top_k(q_vec, self._chunks, self._vectors, top_k=k)

    def answer(self, question: str, top_k: int | None = None) -> str:
        if self.generator is None:
            raise RuntimeError("Generation disabled. Set generation.provider in config/settings.yaml.")
        results = self.query(question, top_k=top_k)
        return self.generator.generate(question, results)
