from typing import Protocol


class Embedder(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class LocalTfidfEmbedder:
    """Placeholder embedder for a no-LLM RAG baseline.

    Replace with a real embedding implementation (e.g., sentence-transformers)
    when you are ready.
    """

    def __init__(self) -> None:
        self._vectorizer = None

    def fit(self, texts: list[str]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer()
        self._vectorizer.fit(texts)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self._vectorizer is None:
            raise RuntimeError("Embedder not fitted. Call fit() with corpus texts first.")
        matrix = self._vectorizer.transform(texts)
        return matrix.toarray().astype(float).tolist()
