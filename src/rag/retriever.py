import numpy as np

from .models import Chunk, RetrievalResult


def cosine_similarity_matrix(query: list[float], matrix: list[list[float]]) -> np.ndarray:
    q = np.asarray(query, dtype=float)
    m = np.asarray(matrix, dtype=float)
    if m.size == 0:
        return np.array([])
    q_norm = np.linalg.norm(q) + 1e-12
    m_norm = np.linalg.norm(m, axis=1) + 1e-12
    return (m @ q) / (m_norm * q_norm)


def retrieve_top_k(
    query_vector: list[float],
    chunks: list[Chunk],
    vectors: list[list[float]],
    top_k: int = 5,
) -> list[RetrievalResult]:
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors length mismatch")
    scores = cosine_similarity_matrix(query_vector, vectors)
    if scores.size == 0:
        return []
    ranked_idx = np.argsort(scores)[::-1][:top_k]
    return [RetrievalResult(chunk=chunks[i], score=float(scores[i])) for i in ranked_idx]
