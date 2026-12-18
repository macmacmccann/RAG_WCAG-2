from rag.chunking import chunk_document
from rag.models import Document


def test_chunk_document_respects_overlap() -> None:
    doc = Document(id="d1", content="abcdefghijklmnopqrstuvwxyz", source="mem", metadata={})
    chunks = chunk_document(doc, chunk_size=10, chunk_overlap=2)
    assert len(chunks) > 1
    assert chunks[0].content.startswith("abcdefghij")
    assert chunks[1].content.startswith("ijklmnopqr")
