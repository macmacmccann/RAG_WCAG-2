from pathlib import Path

from .models import Document


def load_documents(raw_dir: str | Path, allowed_extensions: list[str] | None = None) -> list[Document]:
    """Load raw files into Document objects. Implement parsing/filtering as needed."""
    base = Path(raw_dir)
    allowed = {ext.lower() for ext in (allowed_extensions or [".txt", ".md"])}
    documents: list[Document] = []

    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        documents.append(
            Document(
                id=str(path.relative_to(base)),
                content=content,
                source=str(path),
                metadata={"suffix": path.suffix.lower()},
            )
        )
    return documents
