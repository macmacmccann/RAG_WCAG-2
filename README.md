# RAG_WCAG-2

Simple boilerplate for a local RAG system (no LLM yet). It includes ingestion, chunking, a local TF-IDF embedding baseline, a JSON-backed vector store, and retrieval scripts.

## Structure

```text
.
├── config/
│   └── settings.yaml
├── data/
│   ├── raw/            # source documents (.txt, .md)
│   └── processed/      # optional processed artifacts
├── scripts/
│   ├── build_index.py  # build local index from data/raw
│   └── query.py        # retrieve top-k chunks for a question
├── src/
│   └── rag/
│       ├── config.py
│       ├── ingest.py
│       ├── chunking.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── retriever.py
│       └── pipeline.py
└── tests/
```

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/build_index.py
python scripts/query.py "your question here"
```

## Notes

- No LLM/generation step is included yet; `query.py` returns retrieved chunks only.
- Default embedding is a local TF-IDF baseline to keep the project runnable without model downloads.
- Replace `src/rag/embeddings.py` and extend `pipeline.py` when adding a real embedding model or LLM.
