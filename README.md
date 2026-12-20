# RAG_WCAG-2

Simple RAG boilerplate with a local no-LLM baseline and an optional LLM generation layer. It includes ingestion, chunking, a local TF-IDF embedding baseline, a JSON-backed vector store, and retrieval/answer scripts.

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
│   └── query.py        # retrieve top-k chunks, optionally generate an answer
├── src/
│   └── rag/
│       ├── config.py
│       ├── ingest.py
│       ├── chunking.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── retriever.py
│       ├── generation.py
│       └── pipeline.py
└── tests/
```

## Quick start (no LLM)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/build_index.py
python scripts/query.py "your question here"
```

## Enable LLM answers

1. Copy `.env.example` to `.env` and add your API key.
2. Set `generation.provider: openai_compatible` in `config/settings.yaml`.
3. Set `generation.api_key_env`, `base_url`, and `model` for your provider (OpenAI, Groq, OpenRouter, etc.).
4. Run with `--answer`:

```powershell
python scripts/query.py "your question here" --answer
```

## Notes

- Without `--answer`, `query.py` returns retrieved chunks only.
- The generation layer uses OpenAI-compatible `/chat/completions` via Python's standard library (no extra SDK).
- Default embedding is a local TF-IDF baseline to keep the project runnable without model downloads.
- Never commit `.env`; it is ignored by git.

## Checks

```powershell
python -m pytest
python -m ruff check .
```
