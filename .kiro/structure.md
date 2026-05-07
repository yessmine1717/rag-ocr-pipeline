---
inclusion: always
---

# Project Structure

## Directory Layout

```
rag_ocr_system/
│
├── .kiro/                        # Kiro spec-driven files (do not modify manually)
│   ├── steering/
│   │   ├── product.md
│   │   ├── tech.md
│   │   └── structure.md
│   └── specs/
│       └── rag-ocr-pipeline/
│           ├── requirements.md
│           ├── design.md
│           └── tasks.md
│
├── core/                         # All business logic lives here
│   ├── __init__.py
│   ├── ocr.py                   # Text extraction from images/PDFs
│   ├── ingest.py                # Chunking, embedding, vector store writes
│   └── retriever.py             # Similarity search + LLM answer synthesis
│
├── data/
│   ├── raw/                     # Drop input images/PDFs here
│   ├── processed/               # Intermediate page PNGs (PDF → image)
│   └── chroma_db/               # ChromaDB persisted index (auto-created)
│
├── tests/
│   ├── test_ocr.py
│   ├── test_ingest.py
│   └── test_retriever.py
│
├── main.py                      # CLI entry point (argparse)
├── example.py                   # Demo script — runs without API key
├── requirements.txt
├── .env.example
├── .env                         # Never commit this
├── .gitignore
└── README.md
```

## Module Responsibilities

### `core/ocr.py`
- **Public API**: `extract_text(file_path, backend, languages)` and `extract_text_from_folder(folder, ...)`
- Internal helpers: `_extract_easyocr`, `_extract_tesseract`, `_pdf_to_images`, `_ocr_image`
- No LlamaIndex imports — this module is pure OCR, zero RAG dependency
- All `console.print()` calls use `rich`

### `core/ingest.py`
- **Public API**: `ingest_text`, `ingest_file`, `ingest_folder`, `load_index`
- Imports from `core.ocr` — OCR is always called here, not in `main.py`
- Builds `VectorStoreIndex` using LlamaIndex + ChromaDB
- `load_index()` loads an existing index without re-ingesting

### `core/retriever.py`
- **Public API**: `build_query_engine(index, top_k, response_mode)`, `ask(query, engine, show_sources)`, `retrieve_chunks(query, index, top_k)`
- `_get_llm()` is private — reads `LLM_PROVIDER` from env and returns the correct LlamaIndex LLM
- `retrieve_chunks` skips the LLM entirely — useful for debugging and inspection
- All answers printed via `rich.Panel`

### `main.py`
- Thin CLI wrapper — imports from `core.*` only, no logic here
- Three subcommands: `ingest`, `ask`, `chat`
- `cmd_ingest` → calls `ingest_file` or `ingest_folder`
- `cmd_ask` → calls `load_index` + `build_query_engine` + `ask`
- `cmd_chat` → interactive loop calling `ask` repeatedly

### `example.py`
- Self-contained demo that works without a real scanned document
- Uses `ingest_text()` directly (skips OCR) so it works without EasyOCR GPU/setup
- Shows ingestion → retrieval → QA end-to-end

## Naming Conventions

- **Files**: `snake_case.py`
- **Classes**: `PascalCase`
- **Functions / variables**: `snake_case`
- **Constants / env defaults**: `UPPER_SNAKE_CASE`
- **Private helpers**: prefix with `_` (e.g. `_get_llm`, `_ocr_image`)

## Import Order (follow isort conventions)

1. Standard library
2. Third-party packages
3. Local imports (`from core.ocr import ...`)

## Error Handling

- Raise `FileNotFoundError` for missing files
- Raise `ValueError` for bad arguments (unsupported format, unknown backend, etc.)
- Wrap OCR errors in `try/except` during batch operations — log with `rich`, skip the file, continue
- Never swallow exceptions silently

## What NOT to Do

- Do not put business logic in `main.py`
- Do not import `core.ingest` from `core.ocr` (would create circular imports)
- Do not call `print()` — always use `rich.console.Console`
- Do not commit `.env` or `data/chroma_db/`
- Do not create files with suffixes like `_new`, `_fixed`, `_v2` — edit in place
