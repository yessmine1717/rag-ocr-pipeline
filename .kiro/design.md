# Design — RAG + OCR Document Retrieval System

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        INGESTION PATH                           │
│                                                                 │
│  Image/PDF ──► core/ocr.py ──► raw text ──► core/ingest.py    │
│                   │                              │              │
│               EasyOCR /                    SentenceSplitter    │
│               Tesseract /                  chunk_size=512      │
│               pdf2image                    chunk_overlap=64    │
│                                                 │              │
│                                    HuggingFaceEmbedding        │
│                                    (BAAI/bge-small-en-v1.5)   │
│                                                 │              │
│                                         ChromaDB               │
│                                    (PersistentClient)          │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                         QUERY PATH                              │
│                                                                 │
│  User query ──► core/retriever.py ──► answer + sources         │
│                       │                                         │
│               VectorIndexRetriever                             │
│               (top_k=5 similarity search)                      │
│                       │                                         │
│               ResponseSynthesizer                              │
│               (compact mode)                                    │
│                       │                                         │
│               LLM (OpenAI / Anthropic / Ollama)               │
└─────────────────────────────────────────────────────────────────┘
```

---

## Module Design

### `core/ocr.py`

**Responsibilities**: Text extraction only. No LlamaIndex, no embeddings.

**Key design decisions**:
- EasyOCR reader is instantiated per-call to avoid holding GPU memory; acceptable since OCR is not called in a tight loop
- PDF pages are rendered at 300 DPI for best OCR accuracy
- `_pdf_to_images` saves intermediate PNGs to `data/processed/pages/` using the PDF stem + page number as filename
- Multi-language is passed as a list: `["en", "fr"]` for EasyOCR, joined as `"eng+fra"` for Tesseract
- Batch function `extract_text_from_folder` catches per-file exceptions and continues

```python
# Public API surface
extract_text(file_path, backend="easyocr", languages=["en"], tmp_dir="./data/processed/pages") -> str
extract_text_from_folder(folder, backend="easyocr", languages=None) -> dict[str, str]
```

---

### `core/ingest.py`

**Responsibilities**: Orchestrates OCR output → LlamaIndex index → ChromaDB storage.

**Key design decisions**:
- `Settings.embed_model` is set globally once — subsequent calls reuse the cached model
- `Settings.llm = None` during ingestion to prevent accidental LLM calls
- `ingest_text` is the lowest-level function; all higher-level functions (`ingest_file`, `ingest_folder`) eventually call it
- ChromaDB collection name is configurable via env; different collections = different document sets
- `load_index` uses `VectorStoreIndex.from_vector_store()` — does NOT rebuild from documents

```python
# Public API surface
ingest_text(text, doc_id, metadata=None, collection_name=COLLECTION_NAME) -> VectorStoreIndex
ingest_file(file_path, backend="easyocr", languages=None, collection_name=..., extra_metadata=None) -> VectorStoreIndex
ingest_folder(folder, backend="easyocr", languages=None, collection_name=...) -> dict[str, VectorStoreIndex]
load_index(collection_name=COLLECTION_NAME) -> VectorStoreIndex
```

**ChromaDB interaction**:
```python
client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_or_create_collection(collection_name)
vector_store = ChromaVectorStore(chroma_collection=collection)
storage_ctx = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents([doc], storage_context=storage_ctx, transformations=[splitter])
```

---

### `core/retriever.py`

**Responsibilities**: Similarity search + LLM answer generation.

**Key design decisions**:
- LLM is instantiated lazily in `build_query_engine`, not at module import time
- `_get_llm()` reads `LLM_PROVIDER` and `LLM_MODEL` from env at call time — allows changing provider without restarting
- `retrieve_chunks` bypasses the synthesizer and returns raw nodes as plain dicts — zero LLM cost
- `response_mode="compact"` is the default — concatenates retrieved chunks into one prompt for efficiency
- `show_sources` prints each chunk with score + 300-char preview; helps users debug retrieval quality

```python
# Public API surface
build_query_engine(index, top_k=TOP_K, response_mode="compact") -> RetrieverQueryEngine
ask(query, engine, show_sources=True) -> str
retrieve_chunks(query, index, top_k=TOP_K) -> list[dict]  # [{text, score, metadata}]
```

**LLM factory**:
```python
def _get_llm():
    if LLM_PROVIDER == "openai":    return OpenAI(model=LLM_MODEL, temperature=0.1)
    if LLM_PROVIDER == "anthropic": return Anthropic(model=LLM_MODEL, temperature=0.1)
    if LLM_PROVIDER == "ollama":    return Ollama(model=LLM_MODEL, request_timeout=120.0)
    if LLM_PROVIDER == "groq":      return Groq(model=LLM_MODEL, temperature=0.1)
    raise ValueError(f"Unknown LLM_PROVIDER='{LLM_PROVIDER}'")
```

---

### `main.py`

**Responsibilities**: CLI parsing only. Zero business logic.

**Subcommand structure**:
```
main.py
  ├── ingest  --file <path> | --folder <path>
  │           --backend [easyocr|tesseract]
  │           --langs <comma-separated codes>
  ├── ask     <query string>
  │           --top-k <int>
  │           --sources
  └── chat    --top-k <int>
              --sources
```

---

## Data Flow Diagram

```
[User drops file in data/raw/]
         │
         ▼
main.py ingest --file data/raw/invoice.png
         │
         ▼
core/ingest.py: ingest_file()
         │
         ├── core/ocr.py: extract_text()
         │       ├── easyocr.Reader.readtext()
         │       └── returns: str (raw text)
         │
         ├── Document(text=..., doc_id=..., metadata={...})
         │
         ├── SentenceSplitter → List[TextNode]
         │
         ├── HuggingFaceEmbedding.embed() per chunk
         │
         └── ChromaDB.add() — vectors persisted to disk
                  │
                  ▼
         [data/chroma_db/ written]

[User runs query]
         │
         ▼
main.py ask "What is the total amount?"
         │
         ▼
core/retriever.py: build_query_engine(load_index())
         │
         ├── HuggingFaceEmbedding.embed(query)
         ├── ChromaDB.query(vector, top_k=5)
         ├── → List[NodeWithScore]
         │
         ├── ResponseSynthesizer (compact)
         ├── → single prompt to LLM with retrieved chunks
         └── → answer string
```

---

## Configuration Schema

```ini
# .env.example — all values with their defaults

EMBED_MODEL=BAAI/bge-small-en-v1.5
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile
GROQ_API_KEY=
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
CHROMA_PERSIST_DIR=./data/chroma_db
CHROMA_COLLECTION=documents
CHUNK_SIZE=512
CHUNK_OVERLAP=64
TOP_K=5
```

---

## Error Handling Strategy

| Scenario | Behaviour |
|---|---|
| File not found | `FileNotFoundError` with full path in message |
| Unsupported file type | `ValueError` listing all supported extensions |
| Empty OCR result | `ValueError` — abort ingestion for that file |
| Unknown LLM provider | `ValueError` listing valid options |
| Single file fails in batch | Log error via `rich`, continue with next file |
| Missing API key at query time | Let the LLM client raise naturally (clear SDK error) |

---

## Testing Strategy

### `tests/test_ocr.py`
- Unit test `extract_text` with a synthetic PIL image (no real scanner needed)
- Test `extract_text_from_folder` with a temp directory
- Test error paths: missing file, unsupported extension

### `tests/test_ingest.py`
- Test `ingest_text` with a short sample text; verify ChromaDB collection grows
- Test `load_index` loads without error after `ingest_text`
- Use a temp ChromaDB path to avoid polluting real data

### `tests/test_retriever.py`
- Test `retrieve_chunks` returns correct number of results
- Mock the LLM to test `ask` without API calls
- Verify `retrieve_chunks` makes zero LLM calls

---

## File & Folder Conventions

- Input files: `data/raw/` (user drops documents here)
- Intermediate PDF pages: `data/processed/pages/{stem}_page_{n}.png`
- ChromaDB: `data/chroma_db/` (gitignored)
- All paths relative to the project root; use `pathlib.Path` throughout
