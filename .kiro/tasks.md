# Tasks — RAG + OCR Document Retrieval System

> Implement the tasks below in order. Each task builds on the previous one.
> Mark each task complete before moving to the next.

---

## Phase 1 — Project Scaffold

- [x] **Task 1.1**: Create the project directory structure
  - Create: `core/`, `data/raw/`, `data/processed/`, `tests/`
  - Create empty `core/__init__.py`
  - Create `.gitignore` that excludes: `.env`, `data/chroma_db/`, `data/processed/`, `__pycache__/`, `*.pyc`, `.DS_Store`

- [x] **Task 1.2**: Create `requirements.txt`
  - Include all packages listed in `tech.md` under "Project Dependencies"
  - Pin no versions — let pip resolve latest compatible versions

- [x] **Task 1.3**: Create `.env.example`
  - Include all config variables from the "Configuration Schema" section of `design.md`
  - Every variable must have a default value or be clearly marked as optional
  - Add inline comments explaining each variable

- [x] **Task 1.4**: Create `README.md`
  - Sections: Overview, Architecture diagram (ASCII), Stack table, Setup instructions, CLI usage examples, Python API examples, Configuration table, Project structure tree
  - Setup section must include: `pip install -r requirements.txt`, `cp .env.example .env`, poppler install note for PDF support

---

## Phase 2 — OCR Layer (`core/ocr.py`)

- [x] **Task 2.1**: Implement `_extract_easyocr(image_path, languages) -> str`
  - Import `easyocr` lazily (inside the function)
  - Use `gpu=False, verbose=False`
  - Use `detail=0, paragraph=True` in `readtext()`
  - Join results with newlines

- [x] **Task 2.2**: Implement `_extract_tesseract(image_path, lang="eng") -> str`
  - Import `pytesseract` lazily
  - Open image with `PIL.Image.open()`
  - Return `pytesseract.image_to_string(img, lang=lang)`

- [x] **Task 2.3**: Implement `_pdf_to_images(pdf_path, output_dir) -> list[str]`
  - Try importing `pdf2image`; raise `ImportError` with install instructions if missing
  - Render at `dpi=300`
  - Save as PNG: `{stem}_page_{i+1}.png`
  - Return list of saved image paths

- [x] **Task 2.4**: Implement `_ocr_image(image_path, backend, languages) -> str`
  - Dispatch to `_extract_easyocr` or `_extract_tesseract` based on `backend`
  - Raise `ValueError` for unknown backend

- [x] **Task 2.5**: Implement public `extract_text(file_path, backend, languages, tmp_dir) -> str`
  - Validate file exists (`FileNotFoundError`)
  - Branch on extension: `.pdf` → `_pdf_to_images` + OCR each page; images → `_ocr_image` directly
  - Raise `ValueError` for unsupported extensions
  - Log progress with `rich`

- [x] **Task 2.6**: Implement `extract_text_from_folder(folder, backend, languages) -> dict[str, str]`
  - Filter for supported extensions only
  - Call `extract_text` per file inside `try/except`
  - Log errors with `rich` and continue
  - Return `{filename: text}` dict

- [x] **Task 2.7**: Write `tests/test_ocr.py`
  - Create a synthetic white PNG with `PIL.Image.new` + `ImageDraw.text` for testing
  - Test `extract_text` returns a non-empty string for the synthetic image
  - Test `extract_text` raises `FileNotFoundError` for a missing path
  - Test `extract_text` raises `ValueError` for `.xyz` extension
  - Test `extract_text_from_folder` processes a temp dir with one image

---

## Phase 3 — Ingestion Pipeline (`core/ingest.py`)

- [x] **Task 3.1**: Implement module-level configuration constants
  - Read `EMBED_MODEL`, `CHROMA_DIR`, `COLLECTION_NAME`, `CHUNK_SIZE`, `CHUNK_OVERLAP` from env
  - Provide sensible defaults for all

- [x] **Task 3.2**: Implement `_get_embed_model() -> HuggingFaceEmbedding`
  - Log the model name via `rich`
  - Return `HuggingFaceEmbedding(model_name=EMBED_MODEL)`

- [x] **Task 3.3**: Implement `_get_chroma_store(collection_name) -> ChromaVectorStore`
  - Use `chromadb.PersistentClient(path=CHROMA_DIR)`
  - Use `get_or_create_collection(collection_name)`
  - Return `ChromaVectorStore(chroma_collection=collection)`

- [x] **Task 3.4**: Implement `_get_storage_context(collection_name) -> StorageContext`
  - Call `_get_chroma_store` and wrap with `StorageContext.from_defaults`

- [x] **Task 3.5**: Implement `ingest_text(text, doc_id, metadata, collection_name) -> VectorStoreIndex`
  - Merge metadata with `{"doc_id": doc_id}`
  - Create `Document(text=text, doc_id=doc_id, metadata=metadata)`
  - Set `Settings.embed_model = _get_embed_model()` and `Settings.llm = None`
  - Build `SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)`
  - Call `VectorStoreIndex.from_documents([document], storage_context=..., transformations=[splitter], show_progress=True)`
  - Log success with character count via `rich`

- [x] **Task 3.6**: Implement `ingest_file(file_path, backend, languages, collection_name, extra_metadata) -> VectorStoreIndex`
  - Step 1: call `extract_text(file_path, backend=backend, languages=languages)`
  - Raise `ValueError` if result is empty/whitespace
  - Step 2: build metadata: `{"source_file": filename, "file_type": suffix}`
  - Merge with `extra_metadata` if provided
  - Step 3: call `ingest_text`
  - Log each step with `rich`

- [x] **Task 3.7**: Implement `ingest_folder(folder, backend, languages, collection_name) -> dict[str, VectorStoreIndex]`
  - Call `extract_text_from_folder` for batch OCR
  - Skip empty results with a `rich` warning
  - Call `ingest_text` per file
  - Log final summary: "Ingested X/Y files"

- [x] **Task 3.8**: Implement `load_index(collection_name) -> VectorStoreIndex`
  - Set `Settings.embed_model` and `Settings.llm = None`
  - Load via `VectorStoreIndex.from_vector_store(storage_ctx.vector_store, storage_context=storage_ctx)`

- [x] **Task 3.9**: Write `tests/test_ingest.py`
  - Use `tmp_path` (pytest fixture) as `CHROMA_DIR` to isolate test data
  - Test `ingest_text` with a short sample string; assert no exception
  - Test `load_index` loads successfully after `ingest_text`
  - Test `ingest_text` does not raise for minimal valid input

---

## Phase 4 — Retrieval & QA (`core/retriever.py`)

- [x] **Task 4.1**: Implement module-level configuration constants
  - Read `TOP_K`, `LLM_PROVIDER`, `LLM_MODEL` from env

- [x] **Task 4.2**: Implement `_get_llm()`
  - Lazy-import each LLM class inside its branch
  - Raise `ValueError` for unknown provider with list of valid options

- [x] **Task 4.3**: Implement `build_query_engine(index, top_k, response_mode) -> RetrieverQueryEngine`
  - Set `Settings.llm = _get_llm()`
  - Build `VectorIndexRetriever(index=index, similarity_top_k=top_k)`
  - Build `get_response_synthesizer(response_mode=response_mode)`
  - Return `RetrieverQueryEngine(retriever=retriever, response_synthesizer=synthesizer)`
  - Log confirmation via `rich`

- [x] **Task 4.4**: Implement `ask(query, engine, show_sources) -> str`
  - Call `engine.query(query)`
  - Print answer in a `rich.Panel` with green title
  - If `show_sources=True`: iterate `response.source_nodes`, print chunk index, score, source filename, and 300-char text preview
  - Return `str(response)`

- [x] **Task 4.5**: Implement `retrieve_chunks(query, index, top_k) -> list[dict]`
  - Use `VectorIndexRetriever(index=index, similarity_top_k=top_k)`
  - Call `retriever.retrieve(query)`
  - Return `[{"text": node.get_text(), "score": node.score, "metadata": node.metadata}]`
  - No LLM calls — pure retrieval

- [x] **Task 4.6**: Write `tests/test_retriever.py`
  - Ingest a short sample text using `ingest_text` (with temp ChromaDB)
  - Call `retrieve_chunks` and assert it returns a list with at least one result
  - Assert each result dict has `text`, `score`, `metadata` keys
  - Mock the LLM in `build_query_engine` using `unittest.mock.patch` to test `ask` without API cost

---

## Phase 5 — CLI Entry Point (`main.py`)

- [x] **Task 5.1**: Set up `argparse` with three subcommands: `ingest`, `ask`, `chat`

- [x] **Task 5.2**: Implement `cmd_ingest(args)`
  - If `args.file` → call `ingest_file`
  - If `args.folder` → call `ingest_folder`
  - If neither → print error and `sys.exit(1)`
  - Parse `--langs` as comma-split list

- [x] **Task 5.3**: Implement `cmd_ask(args)`
  - Call `load_index()` then `build_query_engine(index, top_k=args.top_k)`
  - Call `ask(args.query, engine, show_sources=args.sources)`

- [x] **Task 5.4**: Implement `cmd_chat(args)`
  - Print welcome message and instructions via `rich`
  - Load index and build engine once
  - Loop: `input("You: ")` → call `ask` → repeat
  - Exit cleanly on `"exit"`, `"quit"`, `"q"`, `KeyboardInterrupt`, `EOFError`

- [x] **Task 5.5**: Guard with `if __name__ == "__main__": main()`

---

## Phase 6 — Demo Script (`example.py`)

- [x] **Task 6.1**: Implement `example.py` that demonstrates the full pipeline without needing real images or API keys
  - Use `ingest_text()` directly with a realistic invoice-like text string (skip OCR)
  - Build query engine with `LLM_PROVIDER=openai` or mock
  - Ask 4 sample questions and print answers
  - Show `retrieve_chunks` output at the end
  - Add a note at the top explaining how to switch to real image ingestion

---

## Phase 7 — Polish & Validation

- [x] **Task 7.1**: Verify `.gitignore` includes: `.env`, `data/chroma_db/`, `data/processed/pages/`, `__pycache__/`

- [x] **Task 7.2**: Verify `python main.py --help` prints clean usage text

- [x] **Task 7.3**: Verify `python main.py ingest --help` and `ask --help` and `chat --help` all work

- [x] **Task 7.4**: Run `python example.py` and verify it completes without errors (no API key needed for ingestion portion)

- [x] **Task 7.5**: Confirm no `print()` calls anywhere — only `rich.Console`

- [x] **Task 7.6**: Confirm no circular imports between `core/ocr.py`, `core/ingest.py`, `core/retriever.py`
