# Requirements — RAG + OCR Document Retrieval System

## Overview

Build a local, end-to-end pipeline that enables a user to:
1. Point the system at scanned images or PDFs
2. Have text automatically extracted via OCR
3. Query that content in plain English and receive accurate, grounded answers

---

## Functional Requirements

### REQ-1: OCR Text Extraction

**User Story**: As a user, I want to extract text from scanned images or PDFs so that unstructured visual documents become queryable.

**Acceptance Criteria**:

- [ ] GIVEN a valid image file (PNG, JPG, JPEG, TIFF, BMP, WEBP), WHEN I call `extract_text(file_path)`, THEN the function returns a non-empty string of extracted text
- [ ] GIVEN a valid scanned PDF, WHEN I call `extract_text(file_path)`, THEN each page is converted to an image and OCR'd individually, with pages separated by a `--- PAGE BREAK ---` marker
- [ ] GIVEN an unsupported file extension, WHEN I call `extract_text`, THEN a `ValueError` is raised with a clear message listing supported formats
- [ ] GIVEN a file that does not exist, WHEN I call `extract_text`, THEN a `FileNotFoundError` is raised
- [ ] GIVEN `backend="easyocr"`, WHEN called, THEN EasyOCR is used with the specified language list
- [ ] GIVEN `backend="tesseract"`, WHEN called, THEN pytesseract is used as the OCR engine
- [ ] GIVEN a folder of mixed images and PDFs, WHEN I call `extract_text_from_folder(folder)`, THEN all supported files are processed and a dict of `{filename: text}` is returned
- [ ] GIVEN a file that fails OCR during batch processing, WHEN the error occurs, THEN the error is logged and processing continues for remaining files (no crash)

---

### REQ-2: Document Ingestion (Chunk → Embed → Store)

**User Story**: As a user, I want extracted text to be chunked, embedded, and stored so that I can retrieve relevant passages later without re-processing.

**Acceptance Criteria**:

- [ ] GIVEN a raw text string and a `doc_id`, WHEN I call `ingest_text(text, doc_id)`, THEN the text is split into overlapping chunks using `SentenceSplitter` with configurable `CHUNK_SIZE` and `CHUNK_OVERLAP`
- [ ] GIVEN chunked text, WHEN ingestion runs, THEN each chunk is embedded using the configured HuggingFace model and stored in ChromaDB
- [ ] GIVEN a file path, WHEN I call `ingest_file(file_path)`, THEN the full OCR → chunk → embed → store pipeline runs automatically
- [ ] GIVEN a folder path, WHEN I call `ingest_folder(folder)`, THEN all supported files are ingested in sequence
- [ ] GIVEN an already-ingested collection, WHEN I call `load_index()`, THEN the existing ChromaDB collection is loaded WITHOUT re-running OCR or re-embedding
- [ ] GIVEN metadata passed to `ingest_text`, WHEN chunks are stored, THEN the metadata is attached to each chunk node (source_file, doc_id, file_type)
- [ ] GIVEN `CHUNK_SIZE=512` and `CHUNK_OVERLAP=64` in `.env`, WHEN ingestion runs, THEN those values are used (not hardcoded defaults)
- [ ] GIVEN an OCR result that is empty or whitespace-only, WHEN `ingest_file` is called, THEN a `ValueError` is raised and ingestion is aborted for that file

---

### REQ-3: Retrieval and Question Answering

**User Story**: As a user, I want to ask natural language questions about ingested documents and receive accurate, grounded answers.

**Acceptance Criteria**:

- [ ] GIVEN a loaded index, WHEN I call `build_query_engine(index, top_k=5)`, THEN a `RetrieverQueryEngine` is returned that is ready to answer questions
- [ ] GIVEN a natural language query, WHEN I call `ask(query, engine)`, THEN the system retrieves the top-K most relevant chunks and generates a synthesized answer using the configured LLM
- [ ] GIVEN `show_sources=True`, WHEN `ask` is called, THEN each source chunk is printed to the console with its score and a 300-character preview
- [ ] GIVEN `LLM_PROVIDER=openai` in `.env`, WHEN building the query engine, THEN an OpenAI LLM is used
- [ ] GIVEN `LLM_PROVIDER=anthropic` in `.env`, WHEN building the query engine, THEN an Anthropic (Claude) LLM is used
- [ ] GIVEN `LLM_PROVIDER=ollama` in `.env`, WHEN building the query engine, THEN an Ollama local LLM is used
- [ ] GIVEN an unknown `LLM_PROVIDER`, WHEN `_get_llm()` is called, THEN a `ValueError` is raised listing the valid options
- [ ] GIVEN a query and an index, WHEN I call `retrieve_chunks(query, index, top_k)`, THEN a list of dicts is returned with `text`, `score`, and `metadata` keys — NO LLM is called

---

### REQ-4: CLI Interface

**User Story**: As a developer, I want a command-line interface to run ingestion and querying without writing Python code.

**Acceptance Criteria**:

- [ ] GIVEN `python main.py ingest --file path/to/scan.png`, WHEN run, THEN the file is OCR'd and ingested into ChromaDB
- [ ] GIVEN `python main.py ingest --folder data/raw/`, WHEN run, THEN all supported files in the folder are ingested
- [ ] GIVEN `python main.py ingest --backend tesseract`, WHEN run, THEN Tesseract is used as the OCR backend
- [ ] GIVEN `python main.py ingest --langs en,fr`, WHEN run, THEN EasyOCR uses both English and French language models
- [ ] GIVEN `python main.py ask "What is the total amount?"`, WHEN run, THEN the answer is printed to the console
- [ ] GIVEN `python main.py ask "..." --sources`, WHEN run, THEN source chunks are also printed
- [ ] GIVEN `python main.py chat`, WHEN run, THEN an interactive REPL starts where the user can ask multiple questions until they type `exit` or `quit`
- [ ] GIVEN no subcommand, WHEN `python main.py` is run, THEN the help text is printed

---

### REQ-5: Configuration via Environment Variables

**User Story**: As a developer, I want all tuneable parameters in a `.env` file so I can change behaviour without touching code.

**Acceptance Criteria**:

- [ ] GIVEN `.env.example` exists in the repo root, WHEN a developer copies it to `.env`, THEN all default values work out of the box with no API key for indexing (only querying requires one)
- [ ] GIVEN `EMBED_MODEL`, `CHROMA_PERSIST_DIR`, `COLLECTION_NAME`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `LLM_PROVIDER`, `LLM_MODEL` in `.env`, WHEN the system starts, THEN all of these values are read and applied
- [ ] GIVEN no `.env` file, WHEN the system starts, THEN sensible hardcoded defaults are used and the system does not crash

---

## Non-Functional Requirements

- **NFR-1 Latency**: OCR of a single A4-page image should complete within 30 seconds on CPU
- **NFR-2 Persistence**: Ingested data must survive process restarts (ChromaDB `PersistentClient`)
- **NFR-3 No API Key for Indexing**: The full ingest pipeline must work without any cloud API key
- **NFR-4 Modularity**: Each of `ocr.py`, `ingest.py`, `retriever.py` must be independently importable with no circular imports
- **NFR-5 Error Messages**: All errors shown to users via CLI must include actionable guidance (what to fix, not just what went wrong)
