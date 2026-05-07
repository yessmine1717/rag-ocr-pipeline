---
inclusion: always
---

# Technology Stack

## Language & Runtime

- **Python 3.10+** — use type hints everywhere (`from __future__ import annotations`)
- Use `pathlib.Path` instead of `os.path` for all file operations
- Use `python-dotenv` to load `.env` files; never hardcode secrets

## OCR Layer

- **Primary**: `easyocr` — GPU-optional, works out of the box, supports 80+ languages
- **Fallback**: `pytesseract` — wraps the Tesseract binary; requires OS-level install
- **PDF support**: `pdf2image` + `poppler` — converts each PDF page to a PNG before OCR
- **Image processing**: `Pillow (PIL)` for image loading and preprocessing

## RAG Framework

- **LlamaIndex** (`llama-index-core`) — use for all document, node, index, and query engine abstractions
- Do NOT use LangChain; the project is LlamaIndex-only
- Use `SentenceSplitter` for chunking (not `TokenTextSplitter`)
- Use `VectorStoreIndex` as the primary index type
- Use `RetrieverQueryEngine` for combining retrieval + synthesis

## Embeddings

- **Primary**: `llama-index-embeddings-huggingface` wrapping `sentence-transformers`
- Default model: `BAAI/bge-small-en-v1.5` (fast, local, no API key)
- Configure via `Settings.embed_model` globally — do not pass embed model per-call
- Never use OpenAI embeddings unless the user explicitly opts in

## Vector Store

- **ChromaDB** (`chromadb`) with `PersistentClient` — data survives between sessions
- Use `llama-index-vector-stores-chroma` adapter
- Default persist path: `./data/chroma_db/`
- Default collection name: `documents`

## LLM Backends (pluggable via env var)

| `LLM_PROVIDER` value | Package | Notes |
|---|---|---|
| `groq` | `llama-index-llms-groq` | **Recommended for free use**; fast inference, generous free tier |
| `openai` | `llama-index-llms-openai` | Uses `gpt-4o-mini` |
| `anthropic` | `llama-index-llms-anthropic` | Uses `claude-3-haiku-20240307` |
| `ollama` | `llama-index-llms-ollama` | Fully local; no API key |

- LLM is configured at runtime in `retriever.py`, NOT during ingestion
- `Settings.llm = None` during ingestion to avoid accidental LLM calls

## CLI & Output

- **argparse** — for the CLI (`main.py`); subcommands: `ingest`, `ask`, `chat`
- **rich** — for all console output: use `Console`, `Panel`, `Rule`; no bare `print()` calls
- **tqdm** — for progress bars during batch operations

## Configuration

- All tuneable parameters live in `.env` (see `.env.example`)
- Load with `dotenv.load_dotenv()` at the top of each module that reads env vars
- Required env vars: none (sensible defaults for everything)
- Secrets needed only when using a cloud LLM provider

## Project Dependencies

```
# requirements.txt — keep this the source of truth
easyocr
pytesseract
Pillow
pdf2image
llama-index-core
llama-index-embeddings-huggingface
llama-index-vector-stores-chroma
llama-index-llms-openai
llama-index-llms-anthropic
llama-index-llms-ollama
llama-index-llms-groq
chromadb
sentence-transformers
python-dotenv
rich
tqdm
```
