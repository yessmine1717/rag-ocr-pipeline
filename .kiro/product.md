---
inclusion: always
---

# Product Overview

## What We're Building

A **Document Retrieval System with OCR** — a RAG (Retrieval-Augmented Generation) pipeline that enables users to extract text from scanned documents or camera-captured images, index that content semantically, and query it with natural language to get accurate, grounded answers.

## Target Users

- Developers and data engineers who work with scanned archives, invoices, contracts, or reports
- Researchers who need to search across large collections of physical documents
- Enterprises digitizing paper-based workflows

## Core User Journey

1. User provides a scanned image or PDF (invoice, form, report, handwritten note)
2. System extracts text via OCR (even from low-quality scans)
3. Text is chunked, embedded, and stored in a local vector database
4. User asks a natural language question ("What is the total amount due?")
5. System retrieves the most relevant chunks and generates a precise, cited answer

## Key Features

- **OCR Ingestion** — supports images (PNG, JPG, TIFF) and scanned PDFs via EasyOCR and Tesseract
- **Smart Chunking** — sentence-aware splitting that preserves context across chunk boundaries
- **Local Embeddings** — uses HuggingFace sentence-transformers, no API key required for indexing
- **Persistent Vector Store** — ChromaDB stores embeddings between sessions; no re-ingestion needed
- **Flexible LLM Backend** — pluggable: OpenAI, Anthropic (Claude), or local Ollama models
- **CLI Interface** — `ingest`, `ask`, and interactive `chat` commands
- **Batch Processing** — ingest an entire folder of documents in one command
- **Multi-language OCR** — supports Arabic, French, English, and other languages via EasyOCR

## Non-Goals (Out of Scope for v1)

- No web UI (CLI only in v1; FastAPI layer planned for v2)
- No cloud deployment (runs fully local)
- No real-time document watching / auto-ingestion
- No authentication or multi-user support
