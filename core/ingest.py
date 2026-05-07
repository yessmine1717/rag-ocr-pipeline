"""
Document ingestion module.

Orchestrates OCR output → LlamaIndex index → Vector DB storage.
Supports both Qdrant (recommended) and ChromaDB (legacy).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from rich.console import Console

# Load environment variables
load_dotenv()

console = Console()

# Configuration constants from environment
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
VECTOR_DB = os.getenv("VECTOR_DB", "qdrant").lower()  # qdrant or chroma
QDRANT_MODE = os.getenv("QDRANT_MODE", "local").lower()  # local or server
QDRANT_PATH = os.getenv("QDRANT_PATH", "./data/qdrant_db")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", None)
CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documents")  # Unified name
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))  # Parallel processing workers

# Singleton Qdrant client (to avoid concurrent access issues in local mode)
_qdrant_client = None


def _get_embed_model():
    """
    Get the configured HuggingFace embedding model.
    
    Returns:
        HuggingFaceEmbedding instance
    """
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    
    console.print(f"[cyan]Loading embedding model: {EMBED_MODEL}[/cyan]")
    
    # Some models (like nomic-embed) require trust_remote_code=True
    try:
        return HuggingFaceEmbedding(
            model_name=EMBED_MODEL,
            trust_remote_code=True
        )
    except TypeError:
        # Fallback for models that don't support trust_remote_code parameter
        return HuggingFaceEmbedding(model_name=EMBED_MODEL)


def _get_embedding_dimension() -> int:
    """
    Get the dimension of the embedding model.
    
    Returns:
        Embedding dimension (384, 768, 1024, etc.)
    """
    # Common embedding dimensions
    dimension_map = {
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-large-en-v1.5": 1024,
        "nomic-ai/nomic-embed-text-v1.5": 768,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
        "sentence-transformers/all-mpnet-base-v2": 768,
    }
    
    return dimension_map.get(EMBED_MODEL, 768)  # Default to 768


def _get_qdrant_store(collection_name: str):
    """
    Get or create a Qdrant vector store.
    
    Supports both local (file-based) and server (remote) modes.
    
    Args:
        collection_name: Name of the Qdrant collection
    
    Returns:
        QdrantVectorStore instance
    """
    global _qdrant_client
    
    try:
        from qdrant_client import QdrantClient
        from llama_index.vector_stores.qdrant import QdrantVectorStore
    except ImportError:
        raise ImportError(
            "Qdrant dependencies not installed. "
            "Install with: pip install qdrant-client llama-index-vector-stores-qdrant"
        )
    
    # Create Qdrant client based on mode
    if QDRANT_MODE == "server":
        # Server mode - supports parallel access
        if _qdrant_client is None:
            console.print(f"[cyan]Connecting to Qdrant server: {QDRANT_URL}[/cyan]")
            _qdrant_client = QdrantClient(
                url=QDRANT_URL,
                api_key=QDRANT_API_KEY,
                timeout=60
            )
        console.print(f"[green]✓ Using Qdrant server mode (supports parallel processing)[/green]")
    else:
        # Local mode - singleton to avoid concurrent access
        if _qdrant_client is None:
            _qdrant_client = QdrantClient(path=QDRANT_PATH)
        console.print(f"[yellow]Using Qdrant local mode (sequential only)[/yellow]")
    
    # Get embedding dimension
    dimension = _get_embedding_dimension()
    
    console.print(f"[cyan]Vector dimension: {dimension}[/cyan]")
    
    # Create vector store
    vector_store = QdrantVectorStore(
        client=_qdrant_client,
        collection_name=collection_name,
        dimension=dimension,
        enable_hybrid=False,  # Pure vector search (can enable for hybrid later)
    )
    
    return vector_store


def _get_chroma_store(collection_name: str):
    """
    Get or create a ChromaDB vector store (legacy).
    
    Args:
        collection_name: Name of the ChromaDB collection
    
    Returns:
        ChromaVectorStore instance
    """
    import chromadb
    from llama_index.vector_stores.chroma import ChromaVectorStore
    
    console.print(f"[yellow]Using ChromaDB (legacy). Consider upgrading to Qdrant for 3-5x faster queries.[/yellow]")
    
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(collection_name)
    
    return ChromaVectorStore(chroma_collection=collection)


def _get_vector_store(collection_name: str):
    """
    Get the configured vector store (Qdrant or ChromaDB).
    
    Args:
        collection_name: Name of the collection
    
    Returns:
        Vector store instance
    """
    if VECTOR_DB == "qdrant":
        return _get_qdrant_store(collection_name)
    elif VECTOR_DB == "chroma" or VECTOR_DB == "chromadb":
        return _get_chroma_store(collection_name)
    else:
        raise ValueError(
            f"Unknown VECTOR_DB: '{VECTOR_DB}'. "
            f"Valid options: 'qdrant', 'chroma'"
        )


def _get_storage_context(collection_name: str):
    """
    Get a storage context for the specified collection.
    
    Args:
        collection_name: Name of the collection
    
    Returns:
        StorageContext instance
    """
    from llama_index.core import StorageContext
    
    vector_store = _get_vector_store(collection_name)
    return StorageContext.from_defaults(vector_store=vector_store)


def ingest_text(
    text: str,
    doc_id: str,
    metadata: Optional[dict] = None,
    collection_name: str = COLLECTION_NAME
):
    """
    Ingest raw text into the vector store.
    
    Args:
        text: Raw text to ingest
        doc_id: Unique identifier for the document
        metadata: Optional metadata to attach to chunks
        collection_name: Collection name (works with both Qdrant and ChromaDB)
    
    Returns:
        VectorStoreIndex instance
    """
    from llama_index.core import Document, Settings, VectorStoreIndex
    from llama_index.core.node_parser import SentenceSplitter
    
    # Merge metadata with doc_id
    full_metadata = {"doc_id": doc_id}
    if metadata:
        full_metadata.update(metadata)
    
    # Create document
    document = Document(text=text, doc_id=doc_id, metadata=full_metadata)
    
    # Configure settings
    Settings.embed_model = _get_embed_model()
    Settings.llm = None  # No LLM during ingestion
    
    # Build sentence splitter
    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    
    # Get storage context
    storage_ctx = _get_storage_context(collection_name)
    
    # Build index
    console.print(f"[cyan]Ingesting document: {doc_id}[/cyan]")
    index = VectorStoreIndex.from_documents(
        [document],
        storage_context=storage_ctx,
        transformations=[splitter],
        show_progress=True
    )
    
    console.print(f"[green]✓ Ingested {len(text)} characters from {doc_id}[/green]")
    
    return index


def ingest_file(
    file_path: str | Path,
    backend: str = "docling",
    languages: Optional[list[str]] = None,
    collection_name: str = COLLECTION_NAME,
    extra_metadata: Optional[dict] = None
):
    """
    Ingest a file (image or PDF) into the vector store.
    
    Runs the full OCR → chunk → embed → store pipeline.
    
    Args:
        file_path: Path to the file
        backend: OCR backend ('docling' [recommended], 'easyocr', or 'tesseract')
        languages: List of language codes (only for EasyOCR/Tesseract)
        collection_name: Collection name (works with both Qdrant and ChromaDB)
        extra_metadata: Additional metadata to attach
    
    Returns:
        VectorStoreIndex instance
    
    Raises:
        ValueError: If OCR result is empty or whitespace-only
    """
    from core.ocr import extract_text
    
    file_path = Path(file_path)
    
    # Step 1: Extract text via OCR
    console.print(f"[bold]Step 1: Extracting text from {file_path.name}[/bold]")
    text = extract_text(file_path, backend=backend, languages=languages)
    
    # Validate OCR result
    if not text or text.strip() == "":
        raise ValueError(f"OCR returned empty text for file: {file_path}")
    
    # Step 2: Build metadata
    console.print(f"[bold]Step 2: Building metadata[/bold]")
    metadata = {
        "source_file": file_path.name,
        "file_type": file_path.suffix
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    
    # Step 3: Ingest text
    console.print(f"[bold]Step 3: Ingesting into vector store[/bold]")
    doc_id = file_path.stem
    index = ingest_text(text, doc_id, metadata, collection_name)
    
    return index


def ingest_folder(
    folder: str | Path,
    backend: str = "docling",
    languages: Optional[list[str]] = None,
    collection_name: str = COLLECTION_NAME,
    parallel: bool = True
) -> dict[str, any]:
    """
    Ingest all supported files in a folder.
    
    Args:
        folder: Path to the folder
        backend: OCR backend ('docling' [recommended], 'easyocr', or 'tesseract')
        languages: List of language codes (only for EasyOCR/Tesseract)
        collection_name: Collection name (works with both Qdrant and ChromaDB)
        parallel: Whether to use parallel processing (default: True)
    
    Returns:
        Dictionary mapping filename to VectorStoreIndex
    """
    from core.ocr import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_PDF_EXTENSION
    
    folder = Path(folder)
    
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    
    if not folder.is_dir():
        raise ValueError(f"Path is not a directory: {folder}")
    
    # Find all supported files
    all_extensions = SUPPORTED_IMAGE_EXTENSIONS | {SUPPORTED_PDF_EXTENSION}
    files = [f for f in folder.iterdir() if f.suffix.lower() in all_extensions]
    
    console.print(f"[cyan]Found {len(files)} supported files in {folder}[/cyan]")
    
    if not files:
        console.print("[yellow]No supported files found[/yellow]")
        return {}
    
    indices = {}
    
    # Check if we should use parallel processing
    # Note: Local Qdrant doesn't support concurrent access, but server mode does
    use_parallel = parallel and len(files) > 1
    if use_parallel and VECTOR_DB == "qdrant" and QDRANT_MODE == "local":
        console.print("[yellow]⚠ Local Qdrant doesn't support parallel access. Using sequential mode.[/yellow]")
        console.print("[dim]Tip: Use Qdrant server mode for parallel processing. See documentation.[/dim]")
        use_parallel = False
    
    if use_parallel:
        # Parallel processing
        console.print(f"[cyan]Processing files in parallel (workers={MAX_WORKERS})...[/cyan]")
        
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Submit all tasks
            future_to_file = {
                executor.submit(
                    ingest_file, 
                    file_path, 
                    backend, 
                    languages, 
                    collection_name
                ): file_path 
                for file_path in files
            }
            
            # Collect results as they complete
            success_count = 0
            for future in as_completed(future_to_file):
                file_path = future_to_file[future]
                try:
                    index = future.result()
                    indices[file_path.name] = index
                    success_count += 1
                except Exception as e:
                    console.print(f"[red]✗ Error processing {file_path.name}: {e}[/red]")
        
        console.print(f"\n[bold green]✓ Ingested {success_count}/{len(files)} files (parallel)[/bold green]")
    
    else:
        # Sequential processing (original behavior)
        console.print(f"[cyan]Processing files sequentially...[/cyan]")
        success_count = 0
        
        for file_path in files:
            try:
                console.print(f"\n[bold]Processing: {file_path.name}[/bold]")
                index = ingest_file(file_path, backend, languages, collection_name)
                indices[file_path.name] = index
                success_count += 1
            except Exception as e:
                console.print(f"[red]✗ Error processing {file_path.name}: {e}[/red]")
                continue
        
        console.print(f"\n[bold green]✓ Ingested {success_count}/{len(files)} files (sequential)[/bold green]")
    
    return indices


def load_index(collection_name: str = COLLECTION_NAME):
    """
    Load an existing index from the vector store.
    
    Does NOT rebuild from documents - loads the existing vector store.
    
    Args:
        collection_name: Collection name (works with both Qdrant and ChromaDB)
    
    Returns:
        VectorStoreIndex instance
    """
    from llama_index.core import Settings, VectorStoreIndex
    
    # Configure settings
    Settings.embed_model = _get_embed_model()
    Settings.llm = None  # No LLM during loading
    
    # Get storage context
    storage_ctx = _get_storage_context(collection_name)
    
    # Load index from vector store
    console.print(f"[cyan]Loading index from collection: {collection_name} (db={VECTOR_DB})[/cyan]")
    index = VectorStoreIndex.from_vector_store(
        storage_ctx.vector_store,
        storage_context=storage_ctx
    )
    
    console.print(f"[green]✓ Index loaded successfully[/green]")
    
    return index
