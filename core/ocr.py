"""
OCR text extraction module.

Supports Docling (primary), EasyOCR, and Tesseract backends for extracting text from images and PDFs.
Docling is the recommended backend for modern document processing with better accuracy.
Includes caching to avoid re-processing the same files.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

from rich.console import Console

console = Console()

# Cache configuration
CACHE_ENABLED = os.getenv("OCR_CACHE_ENABLED", "true").lower() == "true"
CACHE_DIR = os.getenv("OCR_CACHE_DIR", "./data/cache/ocr")

# Initialize cache if enabled
_cache = None
if CACHE_ENABLED:
    try:
        from diskcache import Cache
        Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
        _cache = Cache(CACHE_DIR)
    except ImportError:
        console.print("[yellow]⚠ diskcache not installed. OCR caching disabled. Install with: pip install diskcache[/yellow]")
        CACHE_ENABLED = False


def _extract_easyocr(image_path: str | Path, languages: list[str]) -> str:
    """
    Extract text from an image using EasyOCR.
    
    Args:
        image_path: Path to the image file
        languages: List of language codes (e.g., ['en', 'fr'])
    
    Returns:
        Extracted text as a string
    """
    import easyocr
    
    reader = easyocr.Reader(languages, gpu=False, verbose=False)
    results = reader.readtext(str(image_path), detail=0, paragraph=True)
    
    # Join all text results with newlines
    return "\n".join(results)


def _extract_tesseract(image_path: str | Path, lang: str = "eng") -> str:
    """
    Extract text from an image using Tesseract.
    
    Args:
        image_path: Path to the image file
        lang: Language code (e.g., 'eng', 'eng+fra')
    
    Returns:
        Extracted text as a string
    """
    import pytesseract
    from PIL import Image
    
    img = Image.open(image_path)
    text = pytesseract.image_to_string(img, lang=lang)
    
    return text


def _extract_docling(file_path: str | Path) -> str:
    """
    Extract text from a document using Docling (IBM Research).
    
    Docling is a modern document processing library that handles:
    - PDFs (native support, no conversion needed)
    - Images (PNG, JPG, TIFF, etc.)
    - Office documents (DOCX, PPTX, etc.)
    - HTML and Markdown
    
    Args:
        file_path: Path to the document file
    
    Returns:
        Extracted text as a string
    """
    try:
        from docling.document_converter import DocumentConverter
    except ImportError:
        raise ImportError(
            "docling is required for Docling backend. "
            "Install it with: pip install docling"
        )
    
    # Initialize converter
    converter = DocumentConverter()
    
    # Convert document
    result = converter.convert(str(file_path))
    
    # Extract text from the document
    # Docling returns a Document object with structured content
    text = result.document.export_to_markdown()
    
    return text


def _pdf_to_images(pdf_path: str | Path, output_dir: str | Path) -> list[str]:
    """
    Convert PDF pages to PNG images.
    
    Args:
        pdf_path: Path to the PDF file
        output_dir: Directory to save the page images
    
    Returns:
        List of paths to the saved PNG images
    
    Raises:
        ImportError: If pdf2image is not installed
    """
    try:
        from pdf2image import convert_from_path
    except ImportError:
        raise ImportError(
            "pdf2image is required for PDF support. "
            "Install it with: pip install pdf2image\n"
            "Also ensure poppler is installed on your system:\n"
            "  Windows: choco install poppler\n"
            "  macOS: brew install poppler\n"
            "  Linux: sudo apt-get install poppler-utils"
        )
    
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert PDF to images at 300 DPI
    images = convert_from_path(str(pdf_path), dpi=300)
    
    # Save each page as PNG
    image_paths = []
    stem = pdf_path.stem
    
    for i, image in enumerate(images, start=1):
        image_path = output_dir / f"{stem}_page_{i}.png"
        image.save(str(image_path), "PNG")
        image_paths.append(str(image_path))
    
    return image_paths


def _ocr_image(
    image_path: str | Path,
    backend: str,
    languages: Optional[list[str]] = None
) -> str:
    """
    Extract text from an image using the specified OCR backend.
    
    Args:
        image_path: Path to the image file
        backend: OCR backend to use ('docling', 'easyocr', or 'tesseract')
        languages: List of language codes (for EasyOCR) or None
    
    Returns:
        Extracted text as a string
    
    Raises:
        ValueError: If backend is not supported
    """
    if backend == "docling":
        return _extract_docling(image_path)
    elif backend == "easyocr":
        langs = languages or ["en"]
        return _extract_easyocr(image_path, langs)
    elif backend == "tesseract":
        # Convert language list to Tesseract format (e.g., ['en', 'fr'] -> 'eng+fra')
        if languages:
            # Map common codes: en->eng, fr->fra, etc.
            lang_map = {"en": "eng", "fr": "fra", "de": "deu", "es": "spa"}
            tesseract_langs = [lang_map.get(lang, lang) for lang in languages]
            lang_str = "+".join(tesseract_langs)
        else:
            lang_str = "eng"
        return _extract_tesseract(image_path, lang_str)
    else:
        raise ValueError(
            f"Unknown OCR backend: '{backend}'. "
            f"Supported backends: 'docling', 'easyocr', 'tesseract'"
        )


# Supported image extensions
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}
SUPPORTED_PDF_EXTENSION = ".pdf"


def _get_file_hash(file_path: Path) -> str:
    """
    Generate MD5 hash of file content for cache key.
    
    Args:
        file_path: Path to the file
    
    Returns:
        MD5 hash string
    """
    md5_hash = hashlib.md5()
    with open(file_path, "rb") as f:
        # Read in chunks to handle large files
        for chunk in iter(lambda: f.read(4096), b""):
            md5_hash.update(chunk)
    return md5_hash.hexdigest()


def _get_cache_key(file_path: Path, backend: str, languages: Optional[list[str]]) -> str:
    """
    Generate cache key for OCR result.
    
    Args:
        file_path: Path to the file
        backend: OCR backend name
        languages: List of language codes
    
    Returns:
        Cache key string
    """
    file_hash = _get_file_hash(file_path)
    lang_str = "_".join(sorted(languages or ["en"]))
    return f"{file_hash}_{backend}_{lang_str}"


def _get_from_cache(cache_key: str) -> Optional[str]:
    """
    Get OCR result from cache.
    
    Args:
        cache_key: Cache key
    
    Returns:
        Cached text or None if not found
    """
    if not CACHE_ENABLED or _cache is None:
        return None
    
    try:
        return _cache.get(cache_key)
    except Exception as e:
        console.print(f"[yellow]⚠ Cache read error: {e}[/yellow]")
        return None


def _save_to_cache(cache_key: str, text: str) -> None:
    """
    Save OCR result to cache.
    
    Args:
        cache_key: Cache key
        text: Extracted text to cache
    """
    if not CACHE_ENABLED or _cache is None:
        return
    
    try:
        _cache.set(cache_key, text)
    except Exception as e:
        console.print(f"[yellow]⚠ Cache write error: {e}[/yellow]")


def clear_cache() -> None:
    """Clear the OCR cache."""
    if CACHE_ENABLED and _cache is not None:
        _cache.clear()
        console.print("[green]✓ OCR cache cleared[/green]")
    else:
        console.print("[yellow]⚠ Cache not enabled[/yellow]")


def get_cache_stats() -> dict:
    """
    Get cache statistics.
    
    Returns:
        Dictionary with cache stats (size, count, etc.)
    """
    if not CACHE_ENABLED or _cache is None:
        return {"enabled": False}
    
    try:
        return {
            "enabled": True,
            "size": len(_cache),
            "volume": _cache.volume(),
            "directory": CACHE_DIR
        }
    except Exception as e:
        return {"enabled": True, "error": str(e)}


def extract_text(
    file_path: str | Path,
    backend: str = "docling",
    languages: Optional[list[str]] = None,
    tmp_dir: str | Path = "./data/processed/pages",
    use_cache: bool = True
) -> str:
    """
    Extract text from an image or PDF file with caching support.
    
    Args:
        file_path: Path to the image or PDF file
        backend: OCR backend to use ('docling' [recommended], 'easyocr', or 'tesseract')
        languages: List of language codes (e.g., ['en', 'fr']) - only for EasyOCR/Tesseract
        tmp_dir: Directory for storing intermediate PDF page images (not used with Docling)
        use_cache: Whether to use cache (default: True)
    
    Returns:
        Extracted text as a string
    
    Raises:
        FileNotFoundError: If the file does not exist
        ValueError: If the file extension is not supported
    
    Note:
        Docling handles PDFs natively without conversion to images, making it faster
        and more accurate than EasyOCR/Tesseract for PDF processing.
    """
    file_path = Path(file_path)
    
    # Validate file exists
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Check cache first
    if use_cache and CACHE_ENABLED:
        cache_key = _get_cache_key(file_path, backend, languages)
        cached_text = _get_from_cache(cache_key)
        
        if cached_text is not None:
            console.print(f"[green]✓ Cache hit: {file_path.name}[/green]")
            return cached_text
    
    extension = file_path.suffix.lower()
    
    # Docling handles PDFs and images natively
    if backend == "docling":
        console.print(f"[cyan]Processing with Docling: {file_path.name}[/cyan]")
        result_text = _extract_docling(file_path)
    
    # Handle PDF files with EasyOCR/Tesseract (requires conversion)
    elif extension == SUPPORTED_PDF_EXTENSION:
        console.print(f"[cyan]Converting PDF to images: {file_path.name}[/cyan]")
        image_paths = _pdf_to_images(file_path, tmp_dir)
        
        console.print(f"[cyan]OCR'ing {len(image_paths)} pages...[/cyan]")
        page_texts = []
        
        for i, image_path in enumerate(image_paths, start=1):
            console.print(f"[dim]  Page {i}/{len(image_paths)}[/dim]")
            text = _ocr_image(image_path, backend, languages)
            page_texts.append(text)
        
        # Join pages with a clear separator
        result_text = "\n--- PAGE BREAK ---\n".join(page_texts)
    
    # Handle image files
    elif extension in SUPPORTED_IMAGE_EXTENSIONS:
        console.print(f"[cyan]OCR'ing image: {file_path.name}[/cyan]")
        result_text = _ocr_image(file_path, backend, languages)
    
    # Unsupported extension
    else:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS | {SUPPORTED_PDF_EXTENSION}))
        raise ValueError(
            f"Unsupported file extension: '{extension}'. "
            f"Supported formats: {supported}"
        )
    
    # Save to cache
    if use_cache and CACHE_ENABLED:
        _save_to_cache(cache_key, result_text)
        console.print(f"[dim]✓ Cached result for {file_path.name}[/dim]")
    
    return result_text


def extract_text_from_folder(
    folder: str | Path,
    backend: str = "docling",
    languages: Optional[list[str]] = None
) -> dict[str, str]:
    """
    Extract text from all supported files in a folder.
    
    Args:
        folder: Path to the folder containing documents
        backend: OCR backend to use ('docling' [recommended], 'easyocr', or 'tesseract')
        languages: List of language codes (e.g., ['en', 'fr']) - only for EasyOCR/Tesseract
    
    Returns:
        Dictionary mapping filename to extracted text
    """
    folder = Path(folder)
    
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    
    if not folder.is_dir():
        raise ValueError(f"Path is not a directory: {folder}")
    
    # Find all supported files
    all_extensions = SUPPORTED_IMAGE_EXTENSIONS | {SUPPORTED_PDF_EXTENSION}
    files = [f for f in folder.iterdir() if f.suffix.lower() in all_extensions]
    
    console.print(f"[cyan]Found {len(files)} supported files in {folder}[/cyan]")
    
    results = {}
    
    for file_path in files:
        try:
            console.print(f"\n[bold]Processing: {file_path.name}[/bold]")
            text = extract_text(file_path, backend=backend, languages=languages)
            results[file_path.name] = text
            console.print(f"[green]✓ Success: {len(text)} characters extracted[/green]")
        except Exception as e:
            console.print(f"[red]✗ Error processing {file_path.name}: {e}[/red]")
            # Continue with next file
            continue
    
    console.print(f"\n[bold green]Completed: {len(results)}/{len(files)} files processed successfully[/bold green]")
    
    return results
