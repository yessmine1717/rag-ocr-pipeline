"""
Tests for the ingestion module.
"""
import os
from pathlib import Path
import pytest

from core.ingest import ingest_text, load_index


@pytest.fixture
def temp_chroma_dir(tmp_path, monkeypatch):
    """Use a temporary ChromaDB directory for tests."""
    chroma_dir = tmp_path / "test_chroma_db"
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(chroma_dir))
    
    # Reload the module to pick up the new env var
    import importlib
    import core.ingest
    importlib.reload(core.ingest)
    
    return chroma_dir


def test_ingest_text_with_sample_string(temp_chroma_dir):
    """Test that ingest_text works with a short sample string."""
    sample_text = "This is a test document with some sample content."
    doc_id = "test_doc_1"
    
    # Should not raise an exception
    index = ingest_text(sample_text, doc_id, collection_name="test_collection")
    
    assert index is not None


def test_load_index_after_ingest(temp_chroma_dir):
    """Test that load_index successfully loads after ingest_text."""
    sample_text = "Another test document for loading."
    doc_id = "test_doc_2"
    
    # Ingest first
    ingest_text(sample_text, doc_id, collection_name="test_load_collection")
    
    # Load should work without error
    index = load_index(collection_name="test_load_collection")
    
    assert index is not None


def test_ingest_text_minimal_valid_input(temp_chroma_dir):
    """Test that ingest_text does not raise for minimal valid input."""
    minimal_text = "A"
    doc_id = "minimal_doc"
    
    # Should not raise
    index = ingest_text(minimal_text, doc_id, collection_name="test_minimal")
    
    assert index is not None
