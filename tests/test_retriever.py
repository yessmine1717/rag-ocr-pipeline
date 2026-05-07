"""
Tests for the retriever module.
"""
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

from core.ingest import ingest_text
from core.retriever import retrieve_chunks, build_query_engine, ask


@pytest.fixture
def temp_chroma_dir(tmp_path, monkeypatch):
    """Use a temporary ChromaDB directory for tests."""
    chroma_dir = tmp_path / "test_chroma_db"
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(chroma_dir))
    
    # Reload modules to pick up the new env var
    import importlib
    import core.ingest
    import core.retriever
    importlib.reload(core.ingest)
    importlib.reload(core.retriever)
    
    return chroma_dir


@pytest.fixture
def sample_index(temp_chroma_dir):
    """Create a sample index with test data."""
    sample_text = (
        "The invoice total is $1,234.56. "
        "The invoice date is January 15, 2024. "
        "The vendor name is Acme Corporation."
    )
    
    index = ingest_text(sample_text, "test_invoice", collection_name="test_retrieval")
    return index


def test_retrieve_chunks_returns_list(sample_index):
    """Test that retrieve_chunks returns a list with at least one result."""
    results = retrieve_chunks("invoice total", sample_index, top_k=3)
    
    assert isinstance(results, list)
    assert len(results) > 0


def test_retrieve_chunks_has_required_keys(sample_index):
    """Test that each result dict has text, score, and metadata keys."""
    results = retrieve_chunks("invoice date", sample_index, top_k=2)
    
    for result in results:
        assert "text" in result
        assert "score" in result
        assert "metadata" in result


@patch("core.retriever._get_llm")
def test_ask_without_api_cost(mock_get_llm, sample_index):
    """Test ask function with mocked LLM to avoid API calls."""
    # Mock the LLM
    mock_llm = MagicMock()
    mock_get_llm.return_value = mock_llm
    
    # Build engine
    engine = build_query_engine(sample_index, top_k=2)
    
    # Mock the query response
    mock_response = MagicMock()
    mock_response.__str__ = lambda self: "The total is $1,234.56"
    mock_response.source_nodes = []
    engine.query = MagicMock(return_value=mock_response)
    
    # Ask a question
    answer = ask("What is the total?", engine, show_sources=False)
    
    assert isinstance(answer, str)
    assert len(answer) > 0
