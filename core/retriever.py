"""
Retrieval and question answering module.

Handles similarity search and LLM-based answer generation.
"""
from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

# Load environment variables
load_dotenv()

console = Console()

# Configuration constants from environment
TOP_K = int(os.getenv("TOP_K", "5"))
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() == "true"
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-2-v2")


def _get_llm():
    """
    Get the configured LLM instance.
    
    Returns:
        LLM instance based on LLM_PROVIDER
    
    Raises:
        ValueError: If LLM_PROVIDER is not recognized
    """
    if LLM_PROVIDER == "openai":
        from llama_index.llms.openai import OpenAI
        return OpenAI(model=LLM_MODEL, temperature=0.1)
    
    elif LLM_PROVIDER == "anthropic":
        from llama_index.llms.anthropic import Anthropic
        return Anthropic(model=LLM_MODEL, temperature=0.1)
    
    elif LLM_PROVIDER == "ollama":
        from llama_index.llms.ollama import Ollama
        return Ollama(model=LLM_MODEL, request_timeout=120.0)
    
    elif LLM_PROVIDER == "groq":
        from llama_index.llms.groq import Groq
        return Groq(model=LLM_MODEL, temperature=0.1)
    
    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{LLM_PROVIDER}'. "
            f"Valid options: 'openai', 'anthropic', 'ollama', 'groq'"
        )


def build_query_engine(index, top_k: int = TOP_K, response_mode: str = "compact", use_reranker: bool = USE_RERANKER):
    """
    Build a query engine for the given index.
    
    Args:
        index: VectorStoreIndex instance
        top_k: Number of chunks to retrieve
        response_mode: Response synthesis mode ('compact', 'tree_summarize', etc.)
        use_reranker: Whether to use reranking (default from env)
    
    Returns:
        RetrieverQueryEngine instance
    """
    from llama_index.core import Settings
    from llama_index.core.query_engine import RetrieverQueryEngine
    from llama_index.core.retrievers import VectorIndexRetriever
    from llama_index.core.response_synthesizers import get_response_synthesizer
    
    # Set LLM
    Settings.llm = _get_llm()
    
    # Build retriever - fetch more if reranking
    retrieval_top_k = top_k * 3 if use_reranker else top_k
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=retrieval_top_k
    )
    
    # Build node postprocessors
    node_postprocessors = []
    if use_reranker:
        try:
            from llama_index.core.postprocessor import SentenceTransformerRerank
            
            reranker = SentenceTransformerRerank(
                model=RERANK_MODEL,
                top_n=top_k
            )
            node_postprocessors.append(reranker)
            console.print(f"[cyan]✓ Reranker enabled: {RERANK_MODEL}[/cyan]")
        except ImportError:
            console.print("[yellow]⚠ Reranker requested but sentence-transformers not installed. Install with: pip install sentence-transformers[/yellow]")
            use_reranker = False
    
    # Build response synthesizer
    synthesizer = get_response_synthesizer(response_mode=response_mode)
    
    # Build query engine
    engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=synthesizer,
        node_postprocessors=node_postprocessors
    )
    
    rerank_status = "with reranking" if use_reranker else "no reranking"
    console.print(f"[green]✓ Query engine ready (provider={LLM_PROVIDER}, model={LLM_MODEL}, top_k={top_k}, {rerank_status})[/green]")
    
    return engine


def ask(query: str, engine, show_sources: bool = True) -> str:
    """
    Ask a question using the query engine.
    
    Args:
        query: Natural language question
        engine: RetrieverQueryEngine instance
        show_sources: Whether to print source chunks
    
    Returns:
        Answer string
    """
    # Query the engine
    response = engine.query(query)
    
    # Print answer in a panel
    answer_text = str(response)
    console.print(Panel(answer_text, title="[bold green]Answer[/bold green]", border_style="green"))
    
    # Print sources if requested
    if show_sources and hasattr(response, "source_nodes"):
        console.print("\n[bold cyan]Sources:[/bold cyan]")
        
        for i, node in enumerate(response.source_nodes, start=1):
            score = node.score if hasattr(node, "score") else 0.0
            text_preview = node.get_text()[:300]
            source_file = node.metadata.get("source_file", "unknown")
            
            console.print(f"\n[dim]Chunk {i}:[/dim]")
            console.print(f"  Score: {score:.3f}")
            console.print(f"  Source: {source_file}")
            console.print(f"  Text: {text_preview}...")
    
    return answer_text


def retrieve_chunks(query: str, index, top_k: int = TOP_K) -> list[dict]:
    """
    Retrieve relevant chunks without LLM synthesis.
    
    Pure retrieval - no LLM calls.
    
    Args:
        query: Search query
        index: VectorStoreIndex instance
        top_k: Number of chunks to retrieve
    
    Returns:
        List of dicts with 'text', 'score', and 'metadata' keys
    """
    from llama_index.core.retrievers import VectorIndexRetriever
    
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k
    )
    
    nodes = retriever.retrieve(query)
    
    # Convert to plain dicts
    results = []
    for node in nodes:
        results.append({
            "text": node.get_text(),
            "score": node.score if hasattr(node, "score") else 0.0,
            "metadata": node.metadata
        })
    
    return results
