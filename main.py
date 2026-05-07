"""
CLI entry point for RAG + OCR Document Retrieval System.
"""
import argparse
import sys


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="RAG + OCR Document Retrieval System",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Ingest subcommand
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into the vector store")
    ingest_group = ingest_parser.add_mutually_exclusive_group(required=True)
    ingest_group.add_argument("--file", type=str, help="Path to a single file")
    ingest_group.add_argument("--folder", type=str, help="Path to a folder of documents")
    ingest_parser.add_argument("--backend", type=str, default="docling", choices=["docling", "easyocr", "tesseract"], help="OCR backend to use (default: docling)")
    ingest_parser.add_argument("--langs", type=str, help="Comma-separated language codes (e.g., en,fr)")
    
    # Ask subcommand
    ask_parser = subparsers.add_parser("ask", help="Ask a question about ingested documents")
    ask_parser.add_argument("query", type=str, help="Question to ask")
    ask_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    ask_parser.add_argument("--sources", action="store_true", help="Show source chunks")
    
    # Chat subcommand
    chat_parser = subparsers.add_parser("chat", help="Start an interactive chat session")
    chat_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    chat_parser.add_argument("--sources", action="store_true", help="Show source chunks")
    
    # Cache subcommand
    cache_parser = subparsers.add_parser("cache", help="Manage OCR cache")
    cache_subparsers = cache_parser.add_subparsers(dest="cache_command", help="Cache commands")
    cache_subparsers.add_parser("stats", help="Show cache statistics")
    cache_subparsers.add_parser("clear", help="Clear the cache")
    
    # Parse arguments
    args = parser.parse_args()
    
    # Dispatch to appropriate command
    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "ask":
        cmd_ask(args)
    elif args.command == "chat":
        cmd_chat(args)
    elif args.command == "cache":
        cmd_cache(args)
    else:
        parser.print_help()
        sys.exit(1)


def cmd_ingest(args):
    """Handle the ingest command."""
    from core.ingest import ingest_file, ingest_folder
    from rich.console import Console
    
    console = Console()
    
    # Parse languages
    languages = None
    if args.langs:
        languages = [lang.strip() for lang in args.langs.split(",")]
    
    # Ingest file or folder
    if args.file:
        ingest_file(args.file, backend=args.backend, languages=languages)
    elif args.folder:
        ingest_folder(args.folder, backend=args.backend, languages=languages)
    else:
        console.print("[red]Error: Must specify either --file or --folder[/red]")
        sys.exit(1)


def cmd_ask(args):
    """Handle the ask command."""
    from core.ingest import load_index
    from core.retriever import build_query_engine, ask
    
    # Load index
    index = load_index()
    
    # Build query engine
    engine = build_query_engine(index, top_k=args.top_k)
    
    # Ask the question
    ask(args.query, engine, show_sources=args.sources)


def cmd_chat(args):
    """Handle the chat command."""
    from core.ingest import load_index
    from core.retriever import build_query_engine, ask
    from rich.console import Console
    from rich.rule import Rule
    
    console = Console()
    
    # Print welcome message
    console.print(Rule("[bold cyan]RAG + OCR Chat Session[/bold cyan]"))
    console.print("[dim]Type your questions and press Enter. Type 'exit', 'quit', or 'q' to exit.[/dim]\n")
    
    # Load index and build engine once
    index = load_index()
    engine = build_query_engine(index, top_k=args.top_k)
    
    # Interactive loop
    try:
        while True:
            try:
                query = input("You: ").strip()
                
                if not query:
                    continue
                
                if query.lower() in ["exit", "quit", "q"]:
                    console.print("\n[cyan]Goodbye![/cyan]")
                    break
                
                # Ask the question
                console.print()
                ask(query, engine, show_sources=args.sources)
                console.print()
                
            except EOFError:
                console.print("\n[cyan]Goodbye![/cyan]")
                break
    
    except KeyboardInterrupt:
        console.print("\n\n[cyan]Goodbye![/cyan]")
        sys.exit(0)


def cmd_cache(args):
    """Handle the cache command."""
    from core.ocr import get_cache_stats, clear_cache
    from rich.console import Console
    from rich.table import Table
    
    console = Console()
    
    if args.cache_command == "stats":
        stats = get_cache_stats()
        
        if not stats.get("enabled"):
            console.print("[yellow]⚠ OCR cache is not enabled[/yellow]")
            console.print("[dim]Enable it in .env: OCR_CACHE_ENABLED=true[/dim]")
            return
        
        if "error" in stats:
            console.print(f"[red]✗ Error getting cache stats: {stats['error']}[/red]")
            return
        
        table = Table(title="OCR Cache Statistics")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Status", "Enabled")
        table.add_row("Cached Items", str(stats.get("size", 0)))
        table.add_row("Cache Size", f"{stats.get('volume', 0) / 1024 / 1024:.2f} MB")
        table.add_row("Cache Directory", stats.get("directory", "unknown"))
        
        console.print(table)
        console.print("\n[dim]Tip: Use 'python main.py cache clear' to clear the cache[/dim]")
    
    elif args.cache_command == "clear":
        clear_cache()
    
    else:
        console.print("[yellow]Usage: python main.py cache [stats|clear][/yellow]")


if __name__ == "__main__":
    main()
