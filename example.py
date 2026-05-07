"""
Example demonstration of the RAG + OCR pipeline.

This script demonstrates the full pipeline without requiring real images or API keys
for the ingestion portion. It uses synthetic invoice text to show how the system works.

To use with real images:
1. Place your scanned documents in data/raw/
2. Run: python main.py ingest --folder data/raw/
3. Then use this script or the CLI to query
"""
from core.ingest import ingest_text, load_index
from core.retriever import build_query_engine, retrieve_chunks
from rich.console import Console
from rich.rule import Rule

console = Console()

# Synthetic invoice text (simulates OCR output)
SAMPLE_INVOICE = """
INVOICE

Invoice Number: INV-2024-001
Invoice Date: January 15, 2024

Bill To:
John Smith
123 Main Street
Springfield, IL 62701

From:
Acme Corporation
456 Business Ave
Chicago, IL 60601

Description                 Quantity    Unit Price    Total
---------------------------------------------------------
Widget A                    10          $25.00        $250.00
Widget B                    5           $50.00        $250.00
Consulting Services         8 hours     $150.00       $1,200.00

                                        Subtotal:     $1,700.00
                                        Tax (8%):     $136.00
                                        TOTAL:        $1,836.00

Payment Terms: Net 30
Due Date: February 14, 2024

Thank you for your business!
"""


def main():
    console.print(Rule("[bold cyan]RAG + OCR Demo[/bold cyan]"))
    console.print("[dim]This demo uses synthetic invoice text (no OCR required)[/dim]\n")
    
    # Step 1: Ingest the sample text
    console.print("[bold]Step 1: Ingesting sample invoice...[/bold]")
    index = ingest_text(
        text=SAMPLE_INVOICE,
        doc_id="sample_invoice_001",
        metadata={"source": "demo", "type": "invoice"}
    )
    console.print()
    
    # Step 2: Build query engine
    console.print("[bold]Step 2: Building query engine...[/bold]")
    console.print("[yellow]Note: This requires an LLM API key (Groq/OpenAI/Anthropic) or Ollama[/yellow]")
    console.print("[dim]Get a free Groq API key at: https://console.groq.com[/dim]")
    
    try:
        engine = build_query_engine(index, top_k=5)
        console.print()
        
        # Step 3: Ask sample questions
        console.print("[bold]Step 3: Asking sample questions...[/bold]\n")
        
        questions = [
            "What is the total amount on the invoice?",
            "When is the payment due?",
            "Who is the vendor?",
            "What items were purchased?"
        ]
        
        for i, question in enumerate(questions, start=1):
            console.print(f"\n[bold cyan]Question {i}:[/bold cyan] {question}")
            from core.retriever import ask
            ask(question, engine, show_sources=False)
        
        # Step 4: Show raw retrieval (no LLM)
        console.print("\n\n[bold]Step 4: Raw chunk retrieval (no LLM)[/bold]")
        console.print("[dim]This demonstrates pure similarity search without answer generation[/dim]\n")
        
        chunks = retrieve_chunks("invoice total", index, top_k=3)
        
        for i, chunk in enumerate(chunks, start=1):
            console.print(f"\n[cyan]Chunk {i}:[/cyan]")
            console.print(f"  Score: {chunk['score']:.3f}")
            console.print(f"  Text: {chunk['text'][:200]}...")
        
        console.print("\n\n[bold green]✓ Demo complete![/bold green]")
        console.print("\n[dim]To use with real images:[/dim]")
        console.print("[dim]1. Place scanned documents in data/raw/[/dim]")
        console.print("[dim]2. Run: python main.py ingest --folder data/raw/[/dim]")
        console.print("[dim]3. Run: python main.py ask \"your question\"[/dim]")
    
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        console.print("\n[yellow]If you see an API key error:[/yellow]")
        console.print("[dim]1. Copy .env.example to .env[/dim]")
        console.print("[dim]2. Get a free Groq API key at https://console.groq.com[/dim]")
        console.print("[dim]3. Add GROQ_API_KEY to your .env file[/dim]")
        console.print("[dim]4. Or use LLM_PROVIDER=ollama for a local model[/dim]")


if __name__ == "__main__":
    main()
