# How to Use This Kiro Spec

## Starting the Project in Kiro

1. **Open Kiro** and create a new workspace folder (e.g. `rag_ocr_system/`)
2. **Copy this entire `.kiro/` folder** into your workspace root
3. In Kiro, open the **Spec panel** and navigate to `rag-ocr-pipeline`
4. Kiro will read the three spec files automatically:
   - `requirements.md` — what the system does
   - `design.md` — how it's architected
   - `tasks.md` — step-by-step implementation checklist
5. Click **"Implement"** on Task 1.1 to begin, or type in chat:

```
Start implementing the RAG OCR pipeline from Task 1.1 in the spec.
Follow the tasks in order and mark each complete before moving on.
```

---

## Initial Kiro Chat Prompt (paste this to kick off)

```
I want to build a Document Retrieval System with OCR from scratch.

The spec files are already loaded in .kiro/specs/rag-ocr-pipeline/.
The steering files in .kiro/steering/ define the tech stack and structure.

Please start from Task 1.1 and work through the tasks in order.
For each task:
- Implement exactly what the task describes
- Follow the module responsibilities in structure.md
- Use only the libraries defined in tech.md (LlamaIndex, not LangChain)
- Use rich for all console output, never print()
- Use pathlib.Path for all file paths

Begin with Phase 1 (project scaffold) and confirm each task as complete.
```

---

## Steering Files Summary

The three steering files are loaded automatically into every Kiro interaction:

| File | Purpose |
|---|---|
| `product.md` | What the product does, who it's for, what's in/out of scope |
| `tech.md` | Exact libraries to use (and which to avoid) |
| `structure.md` | File layout, module responsibilities, naming rules |

---

## Spec Files Summary

| File | What Kiro Uses It For |
|---|---|
| `requirements.md` | User stories + acceptance criteria (the "what") |
| `design.md` | Architecture, data flow, API surfaces, error strategy (the "how") |
| `tasks.md` | Ordered implementation checklist Kiro executes task by task |

---

## Tips for Working with Kiro on This Project

- **Review tasks before implementing**: Read each task in `tasks.md` and refine if needed before asking Kiro to implement
- **Use retrieve_chunks for debugging**: Before trusting LLM answers, run `retrieve_chunks` to verify the right content is being retrieved
- **Phase 2 (OCR) is independent**: You can test `core/ocr.py` with a real scan at any point — it has no RAG dependency
- **No API key needed through Phase 3**: All ingestion uses local HuggingFace embeddings
- **Add your LLM key in `.env` before Phase 4**: The retriever needs it for answer generation

---

## Quick Validation Commands

After Kiro completes each phase, verify with:

```bash
# Phase 1 done
ls core/ data/ tests/ main.py requirements.txt .env.example README.md

# Phase 2 done
python -m pytest tests/test_ocr.py -v

# Phase 3 done
python -m pytest tests/test_ingest.py -v

# Phase 4 done
python -m pytest tests/test_retriever.py -v

# Phase 5 done
python main.py --help

# Phase 6 done
python example.py

# Full end-to-end
python main.py ingest --file data/raw/your_scan.png
python main.py ask "What does the document say?" --sources
python main.py chat
```
