# Agentic DRHP Financial Analysis & Extraction Pipeline

An enterprise-grade, table-aware Retrieval-Augmented Generation (RAG) and autonomous agent pipeline engineered to parse, extract, calculate, and audit financial figures from **Draft Red Herring Prospectus (DRHP)** IPO filings.

---

## Architecture Overview

```
[DRHP PDF Document] 
       │
       ▼ (Ingestion via LlamaParse)
[Table-Preserving Markdown with Page Headers]
       │
       ▼ (Page-Bound Chunking & BGE Embeddings)
[ChromaDB Vector Store (drhp_documents)]
       │
       ▼ (User Query)
[LangGraph Autonomous Agent]
   ├──► Document Search (Top-k similarity with [Source: doc, p. N] citations)
   ├──► Safe Python AST Arithmetic Sandbox (hallucination-free & injection-safe)
   └──► Groq Llama 3.3 70B (Fast, deterministic reasoning & synthesis)
       │
       ▼
[Chainlit Streaming UI / Structured Pydantic Extraction / Evaluation Report]
```

---

## Key Features

- **Table-Preserving Markdown Ingestion**: Uses LlamaParse to retain complex multi-column balance sheets and financial schedules that standard OCR parsers jumble.
- **Strict Page-Level Provenance**: Retains physical PDF page numbers across chunks so that every extracted metric is auditable (`[Source: filename.pdf, p. 142]`).
- **Deterministic Math via Safe AST**: Zero arithmetic hallucination by delegating all math (`CAGR`, margins, YoY growth) to a sandboxed Python Abstract Syntax Tree (AST) evaluator without `eval()` vulnerabilities.
- **Autonomous Agentic Workflow**: Built on LangGraph's cyclic state machine to perform multi-step document lookup, verification, and computation.
- **Multi-Turn Chat Interface**: Real-time streaming UI built on Chainlit displaying step-by-step tool execution (retrievals and calculations).
- **Automated Retrieval & Groundedness Benchmarking**: Automated evaluation engine measuring retrieval recall and groundedness proxy metrics.

---

## Project Structure

```
agentic-drhp/
├── .env.example              # Environment variables template
├── .env                      # Local API credentials & config
├── .gitignore                # Git exclusions
├── requirements.txt          # Pinned dependency requirements
├── README.md                 # Project documentation
├── eval_cases.json           # Sample evaluation benchmark test cases
├── src/
│   ├── __init__.py           # Package marker
│   ├── config.py             # Dynamic project paths & model settings
│   ├── schemas.py            # Pydantic data schemas (FinancialMetric, DRHPAnalysis)
│   ├── vectorstore.py        # HuggingFace embeddings & ChromaDB vector store
│   ├── ingest.py             # Table-preserving LlamaParse ingestion & chunking
│   ├── agent.py              # LangGraph ReAct agent & safe AST calculator
│   ├── app.py                # Chainlit streaming chat application with step tracing
│   └── eval.py               # Benchmark runner (recall & groundedness proxy)
└── data/
    ├── chroma/               # Persistent ChromaDB vector database
    └── parsed/               # Cached page-level Markdown from LlamaParse
```

---

## Getting Started

### 1. Free API Keys (Pick ONE Free Option for Chat)
- **Option A: Groq (Recommended - 100% Free)**:
  - Sign in at [console.groq.com](https://console.groq.com/keys) and generate an API key. No credit card needed.
  - Set `GROQ_API_KEY=gsk_...` in `.env`.
- **Option B: Google Gemini (100% Free)**:
  - Generate a free key at [aistudio.google.com](https://aistudio.google.com/). No credit card needed.
  - Set `GEMINI_API_KEY=AIzaSy...` in `.env`.

### 2. PDF Parsing (Zero Keys Needed by Default)
- **Local Parser**: Built-in with `pypdf`. Ingest any DRHP document with **0 API keys required**!
- **Optional LlamaParse**: If you provide `LLAMA_CLOUD_API_KEY` from [cloud.llamaindex.ai](https://cloud.llamaindex.ai/) (1,000 free pages/day), it will automatically use cloud table extraction.

### 3. Set Up Virtual Environment & Dependencies

```powershell
# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Install requirements (already prepared in this project)
pip install -r requirements.txt
```

### 4. Configure Credentials in `.env`
Edit `.env` and paste your free key:
```env
# Option A:
GROQ_API_KEY=gsk_your_free_groq_key

# OR Option B:
GEMINI_API_KEY=your_free_gemini_key
```

---

## Usage Guide

### Ingesting a DRHP PDF
Place your DRHP PDF file in the project folder and run:
```powershell
python -m src.ingest path\to\your_drhp.pdf
```
This will:
1. Upload and parse the PDF via LlamaParse into high-fidelity Markdown.
2. Archive the full markdown at `data/parsed/<filename>.md`.
3. Segment the content within page boundaries and index embeddings into `data/chroma`.

### Running the Interactive Chainlit Web UI
Start the real-time conversational agent:
```powershell
chainlit run src/app.py -w
```
Open `http://localhost:8000` in your web browser. Sample prompts to try:
- *"What was the Revenue from Operations for FY22, FY23, and FY24? Cite the page numbers."*
- *"Calculate the year-over-year revenue growth from FY23 to FY24."*
- *"What are the key risk factors related to outstanding borrowings? Provide exact page citations."*
- *"Extract a structured JSON summary conforming to the DRHP schema."*

### Running the Evaluation Benchmark
Run automated quantitative evaluation against test cases:
```powershell
python -m src.eval eval_cases.json --output drhp_eval_results.csv
```
This produces `drhp_eval_results.csv` detailing:
- Question & Generated Answer
- Retrieval Recall (fraction of expected terms retrieved)
- Groundedness Proxy (fraction of answer tokens grounded in retrieved context)
- Context retrieval status
