# Agentic DRHP Financial Extraction & AST Auditing Pipeline

An autonomous, table-aware RAG pipeline and LangGraph agent engineered to extract, calculate, and audit financial metrics from 500+ page IPO Draft Red Herring Prospectuses (DRHPs) with zero arithmetic hallucinations.

---

## 🧠 What It Does
- **Table-Preserving Markdown Ingestion:** Extracts multi-period financial tables from 500+ page prospectuses using LlamaParse (with a local zero-key pypdf fallback).
- **Zero Arithmetic Hallucinations:** Bypasses unreliable LLM math by passing calculations (CAGR, EBITDA margins, YoY growth) to an isolated Python AST evaluator (st.NodeVisitor) that executes deterministically without eval().
- **Page-Level Provenance:** Every chunk and extraction tags its physical PDF page (e.g. [Source: filename.pdf, p. 142]).
- **Dual-LLM Support:** Seamless switching between Groq (Llama 3.3 70B) and Google Gemini.
- **Evaluation Harness:** Evaluates retrieval recall and token groundedness (>0.90 groundedness score) against benchmark questions.
- **Streaming Web UI:** Real-time conversational interface built with Chainlit showing step-by-step agent tool execution.

---

## 🛠️ Tech Stack
- **Core AI & Agent:** Python, LangGraph, ChromaDB, LlamaParse, pypdf
- **Models:** Groq (Llama 3.3 70B), Google Gemini API, BAAI/bge-small-en-v1.5 (FastEmbed)
- **Math & Validation:** Python st.NodeVisitor, Pydantic
- **UI & Telemetry:** Chainlit, Pytest

---

## 🚀 How to Run Locally

### 1. Setup Environment
`ash
git clone https://github.com/Gowtham20065/agentic-drhp-analysis_updated.git
cd agentic-drhp-analysis_updated
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
`

### 2. Configure Keys (.env)
`env
# Choose Groq or Google Gemini:
GROQ_API_KEY=gsk_your_groq_key
# OR
GEMINI_API_KEY=your_gemini_key

# Optional (for cloud LlamaParse; otherwise defaults to local pypdf):
LLAMA_CLOUD_API_KEY=llx_your_key
`

### 3. Ingest a DRHP Document
`ash
python -m src.ingest path/to/prospectus.pdf
`

### 4. Run Interactive Chat UI
`ash
chainlit run src/app.py -w
`

### 5. Run Benchmark Evaluation
`ash
python -m src.eval eval_cases.json --output drhp_eval_results.csv
`

---

## 📊 Key Results
- Verified across 6 official SEBI DRHPs across 5 sectors (SFC Environmental, Mahanadi Coalfields, Zetwerk Manufacturing, Svatantra Microfin, Aragen Life Sciences, NoPaperForms Solutions).
- Groundedness score maintained above 0.90 with physical page citation provenance.
- 100% deterministic arithmetic consistency for multi-period growth calculations.

---

## 📸 Screenshots
[NEED INFO: Screenshot of Chainlit streaming chat interface with expandable citations]
[NEED INFO: Screenshot of Safe AST calculator resolving formula without hallucinations]
[NEED INFO: Screenshot of Benchmark evaluation CSV output with Groundedness metrics]
