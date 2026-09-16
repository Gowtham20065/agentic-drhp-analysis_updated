# 📊 DRHP Financial Analysis & Extraction Pipeline

Welcome to the **Agentic DRHP Financial Analyst**. This autonomous agent is engineered to inspect, parse, calculate, and audit complex figures from IPO Draft Red Herring Prospectus (DRHP) documents.

### 🌟 Core Capabilities
- **Strict Auditable Provenance**: Every metric cited is traceable to an exact document and physical PDF page (`[Source: filename, p. N]`).
- **Hallucination-Free Math**: Calculations (CAGR, EBITDA margins, YoY growth) are executed via a sandboxed Python AST evaluator—never calculated mentally by the LLM.
- **Table-Preserving RAG**: Retains complex multi-column balance sheets and restated financial schedules.

### 💡 Suggested Prompts to Try:
1. *"What was the Revenue from Operations for FY22, FY23, and FY24? Cite the page numbers."*
2. *"Calculate the year-over-year revenue growth rate from FY23 to FY24."*
3. *"What are the primary risk factors regarding debt obligations and borrowing facilities?"*
4. *"What was the EBITDA margin for FY24 and what formula was used?"*
5. *"Generate a structured JSON summary matching the DRHP schema."*
