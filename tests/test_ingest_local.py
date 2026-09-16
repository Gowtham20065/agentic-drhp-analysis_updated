from __future__ import annotations

from pathlib import Path
from langchain_core.documents import Document
from src.ingest import parse_pdf_local, split_documents


def test_split_documents_preserves_provenance():
    docs = [
        Document(
            page_content="## Summary Financials\nRevenue was 12,450 million in FY24.",
            metadata={"source": "sample.pdf", "page": 142},
        ),
        Document(
            page_content="   ",  # whitespace page should be ignored cleanly
            metadata={"source": "sample.pdf", "page": 143},
        ),
    ]
    chunks = split_documents(docs)
    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "sample.pdf"
    assert chunks[0].metadata["page"] == 142
    assert "12,450" in chunks[0].page_content
