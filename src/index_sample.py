from __future__ import annotations

from pathlib import Path
from langchain_core.documents import Document
from src.config import PROJECT_ROOT
from src.ingest import split_documents
from src.vectorstore import get_vectorstore

SAMPLE_FILE = PROJECT_ROOT / "data" / "parsed" / "sample_drhp.md"


def index_sample_drhp() -> int:
    """Index the sample DRHP Markdown dataset into ChromaDB for immediate testing."""
    if not SAMPLE_FILE.exists():
        raise FileNotFoundError(f"Sample file not found at {SAMPLE_FILE}")

    content = SAMPLE_FILE.read_text(encoding="utf-8")
    sections = content.split("## ")

    pages = []
    # Title section as page 1
    if sections:
        pages.append(Document(page_content=sections[0], metadata={"source": "sample_drhp.pdf", "page": 1}))

    # Financial Information as pages 140-146
    for sec in sections[1:]:
        header = sec.split("\n", 1)[0]
        page_num = 142 if "Profit and Loss" in sec else (145 if "Balance Sheet" in sec else (45 if "Debt" in sec else 78))
        pages.append(
            Document(
                page_content=f"## {sec}",
                metadata={"source": "sample_drhp.pdf", "page": page_num},
            )
        )

    chunks = split_documents(pages)
    vs = get_vectorstore()
    vs.add_documents(chunks)
    return len(chunks)


if __name__ == "__main__":
    count = index_sample_drhp()
    print(f"Successfully indexed {count} sample chunks into ChromaDB.")
