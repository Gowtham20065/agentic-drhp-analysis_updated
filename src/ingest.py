from __future__ import annotations

import argparse
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from .config import PARSED_DIR
from .vectorstore import get_vectorstore


def parse_pdf_local(pdf_path: Path) -> list[Document]:
    """Parse PDF locally using pypdf without requiring any API keys."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append(
            Document(
                page_content=text,
                metadata={"source": pdf_path.name, "page": index + 1},
            )
        )
    return pages


def parse_pdf_llamaparse(pdf_path: Path) -> list[Document]:
    """Parse a DRHP to page-level Markdown via LlamaParse, retaining complex tables."""
    from llama_parse import LlamaParse

    parser = LlamaParse(result_type="markdown", verbose=True, language="en")
    parsed_pages = parser.load_data(str(pdf_path))
    return [
        Document(
            page_content=page.text,
            metadata={"source": pdf_path.name, "page": index + 1},
        )
        for index, page in enumerate(parsed_pages)
    ]


def parse_pdf(pdf_path: Path, force_local: bool = False) -> list[Document]:
    """Parse a DRHP PDF with automatic fallback to local parsing if no LlamaParse key is found."""
    llama_key = os.getenv("LLAMA_CLOUD_API_KEY")
    has_valid_key = llama_key and not llama_key.startswith("your_") and not llama_key.startswith("llx-your")

    if not force_local and has_valid_key:
        print(f"Parsing '{pdf_path.name}' with LlamaParse (cloud table-aware parser)...")
        return parse_pdf_llamaparse(pdf_path)
    else:
        print(f"Parsing '{pdf_path.name}' with Local Parser (zero API key needed)...")
        if not force_local and not has_valid_key:
            print("Tip: Add LLAMA_CLOUD_API_KEY to .env for AI-powered multi-column table extraction.")
        return parse_pdf_local(pdf_path)


def split_documents(pages: list[Document]) -> list[Document]:
    """Split within each page so citations never lose their page number."""
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    character_splitter = RecursiveCharacterTextSplitter(chunk_size=1800, chunk_overlap=200)
    chunks: list[Document] = []
    for page in pages:
        if not page.page_content.strip():
            continue
        sections = markdown_splitter.split_text(page.page_content) or [page]
        for section in sections:
            section.metadata = {**page.metadata, **section.metadata}
            sub_chunks = character_splitter.split_documents([section])
            if sub_chunks:
                chunks.extend(sub_chunks)
            else:
                chunks.append(section)
    return chunks


def ingest(pdf_path: Path, force_local: bool = False) -> int:
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"PDF not found: {pdf_path}")
    pages = parse_pdf(pdf_path, force_local=force_local)
    chunks = split_documents(pages)
    if not chunks:
        raise RuntimeError("No readable content was returned from the PDF.")

    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    (PARSED_DIR / f"{pdf_path.stem}.md").write_text(
        "\n\n".join(page.page_content for page in pages), encoding="utf-8"
    )
    get_vectorstore().add_documents(chunks)
    return len(chunks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Parse and index a DRHP PDF.")
    cli.add_argument("pdf", type=Path, help="Path to DRHP PDF file")
    cli.add_argument("--local", action="store_true", help="Force local parser (no API key)")
    args = cli.parse_args()
    count = ingest(args.pdf.resolve(), force_local=args.local)
    print(f"Indexed {count} chunks from {args.pdf.name}.")
