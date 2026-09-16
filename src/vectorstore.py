from __future__ import annotations

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from .config import CHROMA_DIR, EMBEDDING_MODEL


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore() -> Chroma:
    """Open the persistent local Chroma collection."""
    return Chroma(
        collection_name="drhp_documents",
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )
