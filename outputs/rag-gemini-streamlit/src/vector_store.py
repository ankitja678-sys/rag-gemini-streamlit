from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def build_embeddings(api_key: str, model: str) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=api_key,
    )


def create_faiss_index(
    chunks: list[Document],
    api_key: str,
    embedding_model: str,
    index_path: Path,
) -> FAISS:
    embeddings = build_embeddings(api_key, embedding_model)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    index_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_path))
    return vectorstore


def load_faiss_index(
    api_key: str,
    embedding_model: str,
    index_path: Path,
) -> FAISS | None:
    index_file = index_path / "index.faiss"
    pkl_file = index_path / "index.pkl"
    if not index_file.exists() or not pkl_file.exists():
        return None

    embeddings = build_embeddings(api_key, embedding_model)
    return FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
