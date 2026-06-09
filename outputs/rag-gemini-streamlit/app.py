from __future__ import annotations

import shutil

import streamlit as st

from src.config import get_settings
from src.document_loader import (
    SUPPORTED_EXTENSIONS,
    load_documents_from_directory,
    save_uploaded_files,
    split_documents,
)
from src.rag_chain import build_rag_chain, retrieve_sources
from src.vector_store import create_faiss_index, load_faiss_index


st.set_page_config(page_title="Gemini RAG Chatbot", page_icon=":mag:", layout="wide")


def get_api_key(settings) -> str:
    try:
        return st.secrets.get("GOOGLE_API_KEY", settings.google_api_key)
    except Exception:
        return settings.google_api_key


def reset_chat() -> None:
    st.session_state.messages = []


def reset_index(settings) -> None:
    if settings.faiss_index_path.exists():
        shutil.rmtree(settings.faiss_index_path)
    st.session_state.vectorstore = None
    reset_chat()


settings = get_settings()
api_key = get_api_key(settings)

if "messages" not in st.session_state:
    reset_chat()
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

st.title("Gemini RAG Chatbot")
st.caption("Upload documents, build a FAISS index, and chat with grounded answers.")

with st.sidebar:
    st.header("Knowledge base")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )

    chunk_size = st.slider("Chunk size", 300, 2500, settings.chunk_size, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 600, settings.chunk_overlap, step=50)
    retriever_k = st.slider("Sources per answer", 1, 10, settings.retriever_k)

    build_clicked = st.button("Build / Rebuild Index", use_container_width=True)
    load_clicked = st.button("Load Existing Index", use_container_width=True)
    clear_chat_clicked = st.button("Clear Chat", use_container_width=True)
    clear_index_clicked = st.button("Delete Index", use_container_width=True)

    st.divider()
    st.write("Index path")
    st.code(str(settings.faiss_index_path))

if clear_chat_clicked:
    reset_chat()
    st.rerun()

if clear_index_clicked:
    reset_index(settings)
    st.success("Index deleted.")
    st.rerun()

if build_clicked:
    if not api_key:
        st.error("Add GOOGLE_API_KEY to .env or .streamlit/secrets.toml first.")
    else:
        if uploaded_files:
            save_uploaded_files(uploaded_files, settings.data_path)

        with st.spinner("Loading and chunking documents..."):
            docs = load_documents_from_directory(settings.data_path)
            chunks = split_documents(docs, chunk_size, chunk_overlap)

        if not chunks:
            st.warning("No supported documents found. Upload PDF, TXT, MD, or DOCX files.")
        else:
            with st.spinner("Embedding chunks and saving FAISS index..."):
                st.session_state.vectorstore = create_faiss_index(
                    chunks=chunks,
                    api_key=api_key,
                    embedding_model=settings.embedding_model,
                    index_path=settings.faiss_index_path,
                )
            st.success(f"Indexed {len(chunks)} chunks from {len(docs)} document pages/files.")

if load_clicked:
    if not api_key:
        st.error("Add GOOGLE_API_KEY to .env or .streamlit/secrets.toml first.")
    else:
        with st.spinner("Loading FAISS index..."):
            st.session_state.vectorstore = load_faiss_index(
                api_key=api_key,
                embedding_model=settings.embedding_model,
                index_path=settings.faiss_index_path,
            )
        if st.session_state.vectorstore is None:
            st.warning("No saved FAISS index found yet.")
        else:
            st.success("Index loaded.")

if st.session_state.vectorstore is None and api_key:
    st.session_state.vectorstore = load_faiss_index(
        api_key=api_key,
        embedding_model=settings.embedding_model,
        index_path=settings.faiss_index_path,
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(source)

prompt = st.chat_input("Ask about your uploaded documents")

if prompt:
    if not api_key:
        st.error("Add GOOGLE_API_KEY to .env or .streamlit/secrets.toml first.")
        st.stop()

    if st.session_state.vectorstore is None:
        st.warning("Build or load a FAISS index before asking questions.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context and asking Gemini..."):
            chain = build_rag_chain(
                vectorstore=st.session_state.vectorstore,
                api_key=api_key,
                model=settings.gemini_model,
                retriever_k=retriever_k,
            )
            answer = chain.invoke(prompt)
            source_docs = retrieve_sources(st.session_state.vectorstore, prompt, retriever_k)

        st.markdown(answer)
        source_lines = []
        if source_docs:
            with st.expander("Sources"):
                for index, doc in enumerate(source_docs, start=1):
                    source = doc.metadata.get("source", "Unknown source")
                    page = doc.metadata.get("page")
                    page_text = f", page {page + 1}" if isinstance(page, int) else ""
                    line = f"**{index}.** `{source}{page_text}`"
                    st.markdown(line)
                    source_lines.append(line)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": source_lines}
    )
