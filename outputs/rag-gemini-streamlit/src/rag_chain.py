from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI


SYSTEM_TEMPLATE = """
You are a helpful RAG assistant. Answer only from the provided context.
If the context does not contain the answer, say you do not know based on the uploaded documents.

Context:
{context}
""".strip()


def format_documents(docs) -> str:
    formatted = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown source")
        page = doc.metadata.get("page")
        label = f"{source}, page {page + 1}" if isinstance(page, int) else source
        formatted.append(f"[Source {index}: {label}]\n{doc.page_content}")
    return "\n\n".join(formatted)


def build_rag_chain(vectorstore, api_key: str, model: str, retriever_k: int):
    retriever = vectorstore.as_retriever(search_kwargs={"k": retriever_k})
    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=0.2,
        convert_system_message_to_human=True,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_TEMPLATE),
            ("human", "{question}"),
        ]
    )

    return (
        {
            "context": retriever | format_documents,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


def retrieve_sources(vectorstore, question: str, retriever_k: int):
    return vectorstore.similarity_search(question, k=retriever_k)
