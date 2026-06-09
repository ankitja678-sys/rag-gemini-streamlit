# Gemini RAG Chatbot with LangChain, FAISS, and Streamlit

This project is a complete local RAG chatbot. It lets you upload documents, split them into chunks, embed them with the Gemini API, store them in a local FAISS index, and ask grounded questions through a Streamlit chat UI.

## Folder structure

```text
rag-gemini-streamlit/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   └── .gitkeep
├── vectorstore/
│   └── .gitkeep
└── src/
    ├── __init__.py
    ├── config.py
    ├── document_loader.py
    ├── rag_chain.py
    └── vector_store.py
```

## Setup

1. Create and activate a virtual environment.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
source .venv/bin/activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Create your environment file.

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

4. Add your Gemini API key to `.env`.

```text
GOOGLE_API_KEY=your_gemini_api_key_here
```

## Run

```bash
streamlit run app.py
```

## How to use

1. Open the Streamlit app.
2. Upload PDF, TXT, Markdown, or DOCX files in the sidebar.
3. Click **Build / Rebuild Index**.
4. Ask questions in the chat box.
5. Expand **Sources** under an answer to see which document chunks were retrieved.

## Notes

- Uploaded files are saved in `data/`.
- FAISS index files are saved in `vectorstore/faiss_index/`.
- You can change the chat model, embedding model, chunk size, overlap, and retrieval count in `.env`.
- If a document is updated, rebuild the index.
