# Multi-Format PDF RAG Chatbot Engine

A production-grade Retrieval-Augmented Generation (RAG) pipeline built using Python and Streamlit. This application allows users to upload complex, unstructured PDF documents and query them in real-time with high contextual accuracy and zero token leaks.

## 🚀 Key Features
- **Advanced Document Parsing:** Extracts clean text from dense multi-format PDFs without breaking document structure.
- **Context-Aware Retrieval:** Uses high-dimension embeddings to fetch exact matching nodes from the text data.
- **Defensive Error Handling:** Programmed with local exception blocks to mitigate model hallucinations and API rate limits.
- **Interactive UI:** Built a smooth user interface using Streamlit for seamless PDF uploads and continuous chat history.

## 🛠️ Tech Stack
- **Language:** Python 3.x
- **Framework:** Streamlit
- **LLM / API:** Google Gemini API / OpenAI API
- **Vector Storage:** Local Context Management

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd rag-gemini-streamlit
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set Environment Variables:**
   Create a `.env` file in the root directory and add your API Key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   OPENAI_API_KEY=your_api_key_here
   ```

4. **Run the Application:**
   ```bash
   streamlit run app.py
   ```

## 📊 System Architecture
User Uploads PDF ➡️ Text Parsing & Chunking ➡️ Vector Embedding Generation ➡️ Local Index Querying ➡️ LLM Response Generation ➡️ Streamlit Chat Interface
