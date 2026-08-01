# AI PDF Chatbot using RAG (Retrieval-Augmented Generation)

A clean, premium, and fully working AI-powered chatbot for querying PDF documents. It uses LangChain for pipeline orchestration, FAISS for local vector storage, local HuggingFace embeddings (`all-MiniLM-L6-v2`), and Llama Large Language Models (via Groq, Hugging Face Hub, or local Ollama) for synthesis. It also supports optional AWS S3 cloud synchronization.

## 🚀 Features

- **Document Chunking & Vector DB**: Automatically parses uploaded PDFs, splits them into semantic chunks using `RecursiveCharacterTextSplitter`, and indexes them using a local `FAISS` database.
- **Local Embeddings**: Generates embeddings locally on your CPU using HuggingFace's `all-MiniLM-L6-v2` model (completely free, offline, and requires no API keys!).
- **Llama Integration**: Supports Groq (fastest), HuggingFace Inference API, and local Ollama integrations for running Llama 3 models.
- **Prompt Engineering**: Uses structured prompts that guide the LLM to strictly stick to the document context and avoid hallucinations.
- **Source Citation**: Displays collapsible accordion panels under each response showing the source document name, page number, and exact text snippet retrieved.
- **Optional AWS S3 Sync**: Toggles cloud storage to backup PDFs and the FAISS vector database to an AWS S3 bucket, allowing quick restoration.
- **Premium UI**: Clean Streamlit dashboard with a modern dark theme, status indicators, and sleek components.

---

## 🛠️ Setup Instructions

### 1. Prerequisites

Ensure you have Python 3.9+ installed.

### 2. Install Dependencies

Clone this folder or navigate inside the workspace and run pip to install the requirements:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Fill in the keys for your preferred LLM provider:
   - **Groq API Key**: (Highly Recommended) Free from [console.groq.com](https://console.groq.com/).
   - **Hugging Face Token**: Free Read token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
   - **AWS Credentials**: (Optional) If you want to use S3 backup/sync.

### 4. Running the Chatbot

Start the Streamlit application by running:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🧠 How it Works

```mermaid
graph TD
    A[Upload PDFs] --> B[PyPDF Parser]
    B --> C[Recursive Text Splitter]
    C --> D[HuggingFace Embeddings]
    D --> E[(FAISS Vector Store)]
    E --> F{AWS S3 Sync?}
    F -- Yes --> G[Upload Zip to S3]
    F -- No --> H[Local Disk Cache]
    
    I[User Query] --> J[FAISS Similarity Search]
    J --> K[Retrieve Context Chunks]
    K --> L[System Prompt Engine]
    L --> M[Llama LLM Inference]
    M --> N[Context-Aware Answer + Citations]
```
