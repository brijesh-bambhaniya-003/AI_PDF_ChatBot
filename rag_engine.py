import os
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

def extract_documents_from_pdf(pdf_file, filename):
    """
    Extracts text from a PDF file-like object (BytesIO) and returns 
    a list of LangChain Document objects with page metadata.
    """
    reader = PdfReader(pdf_file)
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": filename, "page": i + 1}
            ))
    return docs

def chunk_documents(documents, chunk_size=1000, chunk_overlap=200):
    """
    Splits document objects into smaller chunks using a recursive splitter.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    return text_splitter.split_documents(documents)

def get_embeddings_model():
    """
    Loads and returns a local HuggingFace embeddings model.
    Runs locally on CPU, no API keys required.
    """
    # Using a small, fast, and high-performance embedding model
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def create_vector_store(chunks, embeddings_model, save_path=None):
    """
    Creates a FAISS vector store from document chunks and saves it locally if path provided.
    """
    vector_store = FAISS.from_documents(chunks, embeddings_model)
    if save_path:
        vector_store.save_local(save_path)
    return vector_store

def load_vector_store(save_path, embeddings_model):
    """
    Loads a FAISS vector store from a local directory.
    """
    return FAISS.load_local(save_path, embeddings_model, allow_dangerous_deserialization=True)

def get_llm(provider, api_key=None, model_name=None, temperature=0.1):
    """
    Factory function to initialize and return the requested LLM client.
    Supports Groq, HuggingFace Hub, and local Ollama.
    """
    if provider == "Groq":
        if not api_key:
            raise ValueError("Groq API Key is required.")
        return ChatGroq(
            api_key=api_key,
            model=model_name or "llama-3.1-8b-instant",
            temperature=temperature
        )
        
    elif provider == "HuggingFace Hub":
        if not api_key:
            raise ValueError("Hugging Face API Token is required.")
        return HuggingFaceEndpoint(
            repo_id=model_name or "meta-llama/Llama-3.2-3B-Instruct",
            huggingfacehub_api_token=api_key,
            temperature=temperature,
            max_new_tokens=512,
            huggingface_interactive=False
        )
        
    elif provider == "Ollama (Local)":
        if ChatOllama is None:
            raise ImportError("langchain-ollama package is not installed. Please run 'pip install langchain-ollama'")
        return ChatOllama(
            model=model_name or "llama3.2",
            temperature=temperature,
            base_url="http://localhost:11434"
        )
        
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

def get_qa_chain(vector_store, llm):
    """
    Builds a LangChain RetrievalQA chain using the custom prompt template
    designed to reduce hallucinations by sticking strictly to context.
    """
    # Custom system prompt for RAG
    system_prompt = (
        "You are an AI assistant designed to query PDF documents. "
        "Your task is to answer the user's question using ONLY the provided context. "
        "If the answer is not present in the context, respond exactly with: "
        "'I cannot find the answer in the provided documents.' "
        "Do not make up facts, use outside knowledge, or extrapolate. "
        "Keep your response concise, clear, and direct.\n\n"
        "Context:\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # Create the stuff documents chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    
    # Create retriever (fetches top 4 relevant chunks)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    
    # Create retrieval chain
    retrieval_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return retrieval_chain
