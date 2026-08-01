import os
import tempfile
import shutil
import streamlit as st
from dotenv import load_dotenv

# Import our custom modules
import rag_engine
import s3_helper

# Load environment variables
load_dotenv()
# Also search in the current directory and project directory for .env
load_dotenv(".env")
load_dotenv("ai_pdf_chatbot/.env")

# --- Page Configuration ---
st.set_page_config(
    page_title="AI PDF Chatbot (RAG)",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS Styling for Premium Look ---
st.markdown("""
<style>
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-track {
        background: transparent;
    }
    ::-webkit-scrollbar-thumb {
        background: #4B5563;
        border-radius: 3px;
    }

    /* Gradient banner */
    .title-banner {
        background: linear-gradient(135deg, #3B82F6, #8B5CF6, #EC4899);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    }
    .title-banner h1 {
        margin: 0;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 800;
        font-size: 2.8rem;
    }
    .title-banner p {
        margin: 0.5rem 0 0 0;
        font-size: 1.15rem;
        opacity: 0.95;
    }
    
    /* Styled sidebar components */
    div[data-testid="stSidebar"] {
        border-right: 1px solid #2D3748;
    }
    
    /* Source context snippet styling */
    .source-box {
        background-color: #1A202C;
        border-left: 4px solid #8B5CF6;
        padding: 0.8rem;
        border-radius: 6px;
        margin-bottom: 0.75rem;
        font-size: 0.9rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    .source-header {
        font-weight: bold;
        color: #C084FC;
        margin-bottom: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

# Local vector store directory
LOCAL_INDEX_DIR = os.path.join(tempfile.gettempdir(), "faiss_index_pdf_chatbot")

# Cache embeddings model to prevent reloading on each streamlit rerun
@st.cache_resource
def get_cached_embeddings():
    return rag_engine.get_embeddings_model()

embeddings = get_cached_embeddings()

# Auto-load existing index from local directory if present
if st.session_state.vector_store is None and os.path.exists(LOCAL_INDEX_DIR):
    try:
        st.session_state.vector_store = rag_engine.load_vector_store(LOCAL_INDEX_DIR, embeddings)
        st.session_state.processed_files = ["Loaded cached index (Local)"]
    except Exception as e:
        # Silently fail startup cache loading if vector store files are corrupted/empty
        pass

# --- Sidebar Configuration ---
with st.sidebar:
    st.markdown("## ⚙️ RAG Settings")
    
    # 1. LLM Provider Options
    st.markdown("### 1. LLM Provider (Llama)")
    provider = st.selectbox(
        "Backend Select",
        ["Groq", "HuggingFace Hub", "Ollama (Local)"],
        index=0,
        help="Groq is highly recommended for speed and accuracy. Ollama runs models completely locally."
    )
    
    api_key = ""
    model_name = ""
    
    if provider == "Groq":
        env_key = os.getenv("GROQ_API_KEY", "")
        api_key = st.text_input(
            "Groq API Key",
            value=env_key,
            type="password",
            placeholder="gsk_...",
            help="Get a free key from console.groq.com"
        )
        model_name = st.selectbox(
            "Model Name",
            ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "llama-3.1-70b-versatile"],
            index=0
        )
    elif provider == "HuggingFace Hub":
        env_key = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
        api_key = st.text_input(
            "Hugging Face Token",
            value=env_key,
            type="password",
            placeholder="hf_...",
            help="Get a free access token from huggingface.co"
        )
        model_name = st.selectbox(
            "Model Name",
            ["meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Meta-Llama-3-8B-Instruct"],
            index=0
        )
    elif provider == "Ollama (Local)":
        model_name = st.text_input(
            "Ollama Model Name",
            value="llama3",
            placeholder="e.g. llama3, llama3.2",
            help="Make sure the model is pulled locally: 'ollama pull <model>'"
        )
        st.info("Ensure Ollama dev server is running at http://localhost:11434")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05, 
                            help="Lower values make output more factual and reduce hallucination.")

    st.markdown("---")

    # 2. AWS S3 Integration (Optional)
    st.markdown("### ☁️ AWS S3 Sync (Optional)")
    use_s3 = st.toggle("Enable AWS S3 Integration", value=False)
    s3_client = None
    s3_bucket = ""
    
    if use_s3:
        aws_key = st.text_input("AWS Access Key ID", value=os.getenv("AWS_ACCESS_KEY_ID", ""), type="password")
        aws_secret = st.text_input("AWS Secret Access Key", value=os.getenv("AWS_SECRET_ACCESS_KEY", ""), type="password")
        aws_session_token = st.text_input("AWS Session Token (Optional)", value=os.getenv("AWS_SESSION_TOKEN", ""), type="password")
        aws_region = st.text_input("AWS Region", value=os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
        s3_bucket = st.text_input("S3 Bucket Name", value=os.getenv("AWS_S3_BUCKET", ""))
        
        if aws_key and aws_secret and s3_bucket:
            if st.button("🔌 Connect & Download Index from S3"):
                s3_client = s3_helper.get_s3_client(aws_key, aws_secret, aws_region, aws_session_token)
                if s3_client:
                    st.success("Connected to AWS S3!")
                    with st.spinner("Downloading FAISS index archive..."):
                        local_tmp_dir = os.path.join(tempfile.gettempdir(), "faiss_s3_download")
                        success = s3_helper.download_directory_from_s3(s3_client, s3_bucket, "faiss_index", local_tmp_dir)
                        if success:
                            try:
                                loaded_store = rag_engine.load_vector_store(local_tmp_dir, embeddings)
                                st.session_state.vector_store = loaded_store
                                st.session_state.processed_files = ["Synchronized from S3"]
                                if os.path.exists(LOCAL_INDEX_DIR):
                                    shutil.rmtree(LOCAL_INDEX_DIR)
                                shutil.copytree(local_tmp_dir, LOCAL_INDEX_DIR)
                                st.success("Vector index successfully loaded from S3 bucket!")
                                st.rerun()
                            except Exception as ex:
                                st.error(f"Error loading index: {ex}")
                        else:
                            st.info("No existing index found in S3 bucket. Ready to index new documents.")
                else:
                    st.error("Failed to connect to AWS S3. Please verify access credentials.")
        else:
            st.warning("Provide AWS Access Keys & S3 Bucket Name to enable sync.")

    st.markdown("---")

    # 3. Vector Database Status Card
    st.markdown("### 📊 System Status")
    if st.session_state.vector_store is not None:
        st.success("Vector Index: Loaded")
        st.markdown(f"**Loaded PDF Contexts:**")
        for f in st.session_state.processed_files:
            st.markdown(f"- `{f}`")
        if st.button("🗑️ Reset & Delete Database", use_container_width=True):
            if os.path.exists(LOCAL_INDEX_DIR):
                shutil.rmtree(LOCAL_INDEX_DIR)
            st.session_state.vector_store = None
            st.session_state.processed_files = []
            st.session_state.total_chunks = 0
            st.session_state.messages = []
            st.success("Local database cleared!")
            st.rerun()
    else:
        st.info("Vector Index: Empty")
        st.caption("Upload files and click 'Process & Index Documents' below.")

# --- Main User Interface ---
st.markdown("""
<div class="title-banner">
    <h1>💬 AI PDF Chatbot (RAG)</h1>
    <p>Upload PDF documents, split them into chunks, create a FAISS Vector Database, and chat with LLMs contextually.</p>
</div>
""", unsafe_allow_html=True)

# 1. Document Upload Section
uploaded_files = st.file_uploader(
    "Upload PDF files for RAG context",
    type=["pdf"],
    accept_multiple_files=True,
    help="Select one or more PDF files."
)

if uploaded_files:
    if st.button("🚀 Process & Index Documents", type="primary", use_container_width=True):
        all_docs = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step 1: Text extraction from PDFs
        for idx, file in enumerate(uploaded_files):
            status_text.text(f"Extracting text from: {file.name}...")
            try:
                docs = rag_engine.extract_documents_from_pdf(file, file.name)
                all_docs.extend(docs)
                
                # Upload PDF to S3 if connection parameters are ready
                if use_s3 and aws_key and aws_secret and s3_bucket:
                    s3_c = s3_helper.get_s3_client(aws_key, aws_secret, aws_region, aws_session_token)
                    if s3_c:
                        status_text.text(f"Uploading {file.name} to AWS S3...")
                        file.seek(0)
                        s3_helper.upload_file_to_s3(s3_c, s3_bucket, file.read(), f"pdfs/{file.name}")
            except Exception as e:
                st.error(f"Error parsing PDF '{file.name}': {e}")
                
            progress_bar.progress(int((idx + 1) / len(uploaded_files) * 50))
            
        if not all_docs:
            st.error("Could not extract text content from the uploaded documents. Please check file formatting.")
        else:
            # Step 2: Split text into chunks
            status_text.text("Splitting text into chunks...")
            chunks = rag_engine.chunk_documents(all_docs)
            st.session_state.total_chunks = len(chunks)
            progress_bar.progress(65)
            
            # Step 3: Embed and index in FAISS vector DB
            status_text.text(f"Generating embeddings and building FAISS vector store ({len(chunks)} chunks)...")
            try:
                vector_store = rag_engine.create_vector_store(chunks, embeddings, LOCAL_INDEX_DIR)
                st.session_state.vector_store = vector_store
                st.session_state.processed_files = [f.name for f in uploaded_files]
                progress_bar.progress(90)
                
                # Step 4: Backup FAISS index archive to S3
                if use_s3 and aws_key and aws_secret and s3_bucket:
                    s3_c = s3_helper.get_s3_client(aws_key, aws_secret, aws_region, aws_session_token)
                    if s3_c:
                        status_text.text("Uploading FAISS index backup to S3...")
                        s3_helper.upload_directory_to_s3(s3_c, s3_bucket, LOCAL_INDEX_DIR, "faiss_index")
                
                progress_bar.progress(100)
                status_text.text("Indexing completed!")
                st.success(f"Successfully processed {len(uploaded_files)} PDF(s) into {len(chunks)} chunks and built the FAISS index!")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to create FAISS vector store: {e}")
                progress_bar.empty()
                status_text.empty()

st.markdown("---")

# 2. Chat Interface Section
st.markdown("### 💬 Chat Room")

# Render previous messages from history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("🔍 View Retrieved Sources"):
                for idx, src in enumerate(msg["sources"]):
                    st.markdown(f"""
                    <div class="source-box">
                        <div class="source-header">Source #{idx+1}: {src['source']} (Page {src['page']})</div>
                        <div>{src['content']}</div>
                    </div>
                    """, unsafe_allow_html=True)

# User Query Input
if query := st.chat_input("Ask a question about the uploaded documents..."):
    # Verify index exists
    if st.session_state.vector_store is None:
        st.error("No active vector store index. Please upload and process documents first.")
    else:
        # Show User Message
        with st.chat_message("user"):
            st.write(query)
        st.session_state.messages.append({"role": "user", "content": query})
        
        # Get Assistant response
        with st.chat_message("assistant"):
            try:
                # Initialize LLM via provider factory
                with st.spinner("Connecting to Llama model..."):
                    llm = rag_engine.get_llm(
                        provider=provider,
                        api_key=api_key,
                        model_name=model_name,
                        temperature=temperature
                    )
                    
                    # Create RAG QA chain
                    qa_chain = rag_engine.get_qa_chain(st.session_state.vector_store, llm)
                    
                # Execute retrieval & question answering
                with st.spinner("Searching vector index & synthesizing response..."):
                    response = qa_chain.invoke({"input": query})
                    
                # Extract answer & source chunks
                answer = response["answer"]
                source_documents = response["context"]
                
                # Format sources for history
                sources = []
                for doc in source_documents:
                    sources.append({
                        "source": doc.metadata.get("source", "Unknown"),
                        "page": doc.metadata.get("page", "?"),
                        "content": doc.page_content
                    })
                
                # Write answer to user
                st.write(answer)
                
                # Render sources
                if sources:
                    with st.expander("🔍 View Retrieved Sources"):
                        for idx, src in enumerate(sources):
                            st.markdown(f"""
                            <div class="source-box">
                                <div class="source-header">Source #{idx+1}: {src['source']} (Page {src['page']})</div>
                                <div>{src['content']}</div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                # Append assistant message to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })
                
            except Exception as e:
                error_msg = f"Error during model processing: {str(e)}"
                st.error(error_msg)
                st.info("Troubleshooting: Make sure your API key is correctly provided and has necessary permissions.")
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
