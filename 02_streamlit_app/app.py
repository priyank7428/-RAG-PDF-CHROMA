"""
ChromaDB RAG Streamlit App
=========================
PDF Question Answering using ChromaDB + LangChain.
Works without any API key (shows retrieved chunks).
Works with OpenAI key (generates natural language answers).
"""

import os
import tempfile
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

# ── LangChain imports with fallback compatibility ──────────────────────────
from langchain_community.document_loaders import PyPDFLoader

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

# ── Environment ────────────────────────────────────────────────────────────

def load_environment():
    """Load .env from current folder or parent folders."""
    for folder in [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent]:
        env_file = folder / ".env"
        if env_file.exists():
            load_dotenv(env_file)
            return
    load_dotenv()  # fallback: system environment variables


# ── File handling ──────────────────────────────────────────────────────────

def save_uploaded_file(uploaded_file, target_dir: str) -> str:
    """Save a Streamlit uploaded file to disk and return the path."""
    os.makedirs(target_dir, exist_ok=True)
    file_path = os.path.join(target_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


# ── PDF loading ────────────────────────────────────────────────────────────

def load_pdf_documents(pdf_path: str):
    """Load a PDF file and return a list of LangChain Document objects."""
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return documents


# ── Text splitting ─────────────────────────────────────────────────────────

def split_documents(docs, chunk_size: int = 500, chunk_overlap: int = 50):
    """Split documents into overlapping text chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    return chunks


# ── Embedding model ────────────────────────────────────────────────────────

def get_embedding_model():
    """
    Return embedding model.
    Uses HuggingFace sentence-transformers (free, local, no API key needed).
    """
    model = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return model


# ── ChromaDB store ─────────────────────────────────────────────────────────

def create_chroma_store(chunks, persist_dir: str):
    """Create a new ChromaDB vectorstore from document chunks."""
    embedding_model = get_embedding_model()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_dir,
    )
    return vectorstore


def load_existing_chroma_store(persist_dir: str):
    """Load an existing ChromaDB vectorstore from disk."""
    embedding_model = get_embedding_model()
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_model,
    )
    return vectorstore


# ── Retrieval ──────────────────────────────────────────────────────────────

def retrieve_relevant_docs(vectorstore, query: str, k: int = 4):
    """Retrieve the top-k most relevant document chunks for a query."""
    docs = vectorstore.similarity_search(query, k=k)
    return docs


def format_docs_for_context(docs) -> str:
    """Join retrieved document chunks into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# ── Optional LLM answer generation ────────────────────────────────────────

def get_optional_llm():
    """Return OpenAI LLM if key is available, otherwise None."""
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key.startswith("sk-your"):
        return None
    try:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.2, api_key=api_key)
    except Exception:
        return None


def generate_answer(query: str, context: str) -> str:
    """Generate a natural language answer using OpenAI (if available)."""
    llm = get_optional_llm()
    if not llm:
        return ""
    prompt = (
        "You are a helpful assistant. Use ONLY the context below to answer the question.\n"
        "If the answer is not in the context, say 'I could not find this in the document.'\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    )
    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        return f"Could not generate answer: {e}"


# ── UI rendering ───────────────────────────────────────────────────────────

def render_sidebar():
    """Render the sidebar with app info and settings."""
    with st.sidebar:
        st.image("https://img.shields.io/badge/RAG-ChromaDB-blue", use_column_width=False)
        st.markdown("## Settings")

        chunk_size = st.slider("Chunk Size (characters)", 200, 1000, 500, 50)
        chunk_overlap = st.slider("Chunk Overlap", 0, 200, 50, 10)
        top_k = st.slider("Top K Chunks to Retrieve", 1, 8, 4)

        st.markdown("---")
        st.markdown("### Embedding Mode")
        has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
        if has_key:
            st.success("OpenAI key detected — GPT answer generation enabled")
        else:
            st.info("No API key — using HuggingFace local embeddings (free)")

        st.markdown("---")
        st.caption("Learning Demo — Not for medical or legal advice")

    return chunk_size, chunk_overlap, top_k


def render_upload_section():
    """Render the PDF upload area."""
    st.markdown("### Step 1 — Upload Your PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload any PDF — a textbook chapter, article, or the sample.pdf in this folder",
    )
    return uploaded_file


def render_results(answer: str, docs):
    """Display retrieved chunks and optional answer."""
    if answer:
        st.markdown("### AI Answer")
        st.success(answer)
        st.markdown("---")

    st.markdown("### Retrieved Chunks from Your PDF")
    if not docs:
        st.warning("No chunks retrieved. Try a different question.")
        return

    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page", "?")
        with st.expander(f"Chunk {i} — Page {page}"):
            st.write(doc.page_content)
            st.caption(f"Source: {doc.metadata.get('source', 'uploaded PDF')}, Page {page}")


# ── Main app ───────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="ChromaDB RAG App",
        page_icon="📚",
        layout="wide",
    )

    load_environment()

    st.title("📚 PDF Question Answering with ChromaDB")
    st.markdown(
        "> **Learning App** — Upload a PDF, ask questions, and see how RAG retrieval works."
    )
    st.warning(
        "This is a learning demo. Retrieved content is shown as-is. "
        "Always verify important information from original sources."
    )

    chunk_size, chunk_overlap, top_k = render_sidebar()

    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded_file = render_upload_section()

        persist_dir = os.path.join(os.path.dirname(__file__), "chroma_db")

        if uploaded_file is not None:
            st.markdown("### Step 2 — Process PDF")

            if st.button("Process PDF & Build ChromaDB", type="primary"):
                with st.spinner("Loading and processing PDF..."):
                    try:
                        upload_dir = os.path.join(os.path.dirname(__file__), "uploaded_files")
                        pdf_path = save_uploaded_file(uploaded_file, upload_dir)

                        docs = load_pdf_documents(pdf_path)
                        chunks = split_documents(docs, chunk_size, chunk_overlap)

                        st.session_state["vectorstore"] = create_chroma_store(
                            chunks, persist_dir
                        )
                        st.session_state["pdf_name"] = uploaded_file.name

                        st.success(
                            f"Processed {len(docs)} pages → {len(chunks)} chunks → stored in ChromaDB"
                        )
                    except Exception as e:
                        st.error(f"Error processing PDF: {e}")

        elif os.path.exists(persist_dir) and os.listdir(persist_dir):
            if st.button("Load Existing ChromaDB"):
                with st.spinner("Loading ChromaDB..."):
                    try:
                        st.session_state["vectorstore"] = load_existing_chroma_store(persist_dir)
                        st.success("ChromaDB loaded from disk")
                    except Exception as e:
                        st.error(f"Could not load ChromaDB: {e}")

    with col2:
        st.markdown("### Step 3 — Ask a Question")
        query = st.text_input(
            "Enter your question",
            placeholder="What is RAG? What does ChromaDB store?",
        )

        if st.button("Retrieve Chunks", type="primary") and query:
            if "vectorstore" not in st.session_state:
                st.warning("Please upload and process a PDF first.")
            else:
                with st.spinner("Searching ChromaDB..."):
                    docs = retrieve_relevant_docs(
                        st.session_state["vectorstore"], query, top_k
                    )
                    context = format_docs_for_context(docs)
                    answer = generate_answer(query, context)
                    render_results(answer, docs)


if __name__ == "__main__":
    main()
