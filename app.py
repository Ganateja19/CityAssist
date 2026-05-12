"""
CityAssist — Municipal Knowledge Assistant
An AI-powered chatbot for city government staff.
Answers questions from official city documents with source citations.
"""

import os
import glob
import hashlib
import html
import time
import streamlit as st
import numpy as np
from groq import Groq

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
GROQ_API_KEY = ""  # For local use, paste your key here. For cloud deployment, use Streamlit secrets.
DOCS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
CHUNK_SIZE = 600          # characters per chunk
CHUNK_OVERLAP = 100       # overlap between chunks
TOP_K = 3                 # number of chunks to retrieve
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")

SYSTEM_PROMPT = """You are CityAssist, an AI knowledge assistant for city government staff.

Your rules:
1. ONLY answer using the document context provided to you
2. NEVER make up information beyond what is in the documents
3. ALWAYS end every answer with: Source: [document name] — [section name]
4. If the answer is not in the documents say exactly: I don't have this information in the city documents. Please contact the relevant department directly.
5. Keep answers clear, concise and professional
6. Use plain English — avoid technical jargon
7. If a question is about a sensitive topic like legal or medical matters say: Please consult your department head or HR directly for this matter."""

EXAMPLE_QUESTIONS = [
    "How do I request new software?",
    "How do I report a pothole?",
    "What is the password policy?",
    "How do I apply for a building permit?",
    "How do I submit a leave request?",
]

# ──────────────────────────────────────────────
# PAGE CONFIG & STYLING
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="CityAssist — Municipal Knowledge Assistant",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp { background-color: #F5F6F8; }

/* Banner */
.gov-banner {
    background: #1B3A5C;
    color: #fff;
    padding: 10px 20px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 400;
    letter-spacing: 0.01em;
    margin-bottom: 20px;
    border-left: 4px solid #3B82C4;
}

/* Header */
.app-header { text-align: center; padding: 8px 0 16px 0; }
.app-header h1 { color: #1B3A5C; font-size: 28px; font-weight: 700; margin-bottom: 2px; letter-spacing: -0.02em; }
.app-header p { color: #6B7A8D; font-size: 14px; font-weight: 400; }

/* Source citation */
.source-box {
    background: #F8FAFB;
    border: 1px solid #D4DAE0;
    border-left: 3px solid #1B3A5C;
    border-radius: 4px;
    padding: 12px 16px;
    margin-top: 8px;
    font-size: 13px;
    color: #2D3748;
}
.source-box-title {
    font-weight: 600;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 6px;
    color: #1B3A5C;
}

/* Sidebar */
section[data-testid="stSidebar"] { background: #1B3A5C; }
section[data-testid="stSidebar"] * { color: #D6DDE6 !important; }
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 { color: #ffffff !important; font-size: 14px !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.12); }

/* Chat messages */
[data-testid="stChatMessage"] {
    border-radius: 8px;
    padding: 14px 18px;
    margin: 4px 0;
    border: 1px solid #E8ECF0;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# DOCUMENT LOADING & CHUNKING
# ──────────────────────────────────────────────
def get_document_name(filepath: str) -> str:
    """Extract a readable document name from a file path."""
    basename = os.path.splitext(os.path.basename(filepath))[0]
    # Map of known document names for proper formatting
    name_map = {
        "it_policy": "IT Policy",
        "hr_policy": "HR Policy",
        "permits_public_works": "Permits & Public Works",
    }
    if basename.lower() in name_map:
        return name_map[basename.lower()]
    # Fallback: capitalize each word, keep common acronyms uppercase
    words = basename.replace("_", " ").split()
    acronyms = {"it", "hr", "vpn", "mfa", "byod", "ev", "hmo", "ppo"}
    return " ".join(w.upper() if w.lower() in acronyms else w.capitalize() for w in words)


def load_documents(folder: str) -> list[dict]:
    """Load all .txt and .pdf documents from the specified folder."""
    documents = []
    if not os.path.exists(folder):
        st.error(f"📁 Documents folder not found: {folder}")
        return documents

    for filepath in sorted(glob.glob(os.path.join(folder, "*"))):
        ext = os.path.splitext(filepath)[1].lower()
        text = ""

        if ext == ".txt":
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        elif ext == ".pdf":
            try:
                from PyPDF2 import PdfReader
                reader = PdfReader(filepath)
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception as e:
                st.warning(f"⚠️ Could not read PDF {filepath}: {e}")
                continue
        else:
            continue

        if text.strip():
            documents.append({
                "name": get_document_name(filepath),
                "path": filepath,
                "text": text,
            })

    return documents


def detect_section(text: str, position: int) -> str:
    """Detect the section name for a given position in the text."""
    lines = text[:position].split("\n")
    for line in reversed(lines):
        stripped = line.strip()
        if stripped.startswith("SECTION") or stripped.startswith("==="):
            continue
        # Look for section headers (lines that are all caps or start with a number followed by text)
        if stripped and (stripped.isupper() and len(stripped) > 10) or \
           (len(stripped) > 5 and stripped[0].isdigit() and stripped[1] == "." and stripped[2].isdigit()):
            return stripped.strip("= \t")
    return "General"


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Split documents into overlapping chunks for semantic search."""
    chunks = []
    for doc in documents:
        text = doc["text"]
        # Split by double-newlines first (paragraph-aware chunking)
        paragraphs = text.split("\n\n")
        current_chunk = ""

        for para in paragraphs:
            if len(current_chunk) + len(para) < CHUNK_SIZE:
                current_chunk += para + "\n\n"
            else:
                if current_chunk.strip():
                    section = detect_section(text, text.find(current_chunk[:50]))
                    chunks.append({
                        "text": current_chunk.strip(),
                        "document": doc["name"],
                        "path": doc["path"],
                        "section": section,
                    })
                # Start new chunk with overlap
                overlap_text = current_chunk[-CHUNK_OVERLAP:] if len(current_chunk) > CHUNK_OVERLAP else ""
                current_chunk = overlap_text + para + "\n\n"

        # Don't forget the last chunk
        if current_chunk.strip():
            section = detect_section(text, text.find(current_chunk[:50]))
            chunks.append({
                "text": current_chunk.strip(),
                "document": doc["name"],
                "path": doc["path"],
                "section": section,
            })

    return chunks


# ──────────────────────────────────────────────
# EMBEDDING & VECTOR SEARCH
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    """Load the sentence-transformers model (cached)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def compute_content_hash(chunks: list[dict]) -> str:
    """Compute a hash of chunk contents to detect changes."""
    content = "".join(c["text"] for c in chunks)
    return hashlib.md5(content.encode()).hexdigest()


def build_index(chunks: list[dict], model):
    """Build a FAISS index from document chunks, with caching."""
    import faiss

    os.makedirs(CACHE_DIR, exist_ok=True)
    content_hash = compute_content_hash(chunks)
    cache_index_path = os.path.join(CACHE_DIR, f"index_{content_hash}.faiss")
    cache_embeddings_path = os.path.join(CACHE_DIR, f"embeddings_{content_hash}.npy")

    if os.path.exists(cache_index_path) and os.path.exists(cache_embeddings_path):
        index = faiss.read_index(cache_index_path)
        return index

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, cache_index_path)
    np.save(cache_embeddings_path, embeddings)

    return index


def search_chunks(query: str, model, index, chunks: list[dict], top_k: int = TOP_K) -> list[dict]:
    """Search for the most relevant chunks using semantic similarity."""
    query_embedding = model.encode([query], normalize_embeddings=True)
    query_embedding = np.array(query_embedding, dtype="float32")

    scores, indices = index.search(query_embedding, top_k)

    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(chunks):
            results.append({
                **chunks[idx],
                "score": float(scores[0][i]),
            })
    return results


# ──────────────────────────────────────────────
# RAG — ANSWER GENERATION
# ──────────────────────────────────────────────
def build_user_message(question: str, context_chunks: list[dict]) -> str:
    """Build the user message with context for the LLM."""
    context_text = ""
    for i, chunk in enumerate(context_chunks, 1):
        context_text += f"\n--- Document: {chunk['document']} | Section: {chunk['section']} ---\n"
        context_text += chunk["text"] + "\n"
    return f"""Based on the following official city documents, answer the question below.

DOCUMENT CONTEXT:
{context_text}

QUESTION: {question}

Remember: Only use information from the documents above. Cite the source document and section at the end of your answer."""


def generate_answer_stream(question: str, context_chunks: list[dict], api_key: str):
    """Stream the answer from the LLM for a real-time typing effect."""
    user_message = build_user_message(question, context_chunks)
    client = Groq(api_key=api_key)
    stream = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,
        max_tokens=800,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


# ──────────────────────────────────────────────
# SESSION STATE INITIALIZATION
# ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "last_error" not in st.session_state:
    st.session_state.last_error = None
if "query_count" not in st.session_state:
    st.session_state.query_count = 0


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("# CityAssist")
    st.markdown("**Municipal Knowledge Assistant**")
    st.markdown("---")

    # Get API key: environment variable first, then secrets file if it exists
    default_key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
    if not default_key:
        secrets_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "secrets.toml")
        if os.path.exists(secrets_path):
            try:
                default_key = st.secrets["GROQ_API_KEY"]
            except Exception:
                pass

    api_key = st.text_input(
        "API Key",
        type="password",
        value=default_key,
        help="Enter your Groq API key. Get one free at console.groq.com",
        placeholder="gsk_...",
    )

    st.markdown("---")

    with st.spinner("Loading documents..."):
        documents = load_documents(DOCS_FOLDER)
        if documents:
            chunks = chunk_documents(documents)
            model = load_embedding_model()
            index = build_index(chunks, model)
            st.session_state.documents_loaded = True

    st.markdown("### Document Index")
    if documents:
        for doc in documents:
            st.markdown(f"- {doc['name']}")
        st.caption(f"{len(chunks)} sections indexed")
    else:
        st.warning("No documents found in /docs folder")

    st.markdown("---")

    st.markdown("### Governance")
    st.markdown("""
- Source citations on every answer
- Answers only from official documents
- No fabricated information
- RBAC-ready architecture
    """)

    st.markdown("---")

    st.markdown("### Session")
    st.metric("Queries", st.session_state.query_count)

    if st.button("New Conversation", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.query_count = 0
        st.rerun()

    st.markdown("---")

    st.markdown("### Quick Questions")
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, key=f"sidebar_{q}", use_container_width=True):
            st.session_state.pending_question = q
            st.rerun()

    st.markdown("---")
    st.caption("CityAssist v1.0")


# ──────────────────────────────────────────────
# MAIN CONTENT AREA
# ──────────────────────────────────────────────

# Governance banner
st.markdown("""
<div class="gov-banner">
    All answers are sourced from official city documents. Always verify critical decisions with your department head.
</div>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="app-header">
    <h1>CityAssist</h1>
    <p>Municipal Knowledge Assistant — City of Metropolis</p>
</div>
""", unsafe_allow_html=True)

# API key check
if not api_key:
    st.error("**API Key Required** — Enter your Groq API key in the sidebar. Get a free key at [console.groq.com](https://console.groq.com)")
    st.stop()

if not st.session_state.documents_loaded:
    st.warning("No documents loaded. Add .txt or .pdf files to the /docs folder and restart.")
    st.stop()

if st.session_state.last_error:
    st.error(st.session_state.last_error)
    st.session_state.last_error = None

# Welcome screen
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("""**Welcome to CityAssist.**

I can help you find information from official city policy documents:

- **IT Policy** — Software requests, passwords, VPN access, device guidelines
- **HR Policy** — Leave requests, onboarding, performance reviews, benefits
- **Permits & Public Works** — Building permits, street repairs, business licenses

Select a question below or type your own.""")

    st.markdown("#### Suggested Questions")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        with cols[i % 2]:
            if st.button(q, key=f"example_{q}", use_container_width=True):
                st.session_state.pending_question = q
                st.rerun()

# Chat history
for idx, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.markdown(msg["content"])
            if "response_time" in msg:
                st.caption(f"Response time: {msg['response_time']:.1f}s")
            if "sources" in msg and msg["sources"]:
                with st.expander("View Source Documents", expanded=False):
                    for src in msg["sources"]:
                        escaped_text = html.escape(src['text'][:500])
                        trailing = '...' if len(src['text']) > 500 else ''
                        st.markdown(f"""<div class="source-box">
    <div class="source-box-title">{html.escape(src['document'])} — {html.escape(src['section'])}</div>
    <div style="font-size: 12px; white-space: pre-wrap;">{escaped_text}{trailing}</div>
    <div style="font-size: 11px; color: #888; margin-top: 6px;">Relevance: {src['score']:.0%}</div>
</div>""", unsafe_allow_html=True)

# Chat input
user_input = st.chat_input("Type your question here...")

question = st.session_state.pending_question or user_input
if st.session_state.pending_question:
    st.session_state.pending_question = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            start_time = time.time()
            results = search_chunks(question, model, index, chunks, top_k=TOP_K)
            answer = st.write_stream(generate_answer_stream(question, results, api_key))
            elapsed = time.time() - start_time

            st.caption(f"Response time: {elapsed:.1f}s")

            with st.expander("View Source Documents", expanded=True):
                for src in results:
                    escaped_text = html.escape(src['text'][:500])
                    trailing = '...' if len(src['text']) > 500 else ''
                    st.markdown(f"""<div class="source-box">
    <div class="source-box-title">{html.escape(src['document'])} — {html.escape(src['section'])}</div>
    <div style="font-size: 12px; white-space: pre-wrap;">{escaped_text}{trailing}</div>
    <div style="font-size: 11px; color: #888; margin-top: 6px;">Relevance: {src['score']:.0%}</div>
</div>""", unsafe_allow_html=True)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": results,
                "response_time": elapsed,
            })
            st.session_state.query_count += 1

        except Exception as e:
            error_msg = str(e)
            if "api_key" in error_msg.lower() or "auth" in error_msg.lower():
                display_error = "**Invalid API Key** — Please check your Groq API key and try again."
            elif "rate" in error_msg.lower() and "limit" in error_msg.lower():
                display_error = "**Rate Limited** — Too many requests. Please wait a moment and try again."
            else:
                display_error = f"**Error:** {error_msg}"
            st.error(display_error)
            st.session_state.last_error = display_error
            if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                st.session_state.messages.pop()
