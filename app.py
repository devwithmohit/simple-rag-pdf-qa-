import os
import tempfile
import pickle
import json
import requests

import streamlit as st
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Local modules (implementations live in project files)
from pdf_processor import extract_text_from_pdf, chunk_text

# Config
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.idx")
META_PATH = os.path.join(DATA_DIR, "index_meta.pkl")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # change if desired

st.set_page_config(page_title="Simple Document Q&A", layout="wide")
st.title("Simple Document Q&A (RAG)")

# Sidebar: API keys & options
st.sidebar.header("Settings")
openrouter_api_key = st.sidebar.text_input("OpenRouter API Key", type="password")
default_model = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-r1:free")
openrouter_model = st.sidebar.text_input(
    "OpenRouter Model", value=default_model
) 
chunk_size = st.sidebar.number_input("Chunk size (chars)", value=1000, step=100)
chunk_overlap = st.sidebar.number_input("Chunk overlap (chars)", value=200, step=50)
k = st.sidebar.number_input("Retrieval top-k", value=4, min_value=1, step=1)

# PDF input: upload or select from data folder
st.header("Document")
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
samples = (
    [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    if os.path.isdir(DATA_DIR)
    else []
)
selected_sample = st.selectbox("Or choose a sample PDF", options=["--"] + samples)


def save_temp_pdf(uploaded, selected):
    if uploaded is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(uploaded.read())
        tmp.close()
        return tmp.name
    if selected and selected != "--":
        return os.path.join(DATA_DIR, selected)
    return None


pdf_path = save_temp_pdf(uploaded_file, selected_sample)


# Embedding model (cached)
@st.cache_resource
def load_embed_model(name):
    return SentenceTransformer(name)


embed_model = load_embed_model(EMBED_MODEL_NAME)


# Build or load index
def build_faiss_index(text_chunks, model, index_path=INDEX_PATH, meta_path=META_PATH):
    embeddings = model.encode(
        text_chunks, show_progress_bar=False, convert_to_numpy=True
    )
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype("float32"))
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump({"chunks": text_chunks, "dim": dim}, f)
    return index, text_chunks


def load_faiss_index(index_path=INDEX_PATH, meta_path=META_PATH):
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        return None, None
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return index, meta.get("chunks", [])


# Main pipeline controls
if pdf_path:
    st.write(f"Using document: {os.path.basename(pdf_path)}")
    if st.button("Build / Rebuild index from document"):
        with st.spinner("Extracting text from PDF..."):
            text = extract_text_from_pdf(pdf_path)
        with st.spinner("Chunking text..."):
            chunks = chunk_text(
                text, chunk_size=int(chunk_size), overlap=int(chunk_overlap)
            )
        with st.spinner("Creating embeddings and FAISS index..."):
            build_faiss_index(chunks, embed_model)
        st.success("Index built and saved.")

index, chunks = load_faiss_index()

if index is None:
    st.info(
        "No FAISS index available. Upload a PDF and click 'Build / Rebuild index' first."
    )
else:
    st.success("Index loaded.")
    st.header("Ask a question")
    question = st.text_input("Enter your question")
    if st.button("Ask") and question.strip():
        # embed query
        q_emb = embed_model.encode([question], convert_to_numpy=True).astype("float32")
        D, I = index.search(q_emb, k=int(k))
        hits = [chunks[i] for i in I[0] if i < len(chunks)]

        # Build prompt / context
        context = "\n\n---\n\n".join(hits)
        prompt = (
            "You are a helpful assistant. Use the provided context to answer the question. "
            "If the answer is not in the context, say you don't know.\n\n"
            "CONTEXT:\n" + context + "\n\nQUESTION:\n" + question + "\n\nANSWER:"
        )

        # Call OpenRouter (DeepSeek) via REST
        if not openrouter_api_key:
            st.error("OpenRouter API key is required in the sidebar.")
        else:
            headers = {
                "Authorization": f"Bearer {openrouter_api_key}",
                "Content-Type": "application/json",
            }
            body = {
                "model": openrouter_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 512,
                "temperature": 0.0,
            }
            with st.spinner("Querying model..."):
                resp = requests.post(
                    "https://api.openrouter.ai/v1/chat/completions",
                    headers=headers,
                    data=json.dumps(body),
                )
            if resp.status_code == 200:
                data = resp.json()
                # navigate response structure (may vary by model/wrapper)
                try:
                    answer = data["choices"][0]["message"]["content"]
                except Exception:
                    answer = data.get("choices", [{}])[0].get("text", str(data))
                st.subheader("Answer")
                st.write(answer)
                st.subheader("Top retrieved chunks (sources)")
                for i, h in enumerate(hits):
                    st.markdown(f"**Source {i + 1}:**")
                    st.write(h)
            else:
                st.error(f"OpenRouter request failed: {resp.status_code} {resp.text}")
# ...existing code...
