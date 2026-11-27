"""
app.py
Streamlit application for Grounded RAG Document Q&A.
Deployable on Streamlit Community Cloud (sub-1GB RAM footprint).
"""

import io
import json
import os
import requests
import streamlit as st

from pdf_processor import extract_pages_from_pdf, chunk_pages
from vector_store import load_embedding_model, build_vector_index, search_index

# Configuration Constants
MAX_SESSION_QUERIES = 20
DEFAULT_MODEL = "deepseek/deepseek-r1:free"
OPENROUTER_URL = "https://api.openrouter.ai/v1/chat/completions"

st.set_page_config(
    page_title="Grounded Document Q&A",
    page_icon="📄",
    layout="wide",
)

# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
if "index" not in st.session_state:
    st.session_state.index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "doc_pages" not in st.session_state:
    st.session_state.doc_pages = 0
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "query_count" not in st.session_state:
    st.session_state.query_count = 0

# ---------------------------------------------------------
# Credentials & Configuration (Priority: Secrets -> Env -> Sidebar)
# ---------------------------------------------------------
secret_key = ""
secret_model = ""
try:
    if hasattr(st, "secrets"):
        secret_key = st.secrets.get("OPENROUTER_API_KEY", "")
        secret_model = st.secrets.get("OPENROUTER_MODEL", "")
except Exception:
    pass

env_key = os.getenv("OPENROUTER_API_KEY", "")
env_model = os.getenv("OPENROUTER_MODEL", "")

default_key_val = secret_key or env_key
default_model_val = secret_model or env_model or DEFAULT_MODEL

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.title("⚙️ Settings")

api_key_input = st.sidebar.text_input(
    "OpenRouter API Key",
    value=default_key_val,
    type="password",
    help="Loaded in priority order: Streamlit Secrets -> Environment Variables -> Manual input here.",
)
active_api_key = api_key_input.strip()

model_input = st.sidebar.text_input(
    "OpenRouter Model",
    value=default_model_val,
    help="OpenRouter model identifier (default: deepseek/deepseek-r1:free).",
)
active_model = model_input.strip() or DEFAULT_MODEL

st.sidebar.markdown("---")
st.sidebar.subheader("Retrieval Parameters")
top_k = st.sidebar.slider("Top Chunks (k)", min_value=1, max_value=8, value=4, step=1)
min_score = st.sidebar.slider(
    "Relevance Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.30,
    step=0.05,
    help="Minimum cosine similarity required to include a chunk as context.",
)

st.sidebar.markdown("---")
st.sidebar.caption(f"📊 Queries this session: {st.session_state.query_count} / {MAX_SESSION_QUERIES}")
if st.sidebar.button("Clear Chat History"):
    st.session_state.chat_history = []
    st.rerun()

# ---------------------------------------------------------
# Main UI Layout
# ---------------------------------------------------------
st.title("📄 Grounded Document Q&A (RAG)")
st.caption(
    "Upload a PDF, ask questions, and receive grounded answers with exact page citations. "
    "Designed for Streamlit Community Cloud (sub-1GB memory, FastEmbed ONNX, session-isolated in-memory FAISS)."
)

# PDF Upload Area
uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

if uploaded_file is not None:
    # Check if this is a newly uploaded file
    if st.session_state.doc_name != uploaded_file.name:
        with st.spinner(f"Extracting and indexing '{uploaded_file.name}' in memory..."):
            try:
                # In-memory extraction without saving temp files to disk
                file_buffer = io.BytesIO(uploaded_file.getvalue())
                pages = extract_pages_from_pdf(file_buffer, source_name=uploaded_file.name)
                chunks = chunk_pages(pages, chunk_size=1000, overlap=200)

                embed_model = load_embedding_model()
                index, indexed_chunks = build_vector_index(chunks, embed_model)

                st.session_state.index = index
                st.session_state.chunks = indexed_chunks
                st.session_state.doc_name = uploaded_file.name
                st.session_state.doc_pages = len(pages)
                st.session_state.chat_history = []
                st.success(
                    f"Indexed **{uploaded_file.name}** ({len(pages)} pages, {len(chunks)} chunks) in memory."
                )
            except ValueError as ve:
                st.session_state.index = None
                st.session_state.chunks = []
                st.session_state.doc_name = None
                st.error(f"Validation Error: {ve}")
            except Exception as ex:
                st.session_state.index = None
                st.session_state.chunks = []
                st.session_state.doc_name = None
                st.error(f"Failed to process PDF: {ex}")

if st.session_state.doc_name and st.session_state.index is not None:
    st.info(
        f"Active Document: **{st.session_state.doc_name}** | "
        f"Pages: **{st.session_state.doc_pages}** | "
        f"Chunks: **{len(st.session_state.chunks)}**"
    )

# ---------------------------------------------------------
# Q&A Query Section
# ---------------------------------------------------------
st.subheader("Ask a Question")

if st.session_state.index is None:
    st.info("Please upload a readable PDF above to begin querying.")
else:
    if st.session_state.query_count >= MAX_SESSION_QUERIES:
        st.warning(
            f"Session query limit reached ({MAX_SESSION_QUERIES} queries). "
            "Please reload the page to start a new session."
        )
    else:
        with st.form(key="qa_form", clear_on_submit=False):
            question = st.text_input("Enter your question about the document:")
            submit_button = st.form_submit_button("Ask")

        if submit_button and question.strip():
            embed_model = load_embedding_model()
            hits = search_index(
                index=st.session_state.index,
                chunks=st.session_state.chunks,
                embed_model=embed_model,
                query=question.strip(),
                top_k=top_k,
                min_score=min_score,
            )

            if not hits:
                # Grounded refusal without invoking LLM
                answer = "Not found in the uploaded document."
                reasoning = ""
                st.session_state.query_count += 1
                st.session_state.chat_history.append({
                    "question": question.strip(),
                    "answer": answer,
                    "reasoning": reasoning,
                    "sources": [],
                })
            else:
                if not active_api_key:
                    st.error(
                        "An OpenRouter API key is required to generate an answer. "
                        "Please provide your key in the sidebar."
                    )
                else:
                    # Format context chunks with explicit metadata tags
                    context_blocks = [
                        f"<chunk page={h['page']} source={h['source']}>\n{h['text']}\n</chunk>"
                        for h in hits
                    ]
                    context_str = "\n\n".join(context_blocks)

                    system_prompt = (
                        "You are a strict, grounded document Q&A assistant. "
                        "Answer the question using ONLY the provided context chunks below.\n\n"
                        "Rules:\n"
                        "1. Answer strictly using facts directly mentioned in the context.\n"
                        "2. Cite the source page for every factual statement inline, for example: (Page 2).\n"
                        "3. If the answer cannot be found in the context, reply exactly: 'Not found in the document.'\n"
                        "4. Do not speculate, extrapolate, or assume facts not in the context."
                    )

                    user_prompt = (
                        f"CONTEXT:\n{context_str}\n\n"
                        f"QUESTION:\n{question.strip()}\n\n"
                        "ANSWER:"
                    )

                    headers = {
                        "Authorization": f"Bearer {active_api_key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": "https://streamlit.app",
                        "X-Title": "Grounded RAG Document Q&A",
                    }
                    payload = {
                        "model": active_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.0,
                        "max_tokens": 600,
                    }

                    with st.spinner("Generating grounded answer from OpenRouter..."):
                        try:
                            response = requests.post(
                                OPENROUTER_URL,
                                headers=headers,
                                json=payload,
                                timeout=25,
                            )

                            if response.status_code == 200:
                                res_json = response.json()
                                choice = res_json.get("choices", [{}])[0]
                                message = choice.get("message", {})
                                raw_answer = message.get("content", "") or ""

                                # DeepSeek R1 models may include reasoning in <think> tags or reasoning field
                                reasoning = message.get("reasoning", "")
                                if "<think>" in raw_answer and "</think>" in raw_answer:
                                    parts = raw_answer.split("</think>", 1)
                                    if not reasoning:
                                        reasoning = parts[0].replace("<think>", "").strip()
                                    raw_answer = parts[1].strip()
                                elif "</think>" in raw_answer:
                                    raw_answer = raw_answer.split("</think>")[-1].strip()

                                final_answer = raw_answer.strip() or "Not found in the document."
                                st.session_state.query_count += 1
                                st.session_state.chat_history.append({
                                    "question": question.strip(),
                                    "answer": final_answer,
                                    "reasoning": reasoning,
                                    "sources": hits,
                                })
                            elif response.status_code == 401:
                                st.error("Invalid OpenRouter API Key (401). Please check the key entered in the sidebar.")
                            elif response.status_code == 429:
                                st.error("OpenRouter rate limit exceeded or free model quota full (429). Please retry shortly or choose another model.")
                            elif 500 <= response.status_code < 600:
                                st.error(f"OpenRouter service error ({response.status_code}). Please try again in a few moments.")
                            else:
                                st.error(f"OpenRouter API returned error {response.status_code}: {response.text}")
                        except requests.exceptions.Timeout:
                            st.error("Request timed out (25 seconds limit). OpenRouter API took too long to respond.")
                        except requests.exceptions.ConnectionError:
                            st.error("Network connection error. Unable to reach OpenRouter API.")
                        except (json.JSONDecodeError, KeyError, IndexError) as err:
                            st.error(f"Failed to parse API response: {err}")
                        except requests.exceptions.RequestException as req_err:
                            st.error(f"Request failed: {req_err}")

# ---------------------------------------------------------
# Display Answer & Chat History
# ---------------------------------------------------------
if st.session_state.chat_history:
    st.markdown("---")
    st.subheader("Conversation & Grounded Answers")

    for i, item in enumerate(reversed(st.session_state.chat_history), start=1):
        with st.container():
            st.markdown(f"**Q: {item['question']}**")
            st.markdown(f"**A:** {item['answer']}")

            if item.get("reasoning"):
                with st.expander("💭 View Model Reasoning Process"):
                    st.write(item["reasoning"])

            if item.get("sources"):
                with st.expander(f"📚 Retrieved Context Sources ({len(item['sources'])} chunks)"):
                    for s_idx, src in enumerate(item["sources"], start=1):
                        st.markdown(
                            f"**Source {s_idx} — Page {src['page']}** (Similarity Score: `{src['score']:.4f}`)"
                        )
                        st.caption(f"Document: `{src['source']}` | Chunk ID: `{src.get('chunk_id', s_idx)}`")
                        st.text(src["text"])
                        st.markdown("---")
            else:
                st.caption("No relevant chunks retrieved from document.")

            st.markdown("---")
