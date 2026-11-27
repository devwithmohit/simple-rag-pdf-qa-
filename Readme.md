# Grounded RAG Document Q&A

A lightweight, memory-efficient Retrieval-Augmented Generation (RAG) system engineered for single-document question answering with strict grounding and verifiable page citations. Designed specifically to run reliably under **Streamlit Community Cloud's 1 GB RAM limit**.

---

## Architecture Overview

```
┌─────────────────┐       ┌────────────────────────┐       ┌───────────────────────┐
│  Uploaded PDF   │ ───>  │  pdf_processor.py      │ ───>  │  Metadata-Rich Chunks │
│  (in-memory)    │       │  - Page-aware extract  │       │  [page, source, text] │
└─────────────────┘       │  - Boundary chunking   │       └───────────────────────┘
                          └────────────────────────┘                   │
                                                                       ▼
┌─────────────────┐       ┌────────────────────────┐       ┌───────────────────────┐
│ Grounded Answer │ <───  │   app.py (Streamlit)   │ <───  │   vector_store.py     │
│ + Page Citation │       │   - OpenRouter API     │       │   - FastEmbed (ONNX)  │
│ (Page X)        │       │   - Session isolation  │       │   - faiss.IndexFlatIP │
└─────────────────┘       └────────────────────────┘       └───────────────────────┘
```

### Key Architectural Decisions
- **FastEmbed ONNX Embeddings (`BAAI/bge-small-en-v1.5`)**: Replaces heavy PyTorch and SentenceTransformers dependencies, reducing cold-start times and keeping peak memory well under 500 MB.
- **Session-Isolated In-Memory FAISS (`faiss.IndexFlatIP`)**: Vectors and chunks are stored exclusively in Streamlit's `st.session_state`. No files or pickles are written to disk, preventing cross-tenant data contamination across concurrent users.
- **Page-Aware Chunking**: Text is extracted per page and chunked strictly within page boundaries. Chunks never span across pages, ensuring 100% accurate page citations.
- **Grounded Verification & Pre-LLM Guard**: If the similarity search yields no chunks above the relevance threshold (default `0.30`), the app immediately returns `"Not found in the uploaded document."` without wasting an LLM call.
- **Strict Grounding Prompt**: Instructs the LLM to answer solely using the retrieved context chunks and format inline page citations (e.g., `(Page 2)`).

---

## Local Setup

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12
- An [OpenRouter API Key](https://openrouter.ai/) (supports free models like `deepseek/deepseek-r1:free`)

### 2. Virtual Environment & Dependencies
```bash
# Clone or navigate into the repository
cd d:\rag-single-projects

# Create and activate virtual environment
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Install exact pinned requirements
pip install -r requirements.txt
```

### 3. Configure Credentials (Optional)
Copy `.env.sample` to `.env`:
```bash
cp .env.sample .env
```
Populate your key:
```env
OPENROUTER_API_KEY="your_openrouter_api_key_here"
OPENROUTER_MODEL="deepseek/deepseek-r1:free"
```
*(You can also input your API key directly in the Streamlit sidebar at runtime).*

### 4. Run the Application
```bash
streamlit run app.py
```

---

## Streamlit Community Cloud Deployment

1. Push this repository to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io/) and create a **New app**.
3. Select your repository, branch, and set the **Main file path** to `app.py`.
4. In **Advanced settings** -> **Secrets**, paste your configuration in TOML format:
   ```toml
   OPENROUTER_API_KEY = "sk-or-v1-..."
   OPENROUTER_MODEL = "deepseek/deepseek-r1:free"
   ```
5. Click **Deploy**. The application uses lightweight CPU ONNX runtime and easily stays well below the 1 GB container RAM ceiling.

---

## Testing & Evaluation

### Running Unit Tests
A focused test suite validates page metadata preservation, empty/scanned PDF detection, parameter bounds, FAISS retrieval filtering, and session isolation:

```bash
python -m unittest tests/test_rag.py
```

### 20-Question Evaluation Benchmark
A standardized evaluation template is available at [`eval/eval_questions.json`](eval/eval_questions.json). It covers 4 key testing dimensions:
1. **Factual Lookup**: Verifies single-page factual retrieval and numerical accuracy.
2. **Multi-Page Synthesis**: Verifies synthesis across multiple distinct page boundaries.
3. **Citation Verification**: Ensures inline page references accurately match the physical document pages.
4. **Out-of-Scope Refusal**: Tests rejection of world knowledge and unmentioned facts without hallucination.

---

## File Structure

```
├── app.py                  # Streamlit application with grounded Q&A and session guard
├── pdf_processor.py        # Page-aware text extraction and metadata chunking
├── vector_store.py         # In-memory FAISS index and FastEmbed embeddings
├── requirements.txt        # Pinned, lightweight dependencies (no PyTorch)
├── .env.sample             # Safe environment variable template
├── .gitignore              # Ignores venv, caches, secrets, and temp indices
├── README.md               # Architecture documentation and deployment guide
├── tests/
│   └── test_rag.py         # Unit tests covering PDF extraction, chunking, and FAISS
└── eval/
    └── eval_questions.json # 20-question grounded evaluation benchmark
```
