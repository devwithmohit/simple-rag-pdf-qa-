# Simple Document Q&A (RAG)

Minimal Retrieval-Augmented Generation (RAG) demo that answers questions from a single PDF using:
- FAISS (local vector store)
- SentenceTransformers (embeddings)
- OpenRouter → DeepSeek model (`deepseek/deepseek-r1:free`) for generation
- Streamlit UI

## Features
- PDF text extraction and cleaning
- Character-based chunking with overlap and sentence-boundary preference
- Local FAISS index for similarity search
- Streamlit app to upload PDF, build index, and ask questions
- OpenRouter integration (use DeepSeek model via `OPENROUTER_MODEL`)

## Quickstart (Windows PowerShell)
1. Create and activate venv:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r d:\RAG-Projects\01_Simple_Document_Q&A\requirements.txt
```

2. Set OpenRouter credentials (or paste into the Streamlit sidebar):
```powershell
$env:OPENROUTER_API_KEY = "sk_..."
$env:OPENROUTER_MODEL = "deepseek/deepseek-r1:free"
```

3. Run the app (from project folder):
```powershell
cd d:\RAG-Projects\01_Simple_Document_Q&A
streamlit run app.py
```

4. In the UI:
- Upload a PDF or select one from `data/`
- Click "Build / Rebuild index"
- Enter a question and click "Ask"

## Files overview
- app.py — Streamlit UI and orchestration
- pdf_processor.py — PDF extraction and chunking
- vector_store.py — FAISS index build/load and search helpers
- requirements.txt — dependencies
- data/ — store sample PDFs and generated index files (faiss_index.idx, index_meta.pkl)

## Environment variables / settings
- OPENROUTER_API_KEY — OpenRouter API key (required for generation)
- OPENROUTER_MODEL — model identifier (default: `deepseek/deepseek-r1:free`)
- Streamlit sidebar also exposes model, API key, chunk size/overlap, and top-k

## Troubleshooting
- "No PDF reader available": install `pypdf` (pip install pypdf)
- FAISS install issues on Windows: try conda
  `conda install -c pytorch faiss-cpu` or use a prebuilt wheel matching your Python
- SentenceTransformer downloads models on first run — allow time and network access
- OpenRouter 401/403: verify API key and model name

## Notes
- Index files are stored under `data/` (faiss_index.idx and index_meta.pkl)
- Keep API keys out of source control (use env vars or Streamlit secrets)
- This project is a learning/demo template — adapt embedding model, chunking strategy, and generation prompts for production use.

```<!-- filepath: d:\RAG-Projects\01_Simple_Document_Q&A\Readme.md -->

# Simple Document Q&A (RAG)

Minimal Retrieval-Augmented Generation (RAG) demo that answers questions from a single PDF using:
- FAISS (local vector store)
- SentenceTransformers (embeddings)
- OpenRouter → DeepSeek model (`deepseek/deepseek-r1:free`) for generation
- Streamlit UI

## Features
- PDF text extraction and cleaning
- Character-based chunking with overlap and sentence-boundary preference
- Local FAISS index for similarity search
- Streamlit app to upload PDF, build index, and ask questions
- OpenRouter integration (use DeepSeek model via `OPENROUTER_MODEL`)

## Quickstart (Windows PowerShell)
1. Create and activate venv:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r d:\RAG-Projects\01_Simple_Document_Q&A\requirements.txt
```

2. Set OpenRouter credentials (or paste into the Streamlit sidebar):
```powershell
$env:OPENROUTER_API_KEY = "sk_..."
$env:OPENROUTER_MODEL = "deepseek/deepseek-r1:free"
```

3. Run the app (from project folder):
```powershell
cd d:\RAG-Projects\01_Simple_Document_Q&A
streamlit run app.py
```

4. In the UI:
- Upload a PDF or select one from `data/`
- Click "Build / Rebuild index"
- Enter a question and click "Ask"

## Files overview
- app.py — Streamlit UI and orchestration
- pdf_processor.py — PDF extraction and chunking
- vector_store.py — FAISS index build/load and search helpers
- requirements.txt — dependencies
- data/ — store sample PDFs and generated index files (faiss_index.idx, index_meta.pkl)

## Environment variables / settings
- OPENROUTER_API_KEY — OpenRouter API key (required for generation)
- OPENROUTER_MODEL — model identifier (default: `deepseek/deepseek-r1:free`)
- Streamlit sidebar also exposes model, API key, chunk size/overlap, and top-k

## Troubleshooting
- "No PDF reader available": install `pypdf` (pip install pypdf)
- FAISS install issues on Windows: try conda
  `conda install -c pytorch faiss-cpu` or use a prebuilt wheel matching your Python
- SentenceTransformer downloads models on first run — allow time and network access
- OpenRouter 401/403: verify API key and model name

## Notes
- Index files are stored under `data/` (faiss_index.idx and index_meta.pkl)
- Keep API keys out of source control (use env vars or Streamlit secrets)
- This project is a learning/demo template — adapt embedding model, chunking strategy, and generation prompts for production