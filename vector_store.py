"""
vector_store.py
Session-isolated in-memory FAISS vector store with FastEmbed embeddings.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import faiss
import streamlit as st
from fastembed import TextEmbedding

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


@st.cache_resource
def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> TextEmbedding:
    """
    Loads and caches the lightweight FastEmbed TextEmbedding model across app sessions.
    Runs ONNX under the hood without heavy PyTorch bloat.
    """
    return TextEmbedding(model_name=model_name)


def build_vector_index(
    chunks: List[Dict[str, Any]],
    embed_model: TextEmbedding,
) -> Tuple[Optional[faiss.IndexFlatIP], List[Dict[str, Any]]]:
    """
    Builds an in-memory faiss.IndexFlatIP index for the given chunks.
    Embeddings are L2-normalized so inner product corresponds to cosine similarity.

    Args:
        chunks: List of structured chunk dictionaries.
        embed_model: Loaded FastEmbed TextEmbedding model.

    Returns:
        Tuple[Optional[faiss.IndexFlatIP], List[Dict[str, Any]]]: The FAISS index and chunks.
    """
    if not chunks:
        return None, []

    texts = [c["text"] for c in chunks]
    # FastEmbed returns a generator of numpy arrays
    embeddings = np.array(list(embed_model.embed(texts)), dtype=np.float32)

    # Normalize vectors to unit sphere so IndexFlatIP produces cosine similarity in [0.0, 1.0]
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return index, chunks


def search_index(
    index: Optional[faiss.IndexFlatIP],
    chunks: List[Dict[str, Any]],
    embed_model: TextEmbedding,
    query: str,
    top_k: int = 4,
    min_score: float = 0.30,
) -> List[Dict[str, Any]]:
    """
    Searches the in-memory index using cosine similarity.
    Filters out invalid indices and results below the min_score threshold.

    Args:
        index: In-memory faiss.IndexFlatIP instance.
        chunks: Metadata chunks corresponding to indexed vectors.
        embed_model: Loaded FastEmbed TextEmbedding model.
        query: User question string.
        top_k: Maximum number of chunks to return.
        min_score: Minimum cosine similarity score threshold (0.0 to 1.0).

    Returns:
        List[Dict[str, Any]]: Top hits with text, page, source, score, and chunk_id.
    """
    if index is None or not chunks or not query or not query.strip():
        return []

    q_clean = query.strip()
    q_emb = np.array(list(embed_model.embed([q_clean])), dtype=np.float32)
    faiss.normalize_L2(q_emb)

    k = min(max(1, top_k), len(chunks))
    scores, indices = index.search(q_emb, k)

    hits: List[Dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        # Filter invalid FAISS indices (-1 is returned when k > total vectors or empty slots)
        if idx < 0 or idx >= len(chunks):
            continue

        # Filter low-relevance matches below threshold to prevent hallucination
        if score < min_score:
            continue

        chunk = chunks[idx]
        hits.append({
            "chunk_id": chunk.get("chunk_id", int(idx)),
            "page": chunk.get("page", 1),
            "source": chunk.get("source", "document.pdf"),
            "text": chunk.get("text", ""),
            "score": float(score),
        })

    return hits


__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "load_embedding_model",
    "build_vector_index",
    "search_index",
]
