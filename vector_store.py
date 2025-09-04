import os
import pickle
from typing import List, Tuple, Optional

import faiss
import numpy as np


def build_faiss_index(
    chunks: List[str],
    embed_model,
    index_path: str,
    meta_path: str,
) -> Tuple[faiss.Index, List[str]]:
    """
    Encode chunks with embed_model, build a FAISS index, and save index + metadata.
    """
    embeddings = embed_model.encode(
        chunks, show_progress_bar=False, convert_to_numpy=True
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump({"chunks": chunks, "dim": dim}, f)

    return index, chunks


def load_faiss_index(
    index_path: str, meta_path: str
) -> Tuple[Optional[faiss.Index], List[str]]:
    """
    Load FAISS index and chunk metadata if present, otherwise return (None, []).
    """
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        return None, []
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return index, meta.get("chunks", [])


def embed_texts(texts: List[str], embed_model) -> np.ndarray:
    """
    Convenience wrapper to produce float32 numpy embeddings for a list of texts.
    """
    emb = embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(emb, dtype="float32")


def search_index(
    index: faiss.Index, query_emb: np.ndarray, k: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run a FAISS search. Accepts a single query embedding or batch; returns (distances, indices).
    """
    q = np.asarray(query_emb, dtype="float32")
    if q.ndim == 1:
        q = q.reshape(1, -1)
    return index.search(q, k)
