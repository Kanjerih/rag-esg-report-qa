"""
turns chunks into vectors, and saves/loads that index to disk so the
API doesn't have to re-embed everything on every startup. splitting
chunks.json (the text + metadata) and embeddings.npy (the vectors)
into two files -- keeps the metadata human-readable/diffable in git,
while the vectors stay in an efficient binary format.
"""
import json

import numpy as np
from sentence_transformers import SentenceTransformer

from . import config

_model = None


def get_model() -> SentenceTransformer:
    """lazy-load the model once and reuse it -- loading it is the slow part."""
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _model


def embed_chunks(chunks: list[dict]) -> np.ndarray:
    model = get_model()
    texts = [c["text"] for c in chunks]
    return model.encode(texts, show_progress_bar=True, convert_to_numpy=True)


def save_index(chunks: list[dict], embeddings: np.ndarray) -> None:
    with open(config.CHUNKS_PATH, "w") as f:
        json.dump(chunks, f)
    np.save(config.EMBEDDINGS_PATH, embeddings)
    print(f"saved {len(chunks)} chunks -> {config.CHUNKS_PATH}")
    print(f"saved embeddings shape {embeddings.shape} -> {config.EMBEDDINGS_PATH}")


def load_index() -> tuple[list[dict], np.ndarray]:
    if not config.CHUNKS_PATH.exists() or not config.EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            "no index found -- run `python -m src.build_index` first to parse, "
            "chunk, and embed your PDFs before starting the API."
        )
    with open(config.CHUNKS_PATH) as f:
        chunks = json.load(f)
    embeddings = np.load(config.EMBEDDINGS_PATH)
    return chunks, embeddings
