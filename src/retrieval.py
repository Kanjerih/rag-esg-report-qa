"""
retrieval logic. keeping the pure similarity math (cosine_topk) separate
from anything that needs the actual embedding model or a live index --
that's what makes it possible to unit test the ranking logic with fake
vectors, without downloading a model or having real PDFs on hand.
"""
import numpy as np

from . import config, embedding


def cosine_topk(query_vector: np.ndarray, chunk_vectors: np.ndarray, top_k: int) -> list[int]:
    """
    pure math, no I/O -- given one query vector and a matrix of chunk
    vectors, return the indices of the top_k most similar, best first.
    separated out so this can be unit tested with made-up vectors.
    """
    q_norm = query_vector / np.linalg.norm(query_vector)
    chunk_norms = chunk_vectors / np.linalg.norm(chunk_vectors, axis=1, keepdims=True)
    similarities = chunk_norms @ q_norm
    return list(np.argsort(similarities)[::-1][:top_k]), similarities


class Retriever:
    """wraps a loaded index (chunks + embeddings) with the retrieval methods."""

    def __init__(self, chunks: list[dict], embeddings: np.ndarray):
        self.chunks = chunks
        self.embeddings = embeddings

    @classmethod
    def from_saved_index(cls):
        chunks, embeddings = embedding.load_index()
        return cls(chunks, embeddings)

    def retrieve(self, question: str, top_k: int = config.DEFAULT_TOP_K, source_filter: str | None = None) -> list[dict]:
        model = embedding.get_model()
        question_vector = model.encode([question], convert_to_numpy=True)[0]

        if source_filter is not None:
            indices = [i for i, c in enumerate(self.chunks) if source_filter.lower() in c["source"].lower()]
            if not indices:
                return []
            candidates = [self.chunks[i] for i in indices]
            candidate_vectors = self.embeddings[indices]
        else:
            candidates = self.chunks
            candidate_vectors = self.embeddings

        top_indices, similarities = cosine_topk(question_vector, candidate_vectors, top_k)

        return [
            {
                "score": float(similarities[idx]),
                "source": candidates[idx]["source"],
                "chunk_id": candidates[idx]["chunk_id"],
                "text": candidates[idx]["text"],
            }
            for idx in top_indices
        ]

    def retrieve_balanced(self, question: str, k_per_source: int = config.BALANCED_K_PER_SOURCE) -> list[dict]:
        """guarantees every source document gets a chance to contribute,
        instead of letting one verbose report crowd out the rest -- the
        fix for the comparison-question bug found during eval."""
        sources = sorted({c["source"] for c in self.chunks})
        combined = []
        for source in sources:
            combined.extend(self.retrieve(question, top_k=k_per_source, source_filter=source))
        return combined

    def smart_retrieve(self, question: str, top_k: int = config.DEFAULT_TOP_K) -> list[dict]:
        """auto-detects a named company in the question and filters to it;
        falls back to balanced cross-company retrieval otherwise."""
        question_lower = question.lower()
        detected_source = None
        for alias, source in config.COMPANY_ALIASES.items():
            if alias in question_lower:
                detected_source = source
                break

        if detected_source:
            return self.retrieve(question, top_k=top_k, source_filter=detected_source)
        return self.retrieve_balanced(question)
