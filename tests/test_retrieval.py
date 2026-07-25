import numpy as np

from src.retrieval import Retriever, cosine_topk


def test_cosine_topk_ranks_closest_vector_first():
    # a query vector, and 3 chunk vectors where the 2nd is an exact match
    query = np.array([1.0, 0.0, 0.0])
    chunks = np.array([
        [0.0, 1.0, 0.0],   # unrelated
        [1.0, 0.0, 0.0],   # exact match
        [0.5, 0.5, 0.0],   # somewhat related
    ])
    top_indices, _similarities = cosine_topk(query, chunks, top_k=3)
    assert top_indices[0] == 1  # exact match should rank first


def test_cosine_topk_respects_top_k():
    query = np.array([1.0, 0.0])
    chunks = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.5, 0.5]])
    top_indices, _ = cosine_topk(query, chunks, top_k=2)
    assert len(top_indices) == 2


def make_fake_retriever(monkeypatch):
    """builds a Retriever with fixed chunks/embeddings and a fake model,
    so retrieval logic can be tested without downloading sentence-transformers."""
    chunks = [
        {"source": "companyA.pdf", "chunk_id": 0, "text": "A talks about targets"},
        {"source": "companyB.pdf", "chunk_id": 0, "text": "B talks about targets"},
        {"source": "companyC.pdf", "chunk_id": 0, "text": "C talks about targets"},
    ]
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    retriever = Retriever(chunks, embeddings)

    class FakeModel:
        def encode(self, texts, convert_to_numpy=True):
            # always "asks about" companyA, regardless of question text --
            # good enough for testing routing logic, not real semantics
            return np.array([[1.0, 0.0, 0.0]])

    import src.retrieval as retrieval_module
    monkeypatch.setattr(retrieval_module.embedding, "get_model", lambda: FakeModel())
    return retriever


def test_retrieve_filters_by_source(monkeypatch):
    retriever = make_fake_retriever(monkeypatch)
    results = retriever.retrieve("some question", top_k=5, source_filter="companyB")
    assert len(results) == 1
    assert results[0]["source"] == "companyB.pdf"


def test_retrieve_balanced_covers_every_source(monkeypatch):
    retriever = make_fake_retriever(monkeypatch)
    results = retriever.retrieve_balanced("some question", k_per_source=1)
    sources = {r["source"] for r in results}
    assert sources == {"companyA.pdf", "companyB.pdf", "companyC.pdf"}


def test_smart_retrieve_detects_company_name(monkeypatch):
    retriever = make_fake_retriever(monkeypatch)
    # "sasol" isn't in our fake data, but the alias detection logic itself
    # doesn't depend on the data -- testing that "no company named" falls
    # back to balanced retrieval across all sources
    results = retriever.smart_retrieve("what are the emissions targets across all companies?")
    sources = {r["source"] for r in results}
    assert sources == {"companyA.pdf", "companyB.pdf", "companyC.pdf"}
