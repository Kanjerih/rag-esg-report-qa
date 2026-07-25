from src.chunking import chunk_documents, chunk_text


def test_chunk_text_respects_size():
    text = " ".join(f"word{i}" for i in range(600))
    chunks = chunk_text(text, chunk_size=250, overlap=50)
    for chunk in chunks:
        assert len(chunk.split()) <= 250


def test_chunk_text_overlap_preserves_boundary_words():
    text = " ".join(f"word{i}" for i in range(600))
    chunks = chunk_text(text, chunk_size=250, overlap=50)
    # last 50 words of chunk 0 should reappear at the start of chunk 1
    last_words_chunk0 = chunk_text_words(chunks[0])[-50:]
    first_words_chunk1 = chunk_text_words(chunks[1])[:50]
    assert last_words_chunk0 == first_words_chunk1


def chunk_text_words(chunk: str) -> list[str]:
    return chunk.split()


def test_chunk_documents_tracks_source():
    docs = {"a.pdf": "one two three four five", "b.pdf": "six seven eight nine ten"}
    chunks = chunk_documents(docs)
    sources = {c["source"] for c in chunks}
    assert sources == {"a.pdf", "b.pdf"}
    for c in chunks:
        assert "chunk_id" in c
        assert "text" in c


def test_short_document_produces_one_chunk():
    docs = {"short.pdf": "just a few words here"}
    chunks = chunk_documents(docs)
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == 0
