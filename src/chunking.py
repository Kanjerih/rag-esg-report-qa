"""
splits document text into overlapping chunks.

NOTE on a known limitation, deliberately NOT fixed here: table-of-contents
and header-style text (lots of stray page numbers, almost no real sentence
structure) sometimes produces chunks that dilute retrieval for facts
embedded near them -- confirmed on Pick n Pay's report during eval.
tried a heuristic filter based on digit/period ratios; abandoned it because
it couldn't reliably tell TOC noise apart from legitimate structured
content (timelines, bullet lists) without misclassifying real data. a
proper fix would need layout-aware parsing or an LLM-based classifier --
out of scope for this iteration, documented rather than silently ignored.
"""
from . import config


def chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE_WORDS,
                overlap: int = config.CHUNK_OVERLAP_WORDS) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


def chunk_documents(documents: dict[str, str]) -> list[dict]:
    """
    documents: {filename: full_text}
    returns a flat list of {"source", "chunk_id", "text"} dicts --
    every chunk remembers exactly where it came from.
    """
    all_chunks = []
    for filename, text in documents.items():
        for i, chunk in enumerate(chunk_text(text)):
            all_chunks.append({"source": filename, "chunk_id": i, "text": chunk})
    return all_chunks
