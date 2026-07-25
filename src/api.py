"""
FastAPI wrapper around the RAG pipeline.

startup loads the pre-built index (from build_index.py) once, so every
request just does retrieval + generation, not re-embedding.

run locally with:
    uvicorn src.api:app --reload
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import config
from .generation import generate_answer
from .retrieval import Retriever

app = FastAPI(title="ESG Report RAG API")

# allows the GitHub Pages frontend (a different origin) to call this API.
# tightening allow_origins to your actual frontend URL once it's live is
# more correct than "*", but "*" is fine to get started.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_retriever = None


@app.on_event("startup")
def load_index_on_startup():
    global _retriever
    _retriever = Retriever.from_saved_index()
    print(f"index loaded: {len(_retriever.chunks)} chunks")


class AskRequest(BaseModel):
    question: str
    company: str | None = None  # optional explicit filter, e.g. "SASOL"
    top_k: int = config.DEFAULT_TOP_K


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


@app.get("/health")
def health():
    return {"status": "ok", "chunks_loaded": len(_retriever.chunks) if _retriever else 0}


@app.get("/companies")
def companies():
    """lists the distinct source documents currently indexed -- lets a
    frontend build a company dropdown without hardcoding the list."""
    if _retriever is None:
        raise HTTPException(status_code=503, detail="index not loaded yet")
    return sorted({c["source"] for c in _retriever.chunks})


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if _retriever is None:
        raise HTTPException(status_code=503, detail="index not loaded yet")

    if request.company:
        retrieved = _retriever.retrieve(request.question, top_k=request.top_k, source_filter=request.company)
    else:
        retrieved = _retriever.smart_retrieve(request.question, top_k=request.top_k)

    answer = generate_answer(request.question, retrieved)

    return AskResponse(
        answer=answer,
        sources=[{"source": c["source"], "chunk_id": c["chunk_id"], "score": c["score"]} for c in retrieved],
    )
