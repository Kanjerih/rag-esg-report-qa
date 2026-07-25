"""
the equivalent of "training" in a normal ML pipeline -- run this any
time the PDFs in data/raw/ change. produces data/index/chunks.json and
data/index/embeddings.npy, which the API loads at startup.

usage:
    python -m src.build_index
"""
from . import chunking, embedding, ingest


def main():
    print("loading documents...")
    documents = ingest.load_all_documents()
    print(f"loaded {len(documents)} document(s)")

    print("chunking...")
    chunks = chunking.chunk_documents(documents)
    print(f"produced {len(chunks)} chunks")

    print("embedding (this can take a minute or two on CPU)...")
    embeddings = embedding.embed_chunks(chunks)

    embedding.save_index(chunks, embeddings)
    print("done.")


if __name__ == "__main__":
    main()
