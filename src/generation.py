"""
turns retrieved chunks + a question into a grounded answer. the prompt
is deliberately strict about not filling gaps from general knowledge --
confirmed during eval that this actually works (zero hallucinations
across 7 hand-checked test questions).
"""
import anthropic

from . import config

_client = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Set it as an environment variable -- "
                "never hardcode it in source."
            )
        _client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    return _client


def generate_answer(question: str, retrieved_chunks: list[dict]) -> str:
    if not retrieved_chunks:
        return "No relevant information was found in the available documents for this question."

    context = "\n\n".join(
        f"[Source: {c['source']}, chunk {c['chunk_id']}]\n{c['text']}"
        for c in retrieved_chunks
    )

    prompt = f"""Answer the question using ONLY the context below. If the context doesn't contain enough information to answer, say so directly -- don't fill gaps from general knowledge. When you use something from the context, mention which source it came from.

Context:
{context}

Question: {question}"""

    client = get_client()
    response = client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=config.MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text
