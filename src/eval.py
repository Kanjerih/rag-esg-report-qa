"""
hand-verified eval set -- I confirmed every one of these facts by
reading the raw PDF text myself before trusting the pipeline against it.
run with: python -m src.eval

NOTE: Distell's expected_keywords check the CORRECT non-answer, since
that document genuinely doesn't state a target -- confirmed by manual
search. a match here means the system is being appropriately honest,
not that it found a number.
"""
from .generation import generate_answer
from .retrieval import Retriever

EVAL_SET = [
    {"question": "What is Sasol's emissions reduction target for 2030?",
     "expected_source": "SASOL", "expected_keywords": ["30%", "2030"]},
    {"question": "What is Tongaat Hulett's emissions reduction target?",
     "expected_source": "2021ESG", "expected_keywords": ["5%", "2025"]},
    {"question": "What is Absa's carbon emissions reduction target?",
     "expected_source": "Absa", "expected_keywords": ["51%"]},
    {"question": "What is Clicks Group's carbon neutrality target?",
     "expected_source": "Clicks", "expected_keywords": ["2030"]},
    {"question": "What is Implats' emissions reduction target?",
     "expected_source": "ESG-spreads", "expected_keywords": ["30%", "2030"]},
    {"question": "What is Pick n Pay's carbon target?",
     "expected_source": "picknpay", "expected_keywords": ["net zero", "2050"]},
    {"question": "What is Distell's emissions reduction target?",
     "expected_source": "DISTELL", "expected_keywords": ["cannot", "no specific", "not"]},
]


def run_eval(retriever: Retriever, eval_set: list[dict] = EVAL_SET, top_k: int = 5) -> list[dict]:
    results = []
    for item in eval_set:
        retrieved = retriever.smart_retrieve(item["question"], top_k=top_k)
        retrieved_sources = [r["source"] for r in retrieved]
        retrieval_hit = any(item["expected_source"].lower() in s.lower() for s in retrieved_sources)

        answer = generate_answer(item["question"], retrieved)
        answer_lower = answer.lower()
        keyword_hits = [kw for kw in item["expected_keywords"] if kw.lower() in answer_lower]
        answer_hit = len(keyword_hits) == len(item["expected_keywords"])

        results.append({
            "question": item["question"],
            "retrieval_hit": retrieval_hit,
            "answer_hit": answer_hit,
            "missing_keywords": [kw for kw in item["expected_keywords"] if kw not in keyword_hits],
            "answer": answer,
        })
    return results


def print_summary(results: list[dict]) -> None:
    retrieval_pass = sum(r["retrieval_hit"] for r in results)
    answer_pass = sum(r["answer_hit"] for r in results)
    print(f"retrieval hit rate: {retrieval_pass}/{len(results)}")
    print(f"answer keyword hit rate: {answer_pass}/{len(results)}")
    print()
    for r in results:
        status = "PASS" if r["retrieval_hit"] and r["answer_hit"] else "FAIL"
        print(f"[{status}] {r['question']}")
        if not r["retrieval_hit"]:
            print("  retrieval did not find the expected source")
        if not r["answer_hit"]:
            print(f"  missing keywords in answer: {r['missing_keywords']}")


if __name__ == "__main__":
    retriever = Retriever.from_saved_index()
    results = run_eval(retriever)
    print_summary(results)
