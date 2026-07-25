"""
turns raw PDFs into plain text. kept deliberately dumb -- no chunking,
no cleaning beyond what pdfplumber gives me for free. if extraction
itself fails for a file, I want to know about it here, not three
steps later when a chunk mysteriously doesn't exist.
"""
from pathlib import Path

import pdfplumber

from . import config


def extract_pdf_text(pdf_path: Path) -> str:
    """extract all text from one PDF, page by page, joined with newlines."""
    with pdfplumber.open(pdf_path) as pdf:
        pages_text = [page.extract_text() or "" for page in pdf.pages]
    return "\n".join(pages_text)


def load_all_documents(data_dir: Path = config.DATA_DIR) -> dict[str, str]:
    """
    parse every PDF in data_dir. returns {filename: full_text}.
    doesn't crash the whole run if one file fails -- logs it and moves on,
    same instinct as the fraud project's CI: one bad input shouldn't take
    down the whole pipeline.
    """
    files = sorted(Path(data_dir).glob("*.pdf"))
    if not files:
        raise FileNotFoundError(
            f"no PDFs found in {data_dir} -- drop your ESG reports there before running build_index.py"
        )

    documents = {}
    for pdf_path in files:
        try:
            documents[pdf_path.name] = extract_pdf_text(pdf_path)
        except Exception as e:  # noqa: BLE001 -- pdfplumber/pdfminer can raise many undocumented exception types; one bad file shouldn't crash ingestion of the rest
            print(f"FAILED to parse {pdf_path.name}: {e}")

    return documents
