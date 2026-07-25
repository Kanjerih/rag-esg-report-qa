# ESG Ledger — Multi-Document RAG System

Retrieval-augmented Q&A over corporate ESG/sustainability reports. Ask a
question about any company's climate targets and get an answer grounded
in the actual report text, with citations back to the exact source chunk
— not answered from the model's general knowledge.

Built as the productionized version of a notebook prototype where every
design decision (chunking, balanced retrieval, company auto-detection,
the eval set) was proven out first before being moved here. See the
`docs/decisions.md`-style comments in each module for why things are
built the way they are.

## Architecture

```
src/
├── config.py       single source of truth: chunk size, model names, thresholds
├── ingest.py        PDF -> plain text
├── chunking.py       plain text -> overlapping chunks (+ a documented, deliberately
│                     NOT-fixed limitation around TOC-style noise)
├── embedding.py      chunks -> vectors, saved to / loaded from disk
├── build_index.py    the "training" step -- run this whenever data/raw/ changes
├── retrieval.py       plain / balanced / auto-routed ("smart") retrieval
├── generation.py       retrieved chunks + question -> grounded answer via Claude
├── eval.py             hand-verified test questions + accuracy check
└── api.py               FastAPI app tying it all together

tests/                unit tests using fake vectors -- no real PDFs or API key needed
frontend/index.html    static UI for GitHub Pages, calls the deployed API
```

## Local setup

```bash
python -m venv venv
source venv/bin/activate       # or venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install -r requirements-dev.txt   # for running tests/lint locally
```

Put your PDFs in `data/raw/`, then build the index:

```bash
python -m src.build_index
```

This creates `data/index/chunks.json` and `data/index/embeddings.npy`.
Re-run it any time you add/change PDFs.

Set your API key (never commit it):

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

Run the eval set to sanity-check everything works end to end:

```bash
python -m src.eval
```

Run the API locally:

```bash
uvicorn src.api:app --reload
```

Then open `http://127.0.0.1:8000/docs` for interactive API docs, or POST to
`/ask`:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Sasol'\''s emissions reduction target?"}'
```

## Tests

```bash
pytest tests/ -v
ruff check src/ tests/
```

Tests use hand-built fake vectors instead of the real embedding model, so
they run fast and don't need your PDFs or an API key — same reasoning as
the fraud-detection project's synthetic test data.

## Deploying

**API on Render:**
1. Build the index locally (`python -m src.build_index`) and commit
   `data/index/chunks.json` + `data/index/embeddings.npy` to the repo
   (raw PDFs stay out of git — see `.gitignore`).
2. Push to GitHub.
3. On Render: New → Web Service → connect this repo → Render auto-detects
   the `Dockerfile`.
4. Add `ANTHROPIC_API_KEY` as an environment variable in the Render
   dashboard (Settings → Environment) — not in the repo.
5. Deploy. Note your service URL (e.g. `https://your-app.onrender.com`).

**Frontend on GitHub Pages:**
1. Open `frontend/index.html` and change `API_BASE` to your real Render URL.
2. Enable GitHub Pages for this repo (Settings → Pages → deploy from
   the `frontend/` folder, or a `gh-pages` branch — either works for a
   single static file).
3. Your Q&A tool is live at `https://<username>.github.io/<repo>/`.

Note: Render's free tier spins down after inactivity, so the first
request after a while will be slow (~30s cold start) while it wakes up.
Worth mentioning if you're demoing this live.

## Known limitations

- **TOC/header-style chunks dilute retrieval** for facts embedded near
  document navigation elements (confirmed on Pick n Pay's report). A
  heuristic filter based on digit/punctuation ratios was tried and
  abandoned — it couldn't reliably distinguish noise from legitimate
  structured content (timelines, bullet lists). See the comment in
  `chunking.py`.
- **Flattened tables lose row/column structure** when extracted as plain
  text, which can make precise numeric lookups (e.g. "how many female
  board members in 2019") less reliable than prose-based facts.
- **No re-ranking step** — retrieval relies purely on embedding cosine
  similarity. A cross-encoder re-ranker would likely improve precision
  further but was out of scope for this iteration.
