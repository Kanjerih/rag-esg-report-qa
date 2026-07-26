# ESG Ledger — Multi-Document RAG System

Retrieval-augmented Q&A over corporate ESG/sustainability reports. Ask a
question about any company's climate targets and get an answer grounded
in the actual report text, with citations back to the exact source chunk
-- not answered from the model's general knowledge.

I built this as the productionized version of a notebook prototype, where
I proved out every design decision first (chunking, balanced retrieval,
company auto-detection, the eval set) before moving any of it here. The
comments in each module explain why things are built the way they are,
including the mistakes I found along the way and what I decided to do
about each one.

**Live demo:** [kanjerih.github.io/rag-esg-report-qa](https://kanjerih.github.io/rag-esg-report-qa)
**API:** [rag-esg-report-qa.onrender.com/docs](https://rag-esg-report-qa.onrender.com/docs)

## Architecture

```
src/
├── config.py       single source of truth: chunk size, model names, thresholds
├── ingest.py        PDF -> plain text
├── chunking.py       plain text -> overlapping chunks (+ a documented, deliberately
│                     NOT-fixed limitation around TOC-style noise)
├── embedding.py      chunks -> vectors, saved to / loaded from disk
├── build_index.py    the "training" step -- I run this whenever data/raw/ changes
├── retrieval.py       plain / balanced / auto-routed ("smart") retrieval
├── generation.py       retrieved chunks + question -> grounded answer via Claude
├── eval.py             hand-verified test questions + accuracy check
└── api.py               FastAPI app tying it all together

tests/                unit tests using fake vectors -- no real PDFs or API key needed
docs/index.html        static frontend, served via GitHub Pages, calls the deployed API
```

## Local setup

```bash
python -m venv venv
source venv/bin/activate       # or venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install -r requirements-dev.txt   # for running tests/lint locally
```

Drop your PDFs in `data/raw/`, then build the index:

```bash
python -m src.build_index
```

This creates `data/index/chunks.json` and `data/index/embeddings.npy`.
I re-run this any time I add or change a PDF.

Set your API key (never commit it -- I learned this the hard way going
back and forth between Git Bash and Jupyter, where the key wasn't shared
between the two environments):

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

Run the eval set to sanity-check everything still works end to end:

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

My tests use hand-built fake vectors instead of the real embedding model,
so they run fast and don't need my PDFs or an API key -- same reasoning
as my fraud-detection project's synthetic test data.

## CI/CD

Every push to `main` runs my tests and lint first. If those pass, it
builds a Docker image, pushes it to GitHub Container Registry, and
triggers a Render deploy of that exact image. I wanted build-once,
deploy-that-artifact -- not a separate rebuild happening on the hosting
side. See `.github/workflows/ci.yml` for the actual pipeline.

## Deploying it myself (for reference)

**API on Render, backed by GHCR:**
1. Build the index locally (`python -m src.build_index`) and commit
   `data/index/chunks.json` + `data/index/embeddings.npy` to the repo
   (raw PDFs stay out of git -- see `.gitignore`).
2. Push to GitHub. My GitHub Action builds the Docker image and pushes
   it to `ghcr.io/kanjerih/rag-esg-report-qa`.
3. I made the GHCR package public (GitHub profile -> Packages ->
   package settings -> visibility) so Render can pull it without needing
   registry credentials.
4. In Render, I set the service's source to "Existing Image" pointing at
   `ghcr.io/kanjerih/rag-esg-report-qa:latest`, instead of letting Render
   build from the Dockerfile itself.
5. Added `ANTHROPIC_API_KEY` as an environment variable in Render's
   dashboard (Settings -> Environment) -- never in the repo.
6. Added a Render Deploy Hook URL as a GitHub Actions secret
   (`RENDER_DEPLOY_HOOK`), so every successful build on `main`
   automatically triggers a redeploy of the freshly-pushed image.

**Frontend on GitHub Pages:**
1. `docs/index.html` has `API_BASE` pointed at my Render URL.
2. GitHub Pages is set to deploy from `main`, folder `/docs` (this has
   to be `/docs` specifically -- Pages only supports `/` or `/docs`, not
   an arbitrary folder name, which is why this isn't called `frontend/`).

Render's free tier spins down after inactivity, so the first request
after a while is slow (~30-50s cold start) while it wakes back up --
worth knowing if you're demoing this live and it seems to hang at first.

## Known limitations

Things I found while testing this, that I'm documenting rather than
quietly ignoring or claiming are solved:

- **TOC/header-style chunks dilute retrieval** for facts sitting near
  document navigation elements. I confirmed this on Pick n Pay's report
  -- their real target ("Net zero carbon by 2050") was buried in a chunk
  full of unrelated section headings and page numbers, and didn't rank
  well for a direct question about it. I tried a heuristic filter based
  on digit/punctuation ratios to catch and drop chunks like that before
  embedding, but abandoned it -- it couldn't reliably tell TOC noise
  apart from legitimate structured content like timelines and bullet
  lists, without also misclassifying real data. See the comment in
  `chunking.py` for the full reasoning.
- **Flattened tables lose their row/column structure** when extracted as
  plain text. A precise lookup like "how many female board members in
  2019" is less reliable than a prose-based fact, since the number is
  still in the chunk but no longer tied to its row/column.
- **No re-ranking step.** Retrieval is pure embedding cosine similarity.
  A cross-encoder re-ranker would probably sharpen precision further, but
  I scoped it out of this iteration.
- **Vague questions can under-retrieve.** I noticed "what is Sasol
  emission" pulled less-specific chunks than "what is Sasol's emissions
  reduction target" -- retrieval has no way to know how specific I
  actually meant to be. When this happens, the system correctly says it
  doesn't have enough information instead of guessing, or filling the
  gap from the model's general training knowledge. I decided against
  changing that: the whole point of building this instead of just asking
  an LLM directly is that every answer is grounded in the actual report
  text, not the model's possibly outdated or generic memory. Trading some
  completeness for trustworthiness is the right call here.
- ~~Free-tier hosting memory constraints~~ -- **fixed.** My first Render
  deploy kept crashing under memory pressure the moment it loaded the
  embedding model -- `torch` pulls in a GPU/CUDA build by default even
  with no GPU available, and that alone can blow past the free tier's
  512MB RAM. Forcing the CPU-only `torch` build in the Dockerfile fixed
  it for good.
