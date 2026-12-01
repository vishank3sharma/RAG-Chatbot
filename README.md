# HDFC Mutual Fund FAQ

A facts-only RAG assistant for five HDFC Mutual Fund scheme pages on Groww.
It answers from those pages alone, cites exactly one source, and refuses
personal data, investment advice, and return calculations.

**Live:** <https://rag-chatbot-fawn-kappa.vercel.app>

## What it does

- **Answers only from five allowlisted pages:** the HDFC AMC overview, Large
  Cap, Flexi Cap, ELSS Tax Saver, and Mid Cap pages on Groww.
- **Facts only:** at most three sentences, one citation link, and a
  `Last updated from sources: <date>` line.
- **No advice:** buy/sell/portfolio questions get a fixed refusal with an
  educational link. Return questions get a fixed refusal with the scheme page.
- **No PII:** PAN, Aadhaar, account numbers, OTPs, emails, and phone numbers
  are refused before retrieval or logging. The question is never persisted.

## Pipeline

```text
Groww pages -> load -> chunk -> embed -> Chroma index
                                            |
question -> guardrails -> retrieval --------+-> Groq -> validated answer
```

- `pipeline/load.py` fetches the five URLs and extracts rendered text plus a
  facts block from the page's `__NEXT_DATA__`.
- `pipeline/chunk.py` turns pages into short, citation-ready chunks.
- `pipeline/embed.py` embeds chunks with `sentence-transformers/all-MiniLM-L6-v2`
  (384 dimensions).
- `pipeline/retrieve.py` builds a persistent Chroma collection and retrieves
  chunks for a question.
- `guardrails/` detects PII and classifies intent (`pii`, `advice`,
  `performance`, `factual`).
- `generate/answer.py` calls Groq and accepts a draft only if it has 1–3
  sentences and exactly one link from the retrieved chunks.
- `api/chat.py` exposes `POST /api/chat` and `GET /api/health`, and serves the
  single-page UI in `web/`.

## Quick start

Requires Python 3.12+.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-pipeline.txt
cp .env.example .env          # add GROQ_API_KEY for generated answers
```

Build the corpus and index:

```bash
.venv/bin/python -m pipeline.load
.venv/bin/python -m pipeline.chunk
.venv/bin/python -m pipeline.embed
.venv/bin/python -m pipeline.retrieve
```

Run it:

```bash
.venv/bin/python -m uvicorn api.chat:app --reload
```

Open <http://127.0.0.1:8000>. Without a Groq key, factual questions return the
legitimate `fallback` reply (the source page, linked) instead of generated
prose.

## API

`POST /api/chat`

```json
{ "message": "What is the expense ratio of HDFC Large Cap Fund Direct Growth?" }
```

```json
{
  "kind": "factual",
  "answer": "The expense ratio is 0.99%.",
  "citation": {
    "title": "HDFC Large Cap Fund Direct Growth",
    "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
  },
  "last_updated": "2026-11-30",
  "path": {
    "pages_indexed": 5,
    "chunk_ids": ["large-cap:0"],
    "cited_url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
  }
}
```

`kind` is one of `factual`, `fallback`, `not_found`, `performance`, `advice`,
or `pii`. `GET /api/health` returns `{ "pages_indexed": 5 }` after a successful
index build.

## Tests

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
```

The suite covers loading, chunking, embedding, indexing, guardrails,
retrieval, generation validation, and the API. Network calls and the Groq
client are stubbed in tests.

## Deployment (Vercel)

The app runs on a read-only Vercel Function, so the serverless path drops both
torch and Chroma:

- `pipeline/serve.py` loads the committed `deploy/` artifacts and ranks chunks
  with numpy cosine similarity.
- Questions are encoded by a quantized ONNX export of the same
  `all-MiniLM-L6-v2` model (22 MB), so `similarity` matches the local Chroma
  index (measured within 0.004 on the example questions).
- `api/chat.py` selects the backend from `RETRIEVAL_BACKEND` (`chroma` locally,
  `numpy` on Vercel).

`vercel.json`, `pyproject.toml` (`[tool.vercel]`), and `.python-version` are
already configured. `RETRIEVAL_BACKEND=auto` (the default) selects the numpy
path on Vercel because Chroma is not installed there. Set `GROQ_API_KEY` in the
project's environment variables, then deploy. `GET /api/health` should return
`{"pages_indexed": 5}`.

The heavy local pipeline dependencies live in `requirements-pipeline.txt`;
`requirements.txt` is the small production set installed by Vercel.

## Configuration

Set these in `.env` (see `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | empty | Groq key; empty means `fallback` replies |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | chat model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | local embedding model |
| `CHROMA_PATH` | `store/chroma` | persistent index directory |
| `COLLECTION` | `hdfc_mf_faq` | Chroma collection name |
| `TOP_K` | `4` | retrieved chunks per question |
| `MIN_SIMILARITY` | `0.35` | below this, return `not_found` |
| `EDUCATIONAL_LINK` | `https://groww.in/mutual-funds` | advice refusal link |
| `RETRIEVAL_BACKEND` | `auto` | `auto` picks Chroma when installed, else numpy |

## Notes and limits

- `store/` is generated locally and gitignored, except `store/corpus.json`.
  Run the four pipeline commands to rebuild it.
- The five Groww pages do not mention capital-gains statements, so that PRD
  question is answered with `not_found`.
- Groww currently publishes no factsheet URL for these pages; return questions
  link the scheme page instead.
- The app stores no conversation history and writes no request data to disk.
