# Project instructions

Facts-only HDFC Mutual Fund FAQ assistant. See `README.md` and the global
blueprint at `~/.config/opencode/blueprints/rag-chatbot.md`.

## Commands

- Install: `.venv/bin/pip install -r requirements-pipeline.txt`
- Build: `.venv/bin/python -m pipeline.load` → `pipeline.chunk` →
  `pipeline.embed` → `pipeline.retrieve`
- Run: `.venv/bin/python -m uvicorn api.chat:app --reload`
- Test: `.venv/bin/python -m pytest -q`
- Lint/format: `.venv/bin/python -m ruff check .` and
  `.venv/bin/python -m ruff format --check .`

## Rules

- Keep the five-URL allowlist; update `store/corpus.json` and
  `tests/test_config.py` together.
- `store/` is gitignored except `store/corpus.json`; `deploy/` is committed.
- Local backend: Chroma + torch. Vercel: numpy + ONNX (`pipeline/serve.py`).
- Answers: ≤3 sentences, one citation, date line. Never persist questions.
- Push to `main` auto-deploys on Vercel.
