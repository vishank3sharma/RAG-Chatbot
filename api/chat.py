"""Phase 8 — Chat API.

One HTTP path that runs the question flow and stores nothing on the server:

    uvicorn api.chat:app --reload

Order of work is fixed: classify first, then the fixed replies (which never
retrieve or call Groq), then retrieval, then generation. The question is never
logged or written to disk.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from generate import answer as answers
from guardrails import classify
from pipeline import retrieve, serve

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="HDFC Mutual Fund FAQ", version="1.0.0")


class ChatRequest(BaseModel):
    message: str


# --------------------------------------------------------------------------- #
# Index facts
# --------------------------------------------------------------------------- #


def backend() -> str:
    """Resolve ``RETRIEVAL_BACKEND``; ``auto`` prefers Chroma when installed."""
    if config.RETRIEVAL_BACKEND != "auto":
        return config.RETRIEVAL_BACKEND
    try:
        import chromadb  # noqa: F401
    except ImportError:
        return "numpy"
    return "chroma"


def pages_indexed() -> int:
    """Distinct page ids in the active index. Reads only; never embeds."""
    if backend() == "numpy":
        return serve.pages_indexed()
    try:
        client = retrieve.create_client()
        collection = client.get_collection(retrieve.COLLECTION_NAME)
        metadatas = collection.get(include=["metadatas"]).get("metadatas") or []
    except Exception:  # noqa: BLE001 - a missing index is reported as zero
        return 0
    return len({metadata.get("page_id") for metadata in metadatas})


def retrieve_query(message: str) -> list[dict]:
    """Use the read-only serverless index when configured, else local Chroma."""
    if backend() == "numpy":
        return serve.retrieve_query(message)
    return retrieve.retrieve_query(message)


# --------------------------------------------------------------------------- #
# Question flow
# --------------------------------------------------------------------------- #


def handle_message(message: str, pages: int | None = None) -> dict:
    """Run one question through guardrails, retrieval, and generation."""
    pages = pages_indexed() if pages is None else pages

    kind = classify(message)
    if kind in ("pii", "advice"):
        return answers.fixed_reply(kind, pages_indexed=pages)

    hits = retrieve_query(message)

    if kind == "performance":
        return answers.fixed_reply("performance", question=message, hits=hits, pages_indexed=pages)
    if retrieve.is_weak(hits):
        return answers.fixed_reply("not_found", question=message, hits=hits, pages_indexed=pages)
    return answers.generate_factual(message, hits, pages_indexed=pages)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


@app.get("/api/health")
def health() -> dict:
    return {"pages_indexed": pages_indexed()}


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict:
    message = (request.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="message must not be empty")
    return handle_message(message)


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
