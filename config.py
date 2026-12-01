import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
CHROMA_PATH = os.getenv("CHROMA_PATH", "store/chroma")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EDUCATIONAL_LINK = os.getenv("EDUCATIONAL_LINK", "https://groww.in/mutual-funds")
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.35"))
COLLECTION = os.getenv("COLLECTION", "hdfc_mf_faq")
# "chroma" is the local pipeline; "numpy" is the read-only serverless backend.
RETRIEVAL_BACKEND = os.getenv("RETRIEVAL_BACKEND", "chroma")
