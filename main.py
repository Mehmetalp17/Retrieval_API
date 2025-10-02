import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
from typing import List, Dict
import html
import unicodedata
import re

from vector_store import VectorStore

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Paths
DATA_PATH = "data/sozluk_data.json"
INDEX_PATH = "faiss_index.bin"

# Global VectorStore
vector_store = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global vector_store
    if not os.path.exists(DATA_PATH):
        raise RuntimeError(f"{DATA_PATH} not found. Please run pdf_parser.py first to generate it.")
    vector_store = VectorStore(data_path=DATA_PATH, index_path=INDEX_PATH)
    vector_store.build_index()
    logger.info("Application started successfully")
    yield
    # Shutdown
    logger.info("Application shutting down")


app = FastAPI(
    title="Financial Dictionary Retriever API",
    description="An API to perform semantic search on a financial dictionary and retrieve relevant context.",
    lifespan=lifespan
)


# -------------------------
# Text cleanup utilities
# -------------------------

def _normalize_text(text: str) -> str:
    t = html.unescape(text or "")
    t = unicodedata.normalize("NFKC", t)
    # Remove control characters
    t = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", t)
    # Replace stray hash artifacts between letters
    t = re.sub(r"(?<=[A-Za-zÇĞİÖŞÜçğıöşü])#(?=[A-Za-zÇĞİÖŞÜçğıöşü])", "", t)
    # Fix broken spacing around diacritics
    t = re.sub(r"([A-Za-zÇĞİÖŞÜçğıöşü])\s+([çğıöşüÇĞİÖŞÜ])", r"\1\2", t)
    # Normalize whitespace
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _extract_urls(text: str) -> List[str]:
    urls = re.findall(r"https?://\S+|www\.\S+", text or "")
    # make unique while preserving order
    seen = set()
    uniq = []
    for u in urls:
        if u not in seen:
            uniq.append(u)
            seen.add(u)
    return uniq


def _clean_references(text: str) -> str:
    # Remove trailing "Bkz." segments if they overwhelm the definition
    cleaned = re.sub(r"\bBkz\.[^\.]*\.?", "", text, flags=re.IGNORECASE)
    # Remove multiple consecutive punctuation
    cleaned = re.sub(r"([,;:])\1+", r"\1", cleaned)
    return cleaned.strip()


def _tokenize(text: str) -> List[str]:
    t = (text or "").lower()
    t = re.sub(r"[^a-z0-9çğıöşü\s]", " ", t)
    return [tok for tok in t.split() if tok]


def _remove_stopwords(tokens: List[str]) -> List[str]:
    tr_stop = {
        "nedir", "nedi", "ne", "bir", "ve", "ile", "icin", "için", "mi", "mı", "mu", "mü",
        "nedir?", "nedir:", "nedir,", "nedir.", "nedir!", "nedir;"
    }
    en_stop = {"what", "is", "are", "a", "an", "the", "of", "and", "or", "to", "for"}
    return [t for t in tokens if t not in tr_stop and t not in en_stop]


def _sentences(text: str) -> List[str]:
    # Lightweight sentence splitter
    if not text:
        return []
    # First, protect URLs so we don't split inside them
    text = re.sub(r"(https?://\S+|www\.\S+)", r" \1 ", text)
    parts = re.split(r"(?<=[\.!?؛؛。])\s+|\n+", text)
    # Fallback split on semicolons if no dots
    if len(parts) == 1:
        parts = re.split(r"\s*;\s*", text)
    # Trim and drop empties
    parts = [p.strip() for p in parts if p and p.strip()]
    return parts


def _summarize(definition: str, query: str, max_sentences: int = 2, max_chars: int = 300) -> str:
    if not definition:
        return ""
    # Extract URLs before manipulation
    urls = _extract_urls(definition)
    # Normalize and clean references
    text = _normalize_text(definition)
    text = _clean_references(text)
    # Remove parenthetical blocks if they are too long (usually translations/aliases)
    text = re.sub(r"\(([^)]{60,})\)", "", text)

    sents = _sentences(text)
    if not sents:
        sents = [text]

    # Query-aware scoring: prefer sentences containing query tokens
    q_tokens = _remove_stopwords(_tokenize(query))
    def score_sentence(s: str) -> int:
        stoks = set(_tokenize(s))
        return sum(1 for t in q_tokens if t in stoks)

    sents_sorted = sorted(sents, key=lambda s: (score_sentence(s), len(s) < 200), reverse=True)
    picked: List[str] = []
    for s in sents_sorted:
        if not picked:
            picked.append(s)
        elif len(picked) < max_sentences:
            # Avoid near-duplicates
            if s not in picked and len(s) > 20:
                picked.append(s)
        if len(picked) >= max_sentences:
            break

    summary = " ".join(picked).strip()
    if len(summary) > max_chars:
        summary = summary[:max_chars].rsplit(" ", 1)[0] + " …"

    # Append references if present
    if urls:
        summary = summary.rstrip(" .") + " — References: " + ", ".join(urls[:5])
    return summary


# -------------------------
# Pydantic Models
# -------------------------

class ContextItem(BaseModel):
    term: str
    definition: str


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3
    
    @field_validator('question')
    @classmethod
    def validate_question(cls, v):
        if not v or not v.strip():
            raise ValueError('Question cannot be empty')
        if len(v) > 1000:
            raise ValueError('Question too long (max 1000 characters)')
        return v.strip()
    
    @field_validator('top_k')
    @classmethod
    def validate_top_k(cls, v):
        if v < 1 or v > 20:
            raise ValueError('top_k must be between 1 and 20')
        return v


class QueryResponse(BaseModel):
    retrieved_context: List[ContextItem]


# -------------------------
# API Endpoints
# -------------------------

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "data_available": os.path.exists(DATA_PATH),
        "index_available": os.path.exists(INDEX_PATH)
    }


@app.post("/get_context", response_model=QueryResponse, summary="Retrieve Context for a Question")
async def get_context(request: QueryRequest):
    """Retrieve relevant financial dictionary context for a given question."""
    try:
        results = vector_store.search(request.question, request.top_k)
        cleaned: List[Dict[str, str]] = []
        for r in results:
            term = _normalize_text(r.get("term", ""))
            raw_def = r.get("definition", "")
            # Summarize with query-awareness and keep references readable
            definition = _summarize(raw_def, request.question, max_sentences=2, max_chars=300)
            cleaned.append({"term": term, "definition": definition})
        
        logger.info(f"Successfully retrieved {len(cleaned)} results for query: {request.question[:50]}...")
        return {"retrieved_context": cleaned}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Search error for query '{request.question}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An internal error occurred during the search.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)