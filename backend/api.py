"""
Doca - Decoupled FastAPI Backend Engine
Exposes REST and SSE endpoints for the Next.js frontend:
- Lifespan initialization: single load for SentenceTransformer, ChromaDB, and Ollama connection.
- SSE streaming: token-by-token responses with TTFT measurement.
- Strict grounding, similarity gating (tau), and administrative referrals.
- Active offline status validation.
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Enforce strictly offline execution for HuggingFace / Transformers
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from src.store import DocaVectorStore
from src.generator import DocaGenerator, SYSTEM_PROMPT
from src.offline_guard import check_offline_status
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("doca.api")

# Global instances loaded ONCE via lifespan
app_state: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager:
    Initializes DocaVectorStore and DocaGenerator once during startup.
    Zero re-instantiation per request.
    """
    logger.info("[Doca Backend] Initializing vector store & generator...")
    start_time = time.perf_counter()
    
    # 1. Initialize Vector Store & SentenceTransformer
    store = DocaVectorStore()
    
    # 2. Initialize Generator
    generator = DocaGenerator()
    
    app_state["store"] = store
    app_state["generator"] = generator
    app_state["start_time"] = time.time()
    
    elapsed = time.perf_counter() - start_time
    logger.info(f"[Doca Backend] Lifespan initialization completed in {elapsed:.2f}s")
    
    yield
    
    logger.info("[Doca Backend] Shutting down lifespan...")
    app_state.clear()


app = FastAPI(
    title="Doca University Regulatory API",
    description="Local, private, trilingual assistant for the 9th 5+5 Algerian-Tunisian Border Universities Meeting",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for Next.js frontend (default dev port 3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request & Response Models
class QueryRequest(BaseModel):
    question: str = Field(..., description="The student's regulatory question")
    language: Optional[str] = Field(None, description="Explicit language override (ara, fra, eng)")
    country: Optional[str] = Field(None, description="Country filter ('Tunisie' or 'Algérie')")
    stream: bool = Field(True, description="Whether to stream tokens via SSE")


class CitationModel(BaseModel):
    document_name: str
    page_number: int
    article_id: str
    institution: str
    country: str
    ocr: bool
    ocr_confidence: float
    ocr_warning: Optional[str] = None


class OfflineStatusResponse(BaseModel):
    is_offline: bool
    local_ollama_reachable: bool
    outbound_blocked: bool
    details: Dict[str, Any]


# Endpoints
@app.get("/api/health")
def get_health():
    """Health check endpoint showing backend status, vector store counts, and Ollama status."""
    store: DocaVectorStore = app_state.get("store")
    doc_count = store.collection.count() if store and store.collection else 0
    ollama_ok = False
    
    try:
        r = requests.get("http://127.0.0.1:11434/api/tags", timeout=1.5)
        ollama_ok = (r.status_code == 200)
    except Exception:
        ollama_ok = False
        
    return {
        "status": "online" if ollama_ok and store else "degraded",
        "doca_version": "1.0.0",
        "vector_store_documents": doc_count,
        "ollama_available": ollama_ok,
        "embedding_model": store.model_name if store else None,
        "similarity_threshold": store.similarity_threshold if store else 0.40,
        "uptime_seconds": round(time.time() - app_state.get("start_time", time.time()), 1)
    }


@app.get("/api/offline-status", response_model=OfflineStatusResponse)
def get_offline_status():
    """Verifies that the application operates in 100% offline mode with zero outbound leakage."""
    status = check_offline_status(force_recheck=True)
    return OfflineStatusResponse(
        is_offline=status.get("offline_compliant", True),
        local_ollama_reachable=status.get("local_ollama_reachable", False),
        outbound_blocked=status.get("blocked", True),
        details=status
    )


async def sse_query_generator(question: str, country: Optional[str] = None) -> AsyncGenerator[str, None]:
    """
    Streams the query execution over Server-Sent Events (SSE):
    1. Yields 'retrieval' event with citations and similarity score.
    2. If threshold is not met, yields 'refusal' with administrative redirection and ends.
    3. If threshold is met, streams generated tokens from Ollama with TTFT measurement.
    4. Yields 'done' event with final metrics.
    """
    store: DocaVectorStore = app_state["store"]
    generator: DocaGenerator = app_state["generator"]
    
    start_total = time.perf_counter()
    lang = generator._detect_query_language(question)
    
    # 1. Retrieval
    retrieval_start = time.perf_counter()
    retrieved = store.retrieve(question, top_k=3, country=country)
    retrieval_time = time.perf_counter() - retrieval_start
    
    chunks = retrieved["results"]
    best_score = retrieved.get("max_similarity", 0.0)
    threshold_met = retrieved.get("is_answerable", False)
    
    # Format citations
    _, citations, warnings = generator._format_context_and_citations(chunks, lang)
    
    # Yield initial metadata event
    yield json.dumps({
        "event": "meta",
        "language": lang,
        "best_score": round(best_score, 4),
        "threshold_met": threshold_met,
        "citations": citations,
        "warnings": warnings,
        "retrieval_time_s": round(retrieval_time, 4)
    })
    
    # 2. Strict Refusal Check
    if not threshold_met or not chunks:
        referral = generator._get_administrative_referral(question, lang)
        yield json.dumps({
            "event": "token",
            "token": referral["text"]
        })
        yield json.dumps({
            "event": "done",
            "refused": True,
            "office": referral["office"],
            "total_time_s": round(time.perf_counter() - start_total, 3)
        })
        return

    # 3. Stream from Ollama
    context_str, _, _ = generator._format_context_and_citations(chunks, lang)
    if lang == "ara":
        prompt = f"CONTEXT:\n{context_str}\n\nQUESTION:\n{question}\n\nDETAILED ANSWER (in Arabic, citing [Document, Page, Article]):"
    elif lang == "fra":
        prompt = f"CONTEXTE:\n{context_str}\n\nQUESTION:\n{question}\n\nRÉPONSE DÉTAILLÉE (en Français, avec citations [Document, Page, Article]):"
    else:
        prompt = f"CONTEXT:\n{context_str}\n\nQUESTION:\n{question}\n\nDETAILED ANSWER (in English, citing [Document, Page, Article]):"

    ollama_url = f"{generator.base_url}/api/generate"
    payload = {
        "model": generator.model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": generator.temperature,
            "top_p": 0.9,
            "num_predict": 512,
            "num_ctx": 2048
        }
    }
    
    ttft = None
    token_count = 0
    gen_start = time.perf_counter()
    
    try:
        with requests.post(ollama_url, json=payload, stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line.decode("utf-8"))
                token = data.get("response", "")
                
                if token:
                    if ttft is None:
                        ttft = time.perf_counter() - gen_start
                        yield json.dumps({
                            "event": "ttft",
                            "ttft_s": round(ttft, 3)
                        })
                    token_count += 1
                    yield json.dumps({
                        "event": "token",
                        "token": token
                    })
                
                if data.get("done", False):
                    break
    except Exception as e:
        logger.error(f"[Doca SSE] Ollama streaming error: {e}")
        yield json.dumps({
            "event": "error",
            "error": str(e)
        })
        return
        
    total_time = time.perf_counter() - start_total
    gen_time = time.perf_counter() - gen_start
    tokens_per_sec = round(token_count / gen_time, 2) if gen_time > 0 else 0.0

    yield json.dumps({
        "event": "done",
        "refused": False,
        "token_count": token_count,
        "ttft_s": round(ttft or 0.0, 3),
        "generation_time_s": round(gen_time, 3),
        "total_time_s": round(total_time, 3),
        "tokens_per_sec": tokens_per_sec
    })


@app.post("/api/query")
async def query_endpoint(req: QueryRequest):
    """
    Unified query endpoint supporting both SSE streaming (stream=True)
    and synchronous single-payload JSON response (stream=False).
    """
    if req.stream:
        async def event_generator():
            async for chunk in sse_query_generator(req.question, country=req.country):
                yield {"data": chunk}
        return EventSourceResponse(event_generator())
    else:
        generator: DocaGenerator = app_state["generator"]
        res = generator.answer_question(req.question, country=req.country)
        return res


@app.get("/api/page-snippet")
def get_page_snippet(doc: str = Query(...), page: int = Query(...)):
    """
    Generates an image snippet of a PDF page on the fly via PyMuPDF for visual grounding.
    Returns JPEG binary.
    """
    try:
        import fitz
    except ImportError:
        raise HTTPException(status_code=500, detail="PyMuPDF is not installed")
        
    docs_dir = ROOT_DIR / "data" / "docs"
    # Find matching pdf file in data/docs or subdirectories
    pdf_path = None
    for p in docs_dir.rglob("*.pdf"):
        if p.name.lower() == doc.lower():
            pdf_path = p
            break
            
    if not pdf_path or not pdf_path.exists():
        raise HTTPException(status_code=404, detail=f"Document '{doc}' not found")

    try:
        doc_fitz = fitz.open(str(pdf_path))
        if page < 1 or page > len(doc_fitz):
            raise HTTPException(status_code=400, detail=f"Page {page} out of bounds (1-{len(doc_fitz)})")
        
        pdf_page = doc_fitz[page - 1]
        # Render at 150 DPI for crisp visual preview without huge payload
        zoom = 150 / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = pdf_page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("jpeg")
        return Response(content=img_bytes, media_type="image/jpeg")
    except Exception as e:
        logger.error(f"[Doca Snippet] Failed to render page {page} of {doc}: {e}")
        raise HTTPException(status_code=500, detail=f"Rendering error: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.api:app", host="127.0.0.1", port=8000, reload=False)
