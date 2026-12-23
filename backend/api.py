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

from src.store import DocaVectorStore, CHROMA_DIR
from src.generator import DocaGenerator, SYSTEM_PROMPT, load_config
from src.offline_guard import check_offline_status
from src.readiness import build_readiness_report, check_ollama_model, count_scoped_chunks
from src.query_safety import (
    has_uncertain_ocr_for_dates,
    immediate_response,
    deduplicate_chunks,
    ocr_uncertainty_warning,
    ocr_uncertainty_response,
    ollama_error_payload,
    refusal_response,
    select_relevant_chunks,
    select_date_scope_chunks,
)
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
    
    try:
        generator = DocaGenerator()
        app_state["store"] = generator.store
        app_state["generator"] = generator
        app_state["embedding_error"] = None
    except Exception as exc:
        logger.exception("[Doca Backend] Local embedding/index initialization failed")
        app_state["store"] = None
        app_state["generator"] = None
        app_state["embedding_error"] = str(exc)

    app_state["start_time"] = time.time()
    
    elapsed = time.perf_counter() - start_time
    logger.info(f"[Doca Backend] Lifespan initialization completed in {elapsed:.2f}s")
    
    yield
    
    logger.info("[Doca Backend] Shutting down lifespan...")
    app_state.clear()


app = FastAPI(
    title="Doca University Regulatory API",
    description="Local, private, trilingual assistant for Tunisian university regulations",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for Next.js frontend (default dev port 3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request & Response Models
class QueryRequest(BaseModel):
    question: str = Field(..., description="The student's regulatory question")
    language: Optional[str] = Field(None, description="Explicit language override (ara, fra, eng)")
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
    """Report local model and verified regulation-corpus readiness."""
    store: DocaVectorStore = app_state.get("store")
    generator: DocaGenerator = app_state.get("generator")
    config = generator.config if generator else load_config()
    doc_dir = ROOT_DIR / "data" / "docs"
    source_pdf_count = len(list(doc_dir.rglob("*.pdf"))) if doc_dir.exists() else 0
    model_name = config.get("llm", {}).get("model", "qwen2.5:7b-instruct")
    base_url = config.get("llm", {}).get("base_url", "http://127.0.0.1:11434")
    embedding_model_name = config.get("embeddings", {}).get(
        "model_name",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    ollama_status = check_ollama_model(
        base_url,
        model_name
    )
    scoped_chunk_count = (
        count_scoped_chunks(store.collection, config.get("scope", {}).get("country", "Tunisie"))
        if store and store.collection else 0
    )
    readiness = build_readiness_report(
        ollama=ollama_status,
        model_name=model_name,
        embedding_model_name=embedding_model_name,
        embedding_error=app_state.get("embedding_error"),
        source_pdf_count=source_pdf_count,
        vector_index_exists=CHROMA_DIR.exists(),
        indexed_chunks=scoped_chunk_count,
        docs_directory=doc_dir,
    )

    return {
        **readiness,
        "doca_version": "1.0.0",
        "embedding_model": embedding_model_name,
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


async def sse_query_generator(question: str) -> AsyncGenerator[str, None]:
    """
    Streams the query execution over Server-Sent Events (SSE):
    1. Yields 'meta' event with relevant citations and similarity score.
    2. If evidence is insufficient, yields a short refusal without citations and ends.
    3. If threshold is met, streams generated tokens from Ollama with TTFT measurement.
    4. Yields 'done' event with final metrics.
    """
    store: DocaVectorStore = app_state["store"]
    generator: DocaGenerator = app_state["generator"]
    
    start_total = time.perf_counter()
    lang = generator._detect_query_language(question)
    
    # 1. Retrieval
    retrieval_start = time.perf_counter()
    try:
        retrieved = store.retrieve(question, top_k=3, country=generator.country)
    except Exception:
        logger.exception("[Doca SSE] Local document retrieval failed")
        yield json.dumps({
            "event": "error",
            "code": "retrieval_error",
            "error": "Local document search failed. Check the Doca index and restart the backend.",
        })
        return
    retrieval_time = time.perf_counter() - retrieval_start

    chunks = deduplicate_chunks(select_date_scope_chunks(
        question,
        select_relevant_chunks(question, retrieved["results"]),
    ))
    best_score = retrieved.get("max_similarity", 0.0)
    threshold_met = retrieved.get("is_answerable", False) and bool(chunks)

    if not threshold_met:
        yield json.dumps({
            "event": "meta",
            "language": lang,
            "best_score": round(best_score, 4),
            "threshold_met": False,
            "source_status": "no_relevant_source",
            "citations": [],
            "warnings": [],
            "retrieval_time_s": round(retrieval_time, 4)
        })
        yield json.dumps({"event": "token", "token": refusal_response(question)})
        yield json.dumps({
            "event": "done",
            "refused": True,
            "office": None,
            "total_time_s": round(time.perf_counter() - start_total, 3)
        })
        return

    if has_uncertain_ocr_for_dates(question, chunks):
        _, citations, _ = generator._format_context_and_citations(chunks, lang)
        warnings = [ocr_uncertainty_warning(question)]
        yield json.dumps({
            "event": "meta",
            "language": lang,
            "best_score": round(best_score, 4),
            "threshold_met": True,
            "source_status": "uncertain_ocr",
            "citations": citations,
            "warnings": warnings,
            "retrieval_time_s": round(retrieval_time, 4),
        })
        yield json.dumps({"event": "token", "token": ocr_uncertainty_response(question)})
        yield json.dumps({
            "event": "done",
            "refused": True,
            "uncertain": True,
            "office": None,
            "total_time_s": round(time.perf_counter() - start_total, 3)
        })
        return

    # Format citations only after the relevance and confidence gates pass.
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
    
    # 2. Stream from Ollama
    context_str, _, _ = generator._format_context_and_citations(chunks, lang)
    if lang == "ara":
        prompt = f"CONTEXT:\n{context_str}\n\nQUESTION:\n{question}\n\nConcise answer in Arabic (one to three sentences, citing [Document, Page, Article]):"
    elif lang == "fra":
        prompt = f"CONTEXTE:\n{context_str}\n\nQUESTION:\n{question}\n\nRéponse concise en français (une à trois phrases, avec citations [Document, Page, Article]):"
    else:
        prompt = f"CONTEXT:\n{context_str}\n\nQUESTION:\n{question}\n\nConcise answer in English (one to three sentences, citing [Document, Page, Article]):"

    ollama_url = f"{generator.base_url}/api/generate"
    payload = {
        "model": generator.model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": generator.temperature,
            "top_p": 0.9,
            "num_predict": 192,
            "num_ctx": 2048
        },
        "keep_alive": "5m",
    }
    
    ttft = None
    token_count = 0
    gen_start = time.perf_counter()
    
    try:
        with requests.post(ollama_url, json=payload, stream=True, timeout=(3, 120)) as r:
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
    except requests.exceptions.RequestException as e:
        logger.error("[Doca SSE] Ollama streaming request failed: %s", type(e).__name__)
        yield json.dumps({
            "event": "meta",
            "language": lang,
            "best_score": round(best_score, 4),
            "threshold_met": False,
            "citations": [],
            "warnings": [],
            "retrieval_time_s": round(retrieval_time, 4)
        })
        yield json.dumps(ollama_error_payload(e))
        return
    except (ValueError, KeyError):
        logger.exception("[Doca SSE] Invalid Ollama response")
        yield json.dumps({
            "event": "meta",
            "language": lang,
            "best_score": round(best_score, 4),
            "threshold_met": False,
            "citations": [],
            "warnings": [],
            "retrieval_time_s": round(retrieval_time, 4)
        })
        yield json.dumps({
            "event": "error",
            "code": "ollama_invalid_response",
            "error": "Ollama returned an invalid response. Check the local model service.",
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
    direct_response = immediate_response(req.question)
    if direct_response:
        if req.stream:
            async def event_generator():
                yield {"data": json.dumps({
                    "event": "meta",
                    "language": direct_response["language"],
                    "best_score": 0.0,
                    "threshold_met": direct_response["intent"] != "clarification",
                    "citations": [],
                    "warnings": [],
                    "retrieval_time_s": 0.0,
                })}
                yield {"data": json.dumps({
                    "event": "token",
                    "token": direct_response["answer"],
                })}
                yield {"data": json.dumps({
                    "event": "done",
                    "refused": direct_response["intent"] == "clarification",
                    "conversation": direct_response["intent"] != "clarification",
                    "office": None,
                })}
            return EventSourceResponse(event_generator())
        return {
            "question": req.question,
            "answer": direct_response["answer"],
            "is_refused": direct_response["intent"] == "clarification",
            "recommended_office": None,
            "citations": [],
            "warnings": [],
            "total_latency_s": 0.0,
            "model_used": None,
        }

    readiness = get_health()
    if not readiness["ready"]:
        raise HTTPException(status_code=503, detail=readiness["issues"])

    if req.stream:
        async def event_generator():
            async for chunk in sse_query_generator(req.question):
                yield {"data": chunk}
        return EventSourceResponse(event_generator())
    else:
        generator: DocaGenerator = app_state["generator"]
        res = generator.answer_question(req.question)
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
