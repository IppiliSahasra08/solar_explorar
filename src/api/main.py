import logging
import math
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.config import get_settings
from src.llm.chain import RAGChainError, StructuredOutputError, build_rag_chain
from src.llm.provider import (
    ConfigurationError,
    UnsupportedProviderError,
    get_chat_model,
)
from src.llm.schemas import Citation, RAGChainOutput
from src.retrieval.retriever import SolarRerankingRetriever
from src.retrieval.vector_store import SolarVectorStore
from src.telemetry.logger import QUERY_LOG, log_query

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize retrieval, LLM, and LCEL RAG chain once for the app lifetime."""
    try:
        settings = get_settings()
        vector_store = SolarVectorStore(collection_name=settings.chroma_collection)
        retriever = SolarRerankingRetriever(
            vector_store=vector_store,
            settings=settings,
        )
        llm = get_chat_model(settings)
        rag_chain = build_rag_chain(retriever, llm, settings=settings)
    except (ConfigurationError, UnsupportedProviderError, ValueError) as exc:
        logger.error(
            "Application startup configuration failed (%s): %s",
            type(exc).__name__,
            exc,
        )
        raise RuntimeError(
            "RAG application initialization failed due to configuration error."
        ) from None
    except Exception as exc:  # noqa: BLE001 - sanitize startup errors to avoid leaking credentials
        logger.error(
            "Application startup failed during component initialization (%s).",
            type(exc).__name__,
        )
        raise RuntimeError("RAG application initialization failed.") from None

    app.state.settings = settings
    app.state.vector_store = vector_store
    app.state.retriever = retriever
    app.state.llm = llm
    app.state.rag_chain = rag_chain

    try:
        yield
    finally:
        for attr in ("rag_chain", "llm", "retriever", "vector_store", "settings"):
            if hasattr(app.state, attr):
                delattr(app.state, attr)


# ── App init ──
app = FastAPI(title="Solar Explorer RAG API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def _validate_non_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class SourceItem(BaseModel):
    source: str
    page: int | str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    latency_ms: float
    chunks_retrieved: int
    citations: list[Citation]
    is_answerable: bool
    provider: str
    model: str


# ── Routes ──
@app.get("/")
def root():
    return {"status": "Solar Explorer RAG API is running"}


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request) -> AskResponse:
    rag_chain = getattr(request.app.state, "rag_chain", None)
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized.")

    start = time.time()
    try:
        chain_output: RAGChainOutput = rag_chain.invoke(req.question)
    except (ValueError, TypeError) as exc:
        logger.warning("Invalid /api/ask request rejected (%s).", type(exc).__name__)
        raise HTTPException(status_code=422, detail="Invalid question input.") from None
    except StructuredOutputError:
        logger.error("Structured output parsing/validation failed during /api/ask.")
        raise HTTPException(
            status_code=502,
            detail="Model returned an invalid structured response.",
        ) from None
    except RAGChainError:
        logger.error("RAG chain execution failed during /api/ask.")
        raise HTTPException(
            status_code=502,
            detail="Upstream LLM generation failed.",
        ) from None
    except Exception as exc:  # noqa: BLE001 - sanitize unexpected failures to avoid leaking secrets
        logger.error("Unexpected failure during /api/ask (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Internal error while processing the request.",
        ) from None

    latency_ms = round((time.time() - start) * 1000, 2)
    structured = chain_output.structured_answer
    chunks = chain_output.retrieved_chunks

    try:
        log_query(req.question, structured.answer, latency_ms, len(chunks))
    except Exception as exc:  # noqa: BLE001 - telemetry failure must not fail a valid response
        logger.warning("Failed to record query telemetry (%s).", type(exc).__name__)

    sources = [
        SourceItem(
            source=str(c.get("source") or "Unknown"),
            page=c.get("page") if c.get("page") is not None else "N/A",
        )
        for c in chunks
    ]

    return AskResponse(
        answer=structured.answer,
        sources=sources,
        latency_ms=latency_ms,
        chunks_retrieved=len(chunks),
        citations=structured.citations,
        is_answerable=structured.is_answerable,
        provider=chain_output.provider,
        model=chain_output.model,
    )


app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/dashboard")
def dashboard():
    return FileResponse("frontend/index.html")

@app.get("/api/telemetry")
def get_telemetry():
    if not QUERY_LOG.exists():
        return JSONResponse({"total_queries": 0, "avg_latency_ms": 0, "avg_chunks_retrieved": 0, "recent_queries": []})
    
    df = pd.read_csv(QUERY_LOG)
    
    def clean(val):
        """Convert NaN/inf to None for JSON safety."""
        if val is None:
            return None
        try:
            if math.isnan(val) or math.isinf(val):
                return None
        except (TypeError, ValueError):
            pass
        return val
    
    # Clean each row manually
    rows = []
    for _, row in df.tail(5).iterrows():
        rows.append({
            "timestamp": str(row.get("timestamp", "")),
            "question": str(row.get("question", "")),
            "answer_length": clean(row.get("answer_length")),
            "chunks_retrieved": clean(row.get("chunks_retrieved")),
            "latency_ms": clean(row.get("latency_ms")),
        })
    
    lat = df["latency_ms"].dropna()
    chunks = df["chunks_retrieved"].dropna()
    
    return JSONResponse({
        "total_queries": len(df),
        "avg_latency_ms": round(float(lat.mean()), 2) if len(lat) else 0,
        "avg_chunks_retrieved": round(float(chunks.mean()), 2) if len(chunks) else 0,
        "recent_queries": rows
    })