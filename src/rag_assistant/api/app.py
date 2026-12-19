"""FastAPI application exposing /health, /ingest, and /ask endpoints."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
import psycopg
from pydantic import BaseModel, Field

from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.generation.llm_client import LLMClient, LLMError
from rag_assistant.generation.qa import answer_question
from rag_assistant.ingestion.pipeline import ingest_directory


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    database: str


class IngestRequest(BaseModel):
    """Request payload for POST /ingest."""

    tenant_id: str = Field(..., min_length=1)
    path: str = Field(..., min_length=1)
    classification: str = "internal"
    allowed_roles: list[str] | None = None
    force: bool = False


class IngestFileItem(BaseModel):
    """Per-file ingestion outcome."""

    path: str
    status: str
    document_id: int | None = None
    chunk_count: int = 0
    error: str | None = None


class IngestResponse(BaseModel):
    """Response payload for POST /ingest."""

    tenant_id: str
    total: int
    done: int
    skipped: int
    failed: int
    results: list[IngestFileItem]


class AskRequest(BaseModel):
    """Request payload for POST /ask."""

    question: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    top_k: int = Field(default=8, ge=1, le=50)
    candidate_k: int | None = Field(default=None, ge=1, le=200)
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid"
    user_roles: list[str] | None = None
    allowed_classifications: list[str] | None = None
    abstention_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    rewrite: bool | None = None
    rerank: bool | None = None


class CitationItem(BaseModel):
    """Citation metadata returned by POST /ask."""

    chunk_id: int
    filename: str
    page: str
    page_start: int | None = None
    page_end: int | None = None
    snippet: str
    score: float


class AskResponse(BaseModel):
    """Response payload for POST /ask."""

    answer: str
    citations: list[CitationItem]
    abstained: bool
    retrieval_mode: str
    retrieved_count: int


def _format_page(page_start: int | None, page_end: int | None) -> str:
    if page_start is None:
        return "unknown"
    if page_end is None or page_start == page_end:
        return str(page_start)
    return f"{page_start}-{page_end}"


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    apply_migrations()
    yield


def create_app(llm_client: LLMClient | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="RAG Assistant API",
        version="0.1.0",
        description="Permission-aware, grounded RAG assistant over pgvector + Postgres FTS.",
        lifespan=_lifespan,
    )
    application.state.llm_client = llm_client

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        try:
            with get_connection() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        except psycopg.Error as exc:
            raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc
        return HealthResponse(status="ok", database="ok")

    @application.post("/ingest", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        target = Path(request.path)
        if not target.exists() or not target.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Directory does not exist: {request.path}",
            )
        try:
            summary = ingest_directory(
                tenant_id=request.tenant_id,
                path=target,
                force=request.force,
                classification=request.classification,
                allowed_roles=request.allowed_roles,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return IngestResponse(
            tenant_id=summary.tenant_id,
            total=summary.total,
            done=summary.done,
            skipped=summary.skipped,
            failed=summary.failed,
            results=[
                IngestFileItem(
                    path=item.path,
                    status=item.status,
                    document_id=item.document_id,
                    chunk_count=item.chunk_count,
                    error=item.error,
                )
                for item in summary.results
            ],
        )

    @application.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        try:
            response = answer_question(
                question=request.question,
                tenant_id=request.tenant_id,
                top_k=request.top_k,
                candidate_k=request.candidate_k,
                mode=request.mode,
                user_roles=request.user_roles,
                allowed_classifications=request.allowed_classifications,
                abstention_threshold=request.abstention_threshold,
                rewrite=request.rewrite,
                rerank=request.rerank,
                llm_client=application.state.llm_client,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return AskResponse(
            answer=response.answer,
            citations=[
                CitationItem(
                    chunk_id=c.chunk_id,
                    filename=c.filename,
                    page=_format_page(c.page_start, c.page_end),
                    page_start=c.page_start,
                    page_end=c.page_end,
                    snippet=c.snippet,
                    score=round(c.score, 4),
                )
                for c in response.citations
            ],
            abstained=response.abstained,
            retrieval_mode=response.retrieval_mode,
            retrieved_count=response.retrieved_count,
        )

    return application


app = create_app()