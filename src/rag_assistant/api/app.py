"""FastAPI application exposing health probes, /ingest, and /ask endpoints."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import re
import time
from typing import Any, Literal
import uuid

from arq.connections import ArqRedis, RedisSettings, create_pool
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
import psycopg
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, ConfigDict, Field
import redis

from rag_assistant.api.auth import (
    Principal,
    get_current_user,
    require_admin,
    validate_jwt_config,
)
from rag_assistant.api.routes_admin import router as admin_router
from rag_assistant.api.routes_auth import router as auth_router
from rag_assistant.api.routes_documents import router as documents_router
from rag_assistant.api.routes_jobs import router as jobs_router
from rag_assistant.config import get_settings
from rag_assistant.db import apply_migrations, close_pool, get_connection, get_pool, init_pool
from rag_assistant.generation.llm_client import LLMClient, LLMError
from rag_assistant.generation.qa import answer_question
from rag_assistant.ingestion.pipeline import ingest_directory
from rag_assistant.observability.logging import configure_logging, request_id_var
from rag_assistant.observability.traces_repo import QueryTraceRecord, insert_query_trace
from rag_assistant.observability.tracing import (
    flush_tracing,
    rag_trace,
    sanitize_trace_payload,
    update_observation,
)
from rag_assistant.storage.object_store import ObjectStore, S3ObjectStore

logger = logging.getLogger("rag_assistant.api")

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_READINESS_DB_TIMEOUT_SECONDS = 2.0


class HealthResponse(BaseModel):
    """Backwards-compatible health check response."""

    status: str
    database: str


class LiveResponse(BaseModel):
    """Liveness probe response."""

    status: Literal["ok"] = "ok"


class ReadinessResponse(BaseModel):
    """Readiness probe response with per-dependency status."""

    status: Literal["ok", "degraded"]
    db: Literal["ok", "error"]
    pgvector: Literal["ok", "error"]
    redis: Literal["ok", "error"]


class IngestRequest(BaseModel):
    """Request payload for POST /api/v1/ingest (tenant derived strictly from JWT)."""

    model_config = ConfigDict(extra="forbid")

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
    """Request payload for POST /api/v1/ask (tenant/roles/classifications derived from JWT)."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=8, ge=1, le=50)
    candidate_k: int | None = Field(default=None, ge=1, le=200)
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid"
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


def _resolve_request_id(header_value: str | None) -> str:
    if header_value and _REQUEST_ID_PATTERN.match(header_value):
        return header_value
    return uuid.uuid4().hex


def _check_database() -> tuple[Literal["ok", "error"], Literal["ok", "error"]]:
    """Verify Postgres connectivity and pgvector extension presence."""
    timeout = min(get_settings().db_pool_timeout_seconds, _READINESS_DB_TIMEOUT_SECONDS)
    active_pool = get_pool()
    try:
        conn_ctx = (
            active_pool.connection(timeout=timeout)
            if active_pool is not None
            else get_connection()
        )
        with conn_ctx as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL statement_timeout = 2000")
            cur.execute("SELECT 1")
            cur.fetchone()
            cur.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            has_vector = cur.fetchone() is not None
        return ("ok", "ok" if has_vector else "error")
    except PoolTimeout as exc:
        logger.warning("Readiness DB pool exhausted", extra={"error": str(exc)})
        return ("error", "error")
    except psycopg.Error as exc:
        logger.warning("Readiness DB check failed", extra={"error": str(exc)})
        return ("error", "error")


def _check_redis(client: Any | None) -> Literal["ok", "error"]:
    """Verify Redis connectivity with PING."""
    if client is None:
        return "error"
    try:
        return "ok" if client.ping() else "error"
    except (redis.RedisError, OSError) as exc:
        logger.warning("Readiness Redis check failed", extra={"error": str(exc)})
        return "error"


@asynccontextmanager
async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.log_json)
    validate_jwt_config()
    apply_migrations()

    owns_redis = False
    try:
        pool = init_pool(
            database_url=settings.database_url,
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
            timeout=settings.db_pool_timeout_seconds,
        )
        application.state.db_pool = pool

        if application.state.redis_client is None:
            application.state.redis_client = redis.Redis.from_url(
                settings.redis_url,
                socket_connect_timeout=settings.redis_health_timeout_seconds,
                socket_timeout=settings.redis_health_timeout_seconds,
            )
            owns_redis = True

        if application.state.object_store is None and settings.storage_backend == "s3":
            application.state.object_store = S3ObjectStore.from_settings(settings)

        owns_arq = False
        if application.state.job_enqueuer is None:
            redis_settings = RedisSettings.from_dsn(settings.redis_url)
            arq_lock = asyncio.Lock()

            async def _default_enqueue(job_id: str, force: bool) -> None:
                arq_pool: ArqRedis | None = application.state.arq_pool
                if arq_pool is None:
                    async with arq_lock:
                        arq_pool = application.state.arq_pool
                        if arq_pool is None:
                            arq_pool = await create_pool(redis_settings)
                            application.state.arq_pool = arq_pool
                await arq_pool.enqueue_job(
                    "process_document_job",
                    job_id,
                    force,
                    _job_id=job_id,
                )

            application.state.job_enqueuer = _default_enqueue
            owns_arq = True

        logger.info(
            "application_started",
            extra={
                "db_pool_min_size": settings.db_pool_min_size,
                "db_pool_max_size": settings.db_pool_max_size,
            },
        )
        yield
    finally:
        flush_tracing()
        if owns_arq and application.state.arq_pool is not None:
            await application.state.arq_pool.aclose()
            application.state.arq_pool = None
        if owns_arq:
            application.state.job_enqueuer = None
        close_pool()
        application.state.db_pool = None
        if owns_redis and application.state.redis_client is not None:
            application.state.redis_client.close()
            application.state.redis_client = None
        logger.info("application_stopped")


def create_app(
    llm_client: LLMClient | None = None,
    redis_client: Any | None = None,
    object_store: ObjectStore | None = None,
    job_enqueuer: Callable[[str, bool], Any] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="RAG Assistant API",
        version="0.1.0",
        description="Permission-aware, grounded RAG assistant over pgvector + Postgres FTS.",
        lifespan=_lifespan,
    )
    application.state.llm_client = llm_client
    application.state.redis_client = redis_client
    application.state.object_store = object_store
    application.state.job_enqueuer = job_enqueuer
    application.state.arq_pool = None
    application.state.db_pool = None

    @application.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = _resolve_request_id(request.headers.get("X-Request-ID"))
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception:
            logger.exception(
                "unhandled_request_error",
                extra={"method": request.method, "path": request.url.path},
            )
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": request_id},
                headers={"X-Request-ID": request_id},
            )
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.info(
                "http_request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )
            request_id_var.reset(token)

    @application.get("/health/live", response_model=LiveResponse)
    def health_live() -> LiveResponse:
        return LiveResponse(status="ok")

    @application.get(
        "/health/ready",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse}},
    )
    def health_ready() -> Response:
        db_status, pgvector_status = _check_database()
        redis_status = _check_redis(application.state.redis_client)
        is_ready = db_status == "ok" and pgvector_status == "ok" and redis_status == "ok"
        payload = ReadinessResponse(
            status="ok" if is_ready else "degraded",
            db=db_status,
            pgvector=pgvector_status,
            redis=redis_status,
        )
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content=payload.model_dump(),
        )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        db_status, _ = _check_database()
        if db_status != "ok":
            raise HTTPException(status_code=503, detail="Database unavailable")
        return HealthResponse(status="ok", database="ok")

    application.include_router(auth_router)
    application.include_router(documents_router)
    application.include_router(jobs_router)
    application.include_router(admin_router)

    # Interim local-path ingest endpoint; replaced by S3/MinIO presigned uploads in Step 1.3.
    @application.post("/api/v1/ingest", response_model=IngestResponse)
    @application.post("/ingest", response_model=IngestResponse, deprecated=True)
    def ingest(
        request: IngestRequest,
        current_admin: Principal = Depends(require_admin),
    ) -> IngestResponse:
        target = Path(request.path)
        if not target.exists() or not target.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Directory does not exist: {request.path}",
            )
        try:
            summary = ingest_directory(
                tenant_id=current_admin.tenant_id,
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

    @application.post("/api/v1/ask", response_model=AskResponse)
    @application.post("/ask", response_model=AskResponse, deprecated=True)
    def ask(
        request: AskRequest,
        current_user: Principal = Depends(get_current_user),
    ) -> AskResponse:
        trace_id = str(uuid.uuid4())
        req_id = request_id_var.get()
        start = time.perf_counter()
        with rag_trace(
            trace_id=trace_id,
            tenant_id=current_user.tenant_id,
            user_id=current_user.user_id,
            retrieval_mode=request.mode,
            question=request.question,
        ) as root_obs:
            try:
                response = answer_question(
                    question=request.question,
                    tenant_id=current_user.tenant_id,
                    top_k=request.top_k,
                    candidate_k=request.candidate_k,
                    mode=request.mode,
                    user_roles=list(current_user.roles),
                    allowed_classifications=list(current_user.allowed_classifications),
                    abstention_threshold=request.abstention_threshold,
                    rewrite=request.rewrite,
                    rerank=request.rerank,
                    llm_client=application.state.llm_client,
                )
            except ValueError as exc:
                update_observation(root_obs, metadata={"error_message": str(exc)})
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except LLMError as exc:
                total_ms = round((time.perf_counter() - start) * 1000, 2)
                insert_query_trace(
                    QueryTraceRecord(
                        trace_id=trace_id,
                        request_id=req_id,
                        tenant_id=current_user.tenant_id,
                        user_id=current_user.user_id,
                        retrieval_mode=request.mode,
                        question_text=request.question,
                        abstained=False,
                        latencies_ms={"total_ms": total_ms},
                        error_message=str(exc),
                    )
                )
                update_observation(
                    root_obs,
                    metadata={"error_message": str(exc), "latencies_ms": {"total_ms": total_ms}},
                )
                raise HTTPException(status_code=502, detail=str(exc)) from exc

            llm_meta = response.llm_result
            retrieved_ids = [c.chunk_id for c in response.retrieved_chunks]
            invalid_ids = list(response.invalid_citation_ids)
            insert_query_trace(
                QueryTraceRecord(
                    trace_id=trace_id,
                    request_id=req_id,
                    tenant_id=current_user.tenant_id,
                    user_id=current_user.user_id,
                    retrieval_mode=response.retrieval_mode,
                    question_text=request.question,
                    rewritten_query=response.rewritten_query,
                    top_vector_score=response.top_vector_score,
                    retrieved_chunk_ids=retrieved_ids,
                    invalid_citation_ids=invalid_ids,
                    abstained=response.abstained,
                    abstention_reason=response.abstention_reason,
                    prompt_tokens=llm_meta.prompt_tokens if llm_meta else None,
                    completion_tokens=llm_meta.completion_tokens if llm_meta else None,
                    total_tokens=llm_meta.total_tokens if llm_meta else None,
                    llm_provider=llm_meta.provider if llm_meta else None,
                    llm_model=llm_meta.model if llm_meta else None,
                    latencies_ms=response.latencies_ms,
                )
            )
            update_observation(
                root_obs,
                output=sanitize_trace_payload(question=None, answer=response.answer)["output"],
                metadata={
                    "trace_id": trace_id,
                    "request_id": req_id,
                    "tenant_id": current_user.tenant_id,
                    "retrieval_mode": response.retrieval_mode,
                    "abstained": response.abstained,
                    "abstention_reason": response.abstention_reason,
                    "top_vector_score": response.top_vector_score,
                    "retrieved_chunk_ids": retrieved_ids,
                    "invalid_citation_ids": invalid_ids,
                    "latencies_ms": response.latencies_ms,
                    "llm_provider": llm_meta.provider if llm_meta else None,
                    "llm_model": llm_meta.model if llm_meta else None,
                },
            )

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
