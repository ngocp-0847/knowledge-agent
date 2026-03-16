from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.graph import run_query
from src.config import settings
from src.logging import get_logger, setup_logging
from src.queue.workers import (
    enqueue_figma_ingestion,
    enqueue_github_ingestion,
    enqueue_slack_ingestion,
    get_job_status,
)
from src.storage.pgvector import VectorStore

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("app_starting", version="0.1.0")
    yield
    logger.info("app_shutting_down")


app = FastAPI(
    title="Knowledge Agent API",
    description="AI Personal Knowledge Agent with multi-source ingestion",
    version="0.1.0",
    lifespan=lifespan,
)


# --- Request/Response Models ---


class SlackIngestRequest(BaseModel):
    channels: list[str] | None = Field(
        default=None,
        description="Slack channels to ingest. Defaults to configured channels.",
    )


class GitHubIngestRequest(BaseModel):
    repos: list[str] | None = Field(
        default=None,
        description="GitHub repos (owner/repo format) to ingest. Defaults to configured repos.",
    )


class FigmaIngestRequest(BaseModel):
    file_keys: list[str] = Field(
        ...,
        min_length=1,
        description="Figma file keys to ingest.",
    )


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="The question to ask.")
    session_id: str | None = Field(
        default=None,
        description="Session ID for conversation continuity. Auto-generated if not provided.",
    )


class IngestResponse(BaseModel):
    job_id: str
    status: str
    message: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    session_id: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    result: Any = None
    enqueued_at: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    description: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    services: dict[str, str]


# --- Endpoints ---


@app.post("/ingest/slack", response_model=IngestResponse)
def ingest_slack(request: SlackIngestRequest) -> IngestResponse:
    """Trigger Slack batch ingestion via background queue."""
    try:
        channels = request.channels or settings.slack_channel_list
        job_id = enqueue_slack_ingestion(channels)
        logger.info("slack_ingest_triggered", channels=channels, job_id=job_id)
        return IngestResponse(
            job_id=job_id,
            status="queued",
            message=f"Slack ingestion queued for channels: {', '.join(channels)}",
        )
    except Exception as e:
        logger.error("slack_ingest_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to queue Slack ingestion: {e}")


@app.post("/ingest/github", response_model=IngestResponse)
def ingest_github(request: GitHubIngestRequest) -> IngestResponse:
    """Trigger GitHub batch ingestion via background queue."""
    try:
        repos = request.repos or settings.github_repo_list
        job_id = enqueue_github_ingestion(repos)
        logger.info("github_ingest_triggered", repos=repos, job_id=job_id)
        return IngestResponse(
            job_id=job_id,
            status="queued",
            message=f"GitHub ingestion queued for repos: {', '.join(repos)}",
        )
    except Exception as e:
        logger.error("github_ingest_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to queue GitHub ingestion: {e}")


@app.post("/ingest/figma", response_model=IngestResponse)
def ingest_figma(request: FigmaIngestRequest) -> IngestResponse:
    """Trigger Figma file ingestion via background queue."""
    try:
        job_id = enqueue_figma_ingestion(request.file_keys)
        logger.info("figma_ingest_triggered", file_keys=request.file_keys, job_id=job_id)
        return IngestResponse(
            job_id=job_id,
            status="queued",
            message=f"Figma ingestion queued for files: {', '.join(request.file_keys)}",
        )
    except Exception as e:
        logger.error("figma_ingest_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to queue Figma ingestion: {e}")


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """Query the knowledge agent with a question."""
    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = run_query(query=request.query, session_id=session_id)
        logger.info("query_completed", session_id=session_id, sources_count=len(result["sources"]))
        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            session_id=result["session_id"],
        )
    except Exception as e:
        logger.error("query_error", error=str(e), session_id=session_id)
        raise HTTPException(status_code=500, detail=f"Query failed: {e}")


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
def job_status(job_id: str) -> JobStatusResponse:
    """Check the status of an ingestion job."""
    result = get_job_status(job_id)
    return JobStatusResponse(**result)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check endpoint."""
    services: dict[str, str] = {}

    # Check PostgreSQL
    try:
        store = VectorStore()
        store.count()
        services["postgres"] = "healthy"
        store.close()
    except Exception as e:
        services["postgres"] = f"unhealthy: {e}"

    # Check Redis
    try:
        import redis

        r = redis.from_url(settings.redis_url)
        r.ping()
        services["redis"] = "healthy"
        r.close()
    except Exception as e:
        services["redis"] = f"unhealthy: {e}"

    overall = "healthy" if all(v == "healthy" for v in services.values()) else "degraded"
    return HealthResponse(status=overall, version="0.1.0", services=services)
