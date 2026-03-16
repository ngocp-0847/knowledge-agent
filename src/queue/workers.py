from __future__ import annotations

from typing import Any

import redis
from rq import Queue

from src.config import settings
from src.logging import get_logger

logger = get_logger(__name__)


def _get_redis_connection() -> redis.Redis:
    return redis.from_url(settings.redis_url)


def _get_queue(name: str, **kwargs: Any) -> Queue:
    return Queue(name, connection=_get_redis_connection(), **kwargs)


# Queue definitions with different priorities
slack_queue = _get_queue("slack_ingestion", default_timeout=600)
github_queue = _get_queue("github_ingestion", default_timeout=900)
figma_queue = _get_queue("figma_ingestion", default_timeout=900)


# --- Job functions (executed by rq workers) ---


def slack_ingest_job(channels: list[str] | None = None) -> list[dict[str, Any]]:
    """RQ job: Ingest Slack messages from specified channels."""
    from src.ingestion.slack_ingester import SlackIngester
    from src.logging import setup_logging

    setup_logging()
    logger.info("slack_ingest_job_start", channels=channels)

    ingester = SlackIngester()
    try:
        results = ingester.ingest_all(channels)
        logger.info("slack_ingest_job_complete", results=results)
        return results
    finally:
        ingester.close()


def github_ingest_job(repos: list[str] | None = None) -> list[dict[str, Any]]:
    """RQ job: Ingest GitHub content from specified repositories."""
    from src.ingestion.github_ingester import GitHubIngester
    from src.logging import setup_logging

    setup_logging()
    logger.info("github_ingest_job_start", repos=repos)

    ingester = GitHubIngester()
    try:
        results = ingester.ingest_all(repos)
        logger.info("github_ingest_job_complete", results=results)
        return results
    finally:
        ingester.close()


def figma_ingest_job(file_keys: list[str]) -> list[dict[str, Any]]:
    """RQ job: Ingest Figma file content from specified file keys."""
    from src.ingestion.figma_ingester import FigmaIngester
    from src.logging import setup_logging

    setup_logging()
    logger.info("figma_ingest_job_start", file_keys=file_keys)

    ingester = FigmaIngester()
    try:
        results = ingester.ingest_all(file_keys)
        logger.info("figma_ingest_job_complete", results=results)
        return results
    finally:
        ingester.close()


def enqueue_slack_ingestion(channels: list[str] | None = None) -> str:
    """Enqueue a Slack ingestion job. Returns job ID."""
    job = slack_queue.enqueue(
        slack_ingest_job,
        channels,
        job_timeout=600,
        result_ttl=3600,
        description=f"Slack ingestion: {channels or 'all channels'}",
    )
    logger.info("slack_job_enqueued", job_id=job.id)
    return job.id


def enqueue_github_ingestion(repos: list[str] | None = None) -> str:
    """Enqueue a GitHub ingestion job. Returns job ID."""
    job = github_queue.enqueue(
        github_ingest_job,
        repos,
        job_timeout=900,
        result_ttl=3600,
        description=f"GitHub ingestion: {repos or 'all repos'}",
    )
    logger.info("github_job_enqueued", job_id=job.id)
    return job.id


def enqueue_figma_ingestion(file_keys: list[str]) -> str:
    """Enqueue a Figma ingestion job. Returns job ID."""
    job = figma_queue.enqueue(
        figma_ingest_job,
        file_keys,
        job_timeout=900,
        result_ttl=3600,
        description=f"Figma ingestion: {file_keys}",
    )
    logger.info("figma_job_enqueued", job_id=job.id)
    return job.id


def get_job_status(job_id: str, queue_name: str = "slack_ingestion") -> dict[str, Any]:
    """Get the status of an enqueued job."""
    from rq.job import Job

    conn = _get_redis_connection()
    try:
        job = Job.fetch(job_id, connection=conn)
        return {
            "job_id": job_id,
            "status": job.get_status(),
            "result": job.result,
            "enqueued_at": str(job.enqueued_at) if job.enqueued_at else None,
            "started_at": str(job.started_at) if job.started_at else None,
            "ended_at": str(job.ended_at) if job.ended_at else None,
            "description": job.description,
        }
    except Exception as e:
        return {"job_id": job_id, "status": "not_found", "error": str(e)}
