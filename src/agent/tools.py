from __future__ import annotations

from typing import Any

from src.ingestion.chunker import TextChunker
from src.logging import get_logger
from src.storage.pgvector import VectorStore

logger = get_logger(__name__)

_chunker = TextChunker()
_store = VectorStore()


def vector_search(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search the knowledge base for documents relevant to the query.

    Args:
        query: The search query text.
        limit: Maximum number of results to return.

    Returns:
        List of matching documents with content, source, and similarity score.
    """
    embedding = _chunker.embed_text(query)
    results = _store.search(query_embedding=embedding, limit=limit)
    logger.info("tool_vector_search", query=query[:100], results=len(results))
    return results


def slack_context(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search for relevant Slack conversations.

    Args:
        query: The search query about Slack discussions.
        limit: Maximum number of results to return.

    Returns:
        List of matching Slack message chunks with context.
    """
    embedding = _chunker.embed_text(query)
    results = _store.search(query_embedding=embedding, limit=limit, source_filter="slack")
    logger.info("tool_slack_context", query=query[:100], results=len(results))
    return results


def github_context(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search for relevant GitHub content (issues, PRs, documentation).

    Args:
        query: The search query about GitHub content.
        limit: Maximum number of results to return.

    Returns:
        List of matching GitHub documents with metadata.
    """
    embedding = _chunker.embed_text(query)
    results = _store.search(query_embedding=embedding, limit=limit, source_filter="github")
    logger.info("tool_github_context", query=query[:100], results=len(results))
    return results
