from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from src.config import settings
from src.logging import get_logger

logger = get_logger(__name__)


class VectorStore:
    """PostgreSQL + pgvector storage for document chunks with embeddings."""

    def __init__(self, database_url: str | None = None) -> None:
        self._database_url = database_url or settings.database_url
        self._conn: psycopg.Connection | None = None

    def _get_connection(self) -> psycopg.Connection:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(self._database_url, row_factory=dict_row)
            register_vector(self._conn)
            logger.info("pgvector_connected")
        return self._conn

    def close(self) -> None:
        if self._conn and not self._conn.closed:
            self._conn.close()
            logger.info("pgvector_disconnected")

    def upsert_document(
        self,
        source: str,
        source_id: str,
        title: str,
        content: str,
        embedding: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Insert or update a document chunk. Returns the document ID."""
        conn = self._get_connection()
        meta = metadata or {}
        now = datetime.now(timezone.utc)

        with conn.cursor() as cur:
            # Check if document with same source+source_id exists
            cur.execute(
                "SELECT id FROM documents WHERE source = %s AND source_id = %s",
                (source, source_id),
            )
            existing = cur.fetchone()

            if existing:
                doc_id = existing["id"]
                cur.execute(
                    """
                    UPDATE documents
                    SET title = %s, content = %s, embedding = %s, metadata = %s, updated_at = %s
                    WHERE id = %s
                    """,
                    (title, content, embedding, psycopg.types.json.Json(meta), now, doc_id),
                )
                logger.info("document_updated", doc_id=str(doc_id), source=source)
            else:
                doc_id = uuid.uuid4()
                cur.execute(
                    """
                    INSERT INTO documents (id, source, source_id, title, content, embedding, metadata, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (doc_id, source, source_id, title, content, embedding, psycopg.types.json.Json(meta), now, now),
                )
                logger.info("document_inserted", doc_id=str(doc_id), source=source)

            conn.commit()
        return str(doc_id)

    def search(
        self,
        query_embedding: list[float],
        limit: int = 5,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search for similar documents using cosine distance. Returns top-k results."""
        conn = self._get_connection()

        where_clause = ""
        params: list[Any] = [query_embedding, limit]
        if source_filter:
            where_clause = "WHERE source = %s"
            params = [query_embedding, source_filter, limit]

        query = f"""
            SELECT id, source, source_id, title, content, metadata,
                   1 - (embedding <=> %s) AS similarity
            FROM documents
            {where_clause}
            ORDER BY embedding <=> %s
            LIMIT %s
        """

        if source_filter:
            query = f"""
                SELECT id, source, source_id, title, content, metadata,
                       1 - (embedding <=> %s) AS similarity
                FROM documents
                WHERE source = %s
                ORDER BY embedding <=> %s
                LIMIT %s
            """
            params = [query_embedding, source_filter, query_embedding, limit]
        else:
            query = """
                SELECT id, source, source_id, title, content, metadata,
                       1 - (embedding <=> %s) AS similarity
                FROM documents
                ORDER BY embedding <=> %s
                LIMIT %s
            """
            params = [query_embedding, query_embedding, limit]

        with conn.cursor() as cur:
            cur.execute(query, params)
            results = cur.fetchall()

        logger.info("vector_search", results_count=len(results), source_filter=source_filter)
        return [
            {
                "id": str(row["id"]),
                "source": row["source"],
                "source_id": row["source_id"],
                "title": row["title"],
                "content": row["content"],
                "metadata": row["metadata"],
                "similarity": float(row["similarity"]),
            }
            for row in results
        ]

    def delete_by_source(self, source: str, source_id: str | None = None) -> int:
        """Delete documents by source, optionally filtering by source_id."""
        conn = self._get_connection()
        with conn.cursor() as cur:
            if source_id:
                cur.execute(
                    "DELETE FROM documents WHERE source = %s AND source_id = %s",
                    (source, source_id),
                )
            else:
                cur.execute("DELETE FROM documents WHERE source = %s", (source,))
            deleted = cur.rowcount
            conn.commit()
        logger.info("documents_deleted", count=deleted, source=source)
        return deleted

    def count(self, source: str | None = None) -> int:
        """Count documents, optionally filtered by source."""
        conn = self._get_connection()
        with conn.cursor() as cur:
            if source:
                cur.execute("SELECT COUNT(*) AS cnt FROM documents WHERE source = %s", (source,))
            else:
                cur.execute("SELECT COUNT(*) AS cnt FROM documents")
            result = cur.fetchone()
        return result["cnt"] if result else 0
