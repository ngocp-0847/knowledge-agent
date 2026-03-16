from __future__ import annotations

import json
from typing import Any

import redis

from src.config import settings
from src.logging import get_logger

logger = get_logger(__name__)


class ConversationMemory:
    """Redis-backed conversation session memory with TTL."""

    def __init__(self, redis_url: str | None = None, ttl: int | None = None) -> None:
        self._redis_url = redis_url or settings.redis_url
        self._ttl = ttl or settings.session_ttl
        self._client: redis.Redis | None = None

    def _get_client(self) -> redis.Redis:
        if self._client is None:
            self._client = redis.from_url(self._redis_url, decode_responses=True)
            logger.info("redis_connected")
        return self._client

    def close(self) -> None:
        if self._client:
            self._client.close()
            logger.info("redis_disconnected")

    def _session_key(self, session_id: str) -> str:
        return f"session:{session_id}"

    def get_session(self, session_id: str) -> dict[str, Any]:
        """Retrieve a conversation session."""
        client = self._get_client()
        data = client.get(self._session_key(session_id))
        if data is None:
            return {"messages": [], "metadata": {}}
        return json.loads(data)

    def save_session(self, session_id: str, session_data: dict[str, Any]) -> None:
        """Save a conversation session with TTL refresh."""
        client = self._get_client()
        client.setex(
            self._session_key(session_id),
            self._ttl,
            json.dumps(session_data, default=str),
        )
        logger.debug("session_saved", session_id=session_id)

    def add_message(
        self, session_id: str, role: str, content: str, metadata: dict[str, Any] | None = None
    ) -> None:
        """Append a message to the session history."""
        session = self.get_session(session_id)
        message: dict[str, Any] = {"role": role, "content": content}
        if metadata:
            message["metadata"] = metadata
        session["messages"].append(message)
        self.save_session(session_id, session)

    def get_messages(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        """Get conversation messages, optionally limited to last N."""
        session = self.get_session(session_id)
        messages = session.get("messages", [])
        if limit:
            return messages[-limit:]
        return messages

    def clear_session(self, session_id: str) -> None:
        """Delete a conversation session."""
        client = self._get_client()
        client.delete(self._session_key(session_id))
        logger.info("session_cleared", session_id=session_id)

    def session_exists(self, session_id: str) -> bool:
        """Check if a session exists."""
        client = self._get_client()
        return bool(client.exists(self._session_key(session_id)))
