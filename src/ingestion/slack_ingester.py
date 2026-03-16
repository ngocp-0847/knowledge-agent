from __future__ import annotations

from typing import Any

from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

from src.config import settings
from src.ingestion.chunker import TextChunker
from src.logging import get_logger
from src.storage.pgvector import VectorStore

logger = get_logger(__name__)


class SlackIngester:
    """Fetches and ingests Slack messages into the vector store."""

    def __init__(self) -> None:
        self._client = WebClient(token=settings.slack_bot_token)
        self._chunker = TextChunker()
        self._store = VectorStore()

    def close(self) -> None:
        self._store.close()

    def _get_channel_id(self, channel_name: str) -> str | None:
        """Resolve channel name to ID."""
        try:
            cursor = None
            while True:
                response = self._client.conversations_list(
                    types="public_channel,private_channel",
                    limit=200,
                    cursor=cursor,
                )
                for channel in response["channels"]:
                    if channel["name"] == channel_name:
                        return channel["id"]
                cursor = response.get("response_metadata", {}).get("next_cursor")
                if not cursor:
                    break
        except SlackApiError as e:
            logger.error("slack_channel_list_error", error=str(e))
        return None

    def _fetch_messages(
        self, channel_id: str, limit: int = 1000
    ) -> list[dict[str, Any]]:
        """Fetch messages from a channel with cursor-based pagination."""
        messages: list[dict[str, Any]] = []
        cursor = None

        try:
            while len(messages) < limit:
                response = self._client.conversations_history(
                    channel=channel_id,
                    limit=min(200, limit - len(messages)),
                    cursor=cursor,
                )
                batch = response.get("messages", [])
                messages.extend(batch)

                cursor = response.get("response_metadata", {}).get("next_cursor")
                if not cursor or not batch:
                    break
        except SlackApiError as e:
            logger.error("slack_fetch_error", channel_id=channel_id, error=str(e))

        logger.info("slack_messages_fetched", channel_id=channel_id, count=len(messages))
        return messages

    def _format_message(self, message: dict[str, Any], channel_name: str) -> str:
        """Format a Slack message into readable text."""
        user = message.get("user", "unknown")
        text = message.get("text", "")
        ts = message.get("ts", "")
        return f"[#{channel_name}] <@{user}> ({ts}):\n{text}"

    def ingest_channel(self, channel_name: str) -> dict[str, Any]:
        """Ingest all messages from a single channel."""
        channel_id = self._get_channel_id(channel_name)
        if not channel_id:
            logger.warning("slack_channel_not_found", channel=channel_name)
            return {"channel": channel_name, "status": "not_found", "documents": 0}

        messages = self._fetch_messages(channel_id)
        if not messages:
            return {"channel": channel_name, "status": "empty", "documents": 0}

        # Group messages into conversation blocks (batch of 10 for context)
        doc_count = 0
        block_size = 10
        for i in range(0, len(messages), block_size):
            block = messages[i : i + block_size]
            combined_text = "\n\n".join(
                self._format_message(m, channel_name) for m in reversed(block)
            )

            chunks = self._chunker.chunk_text(combined_text)
            texts = [c.text for c in chunks]
            embeddings = self._chunker.embed_batch(texts)

            for chunk, embedding in zip(chunks, embeddings):
                source_id = f"slack:{channel_name}:block_{i}:chunk_{chunk.index}"
                self._store.upsert_document(
                    source="slack",
                    source_id=source_id,
                    title=f"Slack #{channel_name} (block {i // block_size})",
                    content=chunk.text,
                    embedding=embedding,
                    metadata={
                        "channel": channel_name,
                        "channel_id": channel_id,
                        "block_index": i // block_size,
                        "chunk_index": chunk.index,
                        "message_count": len(block),
                    },
                )
                doc_count += 1

        logger.info("slack_channel_ingested", channel=channel_name, documents=doc_count)
        return {"channel": channel_name, "status": "success", "documents": doc_count}

    def ingest_all(self, channels: list[str] | None = None) -> list[dict[str, Any]]:
        """Ingest messages from all configured channels."""
        target_channels = channels or settings.slack_channel_list
        results = []
        for channel in target_channels:
            result = self.ingest_channel(channel)
            results.append(result)
        return results
