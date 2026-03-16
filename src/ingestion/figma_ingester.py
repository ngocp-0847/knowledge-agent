from __future__ import annotations

from typing import Any

import httpx

from src.config import settings
from src.ingestion.chunker import TextChunker
from src.logging import get_logger
from src.storage.pgvector import VectorStore

logger = get_logger(__name__)

FIGMA_BASE_URL = "https://api.figma.com/v1"


class FigmaIngester:
    """Fetches and ingests Figma file content (frames, components, text, comments)."""

    def __init__(self) -> None:
        self._token = settings.figma_access_token
        self._client = httpx.Client(
            base_url=FIGMA_BASE_URL,
            headers={"X-Figma-Token": self._token},
            timeout=60.0,
        )
        self._chunker = TextChunker()
        self._store = VectorStore()

    def close(self) -> None:
        self._client.close()
        self._store.close()

    def _fetch_file(self, file_key: str) -> dict[str, Any]:
        """Fetch the full Figma file structure."""
        response = self._client.get(f"/files/{file_key}")
        response.raise_for_status()
        return response.json()

    def _fetch_comments(self, file_key: str) -> list[dict[str, Any]]:
        """Fetch all comments on a Figma file."""
        response = self._client.get(f"/files/{file_key}/comments")
        response.raise_for_status()
        return response.json().get("comments", [])

    def _extract_text_nodes(self, node: dict[str, Any], path: str) -> list[str]:
        """Recursively extract text content from a node tree."""
        texts: list[str] = []
        if node.get("type") == "TEXT":
            characters = node.get("characters", "").strip()
            if characters:
                texts.append(characters)

        for child in node.get("children", []):
            child_path = f"{path} > {child.get('name', '')}"
            texts.extend(self._extract_text_nodes(child, child_path))

        return texts

    def _extract_frames(self, document: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract all frames and components from the document tree."""
        frames: list[dict[str, Any]] = []
        target_types = {"FRAME", "COMPONENT", "COMPONENT_SET"}

        def walk(node: dict[str, Any], path: str) -> None:
            node_type = node.get("type", "")
            node_name = node.get("name", "")
            current_path = f"{path} > {node_name}" if path else node_name

            if node_type in target_types:
                text_content = self._extract_text_nodes(node, current_path)
                frames.append({
                    "node_id": node.get("id", ""),
                    "name": node_name,
                    "type": node_type,
                    "description": node.get("description", ""),
                    "path": current_path,
                    "text_content": text_content,
                })

            for child in node.get("children", []):
                walk(child, current_path)

        for page in document.get("children", []):
            walk(page, page.get("name", ""))

        return frames

    def _ingest_frames(self, file_key: str, file_name: str, document: dict[str, Any]) -> int:
        """Ingest frames and components from the file."""
        frames = self._extract_frames(document)
        doc_count = 0

        for frame in frames:
            text = f"# {frame['name']}\n"
            text += f"Type: {frame['type']}\n"
            text += f"Path: {frame['path']}\n"
            if frame["description"]:
                text += f"Description: {frame['description']}\n"
            if frame["text_content"]:
                text += f"\nText content:\n" + "\n".join(frame["text_content"])

            chunks = self._chunker.chunk_text(text)
            texts = [c.text for c in chunks]
            embeddings = self._chunker.embed_batch(texts)

            node_type = frame["type"] if frame["type"] in ("FRAME", "COMPONENT") else "FRAME"
            for chunk, embedding in zip(chunks, embeddings):
                self._store.upsert_document(
                    source="figma",
                    source_id=f"figma:{file_key}:{frame['node_id']}:chunk_{chunk.index}",
                    title=f"{file_name} - {frame['name']}",
                    content=chunk.text,
                    embedding=embedding,
                    metadata={
                        "source": "figma",
                        "file_key": file_key,
                        "file_name": file_name,
                        "node_id": frame["node_id"],
                        "node_type": node_type,
                        "path": frame["path"],
                        "url": f"https://figma.com/file/{file_key}?node-id={frame['node_id']}",
                    },
                )
                doc_count += 1

        return doc_count

    def _ingest_comments(self, file_key: str, file_name: str) -> int:
        """Ingest comment threads from the file."""
        try:
            comments = self._fetch_comments(file_key)
        except httpx.HTTPStatusError as e:
            logger.warning("figma_comments_error", file_key=file_key, error=str(e))
            return 0

        # Group comments into threads by parent_id
        threads: dict[str, list[dict[str, Any]]] = {}
        for comment in comments:
            parent_id = comment.get("parent_id", comment["id"])
            threads.setdefault(parent_id, []).append(comment)

        doc_count = 0
        for thread_id, thread_comments in threads.items():
            # Sort by created_at within thread
            thread_comments.sort(key=lambda c: c.get("created_at", ""))

            text = f"# Comment Thread\n"
            for c in thread_comments:
                author = c.get("user", {}).get("handle", "unknown")
                resolved = " [RESOLVED]" if c.get("resolved_at") else ""
                text += f"\n**{author}**{resolved}:\n{c.get('message', '')}\n"

            chunks = self._chunker.chunk_text(text)
            texts = [ch.text for ch in chunks]
            embeddings = self._chunker.embed_batch(texts)

            for chunk, embedding in zip(chunks, embeddings):
                self._store.upsert_document(
                    source="figma",
                    source_id=f"figma:{file_key}:comment:{thread_id}:chunk_{chunk.index}",
                    title=f"{file_name} - Comment Thread",
                    content=chunk.text,
                    embedding=embedding,
                    metadata={
                        "source": "figma",
                        "file_key": file_key,
                        "file_name": file_name,
                        "node_id": thread_id,
                        "node_type": "COMMENT",
                        "path": "",
                        "url": f"https://figma.com/file/{file_key}",
                    },
                )
                doc_count += 1

        return doc_count

    def ingest_file(self, file_key: str) -> dict[str, Any]:
        """Ingest all content from a single Figma file."""
        try:
            file_data = self._fetch_file(file_key)
        except httpx.HTTPStatusError as e:
            logger.error("figma_file_error", file_key=file_key, error=str(e))
            return {"file_key": file_key, "status": "error", "error": str(e)}

        file_name = file_data.get("name", file_key)
        document = file_data.get("document", {})

        frame_count = self._ingest_frames(file_key, file_name, document)
        comment_count = self._ingest_comments(file_key, file_name)
        total = frame_count + comment_count

        logger.info(
            "figma_file_ingested",
            file_key=file_key,
            file_name=file_name,
            frames=frame_count,
            comments=comment_count,
            total=total,
        )
        return {
            "file_key": file_key,
            "file_name": file_name,
            "status": "success",
            "documents": {
                "frames": frame_count,
                "comments": comment_count,
                "total": total,
            },
        }

    def ingest_all(self, file_keys: list[str]) -> list[dict[str, Any]]:
        """Ingest content from multiple Figma files."""
        results = []
        for file_key in file_keys:
            result = self.ingest_file(file_key)
            results.append(result)
        return results
