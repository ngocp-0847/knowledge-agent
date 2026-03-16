from __future__ import annotations

from dataclasses import dataclass

import tiktoken
from openai import OpenAI

from src.config import settings
from src.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    text: str
    index: int
    token_count: int


class TextChunker:
    """Splits text into overlapping token-based chunks and generates embeddings."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        model: str | None = None,
    ) -> None:
        self._chunk_size = chunk_size or settings.chunk_size
        self._chunk_overlap = chunk_overlap or settings.chunk_overlap
        self._model = model or settings.embedding_model
        self._encoding = tiktoken.encoding_for_model(self._model)
        self._openai = OpenAI(api_key=settings.openai_api_key)

    def chunk_text(self, text: str) -> list[Chunk]:
        """Split text into overlapping chunks based on token count."""
        tokens = self._encoding.encode(text)
        chunks: list[Chunk] = []

        if len(tokens) <= self._chunk_size:
            return [Chunk(text=text, index=0, token_count=len(tokens))]

        start = 0
        idx = 0
        while start < len(tokens):
            end = min(start + self._chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self._encoding.decode(chunk_tokens)
            chunks.append(Chunk(text=chunk_text, index=idx, token_count=len(chunk_tokens)))
            idx += 1

            if end >= len(tokens):
                break
            start = end - self._chunk_overlap

        logger.info("text_chunked", num_chunks=len(chunks), total_tokens=len(tokens))
        return chunks

    def embed_text(self, text: str) -> list[float]:
        """Generate embedding for a single text string."""
        response = self._openai.embeddings.create(
            model=self._model,
            input=text,
            dimensions=settings.embedding_dimensions,
        )
        return response.data[0].embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts."""
        if not texts:
            return []

        # OpenAI allows up to 2048 inputs per request; batch in groups
        all_embeddings: list[list[float]] = []
        batch_size = 512
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self._openai.embeddings.create(
                model=self._model,
                input=batch,
                dimensions=settings.embedding_dimensions,
            )
            all_embeddings.extend([d.embedding for d in response.data])

        logger.info("batch_embedded", count=len(all_embeddings))
        return all_embeddings
