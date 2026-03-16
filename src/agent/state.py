from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Typed state for the knowledge agent graph."""

    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    retrieved_docs: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    session_id: str
