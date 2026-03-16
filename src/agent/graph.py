from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from src.agent.state import AgentState
from src.agent.tools import github_context, slack_context, vector_search
from src.config import settings
from src.logging import get_logger
from src.storage.redis_memory import ConversationMemory

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a knowledgeable AI assistant with access to your organization's knowledge base.
You can search across Slack conversations, GitHub repositories (issues, PRs, documentation), and other ingested documents.

When answering questions:
1. Use the retrieved context to provide accurate, specific answers.
2. Always cite your sources - mention which Slack channel, GitHub issue/PR, or document the information came from.
3. If the context doesn't contain enough information to answer confidently, say so clearly.
4. Synthesize information from multiple sources when relevant.
5. Be concise but thorough.

Format citations as: [Source: <source type> - <title/identifier>]"""


def _build_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        temperature=0.1,
    )


def _retrieve_node(state: AgentState) -> dict[str, Any]:
    """Retrieve relevant documents from all sources."""
    query = state["query"]
    logger.info("retrieve_start", query=query[:100])

    # Search across all sources
    all_results = vector_search(query, limit=5)
    slack_results = slack_context(query, limit=3)
    github_results = github_context(query, limit=3)

    # Deduplicate by source_id
    seen: set[str] = set()
    combined: list[dict[str, Any]] = []
    for doc in all_results + slack_results + github_results:
        if doc["source_id"] not in seen:
            seen.add(doc["source_id"])
            combined.append(doc)

    # Sort by similarity (already cosine-ranked by pgvector)
    combined.sort(key=lambda d: d.get("similarity", 0), reverse=True)
    top_docs = combined[:8]

    sources = [
        {
            "source": d["source"],
            "title": d["title"],
            "source_id": d["source_id"],
            "similarity": d["similarity"],
        }
        for d in top_docs
    ]

    logger.info("retrieve_complete", total_results=len(combined), top_results=len(top_docs))
    return {"retrieved_docs": top_docs, "sources": sources}


def _synthesize_node(state: AgentState) -> dict[str, Any]:
    """Synthesize an answer from retrieved documents using the LLM."""
    query = state["query"]
    docs = state["retrieved_docs"]
    session_id = state.get("session_id", "")

    # Build context from retrieved docs
    context_parts: list[str] = []
    for i, doc in enumerate(docs, 1):
        context_parts.append(
            f"[{i}] Source: {doc['source']} | Title: {doc['title']}\n"
            f"Similarity: {doc.get('similarity', 0):.3f}\n"
            f"Content:\n{doc['content']}\n"
        )
    context_block = "\n---\n".join(context_parts)

    # Load conversation history from Redis
    memory = ConversationMemory()
    history_messages: list[Any] = []
    if session_id:
        past = memory.get_messages(session_id, limit=10)
        for msg in past:
            if msg["role"] == "user":
                history_messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                history_messages.append(AIMessage(content=msg["content"]))

    # Build the prompt
    messages: list[Any] = [SystemMessage(content=SYSTEM_PROMPT)]
    messages.extend(history_messages)
    messages.append(
        HumanMessage(
            content=(
                f"Context from knowledge base:\n\n{context_block}\n\n"
                f"---\n\nUser question: {query}\n\n"
                "Please answer based on the context above. Cite your sources."
            )
        )
    )

    llm = _build_llm()
    response = llm.invoke(messages)

    # Save to conversation memory
    if session_id:
        memory.add_message(session_id, "user", query)
        memory.add_message(
            session_id,
            "assistant",
            response.content,
            metadata={"sources": [s["source_id"] for s in state["sources"]]},
        )

    logger.info("synthesize_complete", session_id=session_id)
    return {"messages": [response]}


def _should_retrieve(state: AgentState) -> str:
    """Determine if retrieval is needed (always yes for now)."""
    return "retrieve"


def build_graph() -> StateGraph:
    """Build and compile the knowledge agent LangGraph workflow."""
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("synthesize", _synthesize_node)

    # Define flow: entry → retrieve → synthesize → end
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "synthesize")
    graph.add_edge("synthesize", END)

    return graph


def get_agent():
    """Get a compiled agent instance."""
    graph = build_graph()
    return graph.compile()


def run_query(query: str, session_id: str = "") -> dict[str, Any]:
    """Run a query through the knowledge agent and return the response."""
    agent = get_agent()

    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "retrieved_docs": [],
        "sources": [],
        "session_id": session_id,
    }

    result = agent.invoke(initial_state)

    # Extract the final AI message
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    answer = ai_messages[-1].content if ai_messages else "No answer generated."

    return {
        "answer": answer,
        "sources": result.get("sources", []),
        "session_id": session_id,
    }
