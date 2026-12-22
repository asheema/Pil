
"""Session-scoped LangGraph tool-calling workflow for Ask Anything."""

import json
import sqlite3
from pathlib import Path

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import settings
from app.db import store
from app.services.vector_store import index


_CHECKPOINT_PATH = Path(settings.database_path).with_name(
    "proposalpilot_langgraph.sqlite"
)
_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

_CHECKPOINT_CONNECTION = sqlite3.connect(
    str(_CHECKPOINT_PATH),
    check_same_thread=False
)

_CHECKPOINTER = SqliteSaver(_CHECKPOINT_CONNECTION)
_CHECKPOINTER.setup()


def _make_tools(session_id: str):

    @tool(
        "search_client_transcript",
        description="Search the uploaded discovery transcript for relevant evidence."
    )
    def search_client_transcript(question: str) -> str:
        """Search the project's uploaded discovery transcript."""

        hits = index.search(
            question,
            source_type="transcript",
            top_k=3,
            doc_id=session_id
        )

        if not hits:
            return (
                "No matching evidence was found in this project's transcript."
            )

        results = []
        remaining = 3600

        for hit in hits:
            excerpt = str(hit.get("text", ""))[
                :min(1200, remaining)
            ]

            if excerpt:
                results.append({
                    "excerpt": excerpt,
                    "distance": hit.get("distance"),
                    "source": hit.get("metadata", {}).get(
                        "filename", "transcript"
                    )
                })

                remaining -= len(excerpt)

            if remaining <= 0:
                break

        return json.dumps(results, ensure_ascii=False)

    @tool(
        "get_saved_client_profile",
        description="Retrieve the structured client profile saved for this project."
    )
    def get_saved_client_profile() -> str:
        """Retrieve the saved client profile."""

        session = store.get_session(session_id)

        if not session:
            return "No saved client profile was found for this project."

        return session.get("profile_json") or "{}"

    return [
        search_client_transcript,
        get_saved_client_profile
    ]


def _build_graph(session_id: str):

    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured in Streamlit secrets."
        )

    tools = _make_tools(session_id)

    model = ChatOpenAI(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        base_url="https://api.groq.com/openai/v1",
        temperature=0.1,
    ).bind_tools(tools)

    system_message = SystemMessage(content=(
        "You are ProposalPilot's client intelligence assistant. "
        "Answer using only the current project's uploaded discovery "
        "transcript and saved client profile. "
        "Use the tools to retrieve evidence before answering factual "
        "questions. Never invent facts. If the transcript does not "
        "specify something, say so. "
        "Do not use knowledge from other projects."
    ))

    def call_model(state: MessagesState):

        messages = state["messages"][-6:]

        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [system_message] + messages

        response = model.invoke(messages)

        return {"messages": [response]}

    builder = StateGraph(MessagesState)

    builder.add_node("assistant", call_model)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "assistant")

    builder.add_conditional_edges(
        "assistant",
        tools_condition,
        {
            "tools": "tools",
            END: END
        }
    )

    builder.add_edge("tools", "assistant")

    return builder.compile(checkpointer=_CHECKPOINTER)


def answer_with_graph(session_id: str, question: str) -> str:

    session = store.get_session(session_id)

    if not session:
        return (
            "I could not find the saved project session. "
            "Upload a transcript first."
        )

    if not question or not question.strip():
        return "Please enter a question."

    graph = _build_graph(session_id)

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content=question.strip())
            ]
        },
        {
            "configurable": {
                "thread_id": f"proposalpilot-qa-{session_id}"
            }
        },
    )

    message = result["messages"][-1]
    content = getattr(message, "content", "")

    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "") if isinstance(item, dict)
            else str(item)
            for item in content
        )

    return (
        str(content).strip()
        or "No evidence-backed answer was generated."
    )
