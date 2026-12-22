"""Public Ask Anything entry point backed by LangGraph."""
from app.graphs.qa_graph import answer_with_graph


def answer_question(session_id: str, question: str) -> str:
    try:
        return answer_with_graph(session_id, question)
    except Exception as exc:
        # Keep the UI alive and return a useful deployment/debugging message.
        return f"Ask Anything could not complete: {type(exc).__name__}: {exc}"
