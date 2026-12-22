"""LangGraph orchestration for the four proposal agents."""
from typing import TypedDict, Any
from langgraph.graph import StateGraph, START, END

from app.agents.intake import IntakeAgent
from app.agents.research import ResearchAgent
from app.agents.writer import WriterAgent
from app.agents.quality import QualityAgent


class ProposalState(TypedDict, total=False):
    session_id: str
    transcript: str
    profile: Any
    context: list
    outline: list
    sections: dict
    qa_issues: list


intake_agent = IntakeAgent()
research_agent = ResearchAgent()
writer_agent = WriterAgent()
quality_agent = QualityAgent()


def intake_node(state: ProposalState):
    return {"profile": intake_agent.run(state["transcript"])}


def research_node(state: ProposalState):
    return {"context": research_agent.run(state["profile"], state["transcript"])}


def outline_node(state: ProposalState):
    return {"outline": writer_agent.create_outline(state["profile"], state.get("context", []))}


def writer_node(state: ProposalState):
    return {"sections": writer_agent.write(
        state["profile"], state["transcript"], state.get("context", []), state["outline"]
    )}


def quality_node(state: ProposalState):
    return {"qa_issues": quality_agent.run(
        state["sections"], state["profile"], state["transcript"], state.get("context", [])
    )}


def build_proposal_graph():
    graph = StateGraph(ProposalState)
    graph.add_node("intake", intake_node)
    graph.add_node("research", research_node)
    graph.add_node("outline", outline_node)
    graph.add_node("writer", writer_node)
    graph.add_node("quality_audit", quality_node)
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "research")
    graph.add_edge("research", "outline")
    graph.add_edge("outline", "writer")
    graph.add_edge("writer", "quality_audit")
    graph.add_edge("quality_audit", END)
    return graph.compile()


proposal_graph = build_proposal_graph()
