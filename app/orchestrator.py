"""Proposal workflow facade. Agent execution is coordinated by LangGraph."""
import json
from app.graphs.proposal_graph import proposal_graph
from app.agents.research import ResearchAgent
from app.agents.writer import WriterAgent
from app.agents.quality import QualityAgent
from app.db import store
from app.services.vector_store import index

research = ResearchAgent()
writer = WriterAgent()
quality = QualityAgent()


class ProposalOrchestrator:
    def process(self, session_id, transcript):
        old = store.get_session(session_id)
        combined = ((old.get("transcript", "") + "\n\n" + transcript).strip()
                    if old else transcript)
        store.update(session_id, transcript=combined, status="intake")
        index.add_text(session_id, combined, "transcript", "unknown",
                       f"transcript_{session_id}.txt")

        result = proposal_graph.invoke({
            "session_id": session_id,
            "transcript": combined,
        })
        profile = result["profile"]
        sections = result["sections"]
        store.update(
            session_id,
            profile_json=profile.model_dump_json(),
            sections_json=json.dumps(sections, ensure_ascii=False),
            status="awaiting_approval",
            client_name=profile.company_name or "Client to confirm",
        )
        return {
            "profile": profile,
            "context": result.get("context", []),
            "outline": result.get("outline", []),
            "sections": sections,
            "qa_issues": result.get("qa_issues", []),
            "status": "awaiting_approval",
        }

    def revise(self, session_id, instruction):
        session = store.get_session(session_id)
        if not session:
            raise ValueError("Session not found")
        from app.models import ClientProfile
        from app.services.llm import llm
        if not llm.available:
            raise RuntimeError("GROQ_API_KEY is required for AI revisions")
        profile = ClientProfile.model_validate_json(session["profile_json"])
        sections = json.loads(session.get("sections_json") or "{}")
        if not sections:
            raise ValueError("No proposal draft exists yet")
        names = list(sections)
        target = llm.ask(
            "Choose exactly one section title from the supplied list that best matches "
            "the requested change. Return only the exact title.",
            json.dumps({"sections": names, "request": instruction}),
        )
        target = (target or "").strip().strip('"')
        if target not in sections:
            raise ValueError("Could not identify the section. Please mention its title.")
        hits = research.run(profile, session.get("transcript", ""))
        sections[target] = writer.revise_section(
            target, sections[target], instruction, profile,
            session.get("transcript", ""), hits,
        )
        issues = quality.run(sections, profile, session.get("transcript", ""), hits)
        store.update(session_id, sections_json=json.dumps(sections), status="awaiting_approval")
        return {"sections": sections, "changed_section": target, "qa_issues": issues}


orchestrator = ProposalOrchestrator()
