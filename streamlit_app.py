import os, json, sys
from pathlib import Path
import streamlit as st

for key in ("GROQ_API_KEY", "GROQ_MODEL", "DATABASE_PATH",
            "CHROMA_PATH", "PROPOSAL_SEED_DIR", "OUTPUT_DIR",
            "SLACK_BOT_TOKEN", "SLACK_APP_TOKEN",
            "SLACK_SIGNING_SECRET"):
    try:
        if key in st.secrets and st.secrets[key] is not None:
            os.environ[key] = str(st.secrets[key])
    except Exception:
        pass

BASE = Path(__file__).resolve().parent
# Support both layouts: repository root contains app/, or the project is nested
# one directory below the repository root (a common GitHub upload mistake).
if not (BASE / "app" / "__init__.py").exists() and (BASE / "proposal_agent" / "app" / "__init__.py").exists():
    BASE = BASE / "proposal_agent"
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
os.environ.setdefault("DATABASE_PATH", str(BASE/"storage"/"proposals.db"))
os.environ.setdefault("CHROMA_PATH", str(BASE/"storage"/"chroma"))
os.environ.setdefault("PROPOSAL_SEED_DIR", str(BASE/"data"/"proposals"))
os.environ.setdefault("OUTPUT_DIR", str(BASE/"storage"/"generated"))
for folder in ("storage", "data/proposals"):
    (BASE/folder).mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="ProposalPilot | Agentic Proposal Studio", page_icon="✦", layout="wide")

@st.cache_resource(show_spinner="Loading agents and semantic search…")
def load_system():
    from app.orchestrator import orchestrator
    from app.db import store
    from app.services.vector_store import index
    from app.services.docx import docx_service
    from app.services.llm import llm
    return orchestrator, store, index, docx_service, llm

def read_upload(upload):
    raw, name = upload.getvalue(), upload.name.lower()
    if name.endswith((".txt", ".md")):
        return raw.decode("utf-8", errors="replace")
    if name.endswith(".docx"):
        import io
        from docx import Document
        return "\n".join(p.text for p in Document(io.BytesIO(raw)).paragraphs if p.text.strip())
    if name.endswith(".pdf"):
        import io
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages)
    raise ValueError("Use a TXT, MD, DOCX or text-based PDF file.")

def build_doc(session_id, sections, issues, store, docx_service):
    session = store.get_session(session_id)
    path = docx_service.build(session_id, (session or {}).get("client_name") or "Client to confirm", sections, issues)
    store.update(session_id, latest_docx=path)
    return path

def main():
    st.markdown("""
    <style>
    .block-container{padding-top:1.8rem;max-width:1280px}
    .hero{padding:1.45rem 1.7rem;border-radius:16px;background:linear-gradient(115deg,#10243b,#17608a);color:white;margin-bottom:1rem}
    .hero h1{color:white;margin:0;font-size:2.2rem}.hero p{color:#d8eafa;margin:.4rem 0 0}
    div[data-testid="stMetric"]{background:#f1f5f9;padding:12px;border-radius:12px}
    </style>
    <div class="hero"><h1>✦ ProposalPilot</h1><p>Agentic proposal automation · Semantic research · Evidence-aware drafting</p></div>
    """, unsafe_allow_html=True)
    with st.sidebar:
        st.title("Workspace")
        st.caption("Consultant AI proposal workbench")
        st.markdown("**Agent pipeline**")
        for name, desc in [("01 · Intake","Facts, evidence and unknowns"),("02 · Research","Meaning-based proposal retrieval"),("03 · Writer","Tailored proposal composition"),("04 · QA Auditor","Unsupported-claim checks")]:
            st.markdown(f"**{name}**  \n<small>{desc}</small>", unsafe_allow_html=True)
        st.divider()
        st.subheader("Resume project")
        resume = st.text_input("Session ID", placeholder="Paste a saved project ID")
        if st.button("Load project", use_container_width=True):
            from app.db import store as db
            if resume.strip() and db.get_session(resume.strip()):
                st.session_state["proposal_session_id"] = resume.strip()
                st.rerun()
            else:
                st.error("Project ID not found.")

    try:
        orchestrator, store, index, docx_service, llm = load_system()
    except Exception as exc:
        st.error("Agent services could not start. Check dependencies and deployment logs.")
        st.exception(exc)
        st.stop()
    if not llm.available:
        st.warning("Add GROQ_API_KEY under Streamlit → App settings → Secrets for AI extraction, proposal writing, Q&A and revisions. Without it, only conservative fallback behavior is available.")

    sid = st.session_state.get("proposal_session_id")
    session = store.get_session(sid) if sid else None
    if not session:
        st.info("Upload a discovery-call transcript to start. Copy the project ID after generation to resume it later.")
        st.subheader("1 · Discovery transcript")
        transcript_file = st.file_uploader("Upload transcript", type=["txt","md","docx","pdf"])
        if transcript_file:
            try:
                transcript = read_upload(transcript_file)
                if not transcript.strip():
                    st.error("No readable text found.")
                else:
                    with st.expander("Preview transcript"):
                        st.text(transcript[:12000])
                    if st.button("Run four-agent workflow", type="primary", use_container_width=True):
                        with st.status("Running multi-agent workflow…", expanded=True) as status:
                            sid = store.create_session("streamlit_user","streamlit")
                            st.write("Intake Agent · extracting client facts and evidence")
                            result = orchestrator.process(sid, transcript)
                            st.write(f"Research Agent · retrieved {len(result.get('context',[]))} semantic reference chunks")
                            st.write("Writer Agent · drafting tailored proposal sections")
                            st.write("QA Auditor · reviewing gaps and unsupported claims")
                            path = build_doc(sid,result["sections"],result.get("qa_issues",[]),store,docx_service)
                            st.session_state["proposal_session_id"] = sid
                            st.session_state["last_result"] = result
                            st.session_state["last_docx_path"] = path
                            status.update(label="Proposal draft created",state="complete")
                        st.rerun()
            except Exception as exc:
                st.error(f"Could not read transcript: {exc}")
        st.divider()
        st.subheader("2 · Semantic knowledge base")
        seeds = st.file_uploader("Upload past proposal examples", type=["txt","md"], accept_multiple_files=True, key="seed_uploads")
        if seeds and st.button("Index proposal examples"):
            chunks = 0
            for file in seeds:
                text = file.getvalue().decode("utf-8",errors="replace")
                if text.strip():
                    industry = Path(file.name).stem.replace("proposal_","").replace("_"," ").title()
                    chunks += index.add_text(Path(file.name).stem,text,"proposal",industry,file.name)
            st.success(f"Indexed {chunks} semantic chunks from {len(seeds)} file(s).")
        st.caption("Upload the assessment's original proposal examples before testing RAG relevance.")
        return

    st.caption(f"Project ID: `{sid}` · Updated: {session.get('updated_at','unknown')}")
    if st.button("＋ New project"):
        st.session_state.pop("proposal_session_id",None)
        st.rerun()
    from app.models import ClientProfile
    profile = ClientProfile.model_validate_json(session["profile_json"]) if session.get("profile_json") and session["profile_json"]!="{}" else ClientProfile()
    sections = json.loads(session.get("sections_json") or "{}")
    if not sections:
        st.warning("This session has a transcript but no proposal draft yet.")
        return
    proposal_tab, facts_tab, rag_tab, history_tab = st.tabs(["Proposal studio","Client intelligence","Research trail","Project history"])
    with proposal_tab:
        col1,col2=st.columns([1.55,1])
        with col1:
            st.subheader("Proposal draft")
            for title,body in sections.items():
                with st.expander(title,expanded=title.lower() in ("executive summary","proposed solution")):
                    st.write(body)
        with col2:
            st.subheader("QA review")
            result=st.session_state.get("last_result",{})
            issues=result.get("qa_issues",[])
            if issues:
                for issue in issues: st.warning(issue)
            else:
                st.info("No QA flags are available in this browser view. Review unknown fields before external sharing.")
            st.subheader("Export DOCX")
            path=st.session_state.get("last_docx_path") or session.get("latest_docx")
            if path and Path(path).exists():
                st.download_button("Download formatted proposal",Path(path).read_bytes(),
                    file_name=f"proposal_{sid[:8]}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    type="primary",use_container_width=True)
            if st.button("Regenerate DOCX",use_container_width=True):
                newpath=build_doc(sid,sections,issues,store,docx_service)
                st.session_state["last_docx_path"]=newpath
                st.rerun()
        st.divider()
        st.subheader("Targeted section revision")
        instruction=st.text_area("Describe the change",placeholder="Make the timeline section more detailed, using only what the client said…")
        if st.button("Revise relevant section",type="primary",disabled=not instruction.strip()):
            with st.spinner("Writer Agent revising one section; QA reviewing…"):
                revised=orchestrator.revise(sid,instruction.strip())
                newpath=build_doc(sid,revised["sections"],revised["qa_issues"],store,docx_service)
                st.session_state["last_result"]={"sections":revised["sections"],"qa_issues":revised["qa_issues"]}
                st.session_state["last_docx_path"]=newpath
            st.success(f"Updated only: {revised['changed_section']}")
            st.rerun()
        st.divider()
        

        st.subheader("Ask the discovery transcript")

        question = st.text_input(
            "Ask anything about the uploaded document",
            placeholder="What are the client's main requirements?"
        )

        if st.button("Ask", disabled=not question.strip()):

            from app.services.qa_assistant import answer_question

            session_id = st.session_state.get("proposal_session_id")

            if not session_id:
                st.error("Please upload your document and run the four-agent workflow first.")

            else:
                with st.spinner("AI Agent is searching the uploaded document..."):

                    answer = answer_question(
                        session_id,
                        question.strip()
                    )

                st.markdown("### Agent's Answer")
                st.write(answer)


    with facts_tab:
        st.subheader("Extracted client profile")
        fields=[("Company",profile.company_name),("Industry",profile.industry),("Problem",profile.problem),
                ("Budget",profile.budget),("Timeline",profile.timeline),("Goals",", ".join(profile.goals) or None),
                ("Stakeholders",", ".join(profile.stakeholders) or None)]
        cols=st.columns(3)
        for i,(label,value) in enumerate(fields): cols[i%3].metric(label,value or "Not identified")
        if profile.missing_fields: st.warning("Missing information: "+", ".join(profile.missing_fields))
        if profile.ambiguities: st.warning("Ambiguities: "+"; ".join(profile.ambiguities))
        for key,snippets in profile.evidence.items():
            if snippets:
                with st.expander(key.replace("_"," ").title()):
                    for snippet in snippets: st.write(f"“{snippet}”")
    with rag_tab:
        st.subheader("Retrieved semantic references")
        hits=st.session_state.get("last_result",{}).get("context",[])
        if not hits: st.info("Reference snippets appear after generation. Chroma remains available for future retrieval.")
        for i,hit in enumerate(hits,1):
            meta=hit.get("metadata",{})
            st.markdown(f"**{i}. {meta.get('filename','Reference')}** · {meta.get('industry','Unknown')} · distance `{hit.get('distance',0):.3f}`")
            st.write(hit.get("text",""))
            st.divider()
    with history_tab:
        st.subheader("Persisted project state")
        st.json({"status":session.get("status"),"created":session.get("created_at"),"updated":session.get("updated_at"),
                 "transcript_characters":len(session.get("transcript","")),"proposal_sections":len(sections)})
        with st.expander("View transcript"): st.text(session.get("transcript",""))

if __name__=="__main__":
    main()
