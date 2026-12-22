"""Explicit callable tools used by the follow-up assistant for grounded answers."""
import json
from app.services.vector_store import index
from app.db import store

def search_client_transcript(session_id:str,question:str)->str:
    hits=index.search(question,source_type='transcript',top_k=4)
    return json.dumps([{'excerpt':h['text'],'distance':h['distance']} for h in hits])

def get_saved_client_profile(session_id:str)->str:
    s=store.get_session(session_id)
    return s['profile_json'] if s else '{}'

TOOL_SCHEMAS=[
 {'type':'function','function':{'name':'search_client_transcript','description':'Search the uploaded discovery transcript by semantic meaning to answer a client-fact question.','parameters':{'type':'object','properties':{'session_id':{'type':'string'},'question':{'type':'string'}},'required':['session_id','question']}}},
 {'type':'function','function':{'name':'get_saved_client_profile','description':'Retrieve the saved structured client profile and missing fields.','parameters':{'type':'object','properties':{'session_id':{'type':'string'}},'required':['session_id']}}}
]
TOOL_IMPL={'search_client_transcript':search_client_transcript,'get_saved_client_profile':get_saved_client_profile}
