import sys
import os

print("--- START ---")
os.chdir('Backend')
sys.path.append(os.getcwd())

from app.chain import run_chat, prepare_chat_context

query = "How does a money-lender register under the act?"
session_id = "test_session_123"

print("Calling run_chat...")
resp = run_chat(query, session_id, None, None)
print(f"RUN_CHAT REWRITTEN: {resp.rewritten_query}")
print("CITATIONS:")
for c in resp.citations[:3]:
    print(f"FILE: {getattr(c, 'source_file', 'N/A')}, PAGE: {getattr(c, 'page_number', 'N/A')}, SECTION: {getattr(c, 'section', 'N/A')}")

print("\nCalling prepare_chat_context...")
rq, docs, ctx, lang = prepare_chat_context(query, session_id, None, None)
print(f"PREPARE_CHAT_CONTEXT REWRITTEN: {rq}")
print("DOCS:")
for d in docs[:5]:
    print(f"DOC: {d.metadata.get('source_file')}")
print("--- END ---")
