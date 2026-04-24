import sys
import os

print("PID:", os.getpid())
os.chdir('Backend')
sys.path.append(os.getcwd())

with open('debug_output_direct.txt', 'w') as f:
    f.write("Starting...\n")
    try:
        from app.chain import run_chat, prepare_chat_context
        f.write("Imported\n")
        
        query = "How does a money-lender register under the act?"
        session_id = "test_session_123"

        f.write("Calling run_chat...\n")
        response = run_chat(query, session_id, None, None)
        f.write(f"run_chat success. Rewritten: {getattr(response, 'rewritten_query', 'N/A')}\n")
        f.write(f"Citations: {len(getattr(response, 'citations', []))}\n")
        
        f.write("\nCalling prepare_chat_context...\n")
        rewritten_query, docs, context, language = prepare_chat_context(query, session_id, None, None)
        f.write(f"prepare_chat_context success. Rewritten: {rewritten_query}\n")
        f.write(f"Docs count: {len(docs)}\n")
        
    except Exception as e:
        f.write(f"Error: {e}\n")
        import traceback
        traceback.print_exc(file=f)

print("Finished script")
