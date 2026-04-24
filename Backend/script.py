import sys
import os

sys.path.append(os.getcwd())

from app.chain import prepare_chat_context
from app.retriever import retrieve

query = "What is the definition of a \"money lender\" under the Maharashtra Money Lending (Regulation) Act, 2014?"

try:
    context_data = prepare_chat_context(query, "test", None, None)
    direct_docs = retrieve(query, None, 10)

    print(f"Rewritten Query: {context_data.get('rewritten_query')}")
    print(f"Language: {context_data.get('language')}")

    print("\nTop 8 prepare_chat_context:")
    for i, d in enumerate(context_data.get('docs', [])[:8]):
        m = d.metadata
        print(f"{i+1}. Source: {m.get('source_file')}, Page: {m.get('page')}, Section: {m.get('section')}")

    print("\nTop 8 direct retrieve:")
    for i, d in enumerate(direct_docs[:8]):
        m = d.metadata
        print(f"{i+1}. Source: {m.get('source_file')}, Page: {m.get('page')}, Section: {m.get('section')}")
except Exception as e:
    print(f"Error: {e}")
