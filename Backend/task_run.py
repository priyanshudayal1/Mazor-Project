from app.retriever import retrieve
query = "What is the definition of a \"money lender\" under the Maharashtra Money Lending (Regulation) Act, 2014?"
docs = retrieve(query, k=10)
print(f"Retrieved {len(docs)} documents.")
for i, d in enumerate(docs):
    source = d.metadata.get("source_file")
    page = d.metadata.get("page_start")
    section = d.metadata.get("section_hint")
    text = d.page_content[:240].replace("\n", " ")
    contains_term = "money lender" in d.page_content.lower()
    print(f"Index: {i}")
    print(f"Source: {source}")
    print(f"Page: {page}")
    print(f"Section: {section}")
    print(f"Text: {text}...")
    print(f"Contains 'money lender': {contains_term}")
    print("-" * 40)
