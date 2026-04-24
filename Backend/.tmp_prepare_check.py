from app.chain import prepare_chat_context
rq, docs, context, lang = prepare_chat_context('what does the hindu marriage act says','debug-session-3',None,'en')
print('DOCS', len(docs))
for i, d in enumerate(docs, 1):
    md = d.metadata or {}
    print(i, md.get('act_name'), '|', md.get('source_file'))
