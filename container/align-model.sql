-- Update the local default before ARTEX resumes saved tasks. psql quotes the
-- model as a SQL literal; format() quotes it again for the conditional statement.
SELECT format(
    'UPDATE llm_profiles SET context_window_k = %s,
     reasoning_effort = CASE WHEN model = %L THEN reasoning_effort ELSE '''' END,
     thinking_type = CASE WHEN model = %L THEN thinking_type ELSE '''' END,
     model = %L WHERE name = ''default'' AND format = ''openai''
     AND base_url = ''http://127.0.0.1:8000/v1''',
    :'context_k'::integer, :'model', :'model', :'model')
WHERE to_regclass('public.llm_profiles') IS NOT NULL
\gexec
