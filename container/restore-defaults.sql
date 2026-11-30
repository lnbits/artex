-- Undo settings written by older RunPod wrappers, once per database.
-- On a fresh pod bootstrap calls this again after ARTEX creates its schema.
DO $$
BEGIN
    IF to_regclass('public.settings') IS NULL THEN
        RETURN;
    END IF;
    IF EXISTS (SELECT 1 FROM settings WHERE key = 'runpod.defaults_restored_v1') THEN
        RETURN;
    END IF;

    DELETE FROM settings WHERE key = 'workers' AND value = '1';
    IF EXISTS (SELECT 1 FROM settings WHERE key = 'task_concurrency_enabled' AND value = 'true')
       AND EXISTS (SELECT 1 FROM settings WHERE key = 'task_concurrency_limit' AND value = '1') THEN
        DELETE FROM settings WHERE key IN ('task_concurrency_enabled', 'task_concurrency_limit');
    END IF;
    DELETE FROM settings WHERE key = 'web_search_enabled' AND value = 'false';
    IF to_regclass('public.llm_profiles') IS NOT NULL THEN
        UPDATE llm_profiles SET reasoning_effort = ''
        WHERE name = 'default' AND format = 'openai'
          AND base_url = 'http://127.0.0.1:8000/v1'
          AND reasoning_effort IN ('low', 'high');
    END IF;
    INSERT INTO settings(key, value) VALUES ('runpod.defaults_restored_v1', 'true');
END $$;
