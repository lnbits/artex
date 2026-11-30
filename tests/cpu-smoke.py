#!/usr/bin/env python3
"""Real ARTEX/PostgreSQL/auth/supervision with a clearly identified fake LLM."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
NAME = "artex-cpu-test-" + secrets.token_hex(4)
PASSWORD = secrets.token_urlsafe(24)
PROFILE = os.environ.get("CPU_TEST_PROFILE", "qwen3-coder-next")
MODEL = os.environ.get("CPU_TEST_MODEL_ID") or {"qwen3-coder-next": "Qwen/Qwen3-Coder-Next-FP8",
         "glm-5.3-flash-rtx6000": "12fn/GLM-5.3-Flash-NVFP4-W4A16-2x-RTX-PRO-6000"}[PROFILE]
WORKERS = os.environ.get("CPU_TEST_WORKERS", "")
CONTEXT_K = 98  # Deliberately unlike the model maximum: emulate vLLM auto-fit.

def docker(*args, **kwargs):
    return subprocess.check_output(["docker", *args], text=True, **kwargs).strip()

def main():
    env = dict(os.environ, ARTEX_PASSWORD=PASSWORD)
    overrides = []
    if os.environ.get("CPU_TEST_PROFILE"):
        overrides += ["-e", "MODEL_PROFILE=" + PROFILE]
    if os.environ.get("CPU_TEST_MODEL_ID"):
        overrides += ["-e", "MODEL_ID=" + MODEL]
    docker("run", "-d", "--name", NAME, "--shm-size=1g", "-p", "127.0.0.1::8787",
           "-e", "ARTEX_PASSWORD", *overrides, "-e", "ARTEX_WORKERS=" + WORKERS, "-e", "MODEL_PATH=/test-model", "-e", "STARTUP_TIMEOUT=180",
           "-v", str(ROOT / "tests/mock-vllm.py") + ":/usr/local/bin/vllm:ro",
           "-v", str(ROOT / "tests/mock-model") + ":/test-model:ro",
           os.environ.get("CPU_TEST_IMAGE", "artex-runpod:cpu-test"), env=env)
    port = docker("port", NAME, "8787/tcp").split(":")[-1]
    base = "http://127.0.0.1:" + port
    def req(path, body=None, token=None, method=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        r = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=headers, method=method)
        with urllib.request.urlopen(r, timeout=40) as result:
            return json.load(result)
    def ready():
        for _ in range(90):
            if docker("inspect", "-f", "{{.State.Running}}", NAME) != "true":
                raise AssertionError("Container exited before readiness")
            try:
                if req("/api/ready")["ready"]:
                    return
            except OSError:
                pass
            time.sleep(2)
        raise AssertionError("Readiness timed out")
    ready()
    with urllib.request.urlopen(base + "/", timeout=10) as page:
        assert page.status == 200 and b"<html" in page.read().lower(), "Embedded ARTEX UI is missing"
    assert req("/api/auth/status")["initialized"]
    for path, body, status in [("/api/tasks", None, 401), ("/api/auth/init", {"password": "bad"}, 403),
                                ("/api/auth/login", {"username": "ARTEX", "password": "incorrect"}, 401)]:
        try:
            req(path, body)
            raise AssertionError("Authentication bypass: " + path)
        except urllib.error.HTTPError as exc:
            assert exc.code == status, (path, exc.code)
    token = req("/api/auth/login", {"username": "ARTEX", "password": PASSWORD})["token"]
    req("/api/tasks", token=token)
    assert req("/api/llm", token=token)["context_window_k"] == CONTEXT_K
    settings = req("/api/settings", token=token)
    assert settings["workers"] == int(WORKERS or 3), settings
    assert not settings["task_concurrency_enabled"], settings
    assert req("/api/llm", token=token)["context_window_k"] == CONTEXT_K
    assert req("/api/llm", token=token)["model"] == MODEL
    assert req("/api/llm", token=token)["reasoning_effort"] == ""
    result = req("/api/llm/test", {"provider": "openai", "model": MODEL, "base_url": "http://127.0.0.1:8000/v1", "streaming": True}, token)
    assert result.get("ok") and result.get("reply"), result
    docker("exec", NAME, "python3", "/opt/runpod/service.py", "health")
    listeners = docker("exec", NAME, "ss", "-ltnH")
    proxy = [line.split()[3] for line in listeners.splitlines() if line.split()[3].endswith(":8788")]
    assert proxy == ["127.0.0.1:8788"], "ARTEX traffic recording proxy must be enabled on loopback"
    assert req("/api/llm", token=token)["model"] == MODEL
    for path in ("/run/artex/secrets.json", "/opt/state/pg-app-password", "/opt/state/keys/jwt.key"):
        result = subprocess.run(["docker", "exec", "--user", "10001", NAME, "cat", path], capture_output=True)
        assert result.returncode != 0, "Executor read " + path
    result = subprocess.run(["docker", "exec", NAME, "psql", "-w", "-h", "127.0.0.1", "-U", "artex", "-d", "artex", "-c", "SELECT 1"], capture_output=True)
    assert result.returncode != 0
    first_key = docker("exec", NAME, "sha256sum", "/opt/state/vllm-key")
    # Simulate upgrading a database written by the old wrapper. The startup
    # migration must clear its saved restrictions before ARTEX restores tasks.
    legacy_sql = """
DELETE FROM settings WHERE key = 'runpod.defaults_restored_v1';
INSERT INTO settings(key, value) VALUES
    ('workers', '1'), ('task_concurrency_enabled', 'true'),
    ('task_concurrency_limit', '1'), ('web_search_enabled', 'false')
ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value;
UPDATE llm_profiles SET reasoning_effort = 'low' WHERE name = 'default';
"""
    def sql(statement):
        docker("exec", NAME, "python3", "-c",
               "import sys, subprocess; sys.path.insert(0, '/opt/runpod'); import service; "
               "subprocess.run(['psql', '-X', '-v', 'ON_ERROR_STOP=1', '-c', sys.argv[1]], "
               "env=service.pg_env(), check=True)", statement)
    sql(legacy_sql)
    # Emulate a stale saved context/model from a previous deployment.
    sql("UPDATE llm_profiles SET model = 'previous-model', context_window_k = 262 WHERE name = 'default';")
    docker("stop", "-t", "120", NAME)
    assert docker("inspect", "-f", "{{.State.ExitCode}}", NAME) == "0"
    docker("start", NAME)
    port = docker("port", NAME, "8787/tcp").split(":")[-1]
    base = "http://127.0.0.1:" + port
    ready()
    assert first_key == docker("exec", NAME, "sha256sum", "/opt/state/vllm-key")
    token = req("/api/auth/login", {"username": "ARTEX", "password": PASSWORD})["token"]
    settings = req("/api/settings", token=token)
    assert settings["workers"] == int(WORKERS or 3), settings
    assert not settings["task_concurrency_enabled"], settings
    assert req("/api/llm", token=token)["context_window_k"] == CONTEXT_K
    assert req("/api/llm", token=token)["model"] == MODEL
    assert req("/api/llm", token=token)["reasoning_effort"] == ""

    # A later deliberate UI choice must survive subsequent restarts, including
    # choosing the same values the old wrapper imposed (one worker / low effort).
    req("/api/settings", {"workers": 1, "task_concurrency_enabled": True,
                          "task_concurrency_limit": 1, "web_search_enabled": True}, token, method="PUT")
    req("/api/llm", {"provider": "openai", "model": MODEL, "base_url": "http://127.0.0.1:8000/v1",
                     "context_window_k": CONTEXT_K, "reasoning_effort": "low"}, token)
    docker("stop", "-t", "120", NAME)
    docker("start", NAME)
    port = docker("port", NAME, "8787/tcp").split(":")[-1]
    base = "http://127.0.0.1:" + port
    ready()
    token = req("/api/auth/login", {"username": "ARTEX", "password": PASSWORD})["token"]
    settings = req("/api/settings", token=token)
    assert settings["workers"] == int(WORKERS or 1) and settings["task_concurrency_enabled"], settings
    assert settings["task_concurrency_limit"] == 1 and settings["web_search_enabled"], settings
    assert req("/api/llm", token=token)["reasoning_effort"] == "low"
    pid = docker("exec", NAME, "supervisorctl", "-c", "/opt/runpod/supervisord.conf", "pid", "vllm")
    docker("exec", NAME, "kill", "-KILL", pid)
    for _ in range(60):
        if docker("inspect", "-f", "{{.State.Running}}", NAME) == "false":
            break
        time.sleep(2)
    assert docker("inspect", "-f", "{{.State.Running}}", NAME) == "false"
    assert docker("inspect", "-f", "{{.State.ExitCode}}", NAME) == "1"
    print("PASS: real ARTEX/PostgreSQL startup, authentication, mock streaming connectivity, credential isolation, default restoration, preference persistence and fail-fast shutdown")

try:
    main()
except Exception:
    print(docker("logs", "--tail", "100", NAME), file=sys.stderr)
    if docker("inspect", "-f", "{{.State.Running}}", NAME) == "true":
        log = docker("exec", NAME, "tail", "-40", "/run/artex/artex.log")
        print("\n".join(line for line in log.splitlines() if "Setup token" not in line), file=sys.stderr)
    raise
finally:
    subprocess.run(["docker", "rm", "-f", NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
