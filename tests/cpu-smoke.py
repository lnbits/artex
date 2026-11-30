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

def docker(*args, **kwargs):
    return subprocess.check_output(["docker", *args], text=True, **kwargs).strip()

def main():
    env = dict(os.environ, ARTEX_PASSWORD=PASSWORD)
    docker("run", "-d", "--name", NAME, "--shm-size=1g", "-p", "127.0.0.1::8787",
           "-e", "ARTEX_PASSWORD", "-e", "MODEL_PATH=/test-model", "-e", "STARTUP_TIMEOUT=180",
           "-v", str(ROOT / "tests/mock-vllm.py") + ":/usr/local/bin/vllm:ro",
           "-v", str(ROOT / "tests/mock-model") + ":/test-model:ro",
           os.environ.get("CPU_TEST_IMAGE", "artex-runpod:cpu-test"), env=env)
    port = docker("port", NAME, "8787/tcp").split(":")[-1]
    base = "http://127.0.0.1:" + port
    def req(path, body=None, token=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        r = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=headers)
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
    assert req("/api/llm", token=token)["context_window_k"] == 65
    assert req("/api/settings", token=token)["workers"] == 1
    result = req("/api/llm/test", {"provider": "openai", "model": "artex-local", "base_url": "http://127.0.0.1:8000/v1", "streaming": True}, token)
    assert result.get("ok") and result.get("reply"), result
    docker("exec", NAME, "python3", "/opt/runpod/service.py", "health")
    for path in ("/run/artex/secrets.json", "/opt/state/pg-app-password", "/opt/state/keys/jwt.key"):
        result = subprocess.run(["docker", "exec", "--user", "10001", NAME, "cat", path], capture_output=True)
        assert result.returncode != 0, "Executor read " + path
    result = subprocess.run(["docker", "exec", NAME, "psql", "-w", "-h", "127.0.0.1", "-U", "artex", "-d", "artex", "-c", "SELECT 1"], capture_output=True)
    assert result.returncode != 0
    first_key = docker("exec", NAME, "sha256sum", "/opt/state/vllm-key")
    docker("stop", "-t", "120", NAME)
    assert docker("inspect", "-f", "{{.State.ExitCode}}", NAME) == "0"
    docker("start", NAME)
    port = docker("port", NAME, "8787/tcp").split(":")[-1]
    base = "http://127.0.0.1:" + port
    ready()
    assert first_key == docker("exec", NAME, "sha256sum", "/opt/state/vllm-key")
    req("/api/auth/login", {"username": "ARTEX", "password": PASSWORD})
    pid = docker("exec", NAME, "supervisorctl", "-c", "/opt/runpod/supervisord.conf", "pid", "vllm")
    docker("exec", NAME, "kill", "-KILL", pid)
    for _ in range(60):
        if docker("inspect", "-f", "{{.State.Running}}", NAME) == "false":
            break
        time.sleep(2)
    assert docker("inspect", "-f", "{{.State.Running}}", NAME) == "false"
    assert docker("inspect", "-f", "{{.State.ExitCode}}", NAME) == "1"
    print("PASS: real ARTEX/PostgreSQL startup, authentication, mock streaming connectivity, credential isolation, restart and fail-fast shutdown")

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
