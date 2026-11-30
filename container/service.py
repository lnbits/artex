"""Small lifecycle adapters around upstream PostgreSQL, vLLM and ARTEX."""
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

RUN = Path("/run/artex")
STATE = Path("/opt/state")
ARTEX = "http://127.0.0.1:8789"
VLLM = "http://127.0.0.1:8000"


def request(url, body=None, token=None, timeout=10, raw=False, method=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = response.read()
        return data if raw else json.loads(data or b"{}")


def wait_for(label, check):
    deadline = time.monotonic() + int(os.environ.get("STARTUP_TIMEOUT", "3600"))
    print("Waiting for " + label, flush=True)
    while time.monotonic() < deadline:
        try:
            result = check()
            if result:
                return result
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        time.sleep(2)
    raise RuntimeError(label + " did not become ready before STARTUP_TIMEOUT")


def saved_secret(name, owner=None):
    path = STATE / name
    if not path.exists():
        path.write_text(secrets.token_hex(32))
        path.chmod(0o600)
    if owner:
        shutil.chown(path, user=owner, group=owner)
    return path.read_text().strip()


def private_config():
    return json.loads((RUN / "secrets.json").read_text())


def pg_env():
    return dict(os.environ, PGHOST="127.0.0.1", PGPORT="5432", PGUSER="artex",
                PGDATABASE="artex", PGPASSWORD=(STATE / "pg-app-password").read_text().strip())


def database_ready():
    return subprocess.run(["psql", "-XAt", "-c", "SELECT 1"], env=pg_env(),
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5).returncode == 0


def init():
    password = os.environ.pop("ARTEX_PASSWORD", "")
    if len(password) < 16 or len(password.encode()) > 72:
        raise ValueError("Set ARTEX_PASSWORD to a secret of at least 16 characters and at most 72 UTF-8 bytes")
    os.umask(0o077)
    RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    RUN.chmod(0o700)
    STATE.mkdir(mode=0o711, exist_ok=True)
    STATE.chmod(0o711)
    for name in ("ready", "failed", "auth-ready", "artex.log"):
        (RUN / name).unlink(missing_ok=True)
    for name in ("postgres",):
        path = STATE / name
        path.mkdir(mode=0o700, exist_ok=True)
        path.chmod(0o700)
        shutil.chown(path, user="postgres", group="postgres")
    saved_secret("pg-admin-password", "postgres")
    saved_secret("pg-app-password", "postgres")
    key = saved_secret("vllm-key")
    config = {"password": password, "vllm_key": key, "hf_token": os.environ.pop("HF_TOKEN", "")}
    (RUN / "secrets.json").write_text(json.dumps(config))
    (RUN / "secrets.json").chmod(0o600)
    for path in ("/opt/models", "/opt/cache", "/app/data", "/opt/state/keys"):
        Path(path).mkdir(parents=True, exist_ok=True)
    # Supervisor gets no admin/model-download credentials in its environment.
    child = subprocess.Popen(["/usr/bin/supervisord", "-c", "/opt/runpod/supervisord.conf"])
    signal.signal(signal.SIGTERM, lambda *_: child.send_signal(signal.SIGTERM))
    signal.signal(signal.SIGINT, lambda *_: child.send_signal(signal.SIGTERM))
    code = child.wait()
    return 1 if (RUN / "failed").exists() else code


def postgres():
    env = dict(os.environ, PGDATA="/opt/state/postgres", POSTGRES_USER="postgres", POSTGRES_DB="postgres",
               POSTGRES_PASSWORD_FILE="/opt/state/pg-admin-password", POSTGRES_HOST_AUTH_METHOD="scram-sha-256",
               POSTGRES_INITDB_ARGS="--auth-host=scram-sha-256 --auth-local=trust --encoding=UTF8 --locale=C.UTF-8",
               PGHOST="/var/run/postgresql")
    argv = ["postgres-entrypoint.sh", "postgres", "-c", "listen_addresses=127.0.0.1",
            "-c", "unix_socket_permissions=0700", "-c", "password_encryption=scram-sha-256",
            "-c", "shared_buffers=256MB", "-c", "max_connections=100"]
    os.execvpe(argv[0], argv, env)


def model_path():
    local = os.environ.get("MODEL_PATH")
    if local:
        path = Path(local).resolve(strict=True)
        if not (path / "config.json").is_file():
            raise ValueError("MODEL_PATH must contain a complete Hugging Face snapshot")
        return str(path)
    from huggingface_hub import snapshot_download
    kwargs = dict(repo_id=os.environ["MODEL_ID"], revision=os.environ.get("MODEL_REVISION") or "main",
                  cache_dir=os.environ["HF_HUB_CACHE"], token=private_config()["hf_token"] or None,
                  max_workers=int(os.environ.get("DOWNLOAD_WORKERS", "16")),
                  allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken"])
    # No second copy of the checkpoint: vLLM loads the Hub snapshot's blob symlinks.
    files = snapshot_download(**kwargs, dry_run=True)
    required = sum(f.file_size for f in files if f.will_download)
    reserve = int(os.environ.get("DISK_RESERVE_GIB", "25")) * 2**30
    free = shutil.disk_usage(os.environ["HF_HOME"]).free
    if required + reserve > free:
        raise RuntimeError(f"Insufficient local disk: need {(required + reserve) / 2**30:.1f} GiB; free {free / 2**30:.1f} GiB")
    print(f"Downloading {required / 2**30:.1f} GiB of uncached model files to local storage", flush=True)
    return snapshot_download(**kwargs)


def vllm_args(path, env):
    args = ["vllm", "serve", path, "--host", "127.0.0.1", "--port", "8000",
            "--served-model-name", env.get("SERVED_MODEL_NAME", "artex-local"),
            "--enable-auto-tool-choice", "--tokenizer-mode", "auto",
            "--disable-custom-all-reduce", "--no-enable-flashinfer-autotune",
            "--limit-mm-per-prompt", '{"image":0,"video":0}',
            "--safetensors-load-strategy", "lazy"]
    options = {"TENSOR_PARALLEL_SIZE": ("--tensor-parallel-size", "2"),
               "MAX_MODEL_LEN": ("--max-model-len", "65536"),
               "CPU_OFFLOAD_GB": ("--cpu-offload-gb", "24"),
               "MAX_NUM_SEQS": ("--max-num-seqs", "2"),
               "MAX_NUM_BATCHED_TOKENS": ("--max-num-batched-tokens", "2048"),
               "KV_CACHE_DTYPE": ("--kv-cache-dtype", "fp8"),
               "TOOL_CALL_PARSER": ("--tool-call-parser", "glm47"),
               "REASONING_PARSER": ("--reasoning-parser", "glm45")}
    for key, (flag, default) in options.items():
        args += [flag, env.get(key, default)]
    if env.get("ENFORCE_EAGER", "1") == "1":
        args.append("--enforce-eager")
    if env.get("GPU_MEMORY_UTILIZATION"):
        args += ["--gpu-memory-utilization", env["GPU_MEMORY_UTILIZATION"]]
    return args


def vllm():
    path = model_path()
    args = vllm_args(path, os.environ)
    env = dict(os.environ, VLLM_API_KEY=private_config()["vllm_key"], HF_HUB_OFFLINE="1")
    env.pop("HF_TOKEN", None)
    print("Starting local inference: " + " ".join(args), flush=True)
    os.execvpe(args[0], args, env)


def artex():
    wait_for("PostgreSQL", database_ready)
    # Do not resume saved audit tasks while the model is still loading.
    wait_for("vLLM before ARTEX startup", lambda: request(VLLM + "/health", raw=True) is not None)
    env = dict(os.environ, ARTEX_PG_HOST="127.0.0.1", ARTEX_PG_PORT="5432", ARTEX_PG_USER="artex",
               ARTEX_PG_PASSWORD=pg_env()["PGPASSWORD"], ARTEX_PG_DBNAME="artex", ARTEX_PG_SSLMODE="disable",
               ARTEX_LLM_PROVIDER="openai", ARTEX_LLM_MODEL=os.environ["SERVED_MODEL_NAME"],
               ARTEX_LLM_BASE_URL=VLLM + "/v1", OPENAI_API_KEY=private_config()["vllm_key"],
               ARTEX_LLM_PRIVATE_ENDPOINTS="127.0.0.1:8000", ARTEX_SKILL_DIR="/app/skills")
    os.execve("/app/artex", ["/app/artex", "-addr", "127.0.0.1:8789", "-proxy", "", "-data", "/app/data"], env)


def bootstrap():
    wait_for("ARTEX database readiness", lambda: request(ARTEX + "/api/ready").get("ready"))
    config = private_config()
    if not request(ARTEX + "/api/auth/status")["initialized"]:
        log = (RUN / "artex.log").read_text(errors="replace")
        tokens = re.findall(r"Setup token for the /setup page: ([0-9a-f]{32})", log)
        if not tokens:
            raise RuntimeError("ARTEX did not emit its expected first-run setup token")
        request(ARTEX + "/api/auth/init", {"password": config["password"], "setup_token": tokens[-1]})
    # Check the configured secret also works after a restart. Never overwrite existing authentication.
    token = request(ARTEX + "/api/auth/login", {"username": "ARTEX", "password": config["password"]})["token"]
    request(ARTEX + "/api/tasks", token=token)
    # ARTEX defaults to 200K; explicitly align compaction with the smaller server.
    context_k = int(os.environ["MAX_MODEL_LEN"]) // 1000
    if context_k < 32:
        raise ValueError("This ARTEX build needs MAX_MODEL_LEN >= 32000 for its compaction floor")
    request(ARTEX + "/api/llm", {
        "provider": "openai", "model": os.environ["SERVED_MODEL_NAME"],
        "base_url": VLLM + "/v1", "api_key": config["vllm_key"],
        "context_window_k": context_k,
        "reasoning_effort": os.environ.get("ARTEX_REASONING_EFFORT", "high"),
    }, token)
    request(ARTEX + "/api/settings", {
        "workers": int(os.environ.get("ARTEX_WORKERS", "1")),
        "task_concurrency_enabled": True, "task_concurrency_limit": 1,
        "web_search_enabled": False,
    }, token, method="PUT")
    (RUN / "auth-ready").touch()
    wait_for("vLLM", lambda: request(VLLM + "/health", raw=True) is not None)
    models = request(VLLM + "/v1/models", token=config["vllm_key"])
    if os.environ["SERVED_MODEL_NAME"] not in [m["id"] for m in models["data"]]:
        raise RuntimeError("vLLM did not serve the configured model")
    (RUN / "ready").touch()
    wait_for("public gateway", lambda: request("http://127.0.0.1:8787/api/ready").get("ready"))
    print("READY: ARTEX, PostgreSQL and vLLM. Sign in as ARTEX with your template secret.", flush=True)
    if os.environ.get("GPU_INTEGRATION_TEST") == "1":
        # Acceptance failures are diagnostics, not service failures. Keep the
        # health watchdog alive so users can inspect failures without a reboot loop.
        result = subprocess.run([sys.executable, "/opt/runpod/gpu-integration.py"], check=False)
        if result.returncode:
            print("GPU acceptance test failed; services remain available. Inspect "
                  "/app/data/integration-results/result.json. Audit capability is not validated.",
                  file=sys.stderr, flush=True)
    failures = 0
    while True:
        time.sleep(30)
        try:
            health()
            failures = 0
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            failures += 1
            if failures >= 3:
                raise RuntimeError("Three consecutive readiness checks failed")


def gateway():
    wait_for("authenticated stack", lambda: (RUN / "ready").exists())
    os.execv("/usr/sbin/nginx", ["nginx", "-g", "daemon off;"])


def health():
    if not (RUN / "ready").exists() or (RUN / "failed").exists():
        raise RuntimeError("Stack is not ready")
    if not database_ready():
        raise RuntimeError("PostgreSQL query failed")
    if not request("http://127.0.0.1:8787/api/ready").get("ready"):
        raise RuntimeError("ARTEX is not ready")
    if not request(ARTEX + "/api/auth/status").get("initialized"):
        raise RuntimeError("ARTEX authentication is not initialized")
    request(VLLM + "/health", raw=True)


if __name__ == "__main__":
    actions = {f.__name__: f for f in (init, postgres, vllm, artex, bootstrap, gateway, health)}
    try:
        sys.exit(actions[sys.argv[1]]() or 0)
    except Exception as exc:
        # HTTP response bodies may contain credentials; log only status/type/message.
        print(f"{sys.argv[1]} failed: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
