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


QWEN_MODEL = "Qwen/Qwen3-Coder-Next-FP8"
GLM_MODEL = "12fn/GLM-5.3-Flash-NVFP4-W4A16-2x-RTX-PRO-6000"
PROFILES = {
    "qwen3-coder-next": {
        "MODEL_ID": QWEN_MODEL,
        "MODEL_REVISION": "da6e2ed27304dd39abadd9c82ef50e8de67bdd4c",
        "TOOL_CALL_PARSER": "qwen3_coder", "TENSOR_PARALLEL_SIZE": "1",
    },
    "glm-5.3-flash": {
        "MODEL_ID": GLM_MODEL,
        "MODEL_REVISION": "99b40557d4dfb9c70cd7993d18f046dfd6914b3b",
        "TOOL_CALL_PARSER": "glm47", "REASONING_PARSER": "glm47",
        "TENSOR_PARALLEL_SIZE": "1",
    },
    # Explicit opt-in only: the native handover's two-SM120-GPU recipe.
    "glm-5.3-flash-rtx6000": {
        "MODEL_ID": GLM_MODEL,
        "MODEL_REVISION": "99b40557d4dfb9c70cd7993d18f046dfd6914b3b",
        "TOOL_CALL_PARSER": "glm47", "REASONING_PARSER": "glm47",
        "TENSOR_PARALLEL_SIZE": "2", "DTYPE": "bfloat16",
        "QUANTIZATION": "modelopt_mixed", "MOE_BACKEND": "humming",
        "ATTENTION_BACKEND": "FLASHINFER_MLA_SPARSE_SM120",
        "KV_CACHE_DTYPE": "fp8_ds_mla", "KV_CACHE_MEMORY_BYTES": "2415919104",
        "GPU_MEMORY_UTILIZATION": "0.98", "MAX_NUM_SEQS": "8",
        "DISABLE_CUSTOM_ALL_REDUCE": "1", "ENFORCE_EAGER": "0",
        "ADDITIONAL_CONFIG": '{"kda_prefill_backend":"triton"}',
        "KERNEL_CONFIG": '{"enable_flashinfer_autotune":false}',
        "COMPILATION_CONFIG": '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}',
        "LIMIT_MM_PER_PROMPT": '{"image":0,"video":0}',
    },
    "custom": {"TENSOR_PARALLEL_SIZE": "1"},
}


def local_inference_enabled(env=None):
    env = os.environ if env is None else env
    return env.get("MODEL_ID", "").strip().lower() != "none"


def worker_count(env):
    value = env.get("ARTEX_WORKERS", "").strip()
    if not value:
        return None
    if not value.isascii() or not value.isdecimal() or int(value) < 1:
        raise ValueError("ARTEX_WORKERS must be a positive integer, or unset to keep ARTEX settings")
    return int(value)


def model_config(env):
    if not local_inference_enabled(env):
        worker_count(env)
        return dict(env, MODEL_ID="None")
    model = env.get("MODEL_ID", "").strip()
    profile = env.get("MODEL_PROFILE", "").strip()
    if not profile:
        checkpoint = model.rsplit("/", 1)[-1].lower()
        if not model or checkpoint.startswith("qwen3-coder-next"):
            profile = "qwen3-coder-next"
        elif checkpoint.startswith("glm-5.3-flash"):
            profile = "glm-5.3-flash"
        else:
            profile = "custom"
    if profile not in PROFILES:
        raise ValueError("MODEL_PROFILE must be one of: " + ", ".join(PROFILES))
    defaults = dict(PROFILES[profile])
    # An alternate checkpoint must never inherit the preset checkpoint's commit.
    if model and model != defaults.get("MODEL_ID"):
        defaults.pop("MODEL_REVISION", None)
    if (model or defaults.get("MODEL_ID")) == GLM_MODEL and profile != "custom":
        defaults.update(QUANTIZATION="modelopt_mixed", MOE_BACKEND="humming")
    config = dict(defaults, MAX_MODEL_LEN="auto")
    config.update(env)
    config["MODEL_PROFILE"] = profile
    config["MODEL_ID"] = model or defaults.get("MODEL_ID", "")
    config["SERVED_MODEL_NAME"] = env.get("SERVED_MODEL_NAME") or config["MODEL_ID"]
    config["MODEL_REVISION"] = config.get("MODEL_REVISION") or "main"
    config["MAX_MODEL_LEN"] = config.get("MAX_MODEL_LEN") or "auto"
    if not config["MODEL_ID"] or not config.get("TOOL_CALL_PARSER"):
        raise ValueError("Custom models require MODEL_ID and TOOL_CALL_PARSER; choose a parser supported by vLLM")
    length = config["MAX_MODEL_LEN"]
    if length not in ("auto", "-1") and (not length.isdecimal() or int(length) < 32000):
        raise ValueError("MAX_MODEL_LEN must be auto, -1, or at least 32000 for this ARTEX build")
    worker_count(config)
    return config


def apply_worker_override():
    workers = worker_count(os.environ)
    if workers is None:
        return
    # The only interpolation is a validated integer. Fresh databases have no
    # settings table yet; bootstrap applies this again after schema creation.
    sql = f"""DO $$ BEGIN
        IF to_regclass('public.settings') IS NOT NULL THEN
            INSERT INTO settings(key, value) VALUES ('workers', '{workers}')
            ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value;
        END IF;
    END $$;"""
    subprocess.run(["psql", "-X", "-v", "ON_ERROR_STOP=1", "-c", sql],
                   env=pg_env(), check=True, stdout=subprocess.DEVNULL, timeout=30)


def served_context():
    models = request(VLLM + "/v1/models", token=private_config()["vllm_key"])
    model = next((item for item in models["data"] if item["id"] == os.environ["SERVED_MODEL_NAME"]), None)
    if model is None:
        raise RuntimeError("vLLM did not serve the configured model")
    length = model.get("max_model_len")
    if not isinstance(length, int) or length < 32000:
        raise RuntimeError(f"vLLM reported context {length!r}; this ARTEX build needs at least 32000 tokens. "
                           "Use a smaller model or more GPU memory.")
    # The legacy ARTEX API accepts decimal K tokens, capped at 1M.
    return length, min(length // 1000, 1000)


def align_saved_model(context_k):
    subprocess.run(["psql", "-X", "-v", "ON_ERROR_STOP=1",
                    "-v", "model=" + os.environ["SERVED_MODEL_NAME"], "-v", "context_k=" + str(context_k),
                    "-f", str(Path(__file__).with_name("align-model.sql"))],
                   env=pg_env(), check=True, stdout=subprocess.DEVNULL, timeout=30)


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


def restore_artex_defaults():
    # Worker counts are captured when ARTEX restores task loops, so migrate first.
    # Bootstrap also calls this after schema creation on a fresh database.
    subprocess.run(["psql", "-X", "-v", "ON_ERROR_STOP=1", "-f",
                    str(Path(__file__).with_name("restore-defaults.sql"))],
                   env=pg_env(), check=True, stdout=subprocess.DEVNULL, timeout=30)


def init():
    os.environ.update(model_config(os.environ))
    os.environ["RUN_LOCAL_VLLM"] = "true" if local_inference_enabled() else "false"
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
    for path in (os.environ.get("HF_HOME", "/workspace/huggingface"), "/opt/cache", "/app/data", "/opt/state/keys"):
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
            "-c", "unix_socket_permissions=0700", "-c", "password_encryption=scram-sha-256"]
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
    config = model_config(env)
    args = ["vllm", "serve", path, "--host", "127.0.0.1", "--port", "8000",
            "--served-model-name", config["SERVED_MODEL_NAME"], "--enable-auto-tool-choice"]
    options = {
        "TENSOR_PARALLEL_SIZE": "--tensor-parallel-size", "MAX_MODEL_LEN": "--max-model-len",
        "MAX_NUM_SEQS": "--max-num-seqs", "GPU_MEMORY_UTILIZATION": "--gpu-memory-utilization",
        "KV_CACHE_MEMORY_BYTES": "--kv-cache-memory-bytes", "KV_CACHE_DTYPE": "--kv-cache-dtype",
        "TOOL_CALL_PARSER": "--tool-call-parser", "REASONING_PARSER": "--reasoning-parser",
        "DTYPE": "--dtype", "QUANTIZATION": "--quantization", "MOE_BACKEND": "--moe-backend",
        "ATTENTION_BACKEND": "--attention-backend", "ADDITIONAL_CONFIG": "--additional-config",
        "KERNEL_CONFIG": "--kernel-config", "COMPILATION_CONFIG": "--compilation-config",
        "LIMIT_MM_PER_PROMPT": "--limit-mm-per-prompt",
    }
    for key, flag in options.items():
        if config.get(key):
            args += [flag, config[key]]
    for key, flag in (("ENFORCE_EAGER", "enforce-eager"),
                      ("DISABLE_CUSTOM_ALL_REDUCE", "disable-custom-all-reduce")):
        value = config.get(key, "").lower()
        if value in ("1", "true"):
            args.append("--" + flag)
        elif value in ("0", "false"):
            args.append("--no-" + flag)
        elif value:
            raise ValueError(key + " must be 1/true, 0/false, or empty")
    return args


def vllm():
    if not local_inference_enabled():
        raise RuntimeError("Local inference is disabled by MODEL_ID=None")
    path = model_path()
    args = vllm_args(path, os.environ)
    env = dict(os.environ, VLLM_API_KEY=private_config()["vllm_key"], HF_HUB_OFFLINE="1")
    env.pop("HF_TOKEN", None)
    print("Starting local inference: " + " ".join(args), flush=True)
    os.execvpe(args[0], args, env)


def artex():
    wait_for("PostgreSQL", database_ready)
    restore_artex_defaults()
    apply_worker_override()
    env = dict(os.environ, ARTEX_PG_HOST="127.0.0.1", ARTEX_PG_PORT="5432", ARTEX_PG_USER="artex",
               ARTEX_PG_PASSWORD=pg_env()["PGPASSWORD"], ARTEX_PG_DBNAME="artex", ARTEX_PG_SSLMODE="disable",
               ARTEX_SKILL_DIR="/app/skills")
    if local_inference_enabled():
        # Do not resume saved audit tasks while the local model is still loading.
        wait_for("vLLM before ARTEX startup", lambda: request(VLLM + "/health", raw=True) is not None)
        length, context_k = served_context()
        align_saved_model(context_k)
        print(f"Inference context: {length} tokens; ARTEX context: {context_k}K", flush=True)
        env.update(ARTEX_LLM_PROVIDER="openai", ARTEX_LLM_MODEL=os.environ["SERVED_MODEL_NAME"],
                   ARTEX_LLM_BASE_URL=VLLM + "/v1", OPENAI_API_KEY=private_config()["vllm_key"],
                   ARTEX_LLM_PRIVATE_ENDPOINTS="127.0.0.1:8000")
    os.execve("/app/artex", ["/app/artex", "-addr", "127.0.0.1:8789", "-proxy", "127.0.0.1:8788", "-data", "/app/data"], env)


def bootstrap():
    wait_for("ARTEX database readiness", lambda: request(ARTEX + "/api/ready").get("ready"))
    restore_artex_defaults()
    apply_worker_override()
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
    if local_inference_enabled():
        # Use the engine's actual memory-fitted context, not the requested "auto".
        _, context_k = served_context()
        current = request(ARTEX + "/api/llm", token=token)
        model_config = {
            "provider": "openai", "model": os.environ["SERVED_MODEL_NAME"],
            "base_url": VLLM + "/v1", "api_key": config["vllm_key"],
            "context_window_k": context_k,
        }
        same_route = (current.get("provider") == "openai" and
                      current.get("base_url") == VLLM + "/v1")
        if not (same_route and current.get("configured") and
                current.get("model") == model_config["model"] and
                current.get("context_window_k") == context_k):
            if same_route and current.get("model") == model_config["model"]:
                # Changing required model/context wiring must preserve UI preferences.
                for key in ("reasoning_effort", "thinking_type", "rate_per_second", "rate_per_minute", "proxy"):
                    if key in current:
                        model_config[key] = current[key]
            request(ARTEX + "/api/llm", model_config, token)
        wait_for("vLLM", lambda: request(VLLM + "/health", raw=True) is not None)
        models = request(VLLM + "/v1/models", token=config["vllm_key"])
        if os.environ["SERVED_MODEL_NAME"] not in [m["id"] for m in models["data"]]:
            raise RuntimeError("vLLM did not serve the configured model")
    (RUN / "auth-ready").touch()
    (RUN / "ready").touch()
    wait_for("public gateway", lambda: request("http://127.0.0.1:8787/api/ready").get("ready"))
    if local_inference_enabled():
        print("READY: ARTEX, PostgreSQL and vLLM. Sign in as ARTEX with your template secret.", flush=True)
    else:
        print("READY: ARTEX and PostgreSQL (hosted AI). Sign in as ARTEX and configure System > LLM.", flush=True)
    if local_inference_enabled() and os.environ.get("GPU_INTEGRATION_TEST") == "1":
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
    if local_inference_enabled():
        request(VLLM + "/health", raw=True)


if __name__ == "__main__":
    actions = {f.__name__: f for f in (init, postgres, vllm, artex, bootstrap, gateway, health)}
    try:
        sys.exit(actions[sys.argv[1]]() or 0)
    except Exception as exc:
        # HTTP response bodies may contain credentials; log only status/type/message.
        print(f"{sys.argv[1]} failed: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
