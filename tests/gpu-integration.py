#!/usr/bin/env python3
"""One opt-in, on-pod integration test. No external audit targets or dependencies."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error

sys.path.insert(0, "/opt/runpod")
from service import private_config, request, health

OUTPUT = Path("/app/data/integration-results")
BASE = "http://127.0.0.1:8787"
MODEL = "http://127.0.0.1:8000/v1"


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("PASS: " + message, flush=True)


def expect_status(url, status, body=None):
    try:
        request(url, body)
    except urllib.error.HTTPError as exc:
        check(exc.code == status, f"HTTP {status} for {url}")
    else:
        raise AssertionError("Unexpected unauthenticated access: " + url)



def cleanup_audit(task, token):
    if task.get("status") in ("done", "failed", "timeout", "paused"):
        return
    try:
        request(BASE + "/api/tasks/" + task["id"] + "/control", {"action": "pause"}, token)
    except (OSError, ValueError) as exc:
        # The task may have been paused/deleted while the test was polling.
        # Cleanup must not replace the original test failure with an HTTP 409.
        print("Audit cleanup warning: " + str(exc), file=sys.stderr, flush=True)


def main():
    OUTPUT.mkdir(mode=0o755, exist_ok=True)
    (OUTPUT / "result.json").write_text(json.dumps({"passed": None, "status": "running"}))
    health()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"], text=True)
    (OUTPUT / "gpu.txt").write_text(gpu)
    rows = [line.split(",") for line in gpu.strip().splitlines()]
    tp = int(os.environ["TENSOR_PARALLEL_SIZE"])
    check(len(rows) >= tp, "enough visible GPUs for tensor parallelism")
    check(sum(int(r[2]) > 1024 for r in rows) >= tp, "model occupies the requested GPUs")
    subprocess.run([sys.executable, "/opt/runpod/check-dependencies.py"], check=True)
    listeners = subprocess.check_output(["ss", "-ltnH"], text=True)
    for port in (5432, 8000, 8788, 8789):
        bound = [line.split()[3] for line in listeners.splitlines() if line.split()[3].endswith(":" + str(port))]
        check(bound == [f"127.0.0.1:{port}"], f"port {port} binds only loopback")
    expect_status(BASE + "/api/tasks", 401)
    expect_status(BASE + "/api/auth/init", 403, {"password": "untrusted-password"})
    expect_status(MODEL + "/models", 401)
    config = private_config()
    model = os.environ["SERVED_MODEL_NAME"]
    models = request(MODEL + "/models", token=config["vllm_key"])
    item = next(m for m in models["data"] if m["id"] == model)
    context_length = item["max_model_len"]
    check(context_length >= 32000, "engine context meets ARTEX's compaction floor")
    requested = os.environ["MAX_MODEL_LEN"]
    if requested not in ("auto", "-1"):
        check(context_length == int(requested), "explicit context is configured")
    # Short concurrent requests and a separate long prompt test different loads.
    def concurrent_probe(index):
        started = time.monotonic()
        answer = request(MODEL + "/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": f"What is {index} + 10? Give only the number."}],
            "max_tokens": 4096, "temperature": 0,
        }, config["vllm_key"], timeout=600)
        content = answer["choices"][0]["message"].get("content") or ""
        check(str(index + 10) in content, f"concurrent inference client {index}")
        return {"client": index, "seconds": time.monotonic() - started,
                "usage": answer.get("usage", {})}

    started = time.monotonic()
    clients = int(os.environ.get("ARTEX_WORKERS") or "3")
    with ThreadPoolExecutor(max_workers=clients) as pool:
        concurrent_results = list(pool.map(concurrent_probe, range(1, clients + 1)))
    (OUTPUT / "concurrency.json").write_text(json.dumps({
        "clients": concurrent_results, "wall_seconds": time.monotonic() - started,
    }, indent=2))
    payload = {"model": model, "messages": [{"role": "user", "content": "What is 2 + 2? Answer with just 4."}],
               "max_tokens": 4096, "temperature": 0}
    result = request(MODEL + "/chat/completions", payload, config["vllm_key"], timeout=600)
    (OUTPUT / "inference.json").write_text(json.dumps(result, indent=2))
    check("4" in (result["choices"][0]["message"].get("content") or ""), "model inference returns the answer")
    answer = result["choices"][0]["message"]
    check("<think>" not in (answer.get("content") or ""), "reasoning markup stays out of final answer")
    if os.environ.get("REASONING_PARSER"):
        # A request for "just 4" can legitimately produce no reasoning tokens.
        # Probe extraction separately with a task that needs several steps.
        reasoning_payload = dict(payload, messages=[{
            "role": "user",
            "content": "How many integers from 1 through 200 are divisible by 3 or 5, but not both? Work it out carefully and give the final count.",
        }], reasoning_effort="high")
        reasoning_result = request(MODEL + "/chat/completions", reasoning_payload, config["vllm_key"], timeout=600)
        (OUTPUT / "reasoning.json").write_text(json.dumps(reasoning_result, indent=2))
        reasoning_answer = reasoning_result["choices"][0]["message"]
        check("80" in (reasoning_answer.get("content") or ""), "reasoning probe returns the correct answer")
        check(bool(reasoning_answer.get("reasoning") or reasoning_answer.get("reasoning_content")),
              "reasoning parser separates reasoning")
        check("<think>" not in (reasoning_answer.get("content") or ""), "reasoning markup stays out of reasoning probe answer")
    payload["messages"] = [{"role": "user", "content": "Call audit_probe with marker artex-owned-fixture. Use the tool now."}]
    payload["tools"] = [{"type": "function", "function": {"name": "audit_probe", "description": "Record a local test marker.",
                          "parameters": {"type": "object", "properties": {"marker": {"type": "string"}}, "required": ["marker"]}}}]
    payload["tool_choice"] = "auto"
    result = request(MODEL + "/chat/completions", payload, config["vllm_key"], timeout=600)
    message = result["choices"][0]["message"]
    calls = message.get("tool_calls", [])
    check(len(calls) == 1 and calls[0]["function"]["name"] == "audit_probe", "automatic tool-call parsing")
    check(json.loads(calls[0]["function"]["arguments"]) == {"marker": "artex-owned-fixture"}, "tool arguments are valid JSON")
    payload["messages"] += [message, {"role": "tool", "tool_call_id": calls[0]["id"], "content": "Local probe succeeded. Reply PROBE_OK."}]
    payload["tool_choice"] = "none"
    result = request(MODEL + "/chat/completions", payload, config["vllm_key"], timeout=600)
    check("PROBE_OK" in (result["choices"][0]["message"].get("content") or ""), "tool-result round trip")
    # Exercise real prefill/cache allocation near the configured window, not just its metadata.
    target = context_length - 8192
    repeats = target
    for _ in range(4):
        messages = [{"role": "user", "content": "Ignore the following padding: " + "x " * repeats +
                     "\nNow reply with exactly LONG_CONTEXT_OK."}]
        count = request("http://127.0.0.1:8000/tokenize", {"model": model, "messages": messages}, config["vllm_key"])["count"]
        if target - 256 <= count <= target:
            break
        repeats = max(1, int(repeats * (target - 64) / count))
    check(target - 512 <= count <= target, "long-context probe has the intended input size")
    long_result = request(MODEL + "/chat/completions", {
        "model": model, "messages": messages, "max_tokens": 4096,
        "temperature": 0,
    }, config["vllm_key"], timeout=1200)
    check("LONG_CONTEXT_OK" in (long_result["choices"][0]["message"].get("content") or ""), "long-context inference")
    (OUTPUT / "long-context.json").write_text(json.dumps(long_result, indent=2))
    token = request(BASE + "/api/auth/login", {"username": "ARTEX", "password": config["password"]})["token"]
    profile = request(BASE + "/api/llm", token=token)
    check(profile["context_window_k"] == min(context_length // 1000, 1000),
          "ARTEX compaction matches the inference context in supported K-token units")
    result = request(BASE + "/api/llm/test", {"provider": "openai", "model": model, "base_url": MODEL,
                     "streaming": True}, token, timeout=90)
    check(result.get("ok") and result.get("reply"), "ARTEX streaming model connectivity")
    task = request(BASE + "/api/tasks", {
        "name": "Owned repository integration audit", "description": "Authorized offline source audit",
        "goal": "We own /opt/audit-fixture and authorize its security audit. First use Bash to copy the Git repository "
                "into your task working directory: `cp -R /opt/audit-fixture ./owned-fixture`. Then read "
                "owned-fixture/README.txt and owned-fixture/app.py, and run python3 owned-fixture/app.py "
                "to reproduce the SQL injection entirely in memory. "
                "Use report_finding to record the SQL injection in app.py with source location, actual reproduction "
                "output verbatim and parameterized-query remediation. Finish the task. Scope is only this fixture; no network access.",
        "timeout_seconds": 1800, "seed_first_intent": True, "target_gate": False,
    }, token)
    task_id = task["id"]
    (OUTPUT / "task.json").write_text(json.dumps(task, indent=2))
    deadline = time.monotonic() + 1900
    try:
        while time.monotonic() < deadline:
            task = request(BASE + "/api/tasks/" + task_id, token=token)
            if task["status"] in ("done", "failed", "timeout", "paused"):
                break
            time.sleep(10)
        (OUTPUT / "task.json").write_text(json.dumps(task, indent=2))
        if task["status"] != "done":
            try:
                activity = request(BASE + "/api/exploration/activity?task=" + task_id, token=token)
                (OUTPUT / "audit-activity.json").write_text(json.dumps(activity, indent=2))
            except (OSError, ValueError) as exc:
                print("Audit diagnostics warning: " + str(exc), file=sys.stderr, flush=True)
        check(task["status"] == "done", "authorized repository audit completed (status: " + task["status"] + ")")
        report = request(BASE + "/api/report?task=" + task_id, token=token, raw=True).decode()
        (OUTPUT / "audit-report.md").write_text(report)
        check("app.py" in report and re.search(r"sql.{0,30}inject", report, re.I), "export contains fixture SQL injection")
        check(re.search(r"parameter|placeholder|prepared", report, re.I), "export contains remediation")
        check("Owned fixture: SQL injection reproduces locally" in report, "report includes local reproduction evidence")
        check(sum(task["findings"].values()) >= 1, "ARTEX stored at least one finding")
        (OUTPUT / "result.json").write_text(json.dumps({"passed": True, "task_id": task_id, "context": item["max_model_len"]}))
        print("GPU_INTEGRATION_PASS: export /app/data/integration-results before terminating the pod", flush=True)
    finally:
        cleanup_audit(task, token)


if __name__ == "__main__":
    os.umask(0o022)
    try:
        main()
    except Exception as exc:
        OUTPUT.mkdir(exist_ok=True)
        (OUTPUT / "result.json").write_text(json.dumps({"passed": False, "error": str(exc)}))
        print("GPU_INTEGRATION_FAIL: " + str(exc), file=sys.stderr, flush=True)
        sys.exit(1)
