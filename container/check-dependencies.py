"""Reject accidental dependency drift, allowing precisely the documented exceptions."""
import importlib.metadata as md
import subprocess
import torch

assert md.version("vllm") == "0.34.0"
assert md.version("flashinfer-python") == "0.7.5"
assert md.version("flashinfer-cubin") == "0.7.5"
assert md.version("flashinfer-jit-cache") == "0.7.5+cu130"
assert torch.version.cuda.startswith("13.0"), torch.version.cuda
assert md.version("portalocker") == "4.4.2"
assert md.version("nvidia-nccl-cu13") == "2.31.2"
for name in ("opentelemetry-api", "opentelemetry-sdk", "opentelemetry-exporter-otlp"):
    assert md.version(name) == "1.45.2"
result = subprocess.run(["python3", "-m", "pip", "check"], text=True, capture_output=True)
expected = {
    "vllm 0.34.0 has requirement flashinfer-python==0.7.3, but you have flashinfer-python 0.7.5.",
    # Official vLLM Dockerfile deliberately overrides NCCL for its DeepEPv2 build.
    'torch 2.14.0 has requirement nvidia-nccl-cu13==2.30.7; platform_system == "Linux", but you have nvidia-nccl-cu13 2.31.2.',
}
lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
if set(lines) != expected or result.returncode != 1:
    raise SystemExit("Unexpected dependency check result:\n" + result.stdout + result.stderr)
print("Verified vLLM/CUDA/kernel versions; only the documented FlashInfer and upstream NCCL pin exceptions remain.")
