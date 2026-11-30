"""Verify the inference stack without replacing the model publisher's packages."""
import importlib.metadata as md
import platform
import subprocess
import sys
import torch

expected_vllm = "0.30.1rc1.dev558+g0cbac6cd1"
assert md.version("vllm") == expected_vllm, md.version("vllm")
assert md.version("torch").split("+")[0] == "2.13.0", md.version("torch")
assert torch.version.cuda == "13.0", torch.version.cuda
assert sys.version_info[:2] == (3, 12), sys.version
# These two conflicts are already present in the publisher's immutable image.
# Preserve its tested stack; reject any additional dependency drift.
known = {
    'torch 2.13.0+cu130 has requirement nvidia-nccl-cu13==2.29.7; platform_system == "Linux", but you have nvidia-nccl-cu13 2.30.7.',
    'opentelemetry-exporter-otlp-common 0.66b0 has requirement opentelemetry-sdk~=1.45.0, but you have opentelemetry-sdk 1.40.0.',
}
result = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
conflicts = set(result.stdout.strip().splitlines()) if result.returncode else set()
assert result.returncode in (0, 1) and not result.stderr.strip(), result.stderr
assert conflicts <= known, "Unexpected dependency conflicts: " + str(conflicts - known)
for conflict in sorted(conflicts):
    print("Preserved base-image dependency exception: " + conflict)
print(f"Verified vLLM {expected_vllm}, PyTorch {md.version('torch')}, "
      f"CUDA {torch.version.cuda}, Python {platform.python_version()}")
