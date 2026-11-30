# ARTEX on RunPod

One image: the official vLLM CUDA 13 image, ARTEX's unmodified Docker build stage (embedded UI), PostgreSQL 16, Supervisor and a small Nginx gateway. No Docker daemon, model weights, runtime package installation, or network volumes inside the pod.

**Status:** production image built locally and CPU service tests passed against it; see [validation](VALIDATION.md) for the exact checks. The two-GPU inference, 65,536-token capacity and audit quality are not yet verified on RunPod. Do not treat a successful image build as GPU certification.

## Build and publish once

```bash
bash scripts/build.sh                       # local image: artex-runpod:local
IMAGE=ghcr.io/OWNER/REPOSITORY:VERSION bash scripts/build.sh --push
```

Requires Docker Buildx and adequate builder disk (allow 120 GiB free). Push this folder to your GitHub repository's `main` branch: [the workflow](.github/workflows/publish.yml) runs the CPU service test, then builds and publishes `ghcr.io/<lowercase-owner>/<lowercase-repository>:sha-<full-commit>`. It uses `GITHUB_TOKEN`; no registry password is needed in Actions. Make the GHCR package public, or save GHCR pull credentials in RunPod. Use an immutable commit tag or digest in the saved template. Retain upstream's AGPL license and provide the pinned ARTEX source when distributing the image.

**GitHub build capacity:** the official vLLM image contains large CUDA libraries and FlashInfer kernel binaries. The resulting image is approximately 37 GiB unpacked, without model weights; building also needs compressed layers, extracted snapshots and intermediate stages. The standard `ubuntu-24.04` runner ran out of disk even after cleanup. The publish job now checks for **120 GiB free on Docker's filesystem** before downloading the base image.

For managed builds, configure a larger runner once:

1. In your GitHub organization, open **Settings → Actions → Runners → New runner → New GitHub-hosted runner**.
2. Name it `artex-builder`; choose **Linux x64**, **Ubuntu 24.04**, and **8 vCPUs / 32 GB RAM / 300 GB SSD**. Allow this repository to use its runner group, including public repository access if applicable. No GPU is needed for the build.
3. In this repository, open **Settings → Secrets and variables → Actions → Variables** and add `ARTEX_BUILD_RUNNER=artex-builder` (use the actual runner label if named differently).

[Larger runners](https://docs.github.com/en/actions/reference/runners/larger-runners) are billed and require GitHub Team or Enterprise Cloud. CPU tests still use the standard runner. An existing Linux x64 Docker runner with sufficient free disk can also be selected by its dedicated label. Without the variable, publishing uses the standard runner and fails early with the disk-capacity explanation. Local builds still work with `scripts/build.sh`; the runner setting only affects CI.

After committing a workflow fix, push a **new tag** (for example `v0.1.1`). Re-running an old tag uses the workflow saved at that old commit.

To publish a versioned image and GitHub Release, commit these files to your GitHub repository and push a tag:

```bash
git tag v1.0.0
git push origin v1.0.0
```

After the CPU checks pass, the same workflow builds once and pushes both `:v1.0.0` and `:sha-<full-commit>` to GHCR. It then creates a GitHub Release with the pull command and an `image.txt` attachment containing the tag and immutable digest reference. The Docker image is stored in GHCR; the release links to it through these references. Tag names must be valid Docker tags (for example `v1.0.0` or `v1.1.0-rc.1`, without `/` or `+`). Re-running the release job refreshes the attachment while preserving existing release notes. The repository's Actions policy must permit `packages: write` and `contents: write`; the workflow requests these permissions automatically.

## Save this RunPod template once

[template.json](runpod/template.json) is the REST v2 template body; replace its image placeholder. The equivalent console settings are:

| Setting | Value |
| --- | --- |
| Template | Private; NVIDIA GPU; Pod (not Serverless) |
| Container image | `ghcr.io/OWNER/REPOSITORY:sha-FULL_COMMIT` |
| Container start command / entrypoint override | **Blank** (use image entrypoint) |
| Container disk | **400 GB** |
| Volume disk | **0 GB** |
| Network / Global Volume | **None** |
| HTTP ports | **8787 only** |
| TCP ports | **None** |
| SSH / Jupyter | **Disabled** |
| Required environment | `ARTEX_PASSWORD={{ RUNPOD_SECRET_artex_password }}` |
| Optional download credential | `HF_TOKEN` linked to a RunPod secret, if required |

Create the `artex_password` RunPod secret once: a random password with at least 16 characters, at most 72 UTF-8 bytes. Username is **ARTEX**. Never put a password in this repository. The model is public; `HF_TOKEN` is normally unnecessary.

On deployment select **2 × RTX PRO 6000 Blackwell (96 GB each)**, **at least 282 GB RAM**, and **32 vCPUs**. Select a host supporting **CUDA 13.0** (NVIDIA driver 580 or newer). GPU allocation, host RAM and CPU availability are deployment choices, not guaranteed by the template. Shared memory must be at least 1 GiB (8 GiB recommended); the image uses multiprocess tensor parallelism. With ordinary Docker use `--gpus all --shm-size=8g`; RunPod supplies the GPU/runtime allocation.

After the logs show `READY`, open RunPod's **Connect → HTTP service :8787** (HTTPS proxy), sign in, create an audit with your owned repository and explicit scope, then export its report/results to your computer before terminating. All database, repository and model data is local and disposable. A stop/redeploy can discard the container disk; only reuse files while the disk still exists. No SSH or database setup is needed.

## Configuration

The template mirrors the image defaults. Set these environment variables before deployment:

| Variable | Default / meaning |
| --- | --- |
| `MODEL_ID` | `RedHatAI/GLM-5.3-Flash-NVFP4` |
| `MODEL_REVISION` | Pinned HF commit in the template; change/clear when changing model |
| `MODEL_PATH` | Optional complete local HF snapshot; bypass download |
| `SERVED_MODEL_NAME` | `artex-local` (ARTEX automatically uses it) |
| `TENSOR_PARALLEL_SIZE` | `2` |
| `MAX_MODEL_LEN` | `65536` |
| `CPU_OFFLOAD_GB` | `24` **per GPU**, a provisional memory-fit setting |
| `MAX_NUM_SEQS` / `MAX_NUM_BATCHED_TOKENS` | `2` / `2048` |
| `KV_CACHE_DTYPE` | `fp8` |
| `TOOL_CALL_PARSER` / `REASONING_PARSER` | `glm47` / `glm45` |
| `ARTEX_WORKERS` | `1`; one active audit at a time, additional tasks queue |
| `ARTEX_REASONING_EFFORT` | `high`; use `low` for shorter reasoning |
| `ENFORCE_EAGER` | `1`: avoid graph compilation startup/memory costs; `0` enables graphs |
| `GPU_MEMORY_UTILIZATION` | Unset: use vLLM 0.34's automatic memory sizing |
| `HF_HOME` / `HF_HUB_CACHE` | `/opt/models` / `/opt/models/hub` on local disk |
| `DOWNLOAD_WORKERS` / `DISK_RESERVE_GIB` | `16` / `25` |
| `STARTUP_TIMEOUT` | `3600` seconds |
| `GPU_INTEGRATION_TEST` | `0`; set `1` for the automated hardware acceptance test |

The approximately 184 GiB checkpoint leaves very little of 192 GB VRAM for runtime buffers and KV cache. The [current upstream recipe](https://github.com/vllm-project/vllm/blob/main/recipes/models/zai-org/GLM-5.3-Flash.yaml) lists a higher minimum for NVFP4. CPU offload uses the host RAM to make room, but can substantially reduce generation speed. The default is an unmeasured starting point, not a fit/performance guarantee. The hardware test must establish feasibility. If capacity fails, lower `MAX_MODEL_LEN` to `32768` or increase offload; if memory permits, reduce offload for speed. ARTEX compaction is configured to the same context rounded down to decimal thousands (65K by default), rather than its upstream 200K default. Contexts below 32K are rejected because this ARTEX build has a 32K compaction floor. This image does not silently switch models or downgrade context.

Downloads use HF's existing cache, concurrent Xet transfers, and no second weight copy. vLLM loads directly from the snapshot with lazy mmap suited to local storage. No runtime `pip`, `apt`, Git tool downloads or kernel-wheel downloads. Device-specific JIT/warmup can still occur; precompiled kernel wheels cannot eliminate every GPU-specific compilation. A fresh pod must also pull the container image: six-minute model downloads are not a startup SLA.

## Compatibility and upstream reuse

Checked 2026-11-29: the [latest stable vLLM release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) is 0.34.0 and [pins FlashInfer 0.7.3](https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/cuda.txt). Main currently pins 0.7.4; no newer stable, officially supported 0.7.5 combination was found. This build deliberately uses the supplied known-working override: **vLLM 0.34.0 + FlashInfer Python/cubin 0.7.5 + JIT cache 0.7.5+cu130 + ninja-build + build-time `vllm download-kernels`**. The build also repairs the official image's OpenTelemetry version skew by pinning its API/SDK/OTLP exporter to 1.45.2 and Prometheus exporter to 0.66b2, removing the unused LMCache addon that requires older OTel. FlashInfer's new `portalocker` dependency is pinned to 4.4.2. It retains [upstream's intentional NCCL 2.31.2 override](https://github.com/vllm-project/vllm/blob/v0.34.0/docker/Dockerfile) for DeepEPv2 (PyTorch metadata requests 2.30.7). `pip check` must report exactly the two documented FlashInfer/NCCL pin exceptions; any other conflict fails the build. No dependency metadata is rewritten to hide the conflict. On GPU-free builders, the Dockerfile invokes the exact upstream `download-kernels` subcommand implementation directly: v0.34's top-level CLI otherwise initializes serving arguments and fails device detection before reaching the downloader.

Parsers follow the [Red Hat checkpoint's serving example](https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4/blob/main/README.md). Python frontend/tokenizer auto avoids depending on newer native Rust rendering changes. ARTEX source and the official vLLM image are pinned in [docker-bake.hcl](docker-bake.hcl). Updating these is deliberate.

Inspected [ARTEX Dockerfile](https://github.com/BaaRai/ARTEX/blob/becc47a58fa8859274a9fcd5cd9e599173f5445b/Dockerfile), [Compose](https://github.com/BaaRai/ARTEX/blob/becc47a58fa8859274a9fcd5cd9e599173f5445b/docker-compose.yml), [RunPod's vLLM worker](https://github.com/runpod-workers/worker-vllm/blob/main/Dockerfile), and [RunPod template guidance](https://docs.runpod.io/pods/templates/manage-templates). The worker's serverless wrapper/network-volume defaults are not needed for a Pod. ARTEX's native login, schema migrations, model environment configuration and executor isolation are reused. This focused repository-audit image includes Git, ripgrep, Python, Node/npm, curl, jq, SQLite and nmap; upstream's optional BBOT/browser/recon toolbox is not installed. Tasks requiring additional language runtimes or browser tooling need those baked into the image first.

## Validation and operation

```bash
# Real ARTEX and PostgreSQL; inference is explicitly mocked in this test only.
BASE_IMAGE=ubuntu:24.04 INSTALL_INFERENCE=0 IMAGE=artex-runpod:cpu-test bash scripts/build.sh
chmod +x tests/mock-vllm.py
python3 tests/cpu-smoke.py
```

**Single GPU acceptance test:** deploy the same saved template with `GPU_INTEGRATION_TEST=1`. It automatically tests GPU occupancy, dependency versions, private listeners, login protection, inference, a near-full-context prefill, automatic tool calling and the tool-result round trip, ARTEX streaming connectivity, and an audit of the baked, owned Git fixture. It waits for task completion, verifies a stored finding and exports a report. Look for `GPU_INTEGRATION_PASS`; inspect/download `integration-results/` through ARTEX's workspace. Failure writes `result.json`, logs `GPU_INTEGRATION_FAIL`, and stops the stack with exit code 1. Logs are available in RunPod; files remain on the local disk only as long as the pod keeps it. Restore `GPU_INTEGRATION_TEST=0` for normal audits. The test never creates an external scan target.

Supervisor gates startup, watches service exits and health, and stops gateway → bootstrap → ARTEX → vLLM → PostgreSQL on termination. PostgreSQL uses generated, persistent local SCRAM credentials and a non-superuser ARTEX role. Only the authenticated gateway listens publicly; ARTEX's backend, vLLM (also key-protected) and PostgreSQL bind to loopback. Docker health checks issue a database query and probe ARTEX/auth/vLLM. ARTEX's console log is root-only at `/run/artex/artex.log`; no isolation bypass is enabled.
