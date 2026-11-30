# Validation record

Current default: **Qwen/Qwen3-Coder-Next-FP8**, with automatic vLLM context fitting. `MODEL_ID` selects another checkpoint; the original GLM/RTX handover recipe is an explicit opt-in preset. `ARTEX_WORKERS` is optional and overrides workers per task only when explicitly set. The earlier sections are historical; the selectable-model section below records the latest checks.

Recorded 2026-11-29. This file separates executed checks from tests supplied for later execution.

- Source review: ARTEX build, Compose, authentication, executor isolation, configuration and audit/report API; official vLLM image/requirements/kernel downloader; Red Hat model card; RunPod worker and template documentation.
- Python compilation, Bash syntax, template JSON and production Bake graph checks: passed. Nginx configuration validation passed with its runtime directory present. Four download/cache tests passed (cached checkpoint reuse without duplicate space, disk-space failure, local snapshot reuse, incomplete local path rejection).
- CPU image: built using ARTEX's pinned, unmodified Docker build stage, Ubuntu 24.04 and PostgreSQL 16.
- CPU service test: **passed**, both on the small CPU test image and on the final production image (only inference mocked). Embedded UI HTML served through the public gateway also passed. Real PostgreSQL initialization and SQL query, real ARTEX migrations/startup, its built-in executor-isolation self-test, automated password setup, rejected unauthenticated access and wrong password, authenticated API access, 65K context and single-worker configuration, streaming connectivity to a mock LLM, secret file protection from UID 10001, denied passwordless database access, graceful stop, state-preserving restart, and fail-fast exit code 1 after killing the inference process. No real model inference is implied.
- Owned fixture reproduction: passed locally (`python3 tests/fixture/app.py`), demonstrating the intentional in-memory SQL injection. Copying the Git repository into a task directory, inspecting it with Git, and reproducing the issue also passed as executor UID 10001 inside the container. This does not validate model-driven auditing.
- Pinned vLLM base inspection: confirmed vLLM 0.34.0, PyTorch CUDA 13.0 and packaged native GPU extensions. The default inference flags passed the pinned vLLM argument parser in a parser-only CPU-platform test; no model was instantiated.
- Full production image build: **passed**. Local tag `artex-runpod:local`; image ID `sha256:1b63168cb5fe72227dfcede87075e552960d9eadb44b6c47242ae2aac5d1379a`; Docker reports 39,478,954,691 bytes (about 36.8 GiB, uncompressed layer size). No model downloads were performed and `/opt/models` contains no safetensors weights.
- Build-time kernel download: **passed**, using the unchanged upstream subcommand directly to avoid its top-level CLI's GPU-free device-detection failure. Verified `flashinfer-jit-cache-sm120f==0.7.5+cu130` in the final image.
- Dependency validation: **passed with the two explicit exceptions documented in README**: the requested FlashInfer override and the official image's intentional NCCL override. Added FlashInfer's required Portalocker 4.4.2, aligned OpenTelemetry packages and removed the unused LMCache addon that required an incompatible older OpenTelemetry API. All other `pip check` conflicts are rejected.
- RunPod GPU integration: **not run**. No target GPU hardware was used. Real GLM inference, tool calling, context fit, offload performance and model-driven repository audit remain unverified.
- GHCR publication / saved RunPod template: **not performed**. Workflow and template configuration are provided; this folder has no configured remote repository or RunPod account.

## CI follow-up — 2026-11-30

- [Workflow run 46412150928](https://github.com/lnbits/artex/actions/runs/46412150928), commit `27356ab721d2ebfaa5b730ce5907cc5dc90ff15f`: **passed** on the public repository's standard `ubuntu-24.04` runner, without a paid runner or `ARTEX_BUILD_RUNNER` override. The CPU job built upstream ARTEX and passed its service smoke test; the publish job reused that exact binary/assets, built the full production image, passed dependency checks and pushed it to GHCR.
- Runner storage: this run received a 145 GiB root disk. Pinned cleanup/pooling actions made a 117 GiB Docker filesystem. The earlier failed runner had a 72 GiB root disk; fitting the full build on that smaller layout has not been verified.
- Published image: `ghcr.io/lnbits/artex:sha-27356ab721d2ebfaa5b730ce5907cc5dc90ff15f`; manifest index digest `sha256:db0e4d60afe7454e2109e0757a4a6f00217c54a1ba9471826bfb3b15fb12df55`. Anonymous manifest inspection returned HTTP 401: make the GHCR package public or configure RunPod registry credentials before deployment.
- Local artifact-reuse build and real ARTEX/PostgreSQL CPU smoke test: **passed**. Workflow lint and Bake context overrides: **passed**.
- This was a branch/manual verification, so the tag-only GitHub Release job was correctly skipped. No RunPod GPU test was performed.

## RunPod follow-up — 2026-11-30

- Tested `v0.3.0` on two RTX PRO 6000 Blackwell GPUs with tensor parallelism 2, 65,536-token context and 24 GiB CPU offload per GPU. The downloaded model loaded on both GPUs. GPU dependencies, loopback listeners, authentication, basic inference, automatic tool calls and the tool-result round trip, near-full-context inference, and ARTEX streaming model connectivity passed in the acceptance run.
- Corrected a false failure: the model legitimately returned `4` without reasoning for the simple arithmetic prompt. A separate reasoning probe returned the correct count and a nonempty separate reasoning field on the actual GPUs.
- Full repository audit/export acceptance is **not passed**. The fixture task was paused/deleted by the operator during the test. Cleanup attempted to pause an already paused task and masked the original failure with HTTP 409. The test now preserves the original failure and saves the last observed task status.
- A diagnostic failure previously exited bootstrap and restarted all services. Startup now logs the acceptance failure and continues health monitoring; the standalone test still returns nonzero. Local regression tests verify that a failed acceptance test leaves the watchdog running and that persistent service-health failures still fail bootstrap. All eight local unit tests passed; Python compilation and whitespace checks passed.
- On the live pod, disabled automatic acceptance-test reruns in the bootstrap supervisor configuration and restarted only bootstrap. ARTEX, PostgreSQL, vLLM and gateway PIDs remained unchanged and the full health check passed. Browser login was confirmed by the operator. The chat API recorded a successful response to `are you there?` after approximately 54 seconds; this is evidence of connectivity, not a claim of satisfactory interactive performance.
- These follow-up changes are not part of the already published `v0.3.0` image. Merge the fix branch and publish a new tag for future deployments. GPU acceptance remains incomplete until an uninterrupted fixture audit and export pass.

## GLM performance correction — 2026-11-30

- The original deployment used 24 GiB CPU offload per GPU, eager execution and high reasoning effort. Observed ARTEX chat round trips took approximately 54 and 40 seconds. Its automatic cache allocation advertised capacity for about 33 full-length contexts despite a two-request serving limit.
- Memory profiling with no offload measured 88.68 GiB of loaded model weights per GPU. No-offload startup failed during kernel initialization, both with automatic cache sizing and with a 2 GiB explicit cache plus a 512-token prefill batch. Weight fit alone did not establish runtime fit; zero offload is not the selected configuration.
- The correction under hardware validation uses 4 GiB CPU offload per GPU, a 2 GiB KV cache budget per GPU, 512-token prefill batches, CUDA graphs and low ARTEX reasoning effort. Model, quantization, parsers and 65,536-token context remain unchanged.
- Real ARTEX/PostgreSQL CPU smoke test with the updated wrapper: **passed** using a small derived image. `GPU_INTEGRATION_TEST=1` deliberately fails on the CPU-only test machine; services remain available, authentication and mock streaming work, state survives restart, and killing the mock inference service still causes fail-fast shutdown. This is not GPU inference evidence.

## Restore upstream behaviour — 2026-11-30

- Removed the wrapper's single-worker setting, enabled one-audit cap, forced web-search setting and forced reasoning effort. Upstream ARTEX defaults are three concurrent workers per task, no enabled task concurrency cap and unspecified reasoning effort. The old README incorrectly described worker count as the number of simultaneous audits.
- The RunPod template now supplies only the password secret. The image no longer supplies a two-sequence cap, eager-execution preference, HF transfer tuning, tokenizer-parallelism override or disabled ARTEX update check. The wrapper no longer disables custom all-reduce/FlashInfer autotuning or forces tokenizer/weight-loading strategies.
- Retained model identity/revision, tensor parallelism, parsers, context alignment, private/authenticated service wiring and the existing memory-fit safeguards (4 GiB CPU offload, 2 GiB KV cache, FP8 cache, 512-token prefill, text-only loading). These memory settings are retained conservatively; their exact minimum has not been established.
- Added a one-time PostgreSQL migration before ARTEX restores task loops. It clears matching legacy saved restrictions, including low/high reasoning effort on the local default model profile. Fresh databases are marked after schema creation. Subsequent UI choices are preserved; model setup no longer rewrites an already correctly connected profile.
- All **12 unit tests passed**, including default inference concurrency, legacy environment removal and model preference preservation during context alignment. Python compilation and whitespace checks passed.
- Real ARTEX/PostgreSQL CPU smoke test **passed** on the isolated `artex-runpod:defaults-cpu-test` image derived from the existing CPU image: fresh defaults, simulated legacy database upgrade, preservation of later user settings across restart, authentication, mock streaming, credential isolation and fail-fast shutdown. An initial test-image-only entrypoint permission issue was corrected before this passing run; the production Dockerfile already sets executable permissions.
- **Not deployed or GPU-validated.** No production image publication or live pod change was performed. Removal of the inference request cap and kernel toggles still requires GPU startup, memory and concurrent-throughput validation. Existing RunPod overrides must be removed when deploying the rebuilt image; clearing them on an old image is insufficient.

## Working handover parity — 2026-11-30

The user's native RunPod handover is the configuration baseline. Its model publisher also supplies a [validated image and serving recipe](https://huggingface.co/12fn/GLM-5.3-Flash-NVFP4-W4A16-2x-RTX-PRO-6000). The previous Red Hat checkpoint is a different quantization and is no longer used.

| Item | Current project configuration |
| --- | --- |
| Model | `12fn/GLM-5.3-Flash-NVFP4-W4A16-2x-RTX-PRO-6000` |
| Model revision | `99b40557d4dfb9c70cd7993d18f046dfd6914b3b`, resolved from HF during this review; the handover did not record a revision |
| Inference base | `vllm/vllm-openai:nightly@sha256:8e6e3752946ff2dde451b313cbaec2ea8e7b52221b21bfbcf53fb68dd4f4c42e` |
| vLLM source | `0cbac6cd1305f710e12193596b27488397bcb205`, confirmed by the immutable image metadata |
| Context / sequences | `262144` / `8` |
| CPU weight offload / prefill batch | No overrides; zero offload and the pinned vLLM's prefill default |
| Dtype / quantization | `bfloat16` / `modelopt_mixed` |
| MoE / attention | `humming` / `FLASHINFER_MLA_SPARSE_SM120` |
| KV cache | `fp8_ds_mla`, `2415919104` bytes per GPU; GPU memory utilization `0.98` |
| Graphs | Eager off, compile mode `0`, `FULL_DECODE_ONLY`, capture sizes `[1,2,4,8]` |
| Other kernels | Custom all-reduce disabled, FlashInfer autotuning disabled, KDA prefill `triton` |
| Parsers | Reasoning and tool parser both `glm47`, automatic tool choice on |
| Multimodal / generation | Image/video limits zero; model generation defaults left intact |
| Traffic recording | Restored on `127.0.0.1:8788` |
| Model cache | `/workspace/huggingface`; template uses 100 GB container disk and a 300 GB persistent volume at `/workspace` |

The all-reduce/autotune flags and eight-sequence setting are deliberate here: they are in the supplied working recipe. They replace the previous guessed defaults. The old 4 GiB CPU offload, 512-token prefill cap, 2 GiB cache and v0.34 dependency overrides are removed.

Packaging differences from the native installation:

- ARTEX remains at the project's pinned legacy revision `becc47a58fa8859274a9fcd5cd9e599173f5445b`, as requested. The handover used `256e16a`; this project does not move to the later mandatory Docker-runner architecture. Its upstream build stage and process-isolation self-test remain intact.
- The legacy ARTEX API stores context in decimal thousands, so its compaction setting is `262` (262,000 tokens), safely below the exact 262,144-token server limit. The inference context is not reduced to 65K or 32K.
- The LLM profile is named `default` rather than `glm`; it serves the full model repository name at the same local `/v1` endpoint. The database is named `artex` rather than `artex_legacy`; do not attach a database migrated by a newer, incompatible ARTEX version.
- Nginx exposes port 8787 and forwards to ARTEX on loopback 8789. vLLM, PostgreSQL and the traffic proxy remain private. A generated vLLM API key, automatic database/password setup and supervision are retained. These replace the native installation's manual setup without restricting worker concurrency.
- Packages are supplied by the pinned image, with no runtime UV installation/cache extraction. The old FlashInfer 0.7.5, NCCL and OpenTelemetry replacement steps are removed. The native UV cache workaround is consequently unnecessary.
- Model weights use the retained RunPod volume. Database, audit data and keys remain on container storage, matching the handover's outstanding persistence limitation. No claim of persistent database backups or current container-sandbox isolation is made.

Executed so far: 14 unit tests passed; actual updated CPU Dockerfile build passed; real ARTEX/PostgreSQL service tests passed, including proxy binding, model/context setup, authentication, executor credential isolation, legacy settings migration and preference preservation across restart. Static Python/Bash/Bake checks passed. GPU acceptance now includes eight concurrent short requests plus a separate near-256K request, tool calling/reasoning and the owned fixture audit. Eight full-length simultaneous contexts are not promised.


## Selectable models and pod-local storage — 2026-11-30

- Default checkpoint: `Qwen/Qwen3-Coder-Next-FP8`, revision `da6e2ed27304dd39abadd9c82ef50e8de67bdd4c`, with `qwen3_coder` tool parsing and no reasoning parser. Its [official model card](https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8) describes a non-thinking model. Qwen uses vLLM's normal batching, cache allocation, quantization detection and GPU memory utilization; no GLM-specific backend settings or CPU offload are applied.
- `MODEL_ID` controls download and serving identity. Known Qwen/GLM IDs select their parser recipes. Other checkpoints require `TOOL_CALL_PARSER`, plus `REASONING_PARSER` when appropriate. An alternate checkpoint never inherits another model's pinned revision. `MODEL_PROFILE=qwen3-coder-next`, `glm-5.3-flash`, `glm-5.3-flash-rtx6000` or `custom` can explicitly select a recipe, including for third-party quantizations; model/hardware compatibility remains the operator's responsibility.
- Context defaults to `--max-model-len auto`, supported by the exact pinned vLLM parser/source. This requests the largest context that fits, not an optimization benchmark for six concurrent workers. ARTEX reads the engine's actual `/v1/models` limit, rounds down to decimal K, and respects its legacy 1M-token cap. Less than 32K fails with a clear error because of ARTEX's compaction floor. Explicit `MAX_MODEL_LEN` remains available.
- Setting `MODEL_PROFILE=glm-5.3-flash-rtx6000` explicitly selects the handover's checkpoint and two-GPU backend/cache/graph/eight-sequence recipe. Merely setting `MODEL_ID` does not activate RTX-specific backends or memory tuning. The 12fn checkpoint retains its format-specific `modelopt_mixed` quantization and `humming` MoE loader; other GLM-5.3-Flash checkpoints use vLLM's detection. No B300-specific preset or performance claim is made. The intentional new difference is automatic context fitting; `MAX_MODEL_LEN=262144` restores the handover's explicit limit. The bundled inference image and ARTEX revision remain pinned as recorded above.
- `ARTEX_WORKERS=6` sets six workers before saved tasks resume and after initial schema creation. Unset leaves saved UI choices/upstream defaults intact. It does not impose an audit concurrency limit or change vLLM's sequence limit. Before resuming saved tasks, the local default LLM profile is also aligned to the selected model and actual context; changing models clears the previous model's reasoning preference.
- Template storage: 100 GB container disk plus 300 GB pod-local volume disk at `/workspace`, no network/global volume. This follows [RunPod's distinction between local volume disks and network/global volumes](https://docs.runpod.io/pods/storage/types). Increase capacity for larger checkpoints or multiple cached models. Model cache persists only while the pod volume is retained; database, keys and audits remain on container storage.
- The publisher's immutable inference image contains two pre-existing `pip check` conflicts: PyTorch requests NCCL 2.29.7 but the image has 2.30.7; OpenTelemetry exporter common 0.66b0 requests SDK ~1.45 while the image has SDK 1.40. These exact exceptions are recorded and allowed; all other conflicts fail the build. No replacement packages are installed. Actual base Python is 3.12.3 (the native handover used 3.12.16).

GPU inference, automatic memory fit and six-worker throughput across GPU/model combinations have not been measured here. `GPU_INTEGRATION_TEST=1` runs concurrent short requests, tool calling, a separate long-context probe and an owned-fixture audit on the deployed pod; reasoning checks run only for models with a reasoning parser.

Advanced serving overrides: `MODEL_REVISION`, `SERVED_MODEL_NAME`, `DTYPE`, `QUANTIZATION`, `MOE_BACKEND`, `ATTENTION_BACKEND`, `GPU_MEMORY_UTILIZATION`, `KV_CACHE_DTYPE`, `KV_CACHE_MEMORY_BYTES`, `MAX_NUM_SEQS`, `ADDITIONAL_CONFIG`, `KERNEL_CONFIG`, `COMPILATION_CONFIG`, `LIMIT_MM_PER_PROMPT`, `ENFORCE_EAGER` and `DISABLE_CUSTOM_ALL_REDUCE`. JSON-valued settings are passed as single arguments; boolean settings accept 1/true or 0/false. An empty optional override suppresses that preset argument. GPU count defaults to one, except in the explicit original RTX preset (two); set `TENSOR_PARALLEL_SIZE` to use additional GPUs. No automatic hardware benchmark is performed.

Executed checks for the final configuration:

- **23 unit tests passed**, covering profile separation, checkpoint revision selection, invalid overrides, real reported context alignment and lifecycle behavior.
- **Production image built successfully**: local tag `artex-runpod:models-test`, image ID `sha256:b8fb3e377e2110dad43e28b9b2b3dd60add3517576488ac4f663d734f42bcd38`. Dependency validation and parser-only checks for Qwen, generic GLM, the explicit original RTX recipe, custom models and automatic context passed in the pinned vLLM image.
- **Real ARTEX/PostgreSQL service smoke tests passed**: default Qwen with six workers on the production image, and direct `MODEL_ID` GLM selection with six workers on the CPU image. Inference alone was mocked, reporting 98,304 tokens to verify actual context discovery. Fresh startup, authentication, streaming connectivity, loopback traffic proxy, credential isolation, legacy setting migration, model/context realignment, explicit worker restoration, saved preferences and fail-fast shutdown all passed across restarts. The earlier no-worker-override test also passed with the upstream default of three and subsequent UI choice of one preserved.
- Python compilation, shell syntax, production Bake graph, template storage and whitespace checks passed. CI now tests both default model startup and a direct model/six-worker override.
- No model weights downloaded, GPU inference run, image pushed or release created in this local verification.

## Hosted AI mode — 2026-11-30

- `MODEL_ID=None` (case-insensitive) disables vLLM autostart, model downloads, local model/context configuration and inference health checks. ARTEX, PostgreSQL, authentication, the traffic proxy and gateway still start normally. Unset/empty `MODEL_ID` retains the Qwen default.
- Hosted providers are configured through System → LLM; bootstrap preserves their settings. `ARTEX_WORKERS` still applies. GPU acceptance is skipped in hosted mode. The shared image still includes inference libraries, so this option reduces runtime GPU/RAM requirements and avoids model-weight downloads, but does not reduce the Docker image download size.
- **25 unit tests passed**. Workflow lint, Python compilation, shell syntax and whitespace checks passed. Updated CPU and full production image builds passed; production image ID `sha256:677ff8cd727d745728d6949ee467f9bc693559d6c5053ec21f4089226cffe4b0`.
- **Hosted-mode service tests passed on both images** without any GPU or inference server/test double: authentication, six workers, health, vLLM remaining stopped, empty model cache, named-volume login/provider persistence after container replacement, and fail-fast shutdown when ARTEX exits. No paid hosted API calls were made; provider credentials in the test were placeholders.
- The existing local-inference service smoke test passed after the change, with inference mocked. CI now also runs `tests/hosted-smoke.py`.
- These hosted-mode changes are local and require a new image build/release; the previously verified `v0.4.0-rc.1` predates this option.
