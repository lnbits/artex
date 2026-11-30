# ARTEX on RunPod

Default: **Qwen/Qwen3-Coder-Next-FP8**. The selected model downloads automatically. vLLM fits the context to available GPU memory; ARTEX uses that limit.

## Setup

1. Use the updated Docker image from the publish workflow or [Releases](https://github.com/lnbits/artex/releases). Pushing to `main` builds a new image.
2. Create a private GPU Pod template:
   - **Container disk: 100 GB**
   - **Pod-local volume disk: 300 GB+**, mounted at **`/workspace`**
   - **Network/global volume: none**
   - **HTTP port: 8787**; leave start command blank.
3. Create a RunPod secret `artex_password` (16+ characters, maximum 72 UTF-8 bytes), then add:

   ```text
   ARTEX_PASSWORD={{ RUNPOD_SECRET_artex_password }}
   ```

4. Choose suitable GPUs with a CUDA 13-compatible driver. Allow enough VRAM for the chosen model and concurrent requests.
5. Deploy, wait for **`READY: ARTEX, PostgreSQL and vLLM`**, open **Connect → HTTP :8787**, and sign in as **ARTEX**.

## Optional overrides

| RunPod environment variable | Effect |
| --- | --- |
| `MODEL_ID=owner/model` | Download and serve another Hugging Face model |
| `ARTEX_WORKERS=6` | Six workers per audit; unset preserves ARTEX settings (initially 3) |
| `TENSOR_PARALLEL_SIZE=2` | Use two GPUs; Qwen defaults to 1 |
| `MAX_MODEL_LEN=65536` | Override automatic context fitting |
| `HF_TOKEN` | Access gated/private models |

Qwen3-Coder-Next and GLM-5.3-Flash checkpoints select their parsers automatically. Other models may need `TOOL_CALL_PARSER` and `REASONING_PARSER`. Choose a checkpoint supported by the bundled vLLM build and your GPUs; no RTX-specific backend is selected automatically.

Six workers does not guarantee six simultaneous full-context requests. [Advanced settings and the optional original GLM/RTX preset](VALIDATION.md#selectable-models-and-pod-local-storage--2026-11-30).

**Export reports before stopping/replacing the pod.** Only model weights use the pod-local volume; database and audits use container storage. ARTEX remains pinned to the legacy build. [Technical details and validation](VALIDATION.md).
