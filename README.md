# ARTEX on RunPod

The RunPod image defaults to **Qwen/Qwen3-Coder-Next-FP8**. The selected model downloads automatically. vLLM fits the context to available GPU memory; ARTEX uses that limit.

## RunPod setup (local AI)

1. Select the ARTEX RunPod template. It starts the image automatically and exposes **HTTP port 8787**.
2. For a local model, use:
   - **Container disk: 100 GB**
   - **Pod-local volume disk: 300 GB+**, mounted at **`/workspace`**
   - **Network/global volume: none**
3. Create a RunPod secret `artex_password` (16+ characters, maximum 72 UTF-8 bytes), then add:

   ```text
   ARTEX_PASSWORD={{ RUNPOD_SECRET_artex_password }}
   ```

4. Choose suitable GPUs with a CUDA 13-compatible driver. Allow enough VRAM for the chosen model and concurrent requests.
5. Deploy, wait for **`READY: ARTEX, PostgreSQL and vLLM`**, open the pod’s **port 8787 proxy URL** under **Connect → HTTP :8787**, and sign in as **ARTEX**.

## Optional overrides

| RunPod environment variable | Effect |
| --- | --- |
| `MODEL_ID=owner/model` | Download and serve another Hugging Face model |
| `MODEL_ID=None` | Hosted AI only; skip vLLM and model downloads |
| `ARTEX_WORKERS=6` | Six workers per audit; unset preserves ARTEX settings (initially 3) |
| `TENSOR_PARALLEL_SIZE=2` | Use two GPUs; Qwen defaults to 1 |
| `MAX_MODEL_LEN=65536` | Override automatic context fitting |
| `HF_TOKEN` | Access gated/private models |

Qwen3-Coder-Next and GLM-5.3-Flash checkpoints select their parsers automatically. Other models may need `TOOL_CALL_PARSER` and `REASONING_PARSER`. Choose a checkpoint supported by the bundled vLLM build and your GPUs; no RTX-specific backend is selected automatically.

Six workers does not guarantee six simultaneous full-context requests. [Advanced settings and the optional original GLM/RTX preset](VALIDATION.md#selectable-models-and-pod-local-storage--2026-11-30).

**Export reports before stopping/replacing the pod.** Only model weights use the pod-local volume; database and audits use container storage. ARTEX remains pinned to the legacy build. [Technical details and validation](VALIDATION.md).

## Hosted AI: `MODEL_ID=None`

1. In the RunPod template overrides, set **`MODEL_ID=None`** and your **`ARTEX_PASSWORD`**.
2. Deploy the pod and wait for **`READY: ARTEX and PostgreSQL (hosted AI)`**.
3. Open the pod’s **port 8787 proxy URL**, sign in as **ARTEX**, then configure your provider, model and API key under **System → LLM**.

The template starts everything automatically. Hosted mode skips vLLM and model downloads; `ARTEX_WORKERS` still applies. The shared Docker image remains large, but hosted inference needs no local GPU or model-weight storage.
