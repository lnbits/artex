# syntax=docker/dockerfile:1.7
ARG BASE_IMAGE=vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
FROM postgres:16-bookworm AS postgres-upstream
FROM node:22-bookworm-slim AS node
FROM ${BASE_IMAGE}
ARG ARTEX_REVISION
# Only the CPU smoke build disables inference installation. Never publish that image.
ARG INSTALL_INFERENCE=1
ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/usr/lib/postgresql/16/bin:${PATH} \
    HF_HOME=/opt/models HF_HUB_CACHE=/opt/models/hub HF_XET_CACHE=/opt/models/xet \
    HF_XET_HIGH_PERFORMANCE=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 \
    VLLM_CACHE_ROOT=/opt/cache/vllm VLLM_USE_RUST_FRONTEND=0 \
    VLLM_ENGINE_READY_TIMEOUT_S=3600 TOKENIZERS_PARALLELISM=false \
    MODEL_ID=RedHatAI/GLM-5.3-Flash-NVFP4 \
    MODEL_REVISION=4756632d3fdf88095feaa87974d41354b2afdca4 \
    SERVED_MODEL_NAME=artex-local TENSOR_PARALLEL_SIZE=2 MAX_MODEL_LEN=65536 \
    CPU_OFFLOAD_GB=24 MAX_NUM_SEQS=2 MAX_NUM_BATCHED_TOKENS=2048 \
    KV_CACHE_DTYPE=fp8 TOOL_CALL_PARSER=glm47 REASONING_PARSER=glm45 \
    ENFORCE_EAGER=1 STARTUP_TIMEOUT=3600 GPU_INTEGRATION_TEST=0 \
    ARTEX_UPDATE_CHECK=0 ARTEX_JWT_KEY_DIR=/opt/state/keys
RUN printf '#!/bin/sh\nexit 101\n' > /usr/sbin/policy-rc.d \
    && apt-get update && apt-get install -y --no-install-recommends \
       ca-certificates curl git ripgrep jq unzip sqlite3 nmap dnsutils netcat-openbsd iproute2 \
       python3 python3-venv postgresql-16 postgresql-client-16 gosu locales \
       supervisor tini nginx ninja-build build-essential \
    && rm -rf /var/lib/apt/lists/* /etc/nginx/sites-enabled/default \
    && localedef -i en_US -c -f UTF-8 -A /usr/share/locale/locale.alias en_US.UTF-8
# Reuse the official PostgreSQL initialization lifecycle with Ubuntu's native binaries.
COPY --from=postgres-upstream /usr/local/bin/docker-entrypoint.sh /usr/local/bin/postgres-entrypoint.sh
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
# Deliberate, narrow upstream pin exception; never allow pip to replace vLLM/torch.
RUN if [ "$INSTALL_INFERENCE" = 1 ]; then \
      python3 -m pip install --no-cache-dir --no-deps flashinfer-python==0.7.5 \
      && python3 -m pip install --no-cache-dir --no-deps \
         flashinfer-cubin==0.7.5 --index-url https://flashinfer.ai/whl \
      && python3 -m pip install --no-cache-dir --no-deps \
         flashinfer-jit-cache==0.7.5+cu130 --index-url https://flashinfer.ai/whl/cu130; fi
# v0.34's top-level CLI initializes serve/DeviceConfig even for download-kernels,
# which fails on CPU CI builders. Invoke that exact upstream subcommand directly.
RUN if [ "$INSTALL_INFERENCE" = 1 ]; then \
      python3 -c 'from argparse import Namespace; from vllm.entrypoints.cli.download_kernels import DownloadKernelsSubcommand; DownloadKernelsSubcommand.cmd(Namespace(dry_run=False))'; fi
# The optional LMCache addon pins old OTel; this local, non-KV-offload setup does not use it.
# Align OTel and install the new FlashInfer dependency without resolving vLLM/torch.
RUN if [ "$INSTALL_INFERENCE" = 1 ]; then \
      python3 -m pip uninstall -y lmcache \
      && python3 -m pip install --no-cache-dir 'portalocker[win32]==4.4.2' \
        opentelemetry-api==1.45.2 opentelemetry-sdk==1.45.2 \
        opentelemetry-exporter-otlp==1.45.2 opentelemetry-exporter-prometheus==0.66b2; fi
COPY container/check-dependencies.py /opt/runpod/check-dependencies.py
RUN if [ "$INSTALL_INFERENCE" = 1 ]; then python3 /opt/runpod/check-dependencies.py; fi
# Named contexts below come from docker-bake.hcl: upstream's unmodified build stage.
COPY --from=artex-build /out/artex /app/artex
COPY --from=artex-source /skills /app/skills
COPY --from=artex-source /LICENSE /app/LICENSE
COPY container/ /opt/runpod/
COPY tests/gpu-integration.py /opt/runpod/gpu-integration.py
COPY tests/fixture/ /opt/audit-fixture/
RUN install -m 0644 /opt/runpod/nginx.conf /etc/nginx/nginx.conf \
    && chmod +x /opt/runpod/entrypoint.sh /opt/runpod/init-db.sh \
    && mkdir -p /docker-entrypoint-initdb.d /opt/models /opt/cache /opt/state /app/data \
    && ln -s /opt/runpod/init-db.sh /docker-entrypoint-initdb.d/10-artex.sh \
    && git -C /opt/audit-fixture init -q \
    && git -C /opt/audit-fixture add . \
    && git -C /opt/audit-fixture -c user.name=ARTEX -c user.email=test@localhost commit -qm 'Owned audit fixture' \
    && find / -xdev -type f -perm /6000 -exec chmod a-s {} +
LABEL org.opencontainers.image.title="ARTEX RunPod" \
      org.opencontainers.image.licenses="AGPL-3.0" \
      io.artex.upstream.revision="${ARTEX_REVISION}"
WORKDIR /app
EXPOSE 8787
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=15s --start-period=60m --retries=3 \
    CMD ["python3", "/opt/runpod/service.py", "health"]
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/runpod/entrypoint.sh"]
CMD []
