# syntax=docker/dockerfile:1.7
ARG BASE_IMAGE=vllm/vllm-openai:nightly@sha256:8e6e3752946ff2dde451b313cbaec2ea8e7b52221b21bfbcf53fb68dd4f4c42e
FROM postgres:16-bookworm AS postgres-upstream
FROM node:22-bookworm-slim AS node
FROM ${BASE_IMAGE}
ARG ARTEX_REVISION
# Only the CPU smoke build disables inference installation. Never publish that image.
ARG INSTALL_INFERENCE=1
ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/usr/lib/postgresql/16/bin:${PATH} \
    HF_HOME=/workspace/huggingface HF_HUB_CACHE=/workspace/huggingface/hub HF_XET_CACHE=/workspace/huggingface/xet \
    VLLM_CACHE_ROOT=/opt/cache/vllm \
    VLLM_ENGINE_READY_TIMEOUT_S=3600 \
    TINI_SUBREAPER=1 STARTUP_TIMEOUT=3600 \
    ARTEX_JWT_KEY_DIR=/opt/state/keys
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
# Keep the model publisher's validated inference stack intact. In particular,
# do not layer the former v0.34 FlashInfer/NCCL/OpenTelemetry overrides onto it.
COPY container/check-dependencies.py /opt/runpod/check-dependencies.py
RUN if [ "$INSTALL_INFERENCE" = 1 ]; then python3 /opt/runpod/check-dependencies.py; fi
# Named contexts below come from docker-bake.hcl: upstream's unmodified build stage.
COPY --from=artex-build /out/artex /app/artex
COPY --from=artex-source /skills /app/skills
COPY --from=artex-source /LICENSE /app/LICENSE
COPY container/ /opt/runpod/
COPY tests/gpu-integration.py /opt/runpod/gpu-integration.py
COPY tests/check-vllm-args.py /opt/runpod/check-vllm-args.py
COPY tests/fixture/ /opt/audit-fixture/
RUN install -m 0644 /opt/runpod/nginx.conf /etc/nginx/nginx.conf \
    && chmod +x /opt/runpod/entrypoint.sh /opt/runpod/init-db.sh \
    && mkdir -p /docker-entrypoint-initdb.d /workspace/huggingface /opt/cache /opt/state /app/data \
    && ln -s /opt/runpod/init-db.sh /docker-entrypoint-initdb.d/10-artex.sh \
    && git -C /opt/audit-fixture init -q \
    && git -C /opt/audit-fixture add . \
    && git -C /opt/audit-fixture -c user.name=ARTEX -c user.email=test@localhost commit -qm 'Owned audit fixture' \
    && find / -xdev -type f -perm /6000 -exec chmod a-s {} +
# Validate the selectable serving profiles during builds without loading model weights.
RUN if [ "$INSTALL_INFERENCE" = 1 ]; then python3 /opt/runpod/check-vllm-args.py; fi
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
