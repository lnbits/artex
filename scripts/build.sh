#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
# The same bake graph builds locally and in CI, including upstream's Dockerfile.
if [[ "${1:-}" == --push ]]; then
  shift
  exec docker buildx bake --file docker-bake.hcl --push "$@"
fi
exec docker buildx bake --file docker-bake.hcl --load "$@"
