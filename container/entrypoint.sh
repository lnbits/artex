#!/bin/bash
set -euo pipefail
umask 077
exec python3 /opt/runpod/service.py init
