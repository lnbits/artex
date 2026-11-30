"""Supervisor owns shutdown order; any essential service exit fails the container."""
import os
import signal
from pathlib import Path
from supervisor import childutils

while True:
    headers, payload = childutils.listener.wait()
    childutils.listener.ok()
    # All supervised services are long-lived, including the readiness watchdog.
    Path("/run/artex/failed").touch()
    print("Essential service exited: " + payload, file=__import__("sys").stderr, flush=True)
    os.kill(int(Path("/run/artex/supervisord.pid").read_text()), signal.SIGTERM)
