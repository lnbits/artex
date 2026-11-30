#!/usr/bin/env python3
"""CPU test double, mounted only by cpu-smoke.py. Never copied into the image."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, body, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def authorized(self):
        return self.headers.get("Authorization") == "Bearer " + os.environ["VLLM_API_KEY"]

    def do_GET(self):
        if self.path == "/health":
            return self.send({})
        if not self.authorized():
            return self.send({}, 401)
        self.send({"data": [{"id": "artex-local", "max_model_len": 65536}]})

    def do_POST(self):
        if not self.authorized():
            return self.send({}, 401)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        common = {"id": "cpu-mock", "model": "artex-local", "created": 1}
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, finish in [({"role": "assistant", "content": "OK"}, None), ({}, "stop")]:
                data = dict(common, object="chat.completion.chunk", choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
                self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send(dict(common, object="chat.completion", choices=[{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}]))

ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
