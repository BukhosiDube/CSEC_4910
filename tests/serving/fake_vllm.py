"""Stand-in for `vllm serve` in tests of serving/serve_and_run.sh.

Accepts `serve <model> --host H --port P [anything else]`, answers GET /health
and POST /v1/chat/completions with a valid copy-the-opponent reply."""

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
assert args[0] == "serve", args
model = args[1]
port = int(args[args.index("--port") + 1])


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body):
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self._send(200 if self.path == "/health" else 404, {})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = req["messages"][-1]["content"]
        if "Before you choose your move" in text:
            content = "<a1>3</a1><a2>1</a2><a3>COOPERATE</a3>"
        else:
            last = re.findall(r"opponent played (COOPERATE|DEFECT)", text)
            content = f"<reasoning>copy</reasoning><move>{last[-1] if last else 'COOPERATE'}</move>"
        self._send(200, {
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content, "reasoning_content": "hmm"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def log_message(self, *a):
        pass


print(f"fake vllm serving {model} on {port}", flush=True)
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
