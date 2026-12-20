"""Minimal stand-in for a vLLM OpenAI server, for CPU tests of the GPU scripts.

Serves /v1/models and streamed /v1/chat/completions. The reply is the text
`answer` (fixed), optionally with token logprobs. Runs in a background thread.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def start(name, answer="The answer is 0.", delay=0.0, logprob=-0.1):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"data": [{"id": name}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(delay)
            toks = answer.split(" ")
            if not req.get("stream"):
                content = [{"token": t, "logprob": logprob} for t in toks]
                body = json.dumps({"choices": [{"message": {"content": answer}, "finish_reason": "stop",
                                                "logprobs": {"content": content} if req.get("logprobs") else None}],
                                   "usage": {"prompt_tokens": 10, "completion_tokens": len(toks)}}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                return
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for i, t in enumerate(toks):
                piece = t if i == 0 else " " + t
                ch = {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            ch = {"choices": [{"delta": {}, "finish_reason": "stop"}],
                  "usage": {"prompt_tokens": 10, "completion_tokens": len(toks)}}
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
