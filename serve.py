"""Minimal HTTP sidecar so non-Python apps can call the verifier.

python serve.py --port 8765
POST /score  {"pairs": [{"claim": "...", "passage": "..."}]}
  -> {"scores": [0.93, ...], "model": "...", "threshold": 0.5}
GET /health -> {"ok": true}
Binds to 127.0.0.1 only. Single-threaded stdlib server, meant for local use; put it
behind a real ASGI server for production or concurrent traffic.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from grounding.model import load_checkpoint, predict_proba

MAX_PAIRS = 256
MAX_CHARS = 4000


def make_handler(model, tok, meta, device, threshold):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.log_request(code)
            # status line, headers and body in ONE write: on some Windows setups a loopback
            # filter drops the second send() on a connection, so header-then-body never arrives.
            head = (f"HTTP/1.0 {code} {self.responses.get(code, ('',))[0]}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
                    "Connection: close\r\n\r\n").encode()
            self.wfile.write(head + data)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True, "model": meta["backbone"]})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/score":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > 4 * MAX_PAIRS * MAX_CHARS:
                    raise ValueError("body too large")
                items = json.loads(self.rfile.read(length))["pairs"]
                if not isinstance(items, list) or len(items) > MAX_PAIRS:
                    raise ValueError(f"pairs must be a list of at most {MAX_PAIRS}")
                pairs = []
                for it in items:
                    c, p = it["claim"], it["passage"]
                    if not isinstance(c, str) or not isinstance(p, str):
                        raise ValueError("claim and passage must be strings")
                    pairs.append((c[:MAX_CHARS], p[:MAX_CHARS]))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return self._send(400, {"error": str(e)})
            scores = predict_proba(model, tok, pairs, meta["max_len"], device) if pairs else []
            self._send(200, {"scores": [round(float(s), 4) for s in scores], "model": meta["backbone"],
                             "threshold": threshold})

        def log_message(self, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    model, tok, meta = load_checkpoint(args.ckpt, args.device)
    server = HTTPServer(("127.0.0.1", args.port), make_handler(model, tok, meta, args.device, args.threshold))
    print(f"serving on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
