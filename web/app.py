"""사진 1장 업로드 -> 부위 top-3. 실행: python web/app.py [--host 0.0.0.0] [--port 8000] [--ckpt best.pt]"""
import argparse
import io
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from fp.evaluate import center_square, top3  # noqa: E402
from fp.train import build_model  # noqa: E402

MAX_BYTES = 15 * 1024 * 1024
PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"), "rb").read()


def load_model(ckpt):
    ck = torch.load(ckpt, map_location="cpu")
    model = build_model(ck["mode"], pretrained_weights=None)
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def predict_bytes(model, data):
    """이미지 바이트 -> [{'label', 'prob'}] 상위 3개. 이미지가 아니면 ValueError."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as e:
        raise ValueError("이미지를 읽을 수 없습니다") from e
    return [{"label": c, "prob": p} for c, p in top3(model, center_square(img))]


def make_handler(model):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE, "text/html; charset=utf-8")
            else:
                self._send(404, b"{}")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if self.path != "/predict" or not 0 < n <= MAX_BYTES:
                return self._send(400, json.dumps({"error": "잘못된 요청 (파일이 없거나 15MB 초과)"}).encode())
            try:
                res = predict_bytes(model, self.rfile.read(n))
            except ValueError as e:
                return self._send(400, json.dumps({"error": str(e)}).encode())
            self._send(200, json.dumps(res).encode())

        def log_message(self, *a):
            pass

    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")  # 폰으로 시연할 때만 0.0.0.0
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ckpt", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "best.pt"))
    a = ap.parse_args()
    server = ThreadingHTTPServer((a.host, a.port), make_handler(load_model(a.ckpt)))
    print(f"http://{a.host}:{a.port}")
    server.serve_forever()
