import io
import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from fp.train import build_model  # noqa: E402
from web.app import make_handler, predict_bytes  # noqa: E402


def png(size=(200, 100)):
    b = io.BytesIO()
    Image.new("RGB", size, (120, 80, 60)).save(b, "PNG")
    return b.getvalue()


def test_predict_bytes_top3_and_bad_input():
    model = build_model("finetune", pretrained_weights=None).eval()
    res = predict_bytes(model, png())
    assert len(res) == 3 and res[0]["prob"] >= res[1]["prob"] >= res[2]["prob"]
    with pytest.raises(ValueError):
        predict_bytes(model, b"not an image")


def test_http_predict_ok_and_400():
    model = build_model("finetune", pretrained_weights=None).eval()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = HTTPConnection("127.0.0.1", srv.server_port)
        c.request("POST", "/predict", body=png())
        r = c.getresponse()
        assert r.status == 200 and len(json.loads(r.read())) == 3
        c.request("POST", "/predict", body=b"junk")
        r = c.getresponse()
        assert r.status == 400 and "error" in json.loads(r.read())
        c.request("GET", "/")
        r = c.getresponse()
        assert r.status == 200
    finally:
        srv.shutdown()
