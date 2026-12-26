"""Hy-MT3 (llama.cpp) translator backend tests (subprocess, no torch needed).

The hy-mt3 cards only exist when DAMAI_HYMT3_URL is set at import time, so the
whole probe runs in a subprocess with a fake urllib.request.urlopen standing in
for the llama-server container (health + /v1/chat/completions).
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_PROBE = r"""
import io, json, os, sys, urllib.request

sys.path.insert(0, {root!r})
os.environ["DAMAI_EMBEDDER"] = "0"
os.environ["DAMAI_ENGINE"] = "translator"
os.environ["DAMAI_HYMT3_URL"] = "http://llama-test:8104"

import translator.engine as te
from translator.api import MODEL_CARDS

requests_seen = []

class _Resp:
    def __init__(self, payload):
        self._b = json.dumps(payload).encode()
        self.status = 200
    def read(self):
        return self._b
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False

def fake_urlopen(req, timeout=None):
    url = req.full_url if hasattr(req, "full_url") else str(req)
    if url.endswith("/health"):
        return _Resp({{"status": "ok"}})
    if url.endswith("/v1/chat/completions"):
        body = json.loads(req.data.decode())
        prompt = body["messages"][0]["content"]
        requests_seen.append(prompt)
        text = prompt.split(": ", 1)[1]
        out = "EN<" + text + ">" if "into English" in prompt else "ZH<" + text + ">"
        return _Resp({{"choices": [{{"message": {{"content": out}}}}]}})
    raise AssertionError("unexpected url: " + url)

urllib.request.urlopen = fake_urlopen

# probe flips both hy models to ready
ok = te._hy_probe_once()
snap = te.snapshot()

out_zh = te.translate_batch("hy-mt3-zh-en", ["第一句", "", "第二句"])
out_en = te.translate_batch("hy-mt3-en-zh", ["hello"])
blank_only = te.translate_batch("hy-mt3-zh-en", ["   "])
try:
    te.translate_batch("hy-mt3-zh-en", ["x"]) if snap["models"]["hy-mt3-zh-en"]["status"] != "ready" else None
except Exception as e:
    err = str(e)
else:
    err = None

print(json.dumps({{
    "model_names": list(te.MODEL_NAMES),
    "hy_names": list(te.HYMT3_MODEL_NAMES),
    "cards": [c["id"] for c in MODEL_CARDS],
    "hy_card": {{c["id"]: c for c in MODEL_CARDS}}["hy-mt3-zh-en"]["dam_ai"],
    "probe_ok": ok,
    "hy_state": snap["models"]["hy-mt3-zh-en"]["status"],
    "hy_device": snap["models"]["hy-mt3-zh-en"]["device"],
    "aggregate": snap["status"],
    "out_zh": out_zh,
    "out_en": out_en,
    "blank_only": blank_only,
    "prompts": requests_seen,
    "err": err,
}}))
"""


def _probe() -> dict:
    code = _PROBE.format(root=str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_hymt3_models_and_cards():
    doc = _probe()
    assert doc["hy_names"] == ["hy-mt3-zh-en", "hy-mt3-en-zh"]
    assert doc["model_names"] == [
        "opus-mt-zh-en", "opus-mt-en-zh", "hy-mt3-zh-en", "hy-mt3-en-zh",
    ]
    assert doc["cards"] == [
        "opus-mt-zh-en", "opus-mt-en-zh", "hy-mt3-zh-en", "hy-mt3-en-zh",
    ]
    card = doc["hy_card"]
    assert card["task"] == "translation"
    assert card["pair"] == "zh-en"
    assert card["engine"] == "llama.cpp"
    assert card["loader"] == "gguf"
    assert card["gguf"] == "Hy-MT3-1.8B-Q4_K_M.gguf"
    assert card["quant"] == "Q4_K_M"
    assert card["device"] == "cpu"  # default device


def test_hymt3_probe_marks_ready_and_aggregates():
    doc = _probe()
    assert doc["probe_ok"] is True
    assert doc["hy_state"] == "ready"
    assert doc["hy_device"] == "cpu"
    # opus models are never loaded in this fake probe, so the aggregate stays idle
    assert doc["aggregate"] == "idle"
    assert doc["err"] is None


def test_hymt3_translate_order_blanks_and_prompt():
    doc = _probe()
    assert doc["out_zh"] == ["EN<第一句>", "", "EN<第二句>"]
    assert doc["out_en"] == ["ZH<hello>"]
    assert doc["blank_only"] == ["   "]
    prompts = doc["prompts"]
    assert len(prompts) == 3  # blank input never hits the model
    assert prompts[0] == (
        "Translate the following segment into English, "
        "without additional explanation: 第一句"
    )
    assert prompts[-1].startswith(
        "Translate the following segment into Chinese, "
        "without additional explanation: hello"
    )
