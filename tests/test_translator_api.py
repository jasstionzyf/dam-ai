"""translator engine HTTP contract tests (subprocess, heavy deps not needed).

Like test_nsfw.py, the deployment is exercised in a SUBPROCESS with
DAMAI_ENGINE=translator and `engine.translate_batch` faked: importing
server.app with DAMAI_ENGINE=translator in-process would swap module objects
under the other tests.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

fastapi = pytest.importorskip("fastapi")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_PROBE = r"""
import json, os, sys

sys.path.insert(0, {root!r})
os.environ["DAMAI_EMBEDDER"] = "0"
os.environ["DAMAI_ENGINE"] = {engine_env!r}

import translator.engine as te

te.start_loading = lambda: None
te._STATE.update(status={state!r}, error={error!r}, device="cpu", load_ms=1.0)
for _name, _info in te._STATE["models"].items():
    _info.update(status={state!r}, error={error!r}, device="cpu", load_ms=1.0)

calls = []

def fake_translate_batch(name, texts):
    calls.append([name, list(texts)])
    if {translate_raises!r}:
        raise RuntimeError("boom")
    return [t if not t.strip() else ("EN<" + t + ">") for t in texts]

te.translate_batch = fake_translate_batch

from fastapi.testclient import TestClient
from server.app import app

client = TestClient(app)

single = client.post("/v1/translate", json={{
    "model": "opus-mt-zh-en",
    "inputs": [{{"id": "q1", "text": "一个女孩戴着围巾"}}],
}})
en_zh = client.post("/v1/translate", json={{
    "model": "opus-mt-en-zh",
    "inputs": [{{"id": "q2", "text": "a girl wearing a scarf"}}],
}})
batch = client.post("/v1/translate", json={{"inputs": [
    {{"id": "a", "text": "第一句"}},
    {{"id": "b", "text": ""}},
    {{"text": "第二句"}},
]}})
over = client.post("/v1/translate", json={{
    "inputs": [{{"text": "x"}}] * 65,
}})
empty_inputs = client.post("/v1/translate", json={{"inputs": []}})
bad_model = client.post("/v1/translate", json={{
    "model": "nope", "inputs": [{{"text": "x"}}],
}})
bad_item = client.post("/v1/translate", json={{"inputs": [
    {{"id": "ok", "text": "hi"}},
    {{"id": "bad"}},
    "not-an-object",
]}})
print(json.dumps({{
    "healthz": client.get("/healthz").status_code,
    "readyz": client.get("/readyz").json(),
    "models": client.get("/v1/models").json(),
    "model_one": client.get("/v1/models/opus-mt-en-zh").json(),
    "model_missing": client.get("/v1/models/clip-vit-l14").status_code,
    "single": [single.status_code, single.json()],
    "en_zh": [en_zh.status_code, en_zh.json()],
    "batch": [batch.status_code, batch.json()],
    "over": over.status_code,
    "empty_inputs": empty_inputs.status_code,
    "bad_model": bad_model.status_code,
    "bad_item": [bad_item.status_code, bad_item.json()],
    "calls": calls,
}}))
"""


def _probe(engine_env: str = "translator", state: str = "ready",
           error: str | None = None, translate_raises: bool = False) -> dict:
    code = _PROBE.format(root=str(ROOT), engine_env=engine_env, state=state,
                         error=error, translate_raises=translate_raises)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_translator_deployment_http_contract():
    doc = _probe()

    assert doc["healthz"] == 200

    ready = doc["readyz"]
    assert ready["status"] == "ready"
    assert ready["engine"] == "translator"
    assert ready["models"]["opus-mt-zh-en"]["state"] == "ready"
    assert ready["models"]["opus-mt-en-zh"]["state"] == "ready"

    models = doc["models"]
    assert models["object"] == "list"
    assert [m["id"] for m in models["data"]] == ["opus-mt-zh-en", "opus-mt-en-zh"]
    assert all(m["dam_ai"]["task"] == "translation" for m in models["data"])
    assert doc["model_one"]["id"] == "opus-mt-en-zh"
    assert doc["model_missing"] == 404  # registry models not served here

    status, single = doc["single"]
    assert status == 200
    assert single == {"model": "opus-mt-zh-en",
                      "results": [{"id": "q1", "text": "EN<一个女孩戴着围巾>"}]}
    status, en_zh = doc["en_zh"]
    assert status == 200
    assert en_zh["model"] == "opus-mt-en-zh"

    status, batch = doc["batch"]
    assert status == 200
    assert batch["model"] == "opus-mt-zh-en"  # model defaults to zh-en
    assert [r["id"] for r in batch["results"]] == ["a", "b", 2]  # id passthrough + index
    assert batch["results"][1]["text"] == ""  # blank passed through untouched

    assert doc["over"] == 413          # batch cap 64
    assert doc["empty_inputs"] == 400  # inputs must be non-empty
    assert doc["bad_model"] == 400     # model pinned to the two opus-mt names

    status, bad_item = doc["bad_item"]
    assert status == 200               # per-item isolation, batch survives
    assert bad_item["results"][0] == {"id": "ok", "text": "EN<hi>"}
    assert bad_item["results"][1]["text"] is None and bad_item["results"][1]["error"]
    assert bad_item["results"][2]["text"] is None and bad_item["results"][2]["error"]


def test_translator_not_mounted_outside_translator_deployment():
    doc = _probe(engine_env="classic")
    status, _body = doc["single"]
    assert status == 404
    assert all(m["id"] not in ("opus-mt-zh-en", "opus-mt-en-zh")
               for m in doc["models"]["data"])


def test_translator_loading_state_503():
    doc = _probe(state="loading")
    assert doc["readyz"]["status"] == "loading"
    status, body = doc["single"]
    assert status == 503
    assert body["error"]["code"] == "model_not_ready"


def test_translator_error_state_503():
    doc = _probe(state="error", error="RuntimeError: weights missing")
    assert doc["readyz"]["status"] == "degraded"
    status, body = doc["single"]
    assert status == 503
    assert body["error"]["code"] == "model_unavailable"


def test_translator_inference_error_isolated_per_item():
    doc = _probe(translate_raises=True)
    status, body = doc["batch"]
    assert status == 200
    assert all(r["text"] is None and "boom" in r["error"] for r in body["results"])
