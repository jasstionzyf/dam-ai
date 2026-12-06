"""nsfw engine tests.

Engine-level scoring needs torch/transformers (GPU image); everything else runs
on a CPU-only host: the scoring math is pure python, the model card is static,
and the HTTP envelope is exercised in a SUBPROCESS with `engine.predict` faked
(importing server.app with DAMAI_ENGINE=nsfw in-process would swap module
objects under the other tests, same reason test_degraded.py uses a subprocess).
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("fastapi")

from nsfw import engine  # noqa: E402  (no torch import at module level)
from nsfw.api import MODEL_CARDS, MAX_BATCH  # noqa: E402


def test_max_batch_is_8():
    assert MAX_BATCH == 8


def test_result_from_score_maps_argmax():
    assert engine.result_from_score(0.0) == {"nsfw_score": 0.0, "label": "normal"}
    assert engine.result_from_score(0.032)["label"] == "normal"
    assert engine.result_from_score(0.5)["label"] == "nsfw"  # argmax tie -> nsfw class
    assert engine.result_from_score(0.93)["label"] == "nsfw"
    assert engine.result_from_score(1.0)["nsfw_score"] == 1.0
    # clamped to the probability range
    assert engine.result_from_score(-0.2)["nsfw_score"] == 0.0
    assert engine.result_from_score(1.7)["nsfw_score"] == 1.0


def test_model_card_contract():
    assert len(MODEL_CARDS) == 1
    card = MODEL_CARDS[0]
    assert card["id"] == "nsfw-vit"
    meta = card["dam_ai"]
    assert meta["task"] == "classification"
    assert meta["modalities"] == ["image"]
    assert meta["labels"] == ["normal", "nsfw"]
    assert meta["hf_model"] == "Falconsai/nsfw_image_detection"
    # preprocessing is server-side: callers must not resize
    assert meta["preprocess"]["caller_resize"] is False


_PROBE = r"""
import base64, json, os, sys, types

sys.path.insert(0, {root!r})
os.environ["DAMAI_EMBEDDER"] = "0"
os.environ["DAMAI_ENGINE"] = {engine_env!r}

import nsfw.engine as ne

# Pretend the weights are loaded and freeze the lifecycle: the HTTP contract is
# what this probe checks, not torch.
ne.start_loading = lambda: None
ne._STATE.update(status={state!r}, device="cpu", load_ms=1.0)

def fake_predict(images):
    if {predict_raises!r}:
        raise RuntimeError("boom")
    return [ne.result_from_score(0.93 if i == 0 else 0.01) for i, _ in enumerate(images)]

ne.predict = fake_predict

from fastapi.testclient import TestClient
from server.app import app

client = TestClient(app)
b64 = base64.b64encode(b"not-a-real-image").decode()

single = client.post("/v1/nsfw", json={{"model": "nsfw-vit",
                                       "inputs": [{{"id": "a", "image_base64": b64}}]}})
batch = client.post("/v1/nsfw", json={{"inputs": [
    {{"id": "img-1", "image_base64": b64}},
    {{"image_base64": b64}},
]}})
over = client.post("/v1/nsfw", json={{"inputs": [{{"image_base64": b64}}] * 9}})
bad_model = client.post("/v1/nsfw", json={{"model": "nope", "inputs": [{{"image_base64": b64}}]}})
bad_item = client.post("/v1/nsfw", json={{"inputs": [{{"id": "x"}}]}})
legacy = client.post("/v1/nsfw", json={{"inputs": [{{"id": "old", "imageBase64Str": b64}}]}})
print(json.dumps({{
    "healthz": client.get("/healthz").status_code,
    "readyz": client.get("/readyz").json(),
    "models": client.get("/v1/models").json(),
    "model_one": client.get("/v1/models/nsfw-vit").json(),
    "single": [single.status_code, single.json()],
    "batch": [batch.status_code, batch.json()],
    "over": over.status_code,
    "bad_model": bad_model.status_code,
    "bad_item": [bad_item.status_code, bad_item.json()],
    "legacy": [legacy.status_code, legacy.json()],
}}))
"""


def _probe(engine_env: str = "nsfw", state: str = "ready", predict_raises: bool = False) -> dict:
    code = _PROBE.format(root=str(ROOT), engine_env=engine_env, state=state,
                         predict_raises=predict_raises)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_nsfw_deployment_http_contract():
    doc = _probe()

    assert doc["healthz"] == 200

    ready = doc["readyz"]
    assert ready["status"] == "ready"
    assert ready["engine"] == "nsfw"
    assert ready["models"]["nsfw-vit"]["state"] == "ready"

    models = doc["models"]
    assert models["object"] == "list"
    assert [m["id"] for m in models["data"]] == ["nsfw-vit"]
    assert models["data"][0]["dam_ai"]["task"] == "classification"
    assert doc["model_one"]["id"] == "nsfw-vit"

    status, single = doc["single"]
    assert status == 200
    assert single["model"] == "nsfw-vit"
    assert single["results"] == [{"id": "a", "nsfw_score": 0.93, "label": "nsfw"}]

    status, batch = doc["batch"]
    assert status == 200
    assert [r["id"] for r in batch["results"]] == ["img-1", 1]  # id passthrough + index
    assert [r["label"] for r in batch["results"]] == ["nsfw", "normal"]

    assert doc["over"] == 413          # batch cap 8
    assert doc["bad_model"] == 400     # model pinned to nsfw-vit

    status, bad_item = doc["bad_item"]
    assert status == 200               # per-item isolation, batch survives
    assert bad_item["results"][0]["nsfw_score"] is None
    assert "image_base64" in bad_item["results"][0]["error"]

    status, legacy = doc["legacy"]     # legacy tools field name still accepted
    assert status == 200
    assert legacy["results"][0]["nsfw_score"] == 0.93


def test_nsfw_not_mounted_outside_nsfw_deployment():
    doc = _probe(engine_env="classic")
    # classic/embedder/tagger deployments must not grow an nsfw surface
    assert doc["single"][0] == 404
    assert all(m["id"] != "nsfw-vit" for m in doc["models"]["data"])


def test_nsfw_loading_state_503():
    doc = _probe(state="loading")
    assert doc["readyz"]["status"] == "loading"
    status, body = doc["single"]
    assert status == 503
    assert body["error"]["code"] == "model_not_ready"


def test_nsfw_inference_error_isolated_per_item():
    doc = _probe(predict_raises=True)
    status, body = doc["batch"]
    assert status == 200
    assert all(r["nsfw_score"] is None and "boom" in r["error"] for r in body["results"])
