"""dam-ai nsfw /v1/nsfw: batch binary NSFW scoring over HTTP.

Envelope:
  {"model": "nsfw-vit",
   "inputs": [{"id": ..., "image_base64": ...} | {"id": ..., "image_url": ...}]}
->
  {"model": "nsfw-vit",
   "results": [{"id": ..., "nsfw_score": 0.03, "label": "normal"}]}

Cap 8 inputs (413 above) — the engine is a single ViT forward, callers with
bigger batches shard themselves (same contract as /v1/tagging + /v1/classify).
A bad image (undecodable / unreachable URL) is isolated to its own result
(nsfw_score/label null + error); the batch continues.

The server does all preprocessing and never applies a threshold: nsfw_score is
the raw probability, `label` is just the argmax, and the illegal/clean decision
belongs to the caller (souJpg uses 0.9).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import httpx

from nsfw import engine

if TYPE_CHECKING:  # runtime imports come from fastapi inside nsfw()
    from fastapi import Request
    from fastapi.responses import JSONResponse

SERVICE_NAME = "dam-ai-nsfw"
MAX_BATCH = engine.MAX_BATCH

logger = logging.getLogger("damai.nsfw.api")

# Engine-declared model card, used by /v1/models in an DAMAI_ENGINE=nsfw
# deployment (this model is not part of registry/models.yaml: that registry
# addresses embedding models by local path, this one loads from the HF cache by
# repo id under HF_HOME).
MODEL_CARDS: list[dict] = [{
    "id": engine.MODEL_NAME,
    "object": "model",
    "owned_by": "dam-ai",
    "dam_ai": {
        "task": "classification",
        "modalities": ["image"],
        "labels": list(engine.LABELS),
        "dims": len(engine.LABELS),
        "engine": "transformers",
        "loader": "transformers",
        "hf_model": engine.MODEL_ID,
        "preprocess": {"by": "ViTImageProcessor (checkpoint config)", "caller_resize": False},
    },
}]


def _http_error(status: int, message: str, code: str):
    """OpenAI-style error envelope (same shape as the other engines' 503s)."""
    from fastapi import HTTPException

    return HTTPException(status_code=status, detail={
        "error": {"message": message, "type": "model_error", "code": code}})


async def _fetch_url(client: httpx.AsyncClient, url: str) -> bytes:
    resp = await client.get(url)
    resp.raise_for_status()
    return resp.content


async def _extract_image_bytes(client: httpx.AsyncClient, item: dict) -> bytes:
    b64 = item.get("image_base64") or item.get("image_b64") or item.get("imageBase64Str")
    if b64:
        return engine.decode_image(b64)
    if item.get("image_url"):
        return await _fetch_url(client, item["image_url"])
    raise ValueError("input needs image_base64 or image_url")


async def nsfw(request: "Request") -> "JSONResponse":
    """POST /v1/nsfw (see module docstring for the envelope)."""
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool

    snap = engine.snapshot()
    if snap["status"] == "error":
        raise _http_error(503, f"nsfw engine unavailable: {snap['error']}", "model_unavailable")
    if snap["status"] != "ready":
        raise _http_error(503, f"nsfw engine loading (state={snap['status']})", "model_not_ready")

    try:
        body = await request.json()
    except Exception:
        from fastapi import HTTPException

        raise HTTPException(400, "invalid JSON body") from None

    model = body.get("model") or engine.MODEL_NAME
    if model != engine.MODEL_NAME:
        from fastapi import HTTPException

        raise HTTPException(400, f"unknown model {model!r}; this engine serves {engine.MODEL_NAME!r}")

    inputs = body.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        from fastapi import HTTPException

        raise HTTPException(400, "inputs must be a non-empty array")
    if len(inputs) > MAX_BATCH:
        from fastapi import HTTPException

        raise HTTPException(413, f"inputs cap is {MAX_BATCH}, got {len(inputs)}")

    results: list[dict | None] = [None] * len(inputs)
    pending: list[tuple[int, object, bytes]] = []

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        for idx, item in enumerate(inputs):
            item_id = item.get("id", idx) if isinstance(item, dict) else idx
            try:
                if not isinstance(item, dict):
                    raise ValueError("input item must be an object")
                raw = await _extract_image_bytes(client, item)
                pending.append((idx, item_id, raw))
            except Exception as e:  # noqa: BLE001 - one bad input must not kill the batch
                logger.warning("nsfw item %s failed: %s", item_id, e)
                results[idx] = {"id": item_id, "nsfw_score": None, "label": None, "error": str(e)}

    if pending:
        try:
            scored = await run_in_threadpool(engine.predict, [p[2] for p in pending])
        except Exception as e:  # noqa: BLE001 - engine-level failure, isolated per item
            logger.exception("nsfw inference failed for %d inputs", len(pending))
            for idx, item_id, _raw in pending:
                results[idx] = {"id": item_id, "nsfw_score": None, "label": None, "error": str(e)}
        else:
            for (idx, item_id, _raw), out in zip(pending, scored):
                results[idx] = {
                    "id": item_id,
                    "nsfw_score": out["nsfw_score"],
                    "label": out["label"],
                }

    return JSONResponse({"model": engine.MODEL_NAME, "results": results})
