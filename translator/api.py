"""dam-ai translator /v1/translate: Marian zh<->en translation over HTTP.

Envelope:
  {"model": "opus-mt-zh-en",
   "inputs": [{"id": "q1", "text": "一个女孩戴着围巾"}]}
->
  {"model": "opus-mt-zh-en",
   "results": [{"id": "q1", "text": "a girl wearing a scarf"}]}

`model` selects the direction: opus-mt-zh-en (zh2en) / opus-mt-en-zh (en2zh).
Cap 64 inputs (413 above). A bad input item is isolated to its own result
(text null + error) and the batch continues. Blank / whitespace-only text is
echoed back unchanged. Overlong text is token-truncated to MAX_LENGTH.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from translator import engine

if TYPE_CHECKING:  # runtime imports come from fastapi inside translate()
    from fastapi import Request
    from fastapi.responses import JSONResponse

SERVICE_NAME = "dam-ai-translator"
MAX_BATCH = engine.MAX_BATCH

logger = logging.getLogger("damai.translator.api")

# Engine-declared model cards, used by /v1/models in an DAMAI_ENGINE=translator
# deployment. Not part of registry/models.yaml: that registry addresses
# embedding models by local path, these load from the HF cache by repo id under
# HF_HOME.
MODEL_CARDS: list[dict] = [
    {
        "id": name,
        "object": "model",
        "owned_by": "dam-ai",
        "dam_ai": {
            "task": "translation",
            "modalities": ["text"],
            "pair": pair,
            "engine": "transformers",
            "loader": "transformers",
            "hf_model": engine.NAME_TO_ID[name],
            "max_length": engine.MAX_LENGTH,
            "num_beams": engine.NUM_BEAMS,
        },
    }
    for name, pair in (("opus-mt-zh-en", "zh-en"), ("opus-mt-en-zh", "en-zh"))
] + [
    {
        "id": name,
        "object": "model",
        "owned_by": "dam-ai",
        "dam_ai": {
            "task": "translation",
            "modalities": ["text"],
            "pair": pair,
            "engine": "llama.cpp",
            "loader": "gguf",
            "backend": "llama_server",
            "hf_model": engine.HYMT3_MODEL_ID,
            "gguf": engine.HYMT3_GGUF,
            "device": engine.HYMT3_DEVICE,
            "quant": "Q4_K_M" if "Q4_K_M" in engine.HYMT3_GGUF else None,
        },
    }
    for name, pair in (("hy-mt3-zh-en", "zh-en"), ("hy-mt3-en-zh", "en-zh"))
    if name in engine.HYMT3_MODEL_NAMES
]


def _http_error(status: int, message: str, code: str, err_type: str = "model_error"):
    """OpenAI-style error envelope (same shape as the other engines' 503s)."""
    from fastapi import HTTPException

    return HTTPException(status_code=status, detail={
        "error": {"message": message, "type": err_type, "code": code}})


async def translate(request: "Request") -> "JSONResponse":
    """POST /v1/translate (see module docstring for the envelope)."""
    from fastapi import HTTPException
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool

    snap = engine.snapshot()
    if snap["status"] == "error":
        raise _http_error(503, f"translator engine unavailable: {snap['error']}",
                          "model_unavailable")
    if snap["status"] != "ready":
        raise _http_error(503, f"translator engine loading (state={snap['status']})",
                          "model_not_ready")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "invalid JSON body") from None
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be a JSON object")

    model = body.get("model") or engine.MODEL_NAMES[0]
    if model not in engine.MODEL_NAMES:
        raise HTTPException(
            400,
            f"unknown model {model!r}; this engine serves {list(engine.MODEL_NAMES)}",
        )
    model_state = snap["models"].get(model, {}).get("status")
    if model_state != "ready":
        raise _http_error(503, f"translator model {model} loading (state={model_state})",
                          "model_not_ready")

    inputs = body.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise HTTPException(400, "inputs must be a non-empty array")
    if len(inputs) > MAX_BATCH:
        raise HTTPException(413, f"inputs cap is {MAX_BATCH}, got {len(inputs)}")

    results: list[dict | None] = [None] * len(inputs)
    pending: list[tuple[int, object, str]] = []
    for idx, item in enumerate(inputs):
        item_id = item.get("id", idx) if isinstance(item, dict) else idx
        try:
            if not isinstance(item, dict):
                raise ValueError("input item must be an object")
            text = item.get("text")
            if not isinstance(text, str):
                raise ValueError("input needs a string 'text' field")
            pending.append((idx, item_id, text))
        except Exception as e:  # noqa: BLE001 - one bad input must not kill the batch
            logger.warning("translate item %s failed: %s", item_id, e)
            results[idx] = {"id": item_id, "text": None, "error": str(e)}

    if pending:
        try:
            translated = await run_in_threadpool(
                engine.translate_batch, model, [p[2] for p in pending]
            )
        except Exception as e:  # noqa: BLE001 - engine-level failure, isolated per item
            logger.exception("translator inference failed for %d inputs", len(pending))
            for idx, item_id, _text in pending:
                results[idx] = {"id": item_id, "text": None, "error": str(e)}
        else:
            for (idx, item_id, _text), out in zip(pending, translated):
                results[idx] = {"id": item_id, "text": out}

    return JSONResponse({"model": model, "results": results})
