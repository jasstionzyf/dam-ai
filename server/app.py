"""dam-ai FastAPI server: T1 skeleton + T2 embedder engine.

healthz/readyz/v1/models from T1; /v1/embeddings lands with the embedder
manager (T2). Registry load failure refuses startup. The server imports fine
without torch; embedder models load in the background and readiness reflects
their state.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from registry.schema import RegistryError, load_registry
from server.embeddings import embeddings as embeddings_handler
from server.embeddings import openai_error

SERVICE_NAME = "dam-ai"
SERVICE_VERSION = "0.2.0"
DEFAULT_REGISTRY_PATH = os.path.join(os.path.dirname(__file__), "..", "registry", "models.yaml")
STARTED_AT = time.time()

try:
    _REGISTRY_PATH = os.environ.get("DAMAI_REGISTRY", DEFAULT_REGISTRY_PATH)
    REGISTRY = load_registry(_REGISTRY_PATH)
except (RegistryError, OSError) as e:  # bad yaml / bad entries / missing file all refuse startup
    raise SystemExit(f"dam-ai server refused to start: {e}") from e

# Embedder engine is optional at import time (API tests / CI run without torch).
# When deps are missing, /v1/embeddings reports model_error instead of crashing.
# Model loading starts on the uvicorn startup event — importing this module
# (e.g. unit tests) must NOT spawn GPU loads. Dedicated classic deployments
# (deploy/compose/classic.yml) set DAMAI_EMBEDDER=0 to skip the manager.
_manager = None
try:
    if os.environ.get("DAMAI_EMBEDDER", "1") != "0":
        from embedder.manager import init_manager

        _manager = init_manager()
    else:
        _IMPORT_ERROR = "embedder disabled by DAMAI_EMBEDDER=0"
except ImportError as e:
    _IMPORT_ERROR = str(e)
except Exception as e:  # registry ok but manager init failed — refuse, it is a deployment bug
    raise SystemExit(f"dam-ai embedder manager failed to init: {e}") from e
else:
    _IMPORT_ERROR = None

# nsfw engine is a dedicated deployment (DAMAI_ENGINE=nsfw, port 8093): the
# shared app then mounts /v1/nsfw and advertises the nsfw-vit model card.
# Every other deployment (classic / embedder / tagger) stays byte-for-byte
# unaffected: no route, no listing entry, no model load. nsfw.api imports
# without torch (weights load lazily), so a missing engine dep degrades to 503.
_NSFW_DEPLOYMENT = os.environ.get("DAMAI_ENGINE") == "nsfw"
_nsfw_engine = None
_nsfw_cards: list[dict[str, Any]] = []
_nsfw_import_error: str | None = None
if _NSFW_DEPLOYMENT:
    try:
        from nsfw import engine as _nsfw_engine
        from nsfw.api import MODEL_CARDS as _nsfw_cards
    except ImportError as e:  # pragma: no cover - torch/PIL absent
        _nsfw_import_error = str(e)

# translator engine is a dedicated deployment (DAMAI_ENGINE=translator, port
# 8094, CPU): the shared app then mounts POST /v1/translate and advertises the
# two opus-mt model cards. Every other deployment stays byte-for-byte
# unaffected: no route, no listing entry, no model load. translator.api
# imports without torch (weights load lazily), so a missing engine dep
# degrades to 503.
_TRANSLATOR_DEPLOYMENT = os.environ.get("DAMAI_ENGINE") == "translator"
_translator_engine = None
_translator_cards: list[dict[str, Any]] = []
_translator_import_error: str | None = None
if _TRANSLATOR_DEPLOYMENT:
    try:
        from translator import engine as _translator_engine
        from translator.api import MODEL_CARDS as _translator_cards
    except ImportError as e:  # pragma: no cover - torch/transformers absent
        _translator_import_error = str(e)

app = FastAPI(title=SERVICE_NAME, version=SERVICE_VERSION, docs_url="/docs", redoc_url=None)

if _NSFW_DEPLOYMENT:
    from nsfw.api import nsfw as _nsfw_handler

    @app.post("/v1/nsfw")
    async def v1_nsfw(request: Request) -> JSONResponse:
        return await _nsfw_handler(request)

if _TRANSLATOR_DEPLOYMENT:
    from translator.api import translate as _translate_handler

    @app.post("/v1/translate")
    async def v1_translate(request: Request) -> JSONResponse:
        return await _translate_handler(request)


@app.on_event("startup")
def _start_model_loading() -> None:
    if _manager is not None:
        _manager.start()
    if _nsfw_engine is not None:
        _nsfw_engine.start_loading()
    if _translator_engine is not None:
        _translator_engine.start_loading()


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """HTTPException with a dict detail (OpenAI envelope) passes through verbatim."""
    if isinstance(exc.detail, dict) and "error" in exc.detail:
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    """Process-up probe. Always 200."""
    return {"status": "ok", "service": SERVICE_NAME, "version": SERVICE_VERSION}


@app.get("/readyz")
def readyz() -> JSONResponse:
    """Readiness: registry loaded (startup gate) + per-model embedder states."""
    if _TRANSLATOR_DEPLOYMENT:
        # translator deployment: readiness is "both directions loaded".
        snap = (_translator_engine.snapshot() if _translator_engine is not None
                else {"status": "error", "error": _translator_import_error,
                      "models": {}})
        status = {"idle": "loading", "loading": "loading",
                  "ready": "ready", "error": "degraded"}.get(snap["status"], snap["status"])
        models: dict[str, Any] = {
            name: {
                "state": info.get("status"),
                "device": info.get("device"),
                "load_ms": info.get("load_ms"),
                "error": info.get("error"),
            }
            for name, info in (snap.get("models") or {}).items()
        }
        for card in _translator_cards:
            models.setdefault(card["id"], {"state": "error",
                                           "error": _translator_import_error})
        body = {
            "status": status,
            "engine": "translator",
            "registry_models": len(REGISTRY),
            "models": models,
        }
        return JSONResponse(status_code=200, content=body)
    if _NSFW_DEPLOYMENT:
        # nsfw deployment: readiness is "weights loaded", not "process up".
        snap = (_nsfw_engine.snapshot() if _nsfw_engine is not None
                else {"status": "error", "error": _nsfw_import_error})
        status = {"idle": "loading", "loading": "loading",
                  "ready": "ready", "error": "degraded"}.get(snap["status"], snap["status"])
        body = {
            "status": status,
            "engine": "nsfw",
            "registry_models": len(REGISTRY),
            "models": {
                card["id"]: {
                    "state": snap["status"],
                    "device": snap.get("device"),
                    "load_ms": snap.get("load_ms"),
                    "error": snap.get("error"),
                }
                for card in _nsfw_cards
            },
        }
        return JSONResponse(status_code=200, content=body)
    if _manager is None:
        classic_enabled = "classic.api" in sys.modules
        body: dict[str, Any] = {
            "status": "ok" if classic_enabled else "degraded",
            "registry_models": len(REGISTRY),
            "note": f"embedder unavailable: {_IMPORT_ERROR}",
        }
        if classic_enabled:
            body["engine"] = "classic (embedder not part of this deployment)"
        return JSONResponse(status_code=200, content=body)
    snap = _manager.snapshot()
    if snap["ready"]:
        status = "ready"
    elif any(m["state"] == "error" for m in snap["models"].values()):
        status = "degraded"  # some model failed to load; the rest still serve
    else:
        status = "loading"
    body = {
        "status": status,
        "registry_models": len(REGISTRY),
        "models": snap["models"],
        "uptime_s": snap["uptime_s"],
    }
    return JSONResponse(status_code=200, content=body)


@app.get("/v1/models")
def list_models() -> JSONResponse:
    """OpenAI-style model list, extended with dam_ai metadata."""
    if _TRANSLATOR_DEPLOYMENT:
        # The translator engine serves exactly two opus-mt cards; registry
        # embedding models are not part of this deployment (DAMAI_EMBEDDER=0).
        return JSONResponse({"object": "list", "data": _translator_cards})
    if _NSFW_DEPLOYMENT:
        # The nsfw engine serves exactly one model; registry embedding models
        # are not part of this deployment (DAMAI_EMBEDDER=0), so don't list them.
        return JSONResponse({"object": "list", "data": _nsfw_cards})
    data = []
    for spec in REGISTRY.values():
        data.append({
            "id": spec.name,
            "object": "model",
            "owned_by": SERVICE_NAME,
            "dam_ai": spec.dam_ai_meta,
        })
    return JSONResponse({"object": "list", "data": data})


@app.get("/v1/models/{model_id}")
def get_model(model_id: str) -> dict[str, Any]:
    if _TRANSLATOR_DEPLOYMENT or _NSFW_DEPLOYMENT:
        cards = _translator_cards if _TRANSLATOR_DEPLOYMENT else _nsfw_cards
        for card in cards:
            if card["id"] == model_id:
                return card
        # registry embedding models are not served by this deployment
        raise HTTPException(status_code=404, detail=f"unknown model: {model_id}")
    spec = REGISTRY.get(model_id)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"unknown model: {model_id}")
    return {
        "id": spec.name,
        "object": "model",
        "owned_by": SERVICE_NAME,
        "dam_ai": {**spec.dam_ai_meta, "path": spec.path, "preprocess": spec.preprocess.to_dict()},
    }


@app.post("/v1/embeddings")
async def v1_embeddings(request: Request) -> JSONResponse:
    if _manager is None:
        # Degraded mode (Phase 4): engine absent from this deployment (no torch /
        # DAMAI_EMBEDDER=0) -> OpenAI-style 503 model_unavailable, process stays up.
        raise openai_error(503, f"embedder engine unavailable: {_IMPORT_ERROR}",
                           "model_error", "model_unavailable")
    body = await request.json()
    return JSONResponse(await embeddings_handler(body))


# --- classic engine (T6): /v1/classify (color tasks) ---
# Optional at import time (CI/pytest run without faiss/skimage); when missing,
# the route is absent and /healthz stays green.
try:
    from classic.api import classify as _classic_classify

    @app.post("/v1/classify")
    async def v1_classify(request: Request) -> JSONResponse:
        return await _classic_classify(request)

except ImportError:
    pass
