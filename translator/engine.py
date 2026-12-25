"""dam-ai translator engine: Marian opus-mt zh<->en translation on CPU.

Models: Helsinki-NLP/opus-mt-zh-en (zh2en) and Helsinki-NLP/opus-mt-en-zh
(en2zh), loaded offline from the HF cache (`/hf` mount, local_files_only).
CPU only by design: two ~300MB seq2seq models do not need a GPU and must not
compete with the embedder/tagger engines for card memory.

Each HTTP `model` name maps 1:1 to a direction:
  opus-mt-zh-en -> Helsinki-NLP/opus-mt-zh-en
  opus-mt-en-zh -> Helsinki-NLP/opus-mt-en-zh

HTTP envelope lives in translator/api.py; this module is importable without
torch/transformers (heavy imports happen inside `_load`), so pytest and the
degraded-mode tests run on a CPU-only host.
"""

from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger("damai.translator.engine")

MODEL_ID_ZH_EN = "Helsinki-NLP/opus-mt-zh-en"
MODEL_ID_EN_ZH = "Helsinki-NLP/opus-mt-en-zh"
MODEL_NAMES = ("opus-mt-zh-en", "opus-mt-en-zh")
NAME_TO_ID = {
    "opus-mt-zh-en": MODEL_ID_ZH_EN,
    "opus-mt-en-zh": MODEL_ID_EN_ZH,
}
MAX_BATCH = 64
MAX_LENGTH = 512
NUM_BEAMS = 4
DEVICE_PREF = os.environ.get("DAMAI_TRANSLATE_DEVICE", "cpu")

_LOCK = threading.Lock()  # serializes CPU forward passes
_START_LOCK = threading.Lock()
_THREAD: threading.Thread | None = None
_MODELS: dict[str, tuple[object, object]] = {}  # name -> (tokenizer, model)


def _model_state(name: str) -> dict:
    return {
        "status": "idle",  # idle | loading | ready | error
        "error": None,
        "device": None,
        "load_ms": None,
        "model": NAME_TO_ID[name],
    }


_STATE: dict = {
    "status": "idle",  # aggregate: idle | loading | ready | error
    "error": None,
    "device": None,
    "load_ms": None,
    "models": {name: _model_state(name) for name in MODEL_NAMES},
}


class EngineNotReady(RuntimeError):
    """Weights not loaded (yet) — /v1/translate degrades to 503 model_not_ready."""


def snapshot() -> dict:
    """Readiness snapshot for /readyz (never raises)."""
    with _START_LOCK:
        return {
            "status": _STATE["status"],
            "error": _STATE["error"],
            "device": _STATE["device"],
            "load_ms": _STATE["load_ms"],
            "models": {k: dict(v) for k, v in _STATE["models"].items()},
        }


def _recompute_aggregate() -> None:
    states = [m["status"] for m in _STATE["models"].values()]
    if all(s == "ready" for s in states):
        _STATE["status"] = "ready"
        _STATE["error"] = None
    elif any(s == "error" for s in states):
        _STATE["status"] = "error"
        errs = [f"{k}: {m['error']}" for k, m in _STATE["models"].items() if m["error"]]
        _STATE["error"] = "; ".join(errs) or "model load failed"
    elif any(s == "idle" for s in states):
        _STATE["status"] = "idle"
    else:
        _STATE["status"] = "loading"


def _load_one(name: str) -> None:
    """Load tokenizer + model for one direction. Idempotent."""
    model_id = NAME_TO_ID[name]
    with _START_LOCK:
        if name in _MODELS:
            _STATE["models"][name].update(status="ready", error=None)
            _recompute_aggregate()
            return
        _STATE["models"][name].update(status="loading", error=None)
        _recompute_aggregate()
    t0 = time.perf_counter()
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, local_files_only=True)
        model.eval()
        device = "cpu"
        if DEVICE_PREF != "cpu" and torch.cuda.is_available():
            device = "cuda"
        if device == "cpu":
            threads = max(1, int(os.environ.get("DAMAI_TRANSLATE_THREADS", "8")))
            torch.set_num_threads(threads)
            logger.info("translator CPU: torch.set_num_threads(%d)", threads)
        model.to(device)
        with _START_LOCK:
            _MODELS[name] = (tokenizer, model)
            _STATE["models"][name].update(
                status="ready",
                error=None,
                device=device,
                load_ms=round(1000 * (time.perf_counter() - t0), 1),
            )
            _STATE["device"] = device
            load_ms = round(1000 * (time.perf_counter() - t0), 1)
            _STATE["load_ms"] = load_ms
            _recompute_aggregate()
        logger.info("translator model ready: %s(%s) on %s (%.0f ms)",
                    name, model_id, device, load_ms)
    except Exception as e:  # noqa: BLE001 - surfaced through /readyz, not a crash
        logger.exception("translator model load failed: %s", model_id)
        with _START_LOCK:
            _STATE["models"][name].update(
                status="error", error=f"{type(e).__name__}: {e}"
            )
            _recompute_aggregate()


def _load() -> None:
    for name in MODEL_NAMES:
        with _START_LOCK:
            if _STATE["models"][name]["status"] == "error":
                continue
        _load_one(name)


def start_loading() -> None:
    """Kick off weight loading for both directions in a background thread."""
    global _THREAD
    with _START_LOCK:
        if all(name in _MODELS for name in MODEL_NAMES):
            return
        if _THREAD is not None and _THREAD.is_alive():
            return
        for name in MODEL_NAMES:
            if _STATE["models"][name]["status"] == "error":
                continue
            _STATE["models"][name].update(status="loading", error=None)
        _recompute_aggregate()
        _THREAD = threading.Thread(target=_load, name="translator-model-load", daemon=True)
        _THREAD.start()


def _require_ready(name: str):
    if name not in NAME_TO_ID:
        raise ValueError(f"unknown translator model: {name!r}")
    with _START_LOCK:
        pair = _MODELS.get(name)
        state = _STATE["models"][name]["status"]
    if pair is None:
        raise EngineNotReady(f"translator model {name} not ready (state={state})")
    return pair


def translate_batch(name: str, texts: list[str]) -> list[str]:
    """Translate a batch; output keeps the input order.

    Blank / whitespace-only inputs are echoed back unchanged without hitting
    the model. Overlong inputs are truncated to MAX_LENGTH tokens by the
    tokenizer instead of raising.
    """
    if name not in NAME_TO_ID:
        raise ValueError(f"unknown translator model: {name!r}")
    if not texts:
        return []
    tokenizer, model = _require_ready(name)
    out: list[str] = list(texts)
    idxs: list[int] = []
    batch: list[str] = []
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            raise ValueError(f"input[{i}] is not a string")
        if text.strip():
            idxs.append(i)
            batch.append(text)
    if not batch:
        return out
    import torch

    enc = tokenizer(
        batch,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
    )
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    with _LOCK, torch.inference_mode():
        generated = model.generate(
            **enc,
            num_beams=NUM_BEAMS,
            max_length=MAX_LENGTH,
        )
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    for i, text in zip(idxs, decoded):
        out[i] = text.strip() if isinstance(text, str) else text
    return out
