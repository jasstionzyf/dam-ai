"""dam-ai nsfw engine: ViT binary NSFW scoring.

Model: Falconsai/nsfw_image_detection (ViTForImageClassification, id2label
{0: normal, 1: nsfw}), loaded offline from HF_HOME (`/hf` mount). Scoring keeps
the legacy tools-service contract (v2/nsfwModelInfer.py): softmax(logits)[nsfw]
-> nsfw_score in [0, 1]. No threshold / no illegal flag here — the caller decides.

Preprocessing is server-side and locked to the checkpoint's own
ViTImageProcessor (the shipped preprocessor_config resizes to 224x224 with
mean/std 0.5, NOT 384 — 384 is only some ViT variants' input size; using it
would silently change scores vs the old service). Callers send the raw image
(base64 or URL) and never resize.

HTTP envelope lives in nsfw/api.py; this module is importable without
torch/transformers (heavy imports happen inside `_load`), so pytest and the
degraded-mode tests run on a CPU-only host.
"""

from __future__ import annotations

import base64
import logging
import os
import threading
import time

logger = logging.getLogger("damai.nsfw.engine")

MODEL_NAME = "nsfw-vit"
MODEL_ID = os.environ.get("DAMAI_NSFW_MODEL", "Falconsai/nsfw_image_detection")
DEVICE_PREF = os.environ.get("DAMAI_NSFW_DEVICE", "cuda")
MAX_BATCH = 8

# Locked label order for this checkpoint (config.id2label 0=normal, 1=nsfw).
LABELS = ("normal", "nsfw")

_LOCK = threading.Lock()  # serializes GPU forward passes
_STATE = {
    "status": "idle",  # idle | loading | ready | error
    "error": None,
    "device": None,
    "load_ms": None,
    "model": MODEL_ID,
}
_MODEL = None
_PROCESSOR = None
_NSFW_INDEX = 1
_START_LOCK = threading.Lock()
_THREAD: threading.Thread | None = None


class EngineNotReady(RuntimeError):
    """Weights not loaded (yet) — /v1/nsfw degrades to 503 model_not_ready."""


def snapshot() -> dict:
    """Readiness snapshot for /readyz (never raises)."""
    with _START_LOCK:
        return dict(_STATE)


def decode_image(image_b64: str) -> bytes:
    """base64 (standard or data-url) -> raw bytes; raises ValueError on junk."""
    payload = image_b64
    if payload.startswith("data:"):
        payload = payload.split(",", 1)[1]
    try:
        return base64.b64decode(payload, validate=True)
    except Exception as e:
        raise ValueError(f"invalid base64 image payload: {e}") from e


def _load() -> None:
    """Load processor + model. Idempotent; on failure sets state=error."""
    global _MODEL, _PROCESSOR, _NSFW_INDEX
    with _START_LOCK:
        if _MODEL is not None:
            _STATE.update(status="ready", error=None)
            return
        _STATE.update(status="loading", error=None)
    t0 = time.perf_counter()
    try:
        import torch
        from transformers import AutoModelForImageClassification, ViTImageProcessor

        processor = ViTImageProcessor.from_pretrained(MODEL_ID, local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(
            MODEL_ID, local_files_only=True
        )
        model.eval()

        device = "cuda" if (DEVICE_PREF == "cuda" and torch.cuda.is_available()) else "cpu"
        if device == "cpu":
            # 8 intra-op threads sit on the 8 P-cores of the i7-13700K: measured
            # 44.7ms vs 66.8ms at 16 threads (oversubscription is slower), 76ms at 4.
            threads = max(1, int(os.environ.get("DAMAI_NSFW_THREADS", "8")))
            torch.set_num_threads(threads)
            logger.info("nsfw CPU: torch.set_num_threads(%d)", threads)
        model.to(device)

        # Honest check: the score index must be the "nsfw" class, whatever the
        # checkpoint says. A relabelled checkpoint must not silently invert scores.
        label2id = {str(k).lower(): int(v) for k, v in (model.config.label2id or {}).items()}
        nsfw_index = label2id.get("nsfw", 1)
        if nsfw_index != 1:
            logger.warning(
                "%s: 'nsfw' label index is %s, not 1 (label2id=%s)", MODEL_ID, nsfw_index, label2id
            )

        with _START_LOCK:
            _PROCESSOR, _MODEL, _NSFW_INDEX = processor, model, nsfw_index
            _STATE.update(
                status="ready",
                error=None,
                device=device,
                load_ms=round(1000 * (time.perf_counter() - t0), 1),
            )
        size = getattr(processor, "size", None)
        logger.info(
            "nsfw model ready: %s on %s (%.0f ms), processor size=%s",
            MODEL_ID, device, 1000 * (time.perf_counter() - t0), size,
        )
    except Exception as e:  # noqa: BLE001 - surfaced through /readyz, not a crash
        logger.exception("nsfw model load failed")
        with _START_LOCK:
            _STATE.update(status="error", error=f"{type(e).__name__}: {e}")


def start_loading() -> None:
    """Kick off weight loading in a background thread (idempotent).

    Background (not startup-blocking) so /healthz answers immediately and
    /readyz reports `loading` until the weights are actually usable.
    """
    global _THREAD
    with _START_LOCK:
        if _MODEL is not None or (_THREAD is not None and _THREAD.is_alive()):
            return
        if _STATE["status"] == "error":
            return
        _STATE.update(status="loading", error=None)
        _THREAD = threading.Thread(target=_load, name="nsfw-model-load", daemon=True)
        _THREAD.start()


def _require_ready():
    with _START_LOCK:
        model, processor = _MODEL, _PROCESSOR
    if model is None or processor is None:
        raise EngineNotReady(f"nsfw model not ready (state={snapshot()['status']})")
    return model, processor


def result_from_score(score: float) -> dict:
    """score -> {nsfw_score, label}; label is the argmax of the 2-class softmax."""
    s = max(0.0, min(1.0, float(score)))
    return {"nsfw_score": round(s, 6), "label": LABELS[1] if s >= 0.5 else LABELS[0]}


def predict(images: list[bytes]) -> list[dict]:
    """Batch score raw image bytes; returns one {nsfw_score, label} per input."""
    if not images:
        return []
    model, processor = _require_ready()
    import io

    import torch
    from PIL import Image

    pil_images = []
    for idx, raw in enumerate(images):
        try:
            im = Image.open(io.BytesIO(raw))
            im.load()
        except Exception as e:
            raise ValueError(f"input[{idx}]: undecodable image: {e}") from e
        pil_images.append(im.convert("RGB"))

    inputs = processor(images=pil_images, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with _LOCK, torch.inference_mode():
        logits = model(**inputs).logits.float()
        probs = torch.softmax(logits, dim=-1)[:, _NSFW_INDEX]
    return [result_from_score(p) for p in probs.tolist()]
