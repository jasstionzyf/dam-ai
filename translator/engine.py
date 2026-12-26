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
OPUS_MODEL_NAMES = ("opus-mt-zh-en", "opus-mt-en-zh")
NAME_TO_ID = {
    "opus-mt-zh-en": MODEL_ID_ZH_EN,
    "opus-mt-en-zh": MODEL_ID_EN_ZH,
}
MAX_BATCH = 64
MAX_LENGTH = 512
NUM_BEAMS = 4
DEVICE_PREF = os.environ.get("DAMAI_TRANSLATE_DEVICE", "cpu")

# ------------------------------------------------------- Hy-MT3 (llama.cpp) --
# Opt-in second backend: Tencent Hy-MT3-1.8B GGUF (Q4_K_M) served by a
# llama-server container (CPU or CUDA image, separate container per device).
# Enabled when DAMAI_HYMT3_URL points at it (e.g. http://translator-llama:8104).
# Model names encode the direction exactly like the opus cards; the direction
# is expressed in the fixed prompt, the same one used for the benchmarks.
HYMT3_URL = os.environ.get("DAMAI_HYMT3_URL", "").rstrip("/")
HYMT3_MODEL_NAMES = ("hy-mt3-zh-en", "hy-mt3-en-zh") if HYMT3_URL else ()
HYMT3_TARGET = {"hy-mt3-zh-en": "English", "hy-mt3-en-zh": "Chinese"}
HYMT3_GGUF = os.environ.get("DAMAI_HYMT3_GGUF", "Hy-MT3-1.8B-Q4_K_M.gguf")
HYMT3_DEVICE = os.environ.get("DAMAI_HYMT3_DEVICE", "cpu")
HYMT3_TIMEOUT_S = float(os.environ.get("DAMAI_HYMT3_TIMEOUT", "120"))
HYMT3_CONCURRENCY = max(1, int(os.environ.get("DAMAI_HYMT3_CONCURRENCY", "4")))
HYMT3_MAX_TOKENS = int(os.environ.get("DAMAI_HYMT3_MAX_TOKENS", "1024"))
HYMT3_PROMPT = (
    "Translate the following segment into {lang}, without additional explanation: {text}"
)
HYMT3_MODEL_ID = "tencent/Hy-MT3-1.8B-GGUF"

MODEL_NAMES = OPUS_MODEL_NAMES + HYMT3_MODEL_NAMES
_PLAIN_MODEL_NAMES = set(OPUS_MODEL_NAMES) | set(HYMT3_MODEL_NAMES)

_LOCK = threading.Lock()  # serializes CPU forward passes
_START_LOCK = threading.Lock()
_THREAD: threading.Thread | None = None
_MODELS: dict[str, tuple[object, object]] = {}  # name -> (tokenizer, model)


def _model_state(name: str) -> dict:
    if name in HYMT3_TARGET:
        return {
            "status": "loading",  # probed from llama-server /health
            "error": None,
            "device": HYMT3_DEVICE,
            "load_ms": None,
            "model": f"{HYMT3_MODEL_ID} ({HYMT3_GGUF})",
        }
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
    for name in OPUS_MODEL_NAMES:
        with _START_LOCK:
            if _STATE["models"][name]["status"] == "error":
                continue
        _load_one(name)


_PROBE_THREAD: threading.Thread | None = None


def _hy_probe_once() -> bool:
    """One GET {HYMT3_URL}/health; flips the hy-mt3 model states."""
    import json
    import urllib.request

    ok = False
    err: str | None = None
    try:
        with urllib.request.urlopen(f"{HYMT3_URL}/health", timeout=3.0) as r:
            body = json.loads(r.read() or b"{}")
        ok = r.status == 200 and body.get("status") in (None, "ok")
        if not ok:
            err = f"llama-server not ready: {body}"
    except Exception as e:  # noqa: BLE001 - probe boundary
        err = f"{type(e).__name__}: {e}"
    with _START_LOCK:
        for name in HYMT3_MODEL_NAMES:
            prev = _STATE["models"][name]["status"]
            if ok:
                _STATE["models"][name].update(
                    status="ready", error=None,
                    load_ms=_STATE["models"][name]["load_ms"] or 0.0,
                )
            elif prev != "ready":
                _STATE["models"][name].update(status="loading", error=err)
            else:
                _STATE["models"][name].update(status="error", error=err)
        _STATE["device"] = (
            HYMT3_DEVICE if all(
                _STATE["models"][n]["status"] == "ready" for n in HYMT3_MODEL_NAMES)
            else _STATE["device"]
        )
        _recompute_aggregate()
    return ok


def _hy_probe_loop() -> None:
    while True:
        _hy_probe_once()
        time.sleep(5.0)


def _start_hy_probe() -> None:
    global _PROBE_THREAD
    if not HYMT3_URL:
        return
    with _START_LOCK:
        if _PROBE_THREAD is not None and _PROBE_THREAD.is_alive():
            return
        _PROBE_THREAD = threading.Thread(target=_hy_probe_loop,
                                         name="hy-mt3-probe", daemon=True)
        _PROBE_THREAD.start()


def start_loading() -> None:
    """Kick off weight loading for both directions in a background thread."""
    global _THREAD
    with _START_LOCK:
        if all(name in _MODELS for name in OPUS_MODEL_NAMES):
            pass
        elif _THREAD is not None and _THREAD.is_alive():
            pass
        else:
            for name in OPUS_MODEL_NAMES:
                if _STATE["models"][name]["status"] == "error":
                    continue
                _STATE["models"][name].update(status="loading", error=None)
            _recompute_aggregate()
            _THREAD = threading.Thread(target=_load, name="translator-model-load",
                                       daemon=True)
            _THREAD.start()
    _start_hy_probe()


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
    if name not in _PLAIN_MODEL_NAMES:
        raise ValueError(f"unknown translator model: {name!r}")
    if not texts:
        return []
    if name in HYMT3_TARGET:
        return _translate_hy(name, texts)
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


# ------------------------------------------------------- Hy-MT3 llama.cpp ---
def _hy_chat(lang: str, text: str) -> str:
    """One /v1/chat/completions call against the llama-server container."""
    import json
    import urllib.request

    prompt = HYMT3_PROMPT.format(lang=lang, text=text)
    payload = {
        "model": "hy-mt3",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": HYMT3_MAX_TOKENS,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{HYMT3_URL}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=HYMT3_TIMEOUT_S) as r:
        body = json.loads(r.read())
    return str(body["choices"][0]["message"]["content"])


def _translate_hy(name: str, texts: list[str]) -> list[str]:
    """Hy-MT3 batch: blanks echoed, non-blank sent concurrently to llama-server."""
    from concurrent.futures import ThreadPoolExecutor

    lang = HYMT3_TARGET[name]
    with _START_LOCK:
        state = _STATE["models"][name]["status"]
        err = _STATE["models"][name]["error"]
    if state != "ready":
        raise EngineNotReady(f"translator model {name} not ready (state={state})")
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

    def _one(text: str) -> str:
        return _hy_chat(lang, text).strip()

    with ThreadPoolExecutor(max_workers=min(HYMT3_CONCURRENCY, len(batch))) as ex:
        results = list(ex.map(_one, batch))
    for i, text in zip(idxs, results):
        out[i] = text
    if err:
        logger.warning("hy-mt3 stale probe error: %s", err)
    return out
