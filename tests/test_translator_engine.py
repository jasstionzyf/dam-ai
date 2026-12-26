"""translator engine tests.

Engine-level translation needs torch/transformers + the Marian weights; those
cases are marked slow and skip automatically on hosts without them. The call
shape / ordering / blank handling contract is locked with a fake tokenizer and
model so it runs on the CPU-only pytest host.
"""

from __future__ import annotations

import contextlib
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from translator import engine  # noqa: E402  (no torch import at module level)
from translator.api import MAX_BATCH, MODEL_CARDS  # noqa: E402


def test_constants_and_cards():
    assert engine.MODEL_NAMES == ("opus-mt-zh-en", "opus-mt-en-zh")
    assert engine.MODEL_ID_ZH_EN == "Helsinki-NLP/opus-mt-zh-en"
    assert engine.MODEL_ID_EN_ZH == "Helsinki-NLP/opus-mt-en-zh"
    assert MAX_BATCH == 64
    assert MAX_BATCH == engine.MAX_BATCH
    assert engine.MAX_LENGTH == 512
    assert engine.NUM_BEAMS == 4
    cards = {c["id"]: c for c in MODEL_CARDS}
    assert set(cards) == {"opus-mt-zh-en", "opus-mt-en-zh"}
    assert cards["opus-mt-zh-en"]["dam_ai"]["pair"] == "zh-en"
    assert cards["opus-mt-en-zh"]["dam_ai"]["pair"] == "en-zh"
    for card in cards.values():
        meta = card["dam_ai"]
        assert meta["task"] == "translation"
        assert meta["modalities"] == ["text"]
        assert meta["hf_model"] == engine.NAME_TO_ID[card["id"]]


class _FakeTensor:
    def __init__(self, value):
        self.value = value

    def to(self, _device):
        return self


class _FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, batch, **kwargs):
        self.calls.append((list(batch), kwargs))
        return {"input_ids": _FakeTensor(batch)}

    def batch_decode(self, ids, skip_special_tokens=True):
        return [f"T:{x}" for x in ids]


class _FakeModel:
    def __init__(self):
        self.kwargs = {}

    def parameters(self):
        return iter([type("P", (), {"device": "cpu"})()])

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return kwargs["input_ids"].value


@pytest.fixture()
def fake_engine(monkeypatch):
    fake_torch = type("FakeTorch", (), {
        "inference_mode": staticmethod(contextlib.nullcontext),
    })
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    tokenizer, model = _FakeTokenizer(), _FakeModel()
    monkeypatch.setattr(engine, "_require_ready", lambda name: (tokenizer, model))
    return tokenizer, model


def test_translate_batch_call_shape_and_order(fake_engine):
    tokenizer, model = fake_engine
    out = engine.translate_batch("opus-mt-zh-en", ["  第一句 ", "", "第二句", "\t\n"])
    # blanks echoed verbatim, real inputs translated in place, order preserved
    assert out == ["T:  第一句", "", "T:第二句", "\t\n"]
    assert tokenizer.calls[0][0] == ["  第一句 ", "第二句"]
    token_kwargs = tokenizer.calls[0][1]
    assert token_kwargs["truncation"] is True
    assert token_kwargs["max_length"] == engine.MAX_LENGTH
    assert model.kwargs["num_beams"] == 4
    assert model.kwargs["max_length"] == 512


def test_translate_batch_all_blank_skips_model(fake_engine):
    tokenizer, model = fake_engine
    assert engine.translate_batch("opus-mt-en-zh", ["", "   "]) == ["", "   "]
    assert tokenizer.calls == []
    assert model.kwargs == {}


def test_translate_batch_empty_list(fake_engine):
    assert engine.translate_batch("opus-mt-zh-en", []) == []


def test_translate_batch_unknown_model(fake_engine):
    with pytest.raises(ValueError, match="unknown translator model"):
        engine.translate_batch("nope", ["hi"])


def test_not_ready_raises():
    with pytest.raises(engine.EngineNotReady):
        engine.translate_batch("opus-mt-zh-en", ["hi"])


# --------------------------------------------------------------- real weights
_HF_HOME = "/data/mlib_data/models/huggingface"


def _real_deps_ready() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    hub = pathlib.Path(_HF_HOME) / "hub"
    return all((hub / d).is_dir() for d in (
        "models--Helsinki-NLP--opus-mt-zh-en",
        "models--Helsinki-NLP--opus-mt-en-zh",
    ))


_real = pytest.mark.skipif(not _real_deps_ready(),
                           reason="translator weights/torch not available on this host")


def _load_real():
    import os

    os.environ.setdefault("HF_HOME", _HF_HOME)
    for name in engine.OPUS_MODEL_NAMES:
        engine._load_one(name)


@pytest.mark.slow
@_real
def test_real_zh_en_and_en_zh():
    _load_real()
    zh = engine.translate_batch("opus-mt-zh-en", [
        "一个女孩戴着围巾", "红色背景的商务人士", "秋天的枫树",
    ])
    assert len(zh) == 3
    joined = zh[0].lower()
    assert "girl" in joined and "scarf" in joined
    en = engine.translate_batch("opus-mt-en-zh", [
        "a girl wearing a scarf", "red maple leaves in autumn", "business people",
    ])
    assert len(en) == 3
    assert "女孩" in en[0] or "围巾" in en[0]


@pytest.mark.slow
@_real
def test_real_order_blanks_and_long_text():
    _load_real()
    texts = ["a cat", "", "a dog"]
    out = engine.translate_batch("opus-mt-en-zh", texts)
    assert len(out) == 3
    assert out[1] == ""
    assert out[0] != out[2]
    long_text = "中" * 3000
    trunc = engine.translate_batch("opus-mt-zh-en", [long_text])
    assert isinstance(trunc[0], str)
