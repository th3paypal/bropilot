from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from bropilot import settings as user_settings
from bropilot.config import load_config
from bropilot.schema import Lecture
from bropilot.stages import asr as asr_mod
from bropilot.stages.asr import AsrStage
from bropilot.stages.base import Context


def _ctx(cfg, tmp_path, *, duration: float = 40.0) -> Context:
    audio = tmp_path / "lecture.wav"
    audio.write_bytes(b"")
    doc = Lecture(source="lecture.mp4", audio_path=str(audio), duration=duration)
    return Context(cfg=cfg, workdir=tmp_path, doc=doc)


def _install_fake_gigaam(
    monkeypatch,
    *,
    cuda_available: bool,
    outputs,
    captured: dict,
) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: cuda_available)

    class FakeModel:
        def eval(self):
            captured["eval"] = True
            return self

        def transcribe_longform(self, audio_path, **kwargs):
            captured["audio_path"] = audio_path
            captured["transcribe_kwargs"] = kwargs
            return outputs

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            captured["model_id"] = model_id
            captured["load_kwargs"] = kwargs
            return FakeModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModel = FakeAutoModel

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(asr_mod, "require_binary", lambda name: f"/usr/bin/{name}")


def test_gigaam_preset_loads_expected_config():
    cfg = load_config("gigaam")
    assert cfg.asr.backend == "gigaam"
    assert cfg.asr.model == "ai-sage/GigaAM-v4"
    assert cfg.asr.revision == "rnnt"
    assert cfg.asr.head == "e2e"
    assert cfg.asr.language == "ru"
    assert cfg.asr.device == "auto"
    assert cfg.asr.fp16_encoder is True
    assert cfg.asr.hard_min_logprob is None


def test_gigaam_profile_is_registered_without_changing_default():
    profiles = user_settings.ASR_PROFILES
    assert next(iter(profiles)) == "Быстро — Whisper small (CPU)"
    assert any(cfg_name == "gigaam" for cfg_name, _ in profiles.values())


def test_gigaam_stage_transcribes_filters_and_regroups(monkeypatch, tmp_path):
    cfg = load_config("gigaam", ["asr.group_min_seconds=16.0", "asr.group_pause=1.2"])
    ctx = _ctx(cfg, tmp_path, duration=30.0)
    captured: dict = {}
    outputs = {
        "e2e": [
            SimpleNamespace(text="Сегодня изучим градиентный спуск.", start=0.0, end=8.0),
            SimpleNamespace(text="   ", start=8.1, end=8.5),
            SimpleNamespace(
                text="спасибо спасибо спасибо спасибо спасибо спасибо", start=8.5, end=8.9
            ),
            SimpleNamespace(text="Он минимизирует функцию потерь.", start=9.0, end=15.0),
            SimpleNamespace(text="Теперь перейдём к регуляризации.", start=18.0, end=24.0),
        ],
        "raw": [
            SimpleNamespace(text="сегодня изучим градиентный спуск", start=0.0, end=8.0),
        ],
    }
    _install_fake_gigaam(monkeypatch, cuda_available=True, outputs=outputs, captured=captured)

    doc = AsrStage(cfg).apply(ctx)

    assert captured["eval"] is True
    assert captured["model_id"] == "ai-sage/GigaAM-v4"
    assert captured["load_kwargs"] == {
        "revision": "rnnt",
        "trust_remote_code": True,
        "device": "cuda",
        "fp16_encoder": True,
    }
    assert captured["audio_path"] == ctx.doc.audio_path
    assert captured["transcribe_kwargs"] == {
        "fr_batch_size": 16,
        "language": "ru",
        "merge_gap": 0.7,
        "pad": 0.2,
        "strict_limit_duration": 30.0,
        "vad_batch_size": 32,
        "threshold": 0.5,
        "neg_threshold": 0.35,
        "min_speech_duration": 0.1,
        "min_silence_duration": 0.1,
    }
    assert doc.language == "ru"
    assert len(doc.utterances) == 2
    assert doc.utterances[0].text == (
        "Сегодня изучим градиентный спуск. Он минимизирует функцию потерь."
    )
    assert doc.utterances[0].avg_logprob is None
    assert doc.utterances[0].no_speech_prob is None
    assert doc.utterances[1].text == "Теперь перейдём к регуляризации."
    assert doc.meta["asr"] == {
        "backend": "gigaam",
        "model": "ai-sage/GigaAM-v4",
        "revision": "rnnt",
        "head": "e2e",
        "raw_segments": 5,
        "utterances": 2,
        "dropped": 2,
        "dropped_by_reason": {"empty": 1, "repetition": 1},
        "coverage": round((8.0 + 6.0 + 6.0) / 30.0, 3),
    }


def test_gigaam_auto_device_cpu_disables_fp16_and_supports_raw_head(monkeypatch, tmp_path):
    cache_dir = tmp_path / "hf-cache"
    cfg = load_config("gigaam", ["asr.head=raw", f"asr.cache_dir={cache_dir.as_posix()}"])
    ctx = _ctx(cfg, tmp_path, duration=10.0)
    captured: dict = {}
    outputs = {
        "e2e": [SimpleNamespace(text="Привет.", start=0.0, end=2.0)],
        "raw": [SimpleNamespace(text="привет", start=0.0, end=2.0)],
    }
    _install_fake_gigaam(monkeypatch, cuda_available=False, outputs=outputs, captured=captured)

    doc = AsrStage(cfg).apply(ctx)

    assert captured["load_kwargs"]["device"] == "cpu"
    assert captured["load_kwargs"]["fp16_encoder"] is False
    assert captured["load_kwargs"]["cache_dir"] == str(cache_dir)
    assert [u.text for u in doc.utterances] == ["привет"]
    assert doc.meta["asr"]["head"] == "raw"


def test_gigaam_handles_empty_vad_result(monkeypatch, tmp_path):
    cfg = load_config("gigaam")
    ctx = _ctx(cfg, tmp_path, duration=15.0)
    captured: dict = {}
    _install_fake_gigaam(
        monkeypatch, cuda_available=False, outputs={"e2e": [], "raw": []}, captured=captured
    )

    doc = AsrStage(cfg).apply(ctx)

    assert doc.utterances == []
    assert doc.meta["asr"]["raw_segments"] == 0
    assert doc.meta["asr"]["dropped"] == 0
    assert doc.meta["asr"]["coverage"] == 0.0


def test_gigaam_rejects_unknown_head(monkeypatch, tmp_path):
    cfg = load_config("gigaam", ["asr.head=missing"])
    ctx = _ctx(cfg, tmp_path)
    _install_fake_gigaam(
        monkeypatch, cuda_available=False, outputs={"e2e": [], "raw": []}, captured={}
    )

    with pytest.raises(ValueError, match="missing"):
        AsrStage(cfg).apply(ctx)


def test_gigaam_missing_optional_deps_gives_install_hint(monkeypatch, tmp_path):
    cfg = load_config("gigaam")
    ctx = _ctx(cfg, tmp_path)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)

    with pytest.raises(RuntimeError, match=r"\.\[gigaam\]"):
        AsrStage(cfg).apply(ctx)


def test_gigaam_checks_ffmpeg_before_loading_model(monkeypatch, tmp_path):
    cfg = load_config("gigaam")
    ctx = _ctx(cfg, tmp_path)
    loaded = False

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)

    class FailAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            nonlocal loaded
            loaded = True
            raise AssertionError("model should not be loaded without ffmpeg")

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModel = FailAutoModel

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    def missing_ffmpeg(name):
        raise RuntimeError(f"`{name}` was not found in PATH")

    monkeypatch.setattr(asr_mod, "require_binary", missing_ffmpeg)

    with pytest.raises(RuntimeError, match="ffmpeg"):
        AsrStage(cfg).apply(ctx)
    assert loaded is False


def test_unknown_asr_backend_raises(tmp_path):
    cfg = load_config("cpu", ["asr.backend=nope"])
    ctx = _ctx(cfg, tmp_path)

    with pytest.raises(ValueError, match="nope"):
        AsrStage(cfg).apply(ctx)


def test_default_config_still_uses_faster_whisper_backend(monkeypatch, tmp_path):
    cfg = load_config("cpu")
    assert "backend" not in cfg.asr
    ctx = _ctx(cfg, tmp_path, duration=10.0)
    captured: dict = {}

    class FakeWhisperModel:
        def __init__(self, model_name, **kwargs):
            captured["model_name"] = model_name
            captured["init_kwargs"] = kwargs

        def transcribe(self, audio_path, **kwargs):
            captured["audio_path"] = audio_path
            segs = [
                SimpleNamespace(
                    text="Градиентный спуск.",
                    start=0.0,
                    end=5.0,
                    avg_logprob=-0.2,
                    no_speech_prob=0.1,
                )
            ]
            return iter(segs), SimpleNamespace(duration=10.0, language="ru")

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    doc = AsrStage(cfg).apply(ctx)

    assert captured["model_name"] == "small"
    assert doc.language == "ru"
    assert doc.meta["asr"]["backend"] == "faster_whisper"
    assert [u.text for u in doc.utterances] == ["Градиентный спуск."]
