"""Models that can't translate (turbo, distil) refuse to, instead of returning text in the spoken language (#237, #296)."""
import os
import sys
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

import subgen


@pytest.fixture
def model(monkeypatch):
    def use(name, path="", backend="whispercpp"):
        monkeypatch.setattr(subgen, "whisper_model", name)
        monkeypatch.setattr(subgen, "whisper_cpp_model", path)
        monkeypatch.setattr(subgen, "transcribe_backend", backend)
    return use


@pytest.mark.parametrize("name", ["large-v3-turbo", "large-v3-turbo-q5_0", "distil-large-v3.5"])
@pytest.mark.parametrize("backend", ["whispercpp", "faster-whisper"])
def test_refuses_foreign_audio(model, name, backend):
    model(name, backend=backend)
    with pytest.raises(RuntimeError, match=f"{name} can't translate 'ja' audio"):
        subgen._check_translation("translate", "ja")


@pytest.mark.parametrize("name", ["large-v3", "large-v3-q5_0", "medium-q8_0", "small"])
def test_other_models_translate(model, name):
    model(name)
    subgen._check_translation("translate", "ja")


def test_transcription_and_english_audio_are_unaffected(model):
    model("large-v3-turbo")
    subgen._check_translation("transcribe", "ja")
    subgen._check_translation("translate", "en")


@pytest.mark.parametrize("language", ["", None])
def test_unknown_language_only_warns(model, caplog, language):
    model("large-v3-turbo")
    subgen._check_translation("translate", language)
    assert "can't translate" in caplog.text


def test_custom_model_file_counts(model):
    model("medium", path="/models/ggml-large-v3-turbo-q5_0.bin")
    with pytest.raises(RuntimeError):
        subgen._check_translation("translate", "ja")
    model("large-v3-turbo", path="/turbo/ggml-large-v3.bin")  # only the file name matters
    subgen._check_translation("translate", "ja")


def _asr(monkeypatch, task="translate"):
    transcribe = MagicMock(return_value=subgen.TranscriptionResult(segments=[], language="ja"))
    start = MagicMock()
    monkeypatch.setattr(subgen, "_transcribe_whispercpp", transcribe)
    monkeypatch.setattr(subgen, "start_model", start)
    monkeypatch.setattr(subgen, "delete_model", MagicMock())
    result = subgen.TaskResult()
    subgen.asr_task_worker({"path": "x", "task": task, "language": "ja", "audio_content": bytes(3200), "encode": False,
                            "result_container": result})
    return result, transcribe, start


def test_asr_request_gets_an_error_without_using_the_model(model, monkeypatch):
    model("large-v3-turbo-q5_0")
    result, transcribe, start = _asr(monkeypatch)
    assert "can't translate 'ja' audio" in result.error
    transcribe.assert_not_called()
    start.assert_not_called()


def test_asr_transcription_still_runs(model, monkeypatch):
    model("large-v3-turbo-q5_0")
    result, transcribe, _ = _asr(monkeypatch, task="transcribe")
    assert result.error is None
    transcribe.assert_called_once()


def test_cloud_mode_can_still_translate(model, monkeypatch):
    model("large-v3-turbo-q5_0")
    monkeypatch.setattr(subgen, "_mermeow_mode", lambda: "cloud")
    monkeypatch.setattr(subgen, "_mermeow_request", lambda *a: subgen.TranscriptionResult(segments=[], language="en"))
    result, transcribe, _ = _asr(monkeypatch)
    assert result.error is None and result.result.language == "en"
    transcribe.assert_not_called()


def test_folder_and_webhook_jobs_are_refused_too(model, monkeypatch, caplog):
    model("large-v3-turbo-q5_0")
    transcribe = MagicMock()
    monkeypatch.setattr(subgen, "_transcribe_whispercpp", transcribe)
    monkeypatch.setattr(subgen, "handle_multiple_audio_tracks", lambda *a, **k: b"RIFF")
    monkeypatch.setattr(subgen, "delete_model", MagicMock())
    subgen.gen_subtitles("/media/show.mkv", "translate", subgen.LanguageCode.JAPANESE)
    transcribe.assert_not_called()
    assert "can't translate 'ja' audio" in caplog.text
