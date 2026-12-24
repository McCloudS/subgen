"""Translations are refused when the model can't do them (turbo, distil; #237, #296) or with TRANSCRIBE_OR_TRANSLATE=transcribe_only."""
import os
import subprocess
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
        subgen._check_model_can_translate("translate", "ja")


@pytest.mark.parametrize("name", ["large-v3", "large-v3-q5_0", "medium-q8_0", "small"])
def test_other_models_translate(model, name):
    model(name)
    subgen._check_model_can_translate("translate", "ja")


def test_transcription_and_english_audio_are_unaffected(model):
    model("large-v3-turbo")
    subgen._check_model_can_translate("transcribe", "ja")
    subgen._check_model_can_translate("translate", "en")


@pytest.mark.parametrize("language", ["", None])
def test_unknown_language_only_warns(model, caplog, language):
    model("large-v3-turbo")
    subgen._check_model_can_translate("translate", language)
    assert "can't translate" in caplog.text


def test_custom_model_file_counts(model):
    model("medium", path="/models/ggml-large-v3-turbo-q5_0.bin")
    with pytest.raises(RuntimeError):
        subgen._check_model_can_translate("translate", "ja")
    model("large-v3-turbo", path="/turbo/ggml-large-v3.bin")  # only the file name matters
    subgen._check_model_can_translate("translate", "ja")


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


@pytest.mark.parametrize("value,job_type,allowed", [
    (None, "transcribe", True), ("transcribe", "transcribe", True), ("translate", "translate", True),
    ("transcribe_only", "transcribe", False), ("Transcribe_Only", "transcribe", False),
])
def test_setting(value, job_type, allowed):
    env = {k: v for k, v in os.environ.items() if k != "TRANSCRIBE_OR_TRANSLATE"}
    if value:
        env["TRANSCRIBE_OR_TRANSLATE"] = value
    code = "import tests.conftest, subgen; print(subgen.transcribe_or_translate, subgen.allow_translation)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.stdout.split()[-2:] == [job_type, str(allowed)], out.stderr


@pytest.mark.parametrize("language", ["ja", "", None])
def test_turned_off_refuses_with_any_model(model, monkeypatch, language):
    model("large-v3")
    monkeypatch.setattr(subgen, "allow_translation", False)
    with pytest.raises(RuntimeError, match="TRANSCRIBE_OR_TRANSLATE=transcribe_only"):
        subgen._check_translation_allowed("translate", language)
    subgen._check_translation_allowed("translate", "en")
    subgen._check_translation_allowed("transcribe", language)


def test_turned_off_applies_to_the_cloud_too(model, monkeypatch):
    model("large-v3")
    cloud = MagicMock()
    monkeypatch.setattr(subgen, "allow_translation", False)
    monkeypatch.setattr(subgen, "_mermeow_mode", lambda: "cloud")
    monkeypatch.setattr(subgen, "_mermeow_request", cloud)
    result, transcribe, _ = _asr(monkeypatch)
    assert "TRANSCRIBE_OR_TRANSLATE=transcribe_only" in result.error
    cloud.assert_not_called()
    transcribe.assert_not_called()


def test_turned_off_stops_folder_and_webhook_jobs_before_extracting_audio(model, monkeypatch, caplog):
    model("large-v3")
    extract = MagicMock()
    monkeypatch.setattr(subgen, "allow_translation", False)
    monkeypatch.setattr(subgen, "handle_multiple_audio_tracks", extract)
    monkeypatch.setattr(subgen, "delete_model", MagicMock())
    subgen.gen_subtitles("/media/show.mkv", "translate", subgen.LanguageCode.JAPANESE)
    extract.assert_not_called()
    assert "TRANSCRIBE_OR_TRANSLATE=transcribe_only" in caplog.text
