"""Each file job ends with an explicit outcome that the worker counts in the queue stats."""
import io
import json
import logging
import os
import sys
import threading
import wave
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

import subgen
from subgen import DeduplicatedQueue, LanguageCode

OUTCOMES = ("written", "no_speech", "filtered", "skipped", "failed")
SPEECH = [{"start": 0.0, "end": 1.0, "text": "Hi."}]


@pytest.fixture()
def pipeline(monkeypatch):
    """A real queue served by the real worker threads; only the Whisper call is stubbed."""
    q = DeduplicatedQueue()
    monkeypatch.setattr(subgen, "task_queue", q)  # the running workers read the global each loop
    monkeypatch.setattr(subgen, "transcribe_backend", "whispercpp")
    monkeypatch.setattr(subgen, "start_model", lambda: None)
    monkeypatch.setattr(subgen, "delete_model", lambda: None)
    monkeypatch.setattr(subgen, "handle_multiple_audio_tracks", lambda *a, **k: None)
    monkeypatch.setattr(subgen, "_media_file_to_wav", lambda path: b"RIFF")
    monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
    return q


def _run(q, path):
    q.put({"path": str(path), "type": "transcribe", "transcribe_or_translate": "transcribe",
           "force_language": LanguageCode.ENGLISH})
    joined = threading.Thread(target=q.join, daemon=True)
    joined.start()
    joined.join(10)
    assert not joined.is_alive(), "worker did not finish the job"


def _counts(q):
    counts = q.counts()
    return {name: counts[name] for name in OUTCOMES}


def _video(tmp_path, name="show.mkv"):
    video = tmp_path / name
    video.write_bytes(b"x")
    return video


def test_file_with_speech_counts_as_written(pipeline, monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "_transcribe_whispercpp",
                        lambda *a, **k: subgen.TranscriptionResult(segments=list(SPEECH), language="en"))
    _run(pipeline, _video(tmp_path))
    assert list(tmp_path.glob("show*.srt"))
    assert _counts(pipeline) == {"written": 1, "no_speech": 0, "filtered": 0, "skipped": 0, "failed": 0}
    assert pipeline.counts()["completed"] == 1


def test_empty_segments_count_as_no_speech(pipeline, monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "_transcribe_whispercpp",
                        lambda *a, **k: subgen.TranscriptionResult(segments=[], language="en"))
    _run(pipeline, _video(tmp_path))
    assert not list(tmp_path.glob("*.srt"))
    assert _counts(pipeline) == {"written": 0, "no_speech": 1, "filtered": 0, "skipped": 0, "failed": 0}


def test_a_failed_job_is_counted_and_the_worker_takes_the_next_one(pipeline, monkeypatch, tmp_path):
    def transcribe(audio, task, language, display_name):
        if display_name == "bad.mkv":
            raise RuntimeError("model crashed")
        return subgen.TranscriptionResult(segments=list(SPEECH), language="en")
    monkeypatch.setattr(subgen, "_transcribe_whispercpp", transcribe)
    _run(pipeline, _video(tmp_path, "bad.mkv"))
    assert _counts(pipeline) == {"written": 0, "no_speech": 0, "filtered": 0, "skipped": 0, "failed": 1}
    _run(pipeline, _video(tmp_path, "good.mkv"))
    assert list(tmp_path.glob("good*.srt")) and not list(tmp_path.glob("bad*.srt"))
    assert _counts(pipeline) == {"written": 1, "no_speech": 0, "filtered": 0, "skipped": 0, "failed": 1}
    assert pipeline.counts()["completed"] == 2


def test_planned_subtitle_that_appeared_while_queued_counts_as_skipped(pipeline, monkeypatch, tmp_path):
    video = _video(tmp_path)
    (tmp_path / "show.en.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nold\n")
    monkeypatch.setattr(subgen, "subtitle_language_naming_type", "ISO_639_1")
    monkeypatch.setattr(subgen, "subtitle_language_name", "")
    called = []
    monkeypatch.setattr(subgen, "_transcribe_whispercpp", lambda *a, **k: called.append(a))
    _run(pipeline, video)
    assert not called
    assert _counts(pipeline) == {"written": 0, "no_speech": 0, "filtered": 0, "skipped": 1, "failed": 0}


def _real_whispercpp(monkeypatch, tmp_path, payload):
    """Run the real _transcribe_whispercpp and its filters; only whisper-cli and Silero are replaced."""
    model = tmp_path / "ggml-small.bin"
    model.write_bytes(b"x")
    monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: str(model))
    monkeypatch.setattr(subgen, "whisper_cpp_server", False)
    monkeypatch.setattr(subgen, "vad_filter", False)
    monkeypatch.setattr(subgen, "hallucination_filter", True)
    monkeypatch.setattr(subgen, "speech_check", True)
    monkeypatch.setattr(subgen, "_vad_speech_segments", lambda path: [])  # Silero hears nothing

    def run(cmd, **kwargs):
        with open(cmd[cmd.index("-of") + 1] + ".json", "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return MagicMock(returncode=0, stderr="", stdout="")
    monkeypatch.setattr(subgen.subprocess, "run", run)
    loud = io.BytesIO()
    with wave.open(loud, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((b"\x00\x40\x00\xc0") * 16000 * 2)
    monkeypatch.setattr(subgen, "_media_file_to_wav", lambda path: loud.getvalue())


def test_backend_with_no_cues_is_no_speech(pipeline, monkeypatch, tmp_path):
    _real_whispercpp(monkeypatch, tmp_path, {"result": {"language": "en"}, "transcription": []})
    _run(pipeline, _video(tmp_path))
    assert _counts(pipeline) == {"written": 0, "no_speech": 1, "filtered": 0, "skipped": 0, "failed": 0}


def test_cues_removed_by_the_speech_check_count_as_filtered(pipeline, monkeypatch, tmp_path, caplog):
    # One low-confidence line over audio where Silero finds no speech: the real speech check drops it.
    toks = [{"text": " Thank", "offsets": {"from": 1000, "to": 1400}, "p": 0.3},
            {"text": " you", "offsets": {"from": 1400, "to": 1800}, "p": 0.3},
            {"text": " all.", "offsets": {"from": 1800, "to": 2200}, "p": 0.3}]
    _real_whispercpp(monkeypatch, tmp_path, {"result": {"language": "en"}, "transcription": [
        {"offsets": {"from": 1000, "to": 2200}, "text": " Thank you all.", "tokens": toks}]})
    with caplog.at_level(logging.INFO):
        _run(pipeline, _video(tmp_path))
    assert not list(tmp_path.glob("*.srt"))
    assert _counts(pipeline) == {"written": 0, "no_speech": 0, "filtered": 1, "skipped": 0, "failed": 0}
    assert "All 1 cues in show.mkv were removed by the subtitle filters; no subtitle written." in caplog.text


def test_an_exception_that_escapes_the_job_still_logs_the_finish_line(pipeline, monkeypatch, tmp_path, caplog):
    def explode(*a, **k):
        raise RuntimeError("recheck blew up")
    monkeypatch.setattr(subgen, "_planned_subtitle_exists", explode)
    with caplog.at_level(logging.INFO):
        _run(pipeline, _video(tmp_path))
    assert _counts(pipeline) == {"written": 0, "no_speech": 0, "filtered": 0, "skipped": 0, "failed": 1}
    assert any("WORKER FINISH" in r.getMessage() and "| failed |" in r.getMessage() for r in caplog.records)


def test_segment_with_empty_text_but_dropped_tokens_is_filtered_not_no_speech(pipeline, monkeypatch, tmp_path):
    toks = [{"text": " Thank", "offsets": {"from": 1000, "to": 1400}, "p": 0.3},
            {"text": " you", "offsets": {"from": 1400, "to": 1800}, "p": 0.3}]
    _real_whispercpp(monkeypatch, tmp_path, {"result": {"language": "en"}, "transcription": [
        {"offsets": {"from": 1000, "to": 1800}, "text": "", "tokens": toks}]})
    _run(pipeline, _video(tmp_path))
    assert _counts(pipeline) == {"written": 0, "no_speech": 0, "filtered": 1, "skipped": 0, "failed": 0}


def test_a_file_detect_job_that_raises_is_counted_as_failed(pipeline, monkeypatch, tmp_path):
    def explode(*a, **k):
        raise RuntimeError("detect blew up")
    monkeypatch.setattr(subgen, "detect_language_task", explode)
    pipeline.put({"path": str(_video(tmp_path)), "type": "detect_language"})
    joined = threading.Thread(target=pipeline.join, daemon=True)
    joined.start()
    joined.join(10)
    assert not joined.is_alive()
    assert _counts(pipeline) == {"written": 0, "no_speech": 0, "filtered": 0, "skipped": 0, "failed": 1}
    assert pipeline.counts()["completed"] == 1
