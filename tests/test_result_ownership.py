"""Who owns an upload's result: real /asr requests, the real queue and the worker threads.

A request that stops waiting must not take the result away from requests still waiting on
the same job, and a request that joins a running job must get that job's result.
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from fastapi.testclient import TestClient

import subgen

RESULT = subgen.TranscriptionResult(segments=[], language="en")


@pytest.fixture
def queue(monkeypatch):
    q = subgen.DeduplicatedQueue()
    monkeypatch.setattr(subgen, "task_queue", q)  # the running workers read the global each loop
    monkeypatch.setattr(subgen, "delete_model", lambda: None)
    yield q
    deadline = time.monotonic() + 5
    while not q.is_idle() and time.monotonic() < deadline:
        time.sleep(0.02)


def _post_asr(results, name, **params):
    response = TestClient(subgen.app).post("/asr", params={"task": "transcribe", "output": "srt", **params},
                                           files={"audio_file": ("a.wav", b"same audio")})
    results[name] = response


def _start(results, name, **params):
    t = threading.Thread(target=_post_asr, args=(results, name), kwargs=params, daemon=True)
    t.start()
    return t


def _wait_for(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for the test condition"
        time.sleep(0.01)


def _waiters(task_id):
    with subgen.task_results_lock:
        entry = subgen.task_results.get(task_id)
        return entry.waiters if entry else 0


def _timed_out(response):
    return response.headers["content-type"].startswith("application/json") and response.json()["status"] == "timeout"


def test_request_joining_after_a_timeout_gets_the_running_jobs_result(queue, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(subgen, "_route_transcription", lambda *a, **k: release.wait(5) and RESULT)
    task_id = f"asr-{subgen.generate_audio_hash(b'same audio', 'transcribe', None)}"
    results = {}

    monkeypatch.setattr(subgen, "asr_timeout", 0.3)
    _start(results, "first").join(5)
    assert _timed_out(results["first"]) and queue.is_active(task_id), "the job is still running"

    monkeypatch.setattr(subgen, "asr_timeout", 5)
    late = _start(results, "late")
    _wait_for(lambda: _waiters(task_id) == 1)
    release.set()
    late.join(5)
    assert results["late"].status_code == 200 and not _timed_out(results["late"])
    assert task_id not in subgen.task_results, "the last waiter removes the entry"


def test_timeout_does_not_strand_another_request_on_the_same_file_job(queue, monkeypatch, tmp_path):
    # Issue 310: an /asr upload with video_file waits on the file job for that path.
    video = str(tmp_path / "show.mkv")
    release = threading.Event()

    def file_job(path, *a, **k):
        release.wait(5)
        subgen._publish_result(path, RESULT)

    monkeypatch.setattr(subgen, "gen_subtitles", file_job)
    monkeypatch.setattr(subgen, "get_audio_start_time", lambda path: 0.0)
    queue.put({"path": video, "type": "transcribe", "transcribe_or_translate": "transcribe",
               "force_language": subgen.LanguageCode.NONE})
    _wait_for(lambda: video in queue.get_processing_tasks())
    results = {}

    monkeypatch.setattr(subgen, "asr_timeout", 0.5)
    short = _start(results, "short", video_file=video)
    _wait_for(lambda: _waiters(video) == 1)
    monkeypatch.setattr(subgen, "asr_timeout", 5)
    patient = _start(results, "patient", video_file=video)
    _wait_for(lambda: _waiters(video) == 2)
    short.join(5)
    assert _timed_out(results["short"])

    release.set()
    patient.join(5)
    assert results["patient"].status_code == 200 and not _timed_out(results["patient"])
    assert video not in subgen.task_results


def test_upload_waiting_on_a_file_job_gets_its_result_when_a_subtitle_appears(queue, monkeypatch, tmp_path):
    # An upload that joined a queued file job asked for a transcription: a subtitle that appears
    # while the job waits must not make the worker skip it, or the upload hangs until ASR_TIMEOUT.
    video = tmp_path / "show.mkv"
    video.touch()
    release = threading.Event()
    generated = []

    def gen(path, *a, **k):
        generated.append(path)
        if path == str(video):
            subgen._publish_result(path, RESULT)
        else:
            release.wait(5)

    monkeypatch.setattr(subgen, "asr_timeout", 5)
    monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
    monkeypatch.setattr(subgen, "gen_subtitles", gen)
    monkeypatch.setattr(subgen, "get_audio_start_time", lambda path: 0.0)

    def file_job(path):
        return {"path": path, "type": "transcribe", "transcribe_or_translate": "transcribe",
                "force_language": subgen.LanguageCode.ENGLISH}

    blockers = [str(tmp_path / f"blocker{i}.mkv") for i in range(subgen.concurrent_transcriptions)]
    for blocker in blockers:  # occupy every worker so the file job stays queued
        queue.put(file_job(blocker))
    _wait_for(lambda: all(b in queue.get_processing_tasks() for b in blockers))
    queue.put(file_job(str(video)))
    results = {}
    upload = _start(results, "upload", video_file=str(video))
    _wait_for(lambda: _waiters(str(video)) == 1)

    (tmp_path / "show.en.srt").touch()
    release.set()
    upload.join(5)
    assert str(video) in generated
    assert results["upload"].status_code == 200 and not _timed_out(results["upload"])
