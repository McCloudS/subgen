"""Tests for DeduplicatedQueue."""
import sys
import os
import threading
import time
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

# conftest.py has already patched sys.modules; safe to import subgen now
import subgen
from subgen import DeduplicatedQueue


@pytest.fixture()
def q():
    return DeduplicatedQueue()


def _task(path, task_type="transcribe"):
    return {"path": path, "type": task_type, "transcribe_or_translate": "transcribe", "force_language": None}


def _flush(q):
    assert q.save_soon()


class TestPut:
    def test_new_item_returns_true(self, q):
        assert q.put(_task("/a/b.mkv")) is True

    def test_duplicate_while_queued_returns_false(self, q):
        q.put(_task("/a/b.mkv"))
        assert q.put(_task("/a/b.mkv")) is False

    def test_different_paths_both_accepted(self, q):
        assert q.put(_task("/a/b.mkv")) is True
        assert q.put(_task("/a/c.mkv")) is True

    def test_same_timestamp_ties_preserve_fifo_without_comparing_dicts(self, q, monkeypatch):
        monkeypatch.setattr(time, "time", lambda: 1700000000.0)
        assert q.put(_task("/a/1.mkv")) is True
        assert q.put(_task("/a/2.mkv")) is True
        assert q.put(_task("/a/3.mkv")) is True
        assert [q.get()["path"] for _ in range(3)] == ["/a/1.mkv", "/a/2.mkv", "/a/3.mkv"]

    def test_duplicate_while_processing_returns_false(self, q):
        q.put(_task("/a/b.mkv"))
        q.get()  # moves to _processing
        assert q.put(_task("/a/b.mkv")) is False


class TestPriority:
    def test_detect_language_before_transcribe(self, q):
        q.put({"path": "/a.mkv", "type": "transcribe", "transcribe_or_translate": "transcribe", "force_language": None})
        q.put({"path": "/b.mkv", "type": "detect_language"})
        first = q.get()
        assert first["type"] == "detect_language"

    def test_asr_before_transcribe(self, q):
        q.put({"path": "/a.mkv", "type": "transcribe", "transcribe_or_translate": "transcribe", "force_language": None})
        q.put({"path": "asr-abc", "type": "asr"})
        first = q.get()
        assert first["type"] == "asr"

    def test_full_priority_order(self, q):
        q.put({"path": "/c.mkv", "type": "transcribe", "transcribe_or_translate": "transcribe", "force_language": None})
        q.put({"path": "asr-xyz", "type": "asr"})
        q.put({"path": "/d.mkv", "type": "detect_language"})
        assert q.get()["type"] == "detect_language"
        assert q.get()["type"] == "asr"
        assert q.get()["type"] == "transcribe"


class TestMarkDone:
    def test_mark_done_allows_requeue(self, q):
        task = _task("/a/b.mkv")
        q.put(task)
        popped = q.get()
        q.mark_done(popped)
        assert q.put(task) is True

    def test_without_mark_done_blocks_requeue(self, q):
        task = _task("/a/b.mkv")
        q.put(task)
        q.get()  # now _processing, but not marked done
        assert q.put(task) is False


class TestIsActive:
    def test_active_while_queued(self, q):
        q.put(_task("/a/b.mkv"))
        assert q.is_active("/a/b.mkv") is True

    def test_active_while_processing(self, q):
        q.put(_task("/a/b.mkv"))
        q.get()
        assert q.is_active("/a/b.mkv") is True

    def test_not_active_when_absent(self, q):
        assert q.is_active("/a/b.mkv") is False

    def test_not_active_after_done(self, q):
        task = _task("/a/b.mkv")
        q.put(task)
        popped = q.get()
        q.mark_done(popped)
        assert q.is_active("/a/b.mkv") is False


class TestStatusSnapshots:
    def test_get_queued_tasks_returns_list(self, q):
        q.put(_task("/a.mkv"))
        q.put(_task("/b.mkv"))
        assert len(q.get_queued_tasks()) == 2

    def test_get_processing_tasks_returns_list(self, q):
        q.put(_task("/a.mkv"))
        q.get()
        assert len(q.get_processing_tasks()) == 1


class TestConcurrency:
    def test_concurrent_puts_only_one_wins(self, q):
        successes = []
        lock = threading.Lock()

        def try_put():
            result = q.put(_task("/shared.mkv"))
            with lock:
                successes.append(result)

        threads = [threading.Thread(target=try_put) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sum(successes) == 1, "Exactly one put should succeed for the same path"


class TestIsIdle:
    def test_idle_when_empty(self, q):
        assert q.is_idle() is True

    def test_not_idle_when_queued(self, q):
        q.put(_task("/a.mkv"))
        assert q.is_idle() is False

    def test_not_idle_between_pop_and_processing_registration(self, q):
        # Simulate the instant inside get(): the heap item is already popped but the path has
        # not been moved to _processing yet. is_idle must not report the system idle here.
        import queue as _queue
        q.put(_task("/a.mkv"))
        _queue.PriorityQueue.get(q)
        assert q.is_idle() is False
        q.task_done()

    def test_idle_after_task_done(self, q):
        q.put(_task("/a.mkv"))
        item = q.get()
        q.task_done()
        q.mark_done(item)
        assert q.is_idle() is True


class TestGenSubtitlesQueueReturn:
    def _patch_admission(self, monkeypatch, put_result):
        class FakeQueue:
            def is_active(self, path, joining=False):
                return False

            def put(self, item):
                return put_result

        monkeypatch.setattr(subgen, "has_audio", lambda path: True)
        monkeypatch.setattr(subgen, "get_audio_tracks", lambda path: [])
        monkeypatch.setattr(subgen, "choose_transcribe_language", lambda path, lang, audio_tracks=None: lang)
        monkeypatch.setattr(subgen, "should_skip_file", lambda *a, **k: False)
        monkeypatch.setattr(subgen, "should_whisper_detect_audio_language", False)
        monkeypatch.setattr(subgen, "task_queue", FakeQueue())

    def test_reports_refused_put(self, monkeypatch):
        self._patch_admission(monkeypatch, put_result=False)
        assert subgen.gen_subtitles_queue("/a/b.mkv", "transcribe") is False

    def test_reports_accepted_put(self, monkeypatch):
        self._patch_admission(monkeypatch, put_result=True)
        assert subgen.gen_subtitles_queue("/a/b.mkv", "transcribe") is True


class TestPersistence:
    """File jobs survive a restart through the queue file; uploads don't."""

    def test_file_job_saved_until_done(self, tmp_path):
        f = tmp_path / "queue.json"
        q = DeduplicatedQueue(persist_path=str(f))
        q.put(_task("/tv/a.mkv"))
        _flush(q)
        assert [r["path"] for r in json.loads(f.read_text())] == ["/tv/a.mkv"]
        item = q.get()
        assert json.loads(f.read_text()), "an in-progress job stays saved until it finishes"
        q.mark_done(item)
        _flush(q)
        assert json.loads(f.read_text()) == []

    def test_uploads_not_saved(self, tmp_path):
        f = tmp_path / "queue.json"
        q = DeduplicatedQueue(persist_path=str(f))
        q.put({"path": "abc123", "type": "asr", "audio_content": b"x"})
        q.put({"path": "def456", "type": "detect_language", "audio_content": b"x"})
        assert not f.exists() or json.loads(f.read_text()) == []

    def test_record_is_json_safe(self, tmp_path):
        f = tmp_path / "queue.json"
        q = DeduplicatedQueue(persist_path=str(f))
        q.put({"path": "/tv/a.mkv", "type": "transcribe", "transcribe_or_translate": "translate",
               "force_language": subgen.LanguageCode.from_string("de"), "audio_tracks": [{"x": object()}],
               "plex_item_id": "42", "plex_token": "secret"})
        _flush(q)
        rec = json.loads(f.read_text())[0]
        assert rec == {"path": "/tv/a.mkv", "type": "transcribe", "transcribe_or_translate": "translate",
                       "force_language": "de", "plex_item_id": "42"}

    def test_take_saved_keeps_jobs_until_dropped(self, tmp_path):
        f = tmp_path / "queue.json"
        f.write_text(json.dumps([{"path": "/tv/a.mkv", "type": "transcribe"}, {"nope": 1}]))
        q = DeduplicatedQueue(persist_path=str(f))
        assert q.take_saved() == [{"path": "/tv/a.mkv", "type": "transcribe"}]
        assert q.take_saved() == []
        q.put(_task("/tv/b.mkv"))
        _flush(q)
        assert [r["path"] for r in json.loads(f.read_text())] == ["/tv/a.mkv", "/tv/b.mkv"]
        q.drop_saved("/tv/a.mkv")
        _flush(q)
        assert [r["path"] for r in json.loads(f.read_text())] == ["/tv/b.mkv"]

    def test_drop_saved_keeps_a_newer_active_job(self, tmp_path):
        f = tmp_path / "queue.json"
        f.write_text(json.dumps([_task("/tv/a.mkv")]))
        q = DeduplicatedQueue(persist_path=str(f))
        q.take_saved()
        q.put(_task("/tv/a.mkv", "detect_language"))  # e.g. the watcher queued it first
        q.drop_saved("/tv/a.mkv")
        _flush(q)
        assert json.loads(f.read_text())[0]["type"] == "detect_language"

    def test_old_queue_file_tokens_are_not_written_back(self, tmp_path):
        f = tmp_path / "queue.json"
        f.write_text(json.dumps([{"path": "/tv/a.mkv", "type": "transcribe", "plex_item_id": "7", "plex_token": "old"}]))
        q = DeduplicatedQueue(persist_path=str(f))
        q.put(_task("/tv/b.mkv"))
        _flush(q)
        assert "plex_token" not in f.read_text()

    def test_detect_handoff_keeps_the_job_saved(self, tmp_path):
        f = tmp_path / "queue.json"
        q = DeduplicatedQueue(persist_path=str(f))
        q.put(_task("/tv/a.mkv", "detect_language"))
        _flush(q)
        q.mark_done(q.get(), keep_record=True)
        _flush(q)
        assert [r["type"] for r in json.loads(f.read_text())] == ["detect_language"]
        q.put(_task("/tv/a.mkv"))
        _flush(q)
        assert [r["type"] for r in json.loads(f.read_text())] == ["transcribe"]

    def test_unreadable_file_ignored(self, tmp_path):
        f = tmp_path / "queue.json"
        f.write_text("{broken")
        assert DeduplicatedQueue(persist_path=str(f)).take_saved() == []

    def test_no_path_means_memory_only(self, tmp_path):
        q = DeduplicatedQueue()
        q.put(_task("/tv/a.mkv"))
        assert q.take_saved() == []

    def test_restore_queue_requeues_existing_files(self, tmp_path, monkeypatch):
        video = tmp_path / "a.mkv"
        video.write_bytes(b"")
        f = tmp_path / "queue.json"
        f.write_text(json.dumps([
            {"path": str(video), "type": "transcribe", "transcribe_or_translate": "translate", "force_language": "de", "plex_item_id": "7"},
            {"path": str(tmp_path / "gone.mkv"), "type": "transcribe"},
        ]))
        calls = []
        q = DeduplicatedQueue(persist_path=str(f))
        monkeypatch.setattr(subgen, "task_queue", q)
        monkeypatch.setattr(subgen, "plextoken", "current")
        monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda p, t, l, **kw: calls.append((p, t, l, kw)) or True)
        assert subgen.restore_queue() == 1
        assert calls == [(str(video), "translate", subgen.LanguageCode.from_string("de"),
                          {"plex_item_id": "7", "plex_token": "current"})]
        _flush(q)
        assert [r["path"] for r in json.loads(f.read_text())] == [str(video)], "the missing file is dropped"

    def test_stop_partway_through_restore_keeps_the_rest(self, tmp_path, monkeypatch):
        videos = [tmp_path / f"{i}.mkv" for i in range(3)]
        for v in videos:
            v.write_bytes(b"")
        f = tmp_path / "queue.json"
        f.write_text(json.dumps([_task(str(v)) for v in videos]))
        q = DeduplicatedQueue(persist_path=str(f))
        monkeypatch.setattr(subgen, "task_queue", q)
        outcomes = iter([False, KeyboardInterrupt])  # first one skipped, then the process is stopped

        def admit(*_a, **_k):
            result = next(outcomes)
            if result is KeyboardInterrupt:
                raise KeyboardInterrupt
            return result

        monkeypatch.setattr(subgen, "gen_subtitles_queue", admit)
        with pytest.raises(KeyboardInterrupt):
            subgen.restore_queue()
        _flush(q)
        assert [r["path"] for r in json.loads(f.read_text())] == [str(v) for v in videos[1:]]

    def test_burst_of_puts_coalesces_to_one_snapshot_write(self, tmp_path, monkeypatch):
        f = tmp_path / "queue.json"
        q = DeduplicatedQueue(persist_path=str(f))
        replace = os.replace
        writes = []

        def counted_replace(src, dst):
            writes.append(dst)
            replace(src, dst)

        monkeypatch.setattr(os, "replace", counted_replace)
        for i in range(1000):
            q.put(_task(f"/tv/{i}.mkv"))
        _flush(q)
        assert len(writes) == 1
        assert len(json.loads(f.read_text())) == 1000

    def test_replaying_saved_jobs_coalesces_snapshot_writes(self, tmp_path, monkeypatch):
        f = tmp_path / "queue.json"
        jobs = [_task(f"/tv/{i}.mkv") for i in range(20)]
        f.write_text(json.dumps(jobs))
        q = DeduplicatedQueue(persist_path=str(f))
        writes = []
        monkeypatch.setattr(os, "replace", lambda src, dst: writes.append(dst))
        saved = q.take_saved()
        for job in saved:
            q.put(job)
        assert q.save_soon()
        assert len(writes) <= 2

    def test_failed_snapshot_write_retries_after_destination_recovers(self, tmp_path, monkeypatch):
        f = tmp_path / "queue.json"
        q = DeduplicatedQueue(persist_path=str(f))
        replace = os.replace
        attempts = []

        def unavailable(src, dst):
            attempts.append(dst)
            raise OSError("destination unavailable")

        monkeypatch.setattr(os, "replace", unavailable)
        q.put(_task("/tv/a.mkv"))
        assert q.save_soon(timeout=0.5) is False
        monkeypatch.setattr(os, "replace", replace)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not f.exists():
            time.sleep(0.02)
        assert f.exists()
        assert len(attempts) == 1
        assert json.loads(f.read_text())[0]["path"] == "/tv/a.mkv"

    def test_save_soon_and_restart_restore_last_change(self, tmp_path):
        f = tmp_path / "queue.json"
        q = DeduplicatedQueue(persist_path=str(f))
        q.put(_task("/tv/last.mkv"))
        assert q.save_soon()
        restarted = DeduplicatedQueue(persist_path=str(f))
        assert restarted.take_saved()[0]["path"] == "/tv/last.mkv"


def test_job_skipped_at_dequeue_still_refreshes_plex(tmp_path, monkeypatch):
    """A subtitle that appeared while the job waited skips transcription, but Plex is still told."""
    video = tmp_path / "show.mkv"
    video.touch()
    (tmp_path / "show.en.srt").touch()
    monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
    monkeypatch.setattr(subgen, "task_queue", DeduplicatedQueue())
    generated, refreshed = [], []
    monkeypatch.setattr(subgen, "gen_subtitles", lambda *a, **kw: generated.append(a))
    monkeypatch.setattr(subgen, "refresh_plex_metadata", lambda *a: refreshed.append(a))
    # The worker threads subgen starts at import read subgen.task_queue on each loop.
    subgen.task_queue.put({"path": str(video), "type": "transcribe", "transcribe_or_translate": "transcribe",
                           "force_language": subgen.LanguageCode.ENGLISH,
                           "plex_item_id": "7", "plex_server": "srv", "plex_token": "tok"})
    deadline = time.monotonic() + 5
    while not subgen.task_queue.is_idle() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert generated == []
    assert refreshed == [("7", "srv", "tok")]


class TestCounts:
    def test_counts_jobs_joins_and_queue_file_saves(self, tmp_path):
        q = DeduplicatedQueue(persist_path=str(tmp_path / "queue.json"))
        assert q.put(_task("/tv/a.mkv"))
        assert not q.put(_task("/tv/a.mkv"))       # joins the queued job
        job = q.get(timeout=1)
        assert not q.put(_task("/tv/a.mkv"))       # joins the running job
        q.mark_done(job)
        q.task_done()
        assert q.save_soon()
        counts = q.counts()
        assert counts["saves"] >= 1
        assert {k: v for k, v in counts.items() if k != "saves"} == {
            "admitted": 1, "joined": 2, "completed": 1, "save_failures": 0,
            "written": 0, "no_speech": 0, "filtered": 0, "skipped": 0, "failed": 0}

    def test_repeat_file_request_counts_as_joined(self, monkeypatch):
        # The webhook and scan path returns before put() when the file is already active.
        q = DeduplicatedQueue()
        q.put(_task("/tv/a.mkv"))
        q.get(timeout=1)                            # running, so the workers never see it
        monkeypatch.setattr(subgen, "task_queue", q)
        assert subgen.gen_subtitles_queue("/tv/a.mkv", "transcribe") is False
        assert q.counts()["joined"] == 1
        assert q.is_active("/tv/a.mkv") and q.counts()["joined"] == 1   # plain checks don't count

    def test_counts_queue_file_save_failures(self, tmp_path):
        blocker = tmp_path / "blocker"
        blocker.write_text("")                      # a file where the queue file's folder should be
        q = DeduplicatedQueue(persist_path=str(blocker / "queue.json"))
        q.put(_task("/tv/a.mkv"))
        assert q.save_soon(timeout=0.5) is False
        counts = q.counts()
        assert counts["saves"] == 0
        assert counts["save_failures"] >= 1
