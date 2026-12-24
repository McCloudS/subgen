"""Integration tests for the scan-time directory listing cache and probe prefetch (real files, real ffmpeg)."""
import logging
import os
import threading
import time

import pytest

import subgen
from language_code import LanguageCode

from .test_probe_cache import _make, env  # noqa: F401  (env is a fixture)

LANGS = (LanguageCode.ENGLISH, LanguageCode.FRENCH, LanguageCode.NONE)


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("1\n00:00:00,000 --> 00:00:00,500\nhi\n")


def _tree(root):
    """Names chosen to hit every branch: plain/forced/subgen subtitles, nested dirs, dir named like a subtitle."""
    for name in ("alpha.en.srt", "beta.forced.en.srt", "gamma.subgen.fr.srt", "delta.srt", "alphabet.en.srt"):
        _touch(root / name)
    _touch(root / "sub1" / "alpha.fr.srt")
    _touch(root / "sub1" / "beta.en.forced.srt")
    _touch(root / "sub2" / "gamma.subgen.en.vtt")
    _touch(root / "sub2" / "deep" / "alpha.en.srt")  # two levels down: never searched
    (root / "empty").mkdir()
    (root / "dir.srt").mkdir()  # a directory with a subtitle extension
    _touch(root / "dir.srt" / "alpha.en.srt")
    (root / "notes.txt").write_text("x")
    for n in ("alpha", "beta", "gamma", "delta", "epsilon", "dir"):
        (root / f"{n}.mkv").write_bytes(b"")
    return root


def _decisions(root, monkeypatch):
    out = {}
    for ignore_forced in (True, False):
        monkeypatch.setattr(subgen, "ignore_forced_subtitles", ignore_forced)
        for media in sorted(p for p in os.listdir(root) if p.endswith(".mkv")):
            video = os.path.join(root, media)
            for lang in LANGS:
                for subgen_only in (True, False):
                    for rec in (True, False):
                        out[(ignore_forced, media, lang.name, subgen_only, rec)] = subgen.has_external_subtitle_in_language(
                            video, lang, rec, subgen_only)
    return out


def test_prefetch_submits_a_whole_large_directory(tmp_path, monkeypatch):
    """The walker never resumes prefetching inside a directory, so a large folder is submitted
    whole instead of capped at the lookahead window: the files past the first window would stay
    cold otherwise."""
    root = tmp_path / "big"
    root.mkdir()
    for i in range(100):
        (root / f"f{i:03}.mkv").touch()

    pools = []

    class RecordingPool:
        def __init__(self, *args, **kwargs):
            self.submitted = 0
            pools.append(self)

        def submit(self, *args, **kwargs):
            self.submitted += 1
            return object()

        def shutdown(self):
            pass

    monkeypatch.setattr(subgen, "_ProbePrefetchPool", RecordingPool)
    monkeypatch.setattr(subgen, "path_mapping", lambda p: p)

    walked = list(subgen._walk_with_prefetch(str(root), None, 2))
    assert [r for r, _ in walked] == [str(root)]
    assert set(walked[0][1]) == set(os.listdir(root))
    assert pools and pools[0].submitted == 100


def test_stuck_prefetch_probe_does_not_hold_up_the_walk_or_exit(tmp_path, monkeypatch):
    """A probe that never returns (an unresponsive share) delays the end of the walk by at most
    the pool's shutdown wait, and its thread is a daemon, so interpreter exit doesn't wait for it."""
    root = tmp_path / "share"
    root.mkdir()
    for i in range(4):
        (root / f"ep{i}.mkv").touch()
    release = threading.Event()
    started = threading.Event()

    def stuck_probe(*args, **kwargs):
        started.set()
        release.wait(30)

    monkeypatch.setattr(subgen.probe_cache, "get_facts", stuck_probe)
    monkeypatch.setattr(subgen, "path_mapping", lambda p: p)
    try:
        walk = subgen._walk_with_prefetch(str(root), None, 2)
        assert next(walk)[0] == str(root)
        assert started.wait(5)
        begin = time.monotonic()
        walk.close()
        elapsed = time.monotonic() - begin
        assert elapsed < subgen._ProbePrefetchPool._SHUTDOWN_WAIT_SECONDS + 2.0
        stuck = [t for t in threading.enumerate() if t.name.startswith("probe-prefetch")]
        assert stuck and all(t.daemon for t in stuck)
    finally:
        release.set()
    deadline = time.monotonic() + 5
    while any(t.name.startswith("probe-prefetch") for t in threading.enumerate()):
        assert time.monotonic() < deadline
        time.sleep(0.02)


def test_external_subtitle_decisions_identical_with_cache(tmp_path, monkeypatch):
    root = _tree(tmp_path / "lib")
    stock = _decisions(str(root), monkeypatch)
    with subgen._dir_cache_scan():
        cached = _decisions(str(root), monkeypatch)
        again = _decisions(str(root), monkeypatch)  # second pass is served from the cache
    assert cached == stock == again
    assert any(stock.values()) and not all(stock.values())


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="root can read any folder")
def test_unreadable_dir_same_result_and_warning_per_call(tmp_path, monkeypatch, caplog):
    root = _tree(tmp_path / "lib")
    locked = root / "locked"
    locked.mkdir()
    (locked / "alpha.en.srt").write_text("x")
    locked.chmod(0)
    try:
        video = str(root / "epsilon.mkv")
        with caplog.at_level("WARNING"):
            stock = [subgen.has_external_subtitle_in_language(video, LanguageCode.ENGLISH) for _ in range(2)]
            stock_warnings = caplog.text.count("Could not list directory")
            caplog.clear()
            with subgen._dir_cache_scan():
                cached = [subgen.has_external_subtitle_in_language(video, LanguageCode.ENGLISH) for _ in range(2)]
            cached_warnings = caplog.text.count("Could not list directory")
        assert cached == stock
        assert stock_warnings == cached_warnings == 2
    finally:
        locked.chmod(0o755)


class _RecordingQueue(subgen.DeduplicatedQueue):
    """Records puts without queueing, so the live worker threads never pick anything up."""
    def __init__(self):
        super().__init__()
        self.recorded = []

    def put(self, item, block=True, timeout=None):
        self.recorded.append(item["path"])
        return True


def _run_scan(root, workers, monkeypatch):
    queue_ = _RecordingQueue()
    monkeypatch.setattr(subgen, "task_queue", queue_)
    monkeypatch.setattr(subgen, "monitor", False)
    monkeypatch.setattr(subgen, "use_path_mapping", False)
    monkeypatch.setenv("PROBE_WORKERS", str(workers))
    subgen.probe_cache.configure("")
    summary = subgen.transcribe_existing(str(root))
    queued = sorted(queue_.recorded)
    return summary, queued


def test_prefetch_yields_same_queue_as_serial(env, tmp_path, monkeypatch):
    root = tmp_path / "lib"
    root.mkdir()
    for i in range(6):
        d = root / f"s{i}"
        d.mkdir()
        _make(d / f"ep{i}.mkv", audio=i != 3, subs=("eng",) if i % 2 else ())
    _touch(root / "s0" / "ep0.en.srt")
    (root / "s4" / ".subgen_skip").write_text("")  # skip marker, if SKIP_MARKER matches this name
    monkeypatch.setattr(subgen, "SKIP_MARKER", ".subgen_skip")
    s1, q1 = _run_scan(root, 1, monkeypatch)
    probes_serial = env["probe"]
    env["probe"] = 0
    s4, q4 = _run_scan(root, 4, monkeypatch)
    assert q4 == q1
    assert {k: v for k, v in s4.items() if k != "folders"} == {k: v for k, v in s1.items() if k != "folders"}
    assert q1  # something was queued
    assert str(root / "s4" / "ep4.mkv") not in q1
    assert str(root / "s3" / "ep3.mkv") not in q1  # no audio
    assert env["probe"] >= probes_serial  # every media file probed at least once either way
    assert not any(t.name.startswith("probe-prefetch") for t in threading.enumerate())


def test_prefetch_disabled_values(env, tmp_path, monkeypatch):
    root = tmp_path / "lib"
    root.mkdir()
    _make(root / "a.mkv")
    for value in ("0", "junk"):
        _, q = _run_scan(root, value, monkeypatch)
        assert q == [str(root / "a.mkv")]
    assert subgen._probe_workers() >= 0


def test_prefetch_failure_is_retried_and_warned_once(env, tmp_path, monkeypatch, caplog):
    root = tmp_path / "lib"
    root.mkdir()
    flaky = _make(root / "flaky.mkv")
    (root / "corrupt.mkv").write_bytes(b"\x00garbage" * 64)
    (root / "dangling.mkv").symlink_to(root / "gone.mkv")
    real_get_facts = subgen.probe_cache.get_facts
    prefetched = {str(root / n): threading.Event() for n in ("flaky.mkv", "corrupt.mkv", "dangling.mkv")}

    def failing_once(path, **kwargs):
        raise OSError("transient read error")

    def get_facts(path, probe, speculative=False):
        if speculative:  # the prefetch of flaky.mkv hits one transient error
            try:
                return real_get_facts(path, failing_once if path == flaky else probe, speculative=True)
            finally:
                prefetched[path].set()
        prefetched[path].wait(10)  # make sure prefetch got there first
        return real_get_facts(path, probe)

    monkeypatch.setattr(subgen.probe_cache, "get_facts", get_facts)
    with caplog.at_level(logging.WARNING):
        _, queued = _run_scan(root, 4, monkeypatch)
    assert all(e.is_set() for e in prefetched.values())
    assert queued == [flaky]  # retried by the decision loop instead of trusting the prefetch failure
    # One warning per bad file, from the decision loop; prefetch failures (including the dangling
    # symlink it can't stat) stay at debug level.
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2, warnings
    assert any(w.startswith("Probe failed") and "corrupt.mkv" in w for w in warnings)
    assert any("dangling.mkv" in w and not w.startswith("Could not stat") for w in warnings)
