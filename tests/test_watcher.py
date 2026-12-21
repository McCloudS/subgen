"""Integration tests for the process-wide folder watcher."""
import asyncio
import errno
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import pytest


TEST_SETTLE_SECONDS = 0.4
TEST_TICK_SECONDS = 0.05
TEST_POLL_SECONDS = 0.05


def _import_real(name):
    """Import a real package that conftest replaces with MagicMock."""
    family = [key for key in sys.modules if key == name or key.startswith(name + ".")]
    saved = {key: sys.modules.pop(key) for key in family}
    try:
        return importlib.import_module(name)
    except ImportError:
        return None
    finally:
        for key in list(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]
        sys.modules.update(saved)


real_ffmpeg = _import_real("ffmpeg")

import subgen  # noqa: E402

_real_gen_subtitles_queue = subgen.gen_subtitles_queue


@pytest.fixture
def watcher(monkeypatch):
    subgen.stop_watching()
    subgen._watcher_stopped = False
    monkeypatch.setattr(subgen, "WATCH_POLL_SECONDS", TEST_POLL_SECONDS)
    monkeypatch.setattr(subgen, "_SCAN_MAX_SECONDS", TEST_POLL_SECONDS * 4)
    monkeypatch.setattr(subgen, "WATCH_SETTLE_SECONDS", TEST_SETTLE_SECONDS)
    monkeypatch.setattr(subgen, "WATCH_TICK_SECONDS", TEST_TICK_SECONDS)
    monkeypatch.setattr(subgen, "monitor", True)
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda *args, **kwargs: False)
    monkeypatch.setenv("WATCH_MODE", "poll")
    yield
    subgen.stop_watching()
    subgen._watcher_stopped = False


def _wait_for(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    assert predicate(), "condition was not met before timeout"


@pytest.fixture(scope="module")
def media_bytes():
    if real_ffmpeg is None or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("real ffmpeg-python and ffmpeg/ffprobe are required")
    return subprocess.check_output(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=0.1", "-c:a", "pcm_s16le",
         "-metadata:s:a:0", "language=eng", "-f", "matroska", "pipe:1"],
    )


@pytest.fixture
def real_admission(monkeypatch, caplog):
    monkeypatch.setattr(subgen, "ffmpeg", real_ffmpeg)
    monkeypatch.setattr(subgen, "gen_subtitles_queue", _real_gen_subtitles_queue)
    monkeypatch.setattr(subgen, "clear_vram_on_complete", False)
    caplog.set_level(logging.INFO)
    yield
    _wait_for(subgen.task_queue.is_idle)


def _set_watch_mounts(monkeypatch, tmp_path, mounts):
    mounts_file = tmp_path / "mounts"
    escaped_mounts = [(str(path).replace(" ", r"\040"), kind) for path, kind in mounts]
    mounts_file.write_text("".join(f"device {path} {kind} rw 0 0\n" for path, kind in escaped_mounts))
    monkeypatch.setattr(subgen, "_MOUNTS_FILE", mounts_file)


@pytest.mark.parametrize("mode", [None, "poll", "invalid"], ids=["auto", "poll", "invalid"])
def test_watch_mode_on_local_folder(watcher, real_admission, monkeypatch, tmp_path, caplog, media_bytes, mode):
    if mode is None:
        monkeypatch.delenv("WATCH_MODE")
    else:
        monkeypatch.setenv("WATCH_MODE", mode)
    if mode != "poll" and sys.platform != "linux":
        pytest.skip("auto uses the Linux mount table")

    subgen._watch_folders((str(tmp_path),))
    if mode == "poll":
        assert subgen._observer.is_alive()
        assert subgen._event_observer is None
        assert f"Watching for new files in {tmp_path} (polling, WATCH_MODE=poll)" in caplog.messages
    else:
        assert subgen._event_observer.is_alive()
        assert subgen._observer is None
        assert f"Watching for new files in {tmp_path} (events, " in caplog.text
    if mode == "invalid":
        assert "Invalid WATCH_MODE='invalid', using auto" in caplog.messages

    media = tmp_path / "episode.mkv"
    media.write_bytes(media_bytes)
    _wait_for(lambda: f"File: {media} was added" in caplog.messages)


@pytest.mark.parametrize(
    "mount_case, backend, reason",
    [("root", "polling", "cifs"), ("submount", "polling", "cifs submount"),
     ("escaped", "events", "ext4"), ("symlink", "events", "ext4"),
     ("linked", "polling", "symlinked folder"),
     ("missing", "polling", "unknown filesystem")],
)
def test_watch_mode_auto_from_mount_table(watcher, monkeypatch, tmp_path, caplog, mount_case, backend, reason):
    monkeypatch.setenv("WATCH_MODE", "auto")
    caplog.set_level(logging.INFO)
    root = tmp_path / "media library"
    child = root / "season"
    child.mkdir(parents=True)
    if mount_case == "root":
        mounts = [(tmp_path, "ext4"), (root, "cifs")]
    elif mount_case == "submount":
        mounts = [(tmp_path, "ext4"), (child, "cifs")]
    elif mount_case in ("escaped", "symlink"):
        mounts = [(tmp_path, "cifs"), (root, "ext4"), (tmp_path / "media library other", "cifs")]
        if mount_case == "symlink":
            if os.name == "nt":
                pytest.skip("creating directory symlinks may require Windows privileges")
            alias = tmp_path / "alias"
            alias.symlink_to(root, target_is_directory=True)
            root = alias
    elif mount_case == "linked":
        if os.name == "nt":
            pytest.skip("creating directory symlinks may require Windows privileges")
        mounts = [(tmp_path, "ext4")]
        (tmp_path / "elsewhere").mkdir()
        (child / "link").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    else:
        mounts = []
    if mounts:
        _set_watch_mounts(monkeypatch, tmp_path, mounts)
    else:
        monkeypatch.setattr(subgen, "_MOUNTS_FILE", tmp_path / "missing")

    subgen._watch_folders((str(root),))

    assert f"Watching for new files in {root} ({backend}, {reason})" in caplog.messages
    observer = subgen._event_observer if backend == "events" else subgen._observer
    assert observer.is_alive()
    assert subgen._watched_roots == {str(root)}


@pytest.mark.parametrize("already_watching", [False, True], ids=["new-observer", "running-observer"])
def test_watch_events_schedule_failure_falls_back(
    watcher, real_admission, monkeypatch, tmp_path, caplog, media_bytes, already_watching
):
    monkeypatch.setenv("WATCH_MODE", "events")
    root = tmp_path / "library"
    root.mkdir()
    if already_watching:
        other = tmp_path / "other"
        other.mkdir()
        subgen._watch_folders((str(other),))
    observer = subgen._event_observer

    # The kernel refuses new inotify watches when an emitter starts: in start() for a new
    # observer, in schedule() for one that is already running.
    def fail_start(self):
        raise OSError(errno.ENOSPC, "inotify watch limit reached")

    inotify = pytest.importorskip("watchdog.observers.inotify")
    monkeypatch.setattr(inotify.InotifyEmitter, "on_thread_start", fail_start)
    subgen._watch_folders((str(root),))

    assert subgen._event_observer is observer
    if observer is not None:
        assert observer.is_alive()
        assert {emitter.watch.path for emitter in observer.emitters} == {str(other)}
    assert subgen._observer.is_alive()
    assert "inotify watch limit reached" in caplog.text
    assert "Raise fs.inotify.max_user_watches or set WATCH_MODE=poll" in caplog.text
    assert f"Watching for new files in {root} (polling, events unavailable)" in caplog.messages

    media = root / "episode.mkv"
    media.write_bytes(media_bytes)
    _wait_for(lambda: f"File: {media} was added" in caplog.messages)


def test_watch_stop_both_observers(watcher, monkeypatch, tmp_path):
    baseline = set(threading.enumerate())
    monkeypatch.setenv("WATCH_MODE", "auto")
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    child = remote / "season"
    child.mkdir(parents=True)
    _set_watch_mounts(monkeypatch, tmp_path, [(tmp_path, "ext4"), (remote, "cifs")])

    subgen._watch_folders((str(local),))
    worker, admit_threads = subgen._settle_worker, subgen._admit_threads
    subgen._watch_folders((str(remote),))
    monkeypatch.setenv("WATCH_MODE", "events")
    subgen._watch_folders((str(child),))

    assert subgen._watched_roots == {str(local), str(remote)}
    assert subgen._settle_worker is worker
    assert subgen._admit_threads is admit_threads
    for observer in (subgen._event_observer, subgen._observer):
        assert observer.is_alive()

    subgen.stop_watching()
    subgen._watch_folders((str(local), str(remote)))

    _wait_for(lambda: not (set(threading.enumerate()) - baseline))
    assert subgen._observer is subgen._event_observer is None
    assert not subgen._watched_roots


def test_watch_events_admit_rsync_rename_once(watcher, real_admission, monkeypatch, tmp_path, caplog, media_bytes):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("WATCH_MODE", "events")
    _set_watch_mounts(monkeypatch, tmp_path, [(tmp_path, "cifs")])
    subgen._watch_folders((str(tmp_path),))
    assert subgen._event_observer.is_alive()
    assert subgen._observer is None
    assert f"Watching for new files in {tmp_path} (events, WATCH_MODE=events)" in caplog.messages

    source = tmp_path / ".episode.mkv.Xy12"
    destination = tmp_path / "episode.mkv"
    source.write_bytes(media_bytes)
    source.rename(destination)

    added = f"File: {destination} was added"
    _wait_for(lambda: added in caplog.messages)
    time.sleep(TEST_SETTLE_SECONDS + TEST_TICK_SECONDS * 2)
    assert caplog.messages.count(added) == 1
    assert sum(message.startswith(f"Settled {destination} after ") for message in caplog.messages) == 1


def test_repeated_scans_and_nested_path_keep_one_watch(watcher, tmp_path):
    root = tmp_path / "library"
    child = root / "season"
    child.mkdir(parents=True)

    subgen.transcribe_existing(str(root))
    observer = subgen._observer
    subgen.transcribe_existing(str(root))
    subgen.transcribe_existing(str(child))

    assert subgen._observer is observer
    assert observer.is_alive()
    assert subgen._watched_roots == {str(root)}


def test_distinct_folder_uses_same_observer(watcher, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()

    subgen._watch_folders((str(first),))
    observer = subgen._observer
    subgen._watch_folders((str(second),))

    assert subgen._observer is observer
    assert observer.is_alive()
    assert subgen._watched_roots == {str(first), str(second)}


def test_stop_watching_stops_threads_and_prevents_restart(watcher, tmp_path):
    subgen._watch_folders((str(tmp_path),))
    observer = subgen._observer
    worker = subgen._settle_worker
    media = tmp_path / "pending.mkv"
    media.write_bytes(b"pending")
    _wait_for(lambda: str(media) in subgen._settling)

    subgen.stop_watching()
    subgen._watch_folders((str(tmp_path),))

    assert not observer.is_alive()
    assert not worker.is_alive()
    assert subgen._observer is None
    assert not subgen._watched_roots
    assert subgen._watcher_stopped


def test_lifespan_exit_stops_observer(watcher, monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "transcribe_folders", str(tmp_path))
    monkeypatch.setattr(subgen, "skip_startup_scan", False)
    monkeypatch.setattr(subgen, "restore_queue", lambda: None)

    async def run():
        async with subgen.lifespan(subgen.app):
            _wait_for(lambda: str(tmp_path) in subgen._watched_roots)
            observer = subgen._observer
            assert observer.is_alive()
        return observer

    observer = asyncio.run(run())
    assert not observer.is_alive()
    assert subgen._watcher_stopped


def test_single_observer_admits_new_media_file(watcher, monkeypatch, tmp_path):
    if real_ffmpeg is None or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("real ffmpeg-python and ffmpeg/ffprobe are required")
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    monkeypatch.setattr(subgen, "ffmpeg", real_ffmpeg)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(subgen.WATCH_POLL_SECONDS * 2)
    media = tmp_path / "episode.mkv"
    source = tmp_path.parent / f"{tmp_path.name}-episode.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1",
         "-f", "lavfi", "-i", "sine=d=1", "-c:v", "mpeg4", "-c:a", "aac", str(source)],
        check=True,
    )
    shutil.move(source, media)

    _wait_for(lambda: admitted, timeout=20)
    assert admitted == [str(media)]


def test_stop_watching_does_not_wait_for_slow_first_snapshot(watcher, monkeypatch, tmp_path):
    root = tmp_path / "library"
    child = root / "season"
    child.mkdir(parents=True)
    entered = threading.Event()
    release = threading.Event()
    calls = []

    list_folder = subgen._list_folder

    def slow_list_folder(path):
        # Only the first listing (the scanner's baseline) is slow.
        if not calls:
            calls.append(path)
            entered.set()
            release.wait(8)
        return list_folder(path)

    monkeypatch.setattr(subgen, "_list_folder", slow_list_folder)

    errors = []

    def run(paths):
        try:
            subgen._watch_folders(paths)
        except BaseException as e:  # a crash in the start path must fail the test, not look like "done"
            errors.append(e)

    starter = threading.Thread(target=run, args=((str(root),),))
    starter.start()
    assert entered.wait(5), "the baseline snapshot never started"
    observer = subgen._observer

    nested = threading.Thread(target=run, args=((str(child),),))
    nested.start()

    began = time.monotonic()
    subgen.stop_watching()
    assert time.monotonic() - began < 4  # waiting on the snapshot would take 8s

    release.set()
    starter.join(timeout=10)
    nested.join(timeout=10)
    assert not starter.is_alive()
    assert not nested.is_alive()
    assert errors == []
    _wait_for(lambda: not observer.is_alive(), timeout=5)


def test_ignored_files_and_directories_are_not_admitted(watcher, monkeypatch, tmp_path):
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(subgen.WATCH_POLL_SECONDS * 2)

    (tmp_path / "captions.srt").write_text("subtitle")
    (tmp_path / "metadata.nfo").write_text("metadata")
    (tmp_path / "new-season").mkdir()
    time.sleep(0.2)

    assert not admitted


def test_rsync_style_move_admits_mapped_destination_once(watcher, monkeypatch, tmp_path):
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    source = tmp_path / ".ep.mkv.Xy12"
    source.write_bytes(b"media")
    subgen._watch_folders((str(tmp_path),))
    time.sleep(subgen.WATCH_POLL_SECONDS * 2)

    destination = tmp_path / "ep.mkv"
    source.rename(destination)

    _wait_for(lambda: admitted, timeout=3)
    time.sleep(0.2)
    assert admitted == [subgen.path_mapping(str(destination))]


def test_media_file_under_skip_marker_is_not_admitted(watcher, monkeypatch, tmp_path):
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    skipped = tmp_path / "skipped"
    skipped.mkdir()
    (skipped / subgen.SKIP_MARKER).touch()
    subgen._watch_folders((str(tmp_path),))
    time.sleep(subgen.WATCH_POLL_SECONDS * 2)

    (skipped / "episode.mkv").write_bytes(b"media")
    time.sleep(TEST_SETTLE_SECONDS + TEST_TICK_SECONDS * 2)
    assert not admitted


def test_normal_new_media_file_is_admitted(watcher, monkeypatch, tmp_path):
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(subgen.WATCH_POLL_SECONDS * 2)

    media = tmp_path / "episode.mkv"
    media.write_bytes(b"media")

    _wait_for(lambda: admitted, timeout=3)
    assert subgen.path_mapping(str(media)) in admitted


def test_pause_shorter_than_settle_window_does_not_admit_half_written_file(
    watcher, monkeypatch, tmp_path
):
    admitted = []
    monkeypatch.setattr(subgen, "WATCH_SETTLE_SECONDS", 3)
    monkeypatch.setattr(
        subgen,
        "gen_subtitles_queue",
        lambda path, *args: admitted.append((path, (tmp_path / path).stat().st_size)) or True,
    )
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)

    media = tmp_path / "episode.mkv"
    with media.open("wb") as output:
        output.write(b"a" * 4096)
        output.flush()
        time.sleep(2)
        assert admitted == []
        output.write(b"b" * 4096)
        output.flush()
    written_at = time.monotonic()

    _wait_for(lambda: admitted, timeout=8)
    assert time.monotonic() - written_at >= 2
    time.sleep(3 + TEST_TICK_SECONDS * 2)
    assert admitted == [(str(media), 8192)]


def test_concurrent_growing_files_settle_once_and_callbacks_return_quickly(
    watcher, monkeypatch, tmp_path
):
    admitted = []
    callback_durations = []
    monkeypatch.setattr(
        subgen,
        "gen_subtitles_queue",
        lambda path, *args: admitted.append((path, (tmp_path / path).stat().st_size)) or True,
    )

    class _TimedHandler(subgen.NewFileHandler):
        def _measure(self, callback, event):
            started = time.monotonic()
            try:
                callback(event)
            finally:
                callback_durations.append(time.monotonic() - started)

        def on_created(self, event):
            self._measure(super().on_created, event)

        def on_modified(self, event):
            self._measure(super().on_modified, event)

        def on_moved(self, event):
            self._measure(super().on_moved, event)

    monkeypatch.setattr(subgen, "NewFileHandler", _TimedHandler)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)

    files = [tmp_path / f"episode-{index}.mkv" for index in range(3)]
    final_sizes = {}

    def grow(path):
        with path.open("wb") as output:
            for _ in range(12):
                output.write(b"x" * 4096)
                output.flush()
                time.sleep(0.06)
        final_sizes[str(path)] = path.stat().st_size

    writers = [threading.Thread(target=grow, args=(path,)) for path in files]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join()

    _wait_for(lambda: len(admitted) == len(files), timeout=4)
    time.sleep(TEST_SETTLE_SECONDS + TEST_TICK_SECONDS * 2)
    assert sorted(admitted) == sorted((str(path), final_sizes[str(path)]) for path in files)
    assert callback_durations and max(callback_durations) < 1.0  # the old handlers slept 2-7s


def test_deleted_file_is_removed_while_settling(watcher, monkeypatch, tmp_path):
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)

    media = tmp_path / "deleted.mkv"
    media.write_bytes(b"media")
    _wait_for(lambda: str(media) in subgen._settling)
    media.unlink()
    _wait_for(lambda: str(media) not in subgen._settling)
    time.sleep(TEST_SETTLE_SECONDS + TEST_TICK_SECONDS * 2)
    assert not admitted


def test_stop_watching_with_pending_file_stops_worker_and_drops_it(watcher, monkeypatch, tmp_path):
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    # A long settle time keeps the file pending while we shut down.
    monkeypatch.setattr(subgen, "WATCH_SETTLE_SECONDS", 30)
    subgen._watch_folders((str(tmp_path),))
    observer, worker = subgen._observer, subgen._settle_worker
    time.sleep(TEST_POLL_SECONDS * 2)

    media = tmp_path / "pending.mkv"
    media.write_bytes(b"media")
    _wait_for(lambda: str(media) in subgen._settling)

    started = time.monotonic()
    subgen.stop_watching()

    assert time.monotonic() - started < 5  # the window is 30s
    assert not observer.is_alive()
    assert not worker.is_alive()
    assert not subgen._settling
    assert not admitted


def test_files_settling_together_are_checked_in_parallel_and_log_the_wait(
    watcher, monkeypatch, tmp_path, caplog
):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(subgen, "_probe_workers", lambda: 3)
    starts = {}
    starts_lock = threading.Lock()

    def slow_admission(path, *args):
        with starts_lock:
            starts.setdefault(path, []).append(time.monotonic())
        time.sleep(1)
        return True

    monkeypatch.setattr(subgen, "gen_subtitles_queue", slow_admission)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)

    files = [tmp_path / f"episode-{index}.mkv" for index in range(3)]
    for path in files:
        path.write_bytes(b"media")

    _wait_for(lambda: len(starts) == len(files), timeout=5)
    first_starts = [times[0] for times in starts.values()]
    assert max(first_starts) - min(first_starts) < 0.8  # one at a time would be >= 1s apart

    time.sleep(1.2 + TEST_SETTLE_SECONDS + TEST_TICK_SECONDS * 2)
    assert sorted(starts) == sorted(str(path) for path in files)
    assert all(len(times) == 1 for times in starts.values())

    for path in files:
        pattern = re.escape(f"Settled {path} after ") + r"(\d+\.\d)s \(\d+ changes?\), checking it"
        matches = [m for m in (re.search(pattern, r.getMessage()) for r in caplog.records) if m]
        assert len(matches) == 1
        assert float(matches[0].group(1)) >= TEST_SETTLE_SECONDS - 0.05


def test_stop_watching_with_admission_in_flight_returns_quickly(watcher, monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "_probe_workers", lambda: 2)
    release = threading.Event()
    started = []

    def blocked_admission(path, *args):
        started.append(path)
        release.wait(10)
        return True

    monkeypatch.setattr(subgen, "gen_subtitles_queue", blocked_admission)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)
    (tmp_path / "busy.mkv").write_bytes(b"media")
    _wait_for(lambda: started, timeout=5)

    began = time.monotonic()
    try:
        subgen.stop_watching()
        assert time.monotonic() - began < 5  # the check in flight is held for 10s
    finally:
        release.set()


def test_file_changed_while_being_checked_is_checked_again(watcher, monkeypatch, tmp_path):
    # Needs an observer that reports the growth; the polling scanner only reports new names.
    monkeypatch.setenv("WATCH_MODE", "events")
    monkeypatch.setattr(subgen, "_probe_workers", lambda: 2)
    release = threading.Event()
    seen = []

    def blocking_admission(path, *args):
        seen.append(os.path.getsize(path))
        if len(seen) == 1:
            release.wait(10)
        return True

    monkeypatch.setattr(subgen, "gen_subtitles_queue", blocking_admission)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)

    media = tmp_path / "episode.mkv"
    media.write_bytes(b"a" * 100)
    _wait_for(lambda: len(seen) == 1, timeout=5)

    # The first check is still running when the file grows and settles again.
    with media.open("ab") as f:
        f.write(b"b" * 100)
    time.sleep(TEST_SETTLE_SECONDS + TEST_POLL_SECONDS * 2 + TEST_TICK_SECONDS * 2)
    assert seen == [100], "a second check must wait for the first to finish"
    assert str(media) in subgen._settling, "the changed file must stay settling, not be dropped"

    release.set()
    _wait_for(lambda: len(seen) == 2, timeout=5)
    assert seen == [100, 200]


def test_growth_the_observer_misses_restarts_the_window_from_the_change(
    watcher, monkeypatch, tmp_path
):
    # Over Samba, watchdog reported no change for files that grew after it first saw them, so
    # only the settle worker's own size check found the growth. That check must run every tick:
    # if it only ran when the window ran out, the window would restart from then, not from the
    # moment the file grew.
    settle = 3.0
    monkeypatch.setattr(subgen, "WATCH_SETTLE_SECONDS", settle)
    admitted = []
    monkeypatch.setattr(
        subgen,
        "gen_subtitles_queue",
        lambda path, *args: admitted.append((time.monotonic(), os.path.getsize(path))) or True,
    )
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)

    media = tmp_path / "episode.mkv"
    media.write_bytes(b"a" * 4096)
    _wait_for(lambda: str(media) in subgen._settling, timeout=5)
    time.sleep(settle / 2)
    with media.open("ab") as f:
        f.write(b"b" * 4096)
    grew_at = time.monotonic()

    _wait_for(lambda: admitted, timeout=settle * 4)
    waited = admitted[0][0] - grew_at
    assert admitted[0][1] == 8192
    # Checking only when the window ran out would queue it 1.5 * settle after the growth.
    assert settle - TEST_TICK_SECONDS <= waited < settle + 1.0, (
        f"queued {waited:.2f}s after the file grew; the window should count from the growth"
    )


def test_file_created_at_full_size_and_written_in_place_waits_for_the_writes(watcher, monkeypatch, tmp_path):
    # qBittorrent and other libtorrent clients create a download at its full size (sparse or
    # preallocated) and fill it in place, so its size never changes. The folder scanner only
    # reports the new name, so the settle worker has to notice the writes itself.
    settle = 1.0
    monkeypatch.setattr(subgen, "WATCH_SETTLE_SECONDS", settle)
    chunk, chunks = 4096, 12
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue",
                        lambda path, *args: admitted.append((time.monotonic(), open(path, "rb").read())) or True)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)

    media = tmp_path / "episode.mkv"
    with media.open("wb") as f:
        f.truncate(chunk * chunks)
    with media.open("r+b") as f:
        for i in range(chunks):  # 3.6 s of writes, each 0.3 s apart: well over the 1 s window
            f.seek(i * chunk)
            f.write(bytes([65 + i]) * chunk)
            f.flush()
            time.sleep(0.3)
            assert admitted == [], f"queued after {i + 1} of {chunks} pieces"
    written_at = time.monotonic()

    _wait_for(lambda: admitted, timeout=settle + 3)
    assert admitted[0][0] - written_at >= settle - 0.3 - TEST_TICK_SECONDS
    assert admitted[0][1] == b"".join(bytes([65 + i]) * chunk for i in range(chunks))
    time.sleep(settle + TEST_TICK_SECONDS * 2)
    assert len(admitted) == 1


def test_single_probe_worker_still_admits_files(watcher, monkeypatch, tmp_path):
    # PROBE_WORKERS of 0 or 1 turns off scan prefetching; the watcher still needs one admit thread.
    monkeypatch.setattr(subgen, "_probe_workers", lambda: 0)
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)

    media = tmp_path / "episode.mkv"
    media.write_bytes(b"media")
    _wait_for(lambda: admitted, timeout=5)
    assert admitted == [str(media)]
    assert [t.name for t in subgen._admit_threads] == ["watcher-admit-0"]


def test_file_still_locked_by_its_writer_waits_another_window(watcher, monkeypatch, tmp_path):
    # A Windows copy to a Samba share sets the full size first, so the size can hold still for
    # the whole window while the copy goes on. Windows keeps the file locked until the copy
    # ends, and the CIFS client reports that as EBUSY on open.
    settle = 1.0
    monkeypatch.setattr(subgen, "WATCH_SETTLE_SECONDS", settle)
    media = tmp_path / "episode.mkv"
    locked = threading.Event()
    locked.set()
    refused = []
    real_open = open

    def share_open(path, *args, **kwargs):
        if locked.is_set() and os.fspath(path) == str(media):
            refused.append(time.monotonic())
            raise OSError(errno.EBUSY, os.strerror(errno.EBUSY), str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(subgen, "open", share_open, raising=False)
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)

    media.write_bytes(b"a" * 8192)  # full size from the start, like the Windows copy
    time.sleep(settle * 2.5)
    assert admitted == [], "a locked file was queued"
    # Checked once when it settled, then again a window later instead of being dropped.
    assert len(refused) >= 2, f"checked {len(refused)} time(s) while locked"

    locked.clear()
    unlocked_at = time.monotonic()
    _wait_for(lambda: admitted, timeout=settle * 4)
    assert admitted == [str(media)]
    assert time.monotonic() - unlocked_at < settle + 1.0


def test_startup_jobs_watch_with_startup_scan_skipped(watcher, monkeypatch, tmp_path):
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    monkeypatch.setattr(subgen, "transcribe_folders", str(tmp_path))
    monkeypatch.setattr(subgen, "skip_startup_scan", True)
    monkeypatch.setattr(subgen, "restore_queue", lambda: 0)

    subgen._startup_jobs()
    _wait_for(lambda: str(tmp_path) in subgen._watched_roots)
    assert subgen._observer.is_alive()
    time.sleep(subgen.WATCH_POLL_SECONDS * 2)

    media = tmp_path / "episode.mkv"
    media.write_bytes(b"media")

    _wait_for(lambda: admitted, timeout=3)
    assert subgen.path_mapping(str(media)) in admitted


def test_file_created_during_startup_restore_is_admitted(watcher, monkeypatch, tmp_path):
    admitted = []
    restoring = threading.Event()
    finish_restore = threading.Event()

    def slow_restore():
        restoring.set()
        finish_restore.wait(15)
        return 0

    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    monkeypatch.setattr(subgen, "transcribe_folders", str(tmp_path))
    monkeypatch.setattr(subgen, "skip_startup_scan", False)
    monkeypatch.setattr(subgen, "restore_queue", slow_restore)

    jobs = threading.Thread(target=subgen._startup_jobs, daemon=True)
    jobs.start()
    try:
        assert restoring.wait(5)
        # The restore (and so the scan after it) has not finished, yet the folder is already watched.
        _wait_for(lambda: str(tmp_path) in subgen._watched_roots)
        assert subgen._observer.is_alive()
        assert jobs.is_alive()
        time.sleep(subgen.WATCH_POLL_SECONDS * 2)

        media = tmp_path / "episode.mkv"
        media.write_bytes(b"media")

        _wait_for(lambda: admitted, timeout=3)
        assert jobs.is_alive(), "the file must be admitted by the watcher, not the scan"
        assert subgen.path_mapping(str(media)) in admitted
    finally:
        finish_restore.set()
        jobs.join(timeout=10)


def test_file_that_grew_while_queued_for_a_check_is_not_admitted_at_its_old_size(
    watcher, monkeypatch, tmp_path
):
    # One admit thread, held by file A. B settles and its job waits behind A, then B grows.
    # Needs an observer that reports the growth; the polling scanner only reports new names.
    monkeypatch.setenv("WATCH_MODE", "events")
    monkeypatch.setattr(subgen, "_probe_workers", lambda: 1)
    release = threading.Event()
    admitted = []  # (path, size at admission)

    def admission(path, *args):
        if path.endswith("a.mkv"):
            release.wait(10)
        admitted.append((path, os.path.getsize(path)))
        return True

    monkeypatch.setattr(subgen, "gen_subtitles_queue", admission)
    subgen._watch_folders((str(tmp_path),))
    time.sleep(TEST_POLL_SECONDS * 2)

    a = tmp_path / "a.mkv"
    b = tmp_path / "b.mkv"
    try:
        a.write_bytes(b"a" * 100)
        _wait_for(lambda: str(a) in subgen._admitting and str(a) not in subgen._settling)
        b.write_bytes(b"b" * 100)
        _wait_for(lambda: str(b) in subgen._admitting and str(b) not in subgen._settling)

        with b.open("ab") as f:
            f.write(b"b" * 100)
        _wait_for(lambda: str(b) in subgen._settling)
    finally:
        release.set()

    _wait_for(lambda: any(p == str(b) for p, _ in admitted), timeout=10)
    time.sleep(TEST_SETTLE_SECONDS + TEST_POLL_SECONDS * 2 + TEST_TICK_SECONDS * 2)
    assert [size for p, size in admitted if p == str(b)] == [200]


def test_auto_mode_polls_a_root_with_a_symlinked_folder_and_sees_files_under_it(
    watcher, monkeypatch, tmp_path, caplog
):
    if os.name == "nt":
        pytest.skip("creating directory symlinks may require Windows privileges")
    monkeypatch.setenv("WATCH_MODE", "auto")
    caplog.set_level(logging.INFO)
    root = tmp_path / "library"
    target = tmp_path / "target"
    root.mkdir()
    target.mkdir()
    (root / "link").symlink_to(target, target_is_directory=True)
    _set_watch_mounts(monkeypatch, tmp_path, [(tmp_path, "ext4")])
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)

    subgen._watch_folders((str(root),))
    assert f"Watching for new files in {root} (polling, symlinked folder)" in caplog.messages
    time.sleep(TEST_POLL_SECONDS * 2)

    (target / "episode.mkv").write_bytes(b"media")
    _wait_for(lambda: admitted, timeout=5)
    assert subgen.path_mapping(str(root / "link" / "episode.mkv")) in admitted


@pytest.mark.parametrize(
    "limit, backend, reason",
    [(8, "polling", "too many folders for the inotify watch limit"), (100000, "events", "ext4")],
)
def test_auto_mode_checks_folder_count_against_the_inotify_limit(
    watcher, monkeypatch, tmp_path, caplog, limit, backend, reason
):
    monkeypatch.setenv("WATCH_MODE", "auto")
    caplog.set_level(logging.INFO)
    root = tmp_path / "library"
    for i in range(6):
        (root / f"season {i}").mkdir(parents=True)
    limit_file = tmp_path / "max_user_watches"
    limit_file.write_text(f"{limit}\n")
    monkeypatch.setattr(subgen, "_INOTIFY_LIMIT_FILE", limit_file)
    _set_watch_mounts(monkeypatch, tmp_path, [(tmp_path, "ext4")])

    subgen._watch_folders((str(root),))

    assert f"Watching for new files in {root} ({backend}, {reason})" in caplog.messages
    assert ("fs.inotify.max_user_watches=8" in caplog.text) == (backend == "polling")
    observer = subgen._event_observer if backend == "events" else subgen._observer
    assert observer.is_alive()


def test_event_watched_roots_share_the_inotify_limit(watcher, monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("WATCH_MODE", "auto")
    caplog.set_level(logging.INFO)
    roots = [tmp_path / "one", tmp_path / "two"]
    for root in roots:
        for i in range(3):
            (root / f"season {i}").mkdir(parents=True)
    limit_file = tmp_path / "max_user_watches"
    limit_file.write_text("12\n")  # half is 6; each root has 4 folders
    monkeypatch.setattr(subgen, "_INOTIFY_LIMIT_FILE", limit_file)
    _set_watch_mounts(monkeypatch, tmp_path, [(tmp_path, "ext4")])

    subgen._watch_folders(tuple(str(root) for root in roots))

    assert f"Watching for new files in {roots[0]} (events, ext4)" in caplog.messages
    assert f"Watching for new files in {roots[1]} (polling, too many folders for the inotify watch limit)" \
        in caplog.messages


@pytest.mark.parametrize("failed_attempts", [0, 2])
def test_events_root_that_outgrows_the_inotify_limit_moves_to_polling(
    watcher, monkeypatch, tmp_path, caplog, failed_attempts
):
    inotify_c = pytest.importorskip("watchdog.observers.inotify_c")
    monkeypatch.setenv("WATCH_MODE", "events")
    caplog.set_level(logging.INFO)
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    root = tmp_path / "library"
    (root / "old").mkdir(parents=True)
    existing = root / "old" / "existing.mkv"
    existing.write_bytes(b"x")
    subgen._watch_folders((str(root),))
    observer = subgen._event_observer
    assert str(root) in subgen._event_watches

    # From now on the kernel refuses watches for the new season folder and anything below it,
    # as it does once fs.inotify.max_user_watches is used up. watchdog logs it and carries on.
    full = os.fsencode(root / "season")
    real_add_callback = inotify_c.InotifyFD.add_callback

    def add_callback(self, path, *args):
        if path == full or path.startswith(full + b"/"):
            raise OSError(errno.ENOSPC, "inotify watch limit reached")
        return real_add_callback(self, path, *args)

    monkeypatch.setattr(inotify_c.InotifyFD, "add_callback", add_callback)
    # The share can also fail just then: polling can't start until the root can be listed again.
    failures = [OSError(errno.EIO, "Input/output error")] * failed_attempts
    list_folder = subgen._list_folder

    def flaky_list_folder(path):
        if path == str(root) and failures:
            raise failures.pop()
        return list_folder(path)

    monkeypatch.setattr(subgen, "_list_folder", flaky_list_folder)
    extras = root / "season" / "extras"
    extras.mkdir(parents=True)
    early = extras / "e01.mkv"  # written before the root moves to polling
    early.write_bytes(b"x")
    _wait_for(lambda: f"Watching for new files in {root} (polling, inotify watch limit reached)" in caplog.messages)
    late = root / "season" / "e02.mkv"
    late.write_bytes(b"x")

    _wait_for(lambda: {str(early), str(late)} <= set(admitted), timeout=TEST_SETTLE_SECONDS + 5)
    assert caplog.text.count("now has more folders than fs.inotify.max_user_watches allows") == 1
    assert caplog.text.count(f"Cannot poll {root}") == failed_attempts
    assert subgen._event_observer is observer and not observer.emitters
    assert str(root) not in subgen._event_watches and str(root) in subgen._watched_roots
    time.sleep(TEST_SETTLE_SECONDS * 2)
    assert sorted(admitted) == sorted([str(early), str(late)])  # each once; the existing file isn't reported


def test_roots_that_cannot_be_watched_do_not_stop_later_roots(watcher, monkeypatch, tmp_path, caplog):
    from watchdog.observers.api import BaseObserver

    monkeypatch.setenv("WATCH_MODE", "auto")
    _set_watch_mounts(monkeypatch, tmp_path, [(tmp_path, "ext4")])
    limit_file = tmp_path / "max_user_watches"
    limit_file.write_text("1000\n")
    monkeypatch.setattr(subgen, "_INOTIFY_LIMIT_FILE", limit_file)
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    deep, gone, other = tmp_path / "deep", tmp_path / "gone", tmp_path / "other"
    (gone / "season").mkdir(parents=True)
    other.mkdir()
    # Too many folders for inotify, so it is polled; the folder scanner handles the depth.
    deep.mkdir()
    node = deep
    for _ in range(1020):  # os.makedirs would recurse this deep itself
        node = node / "d"
        node.mkdir()
    # `gone` is deleted after it was classified and before watchdog schedules it, so both the
    # events setup and the polling fallback hit a real missing directory.
    real_schedule = BaseObserver.schedule

    def schedule(self, handler, path, *args, **kwargs):
        if path == str(gone):
            shutil.rmtree(gone, ignore_errors=True)
        return real_schedule(self, handler, path, *args, **kwargs)

    monkeypatch.setattr(BaseObserver, "schedule", schedule)

    try:
        subgen._watch_folders((str(deep), str(gone), str(other)))
        assert f"Cannot watch {gone}" in caplog.text
        assert subgen._watched_roots == {str(deep), str(other)}
        assert subgen._inotify_folders == 1  # only `other`; the failed root's folders are not counted

        media = other / "episode.mkv"
        media.write_bytes(b"media")
        _wait_for(lambda: admitted, timeout=3)
        assert admitted == [str(media)]
    finally:
        subgen.stop_watching()
        # shutil.rmtree would recurse as deeply as the tree
        while node != deep:
            node.rmdir()
            node = node.parent


def test_directory_moved_into_a_watched_root_reports_files_created_in_it_later(
    watcher, monkeypatch, tmp_path
):
    # watchdog before 7.1.0 adds no inotify watch for a directory moved in from outside the tree.
    if sys.platform != "linux":
        pytest.skip("inotify is Linux only")
    monkeypatch.setenv("WATCH_MODE", "events")
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    root, outside = tmp_path / "library", tmp_path / "outside"
    root.mkdir()
    (outside / "show").mkdir(parents=True)
    (outside / "show" / "s01e01.mkv").write_bytes(b"media")

    subgen._watch_folders((str(root),))
    if type(subgen._event_observer).__module__ != "watchdog.observers.inotify":
        pytest.skip("inotify observer unavailable")
    shutil.move(str(outside / "show"), str(root / "show"))
    moved_in = root / "show" / "s01e01.mkv"
    _wait_for(lambda: str(moved_in) in admitted, timeout=5)

    later = root / "show" / "s01e02.mkv"
    later.write_bytes(b"media")
    _wait_for(lambda: str(later) in admitted, timeout=5)


def test_saved_jobs_survive_a_job_admitted_before_restore(watcher, monkeypatch, tmp_path):
    saved_media = tmp_path / "saved.mkv"
    saved_media.write_bytes(b"media")
    queue_file = tmp_path / "queue.json"
    queue_file.write_text(json.dumps([{"path": str(saved_media), "type": "transcribe"}]))
    queue = subgen.DeduplicatedQueue(persist_path=str(queue_file))
    monkeypatch.setattr(subgen, "task_queue", queue)
    restored = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args, **kw: restored.append(path) or True)

    # The watcher (or an HTTP request) admits a file before restore_queue() runs; the queue
    # persists after every put, which used to overwrite the previous run's jobs.
    queue.put({"path": str(tmp_path / "new.mkv"), "type": "transcribe"})
    assert str(saved_media) in [rec["path"] for rec in json.loads(queue_file.read_text())]

    assert subgen.restore_queue() == 1
    assert restored == [str(saved_media)]


def test_folder_scanner_reports_each_new_name_once(watcher, monkeypatch, tmp_path):
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    root, outside = tmp_path / "library", tmp_path / "outside"
    (root / "old").mkdir(parents=True)
    (root / "old" / "keep.mkv").write_bytes(b"old")
    (root / "loop").symlink_to(root)  # followed like any folder, without scanning in circles
    (outside / "show").mkdir(parents=True)
    (outside / "show" / "s01e01.mkv").write_bytes(b"media")
    (outside / "keep.mkv").write_bytes(b"new")

    subgen._watch_folders((str(root),))
    time.sleep(2.5)  # folder times are now seconds old, as in a library that has been quiet

    # A folder's time can't be trusted: rsync -t and copytree set it back, and an SMB client can
    # keep serving a cached one. A new name must be found with the time unchanged.
    old_times = os.stat(root / "old").st_atime_ns, os.stat(root / "old").st_mtime_ns
    (root / "old" / "copied.mkv").write_bytes(b"media")
    (root / "new" / "deeper").mkdir(parents=True)
    (root / "new" / "deeper" / "e01.mkv").write_bytes(b"media")
    shutil.move(str(outside / "show"), str(root / "show"))
    os.replace(outside / "keep.mkv", root / "old" / "keep.mkv")  # same name, new inode
    os.utime(root / "old", ns=old_times)
    expected = {str(root / "new" / "deeper" / "e01.mkv"), str(root / "show" / "s01e01.mkv"),
                str(root / "old" / "keep.mkv"), str(root / "old" / "copied.mkv")}
    _wait_for(lambda: set(admitted) == expected, timeout=5)
    time.sleep(TEST_SETTLE_SECONDS * 2)
    assert sorted(admitted) == sorted(expected)


def test_folder_scanner_backs_off_quiet_folders_within_its_cap_and_budget(watcher, monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "_SCAN_MAX_SECONDS", 1.0)
    monkeypatch.setattr(subgen, "_SCAN_BUDGET", 100)
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    checks = []
    check = subgen._FolderScanner._check
    monkeypatch.setattr(subgen._FolderScanner, "_check",
                        lambda self, path: checks.append(time.monotonic()) or check(self, path))
    for i in range(299):
        (tmp_path / f"d{i}").mkdir()

    subgen._watch_folders((str(tmp_path),))
    time.sleep(5)  # every folder is quiet; 300 folders at 100 checks a second need a 3s cap
    last_second = [t for t in checks if t > time.monotonic() - 1]
    assert 30 < len(last_second) <= 100

    media = tmp_path / "d7" / "episode.mkv"
    media.write_bytes(b"media")
    began = time.monotonic()
    _wait_for(lambda: admitted, timeout=6)
    assert time.monotonic() - began < 3 + TEST_SETTLE_SECONDS + 1

    # d7 just changed, and its new folder is new: both are checked ahead of the quiet folders,
    # which keep the budget busy, so this doesn't take two 3s caps.
    (tmp_path / "d7" / "Season 01").mkdir()
    (tmp_path / "d7" / "Season 01" / "e01.mkv").write_bytes(b"media")
    began = time.monotonic()
    _wait_for(lambda: len(admitted) == 2, timeout=10)
    assert time.monotonic() - began < 2 * subgen.WATCH_POLL_SECONDS + TEST_SETTLE_SECONDS + 1



def test_folder_scanner_keeps_a_slow_root_from_holding_up_another(watcher, monkeypatch, tmp_path):
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    big, small = tmp_path / "downloads", tmp_path / "homevideo"
    for i in range(20):
        (big / f"d{i}").mkdir(parents=True)
    small.mkdir()

    subgen._watch_folders((str(big), str(small)))
    # The big root's share is busy (a large file being read): each listing there takes 3 s. A new
    # file in the other root must not wait behind that root's listings.
    list_folder = subgen._list_folder
    monkeypatch.setattr(subgen, "_list_folder",
                        lambda path: (path.startswith(str(big)) and time.sleep(3)) or list_folder(path))
    time.sleep(0.5)
    (small / "e01.mkv").write_bytes(b"media")
    began = time.monotonic()
    _wait_for(lambda: admitted, timeout=10)
    assert time.monotonic() - began < TEST_SETTLE_SECONDS + 1.5
    assert admitted == [str(small / "e01.mkv")]


def _watch_and_record(monkeypatch, root):
    admitted = []
    monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda path, *args: admitted.append(path) or True)
    subgen._watch_folders((str(root),))
    return admitted


@pytest.mark.parametrize("new_parent", ["tv", "kids"])
def test_folder_scanner_keeps_polling_a_renamed_folder(watcher, monkeypatch, tmp_path, new_parent):
    old, new = tmp_path / "tv" / "Show", tmp_path / new_parent / "Show (2024)"
    (old / "Season 01").mkdir(parents=True)
    (tmp_path / "kids").mkdir()
    admitted = _watch_and_record(monkeypatch, tmp_path)
    # When it moves to another parent, hold back every check of the old path until the new parent
    # has been listed, so the folder is found there while it is still scanned under its old path.
    new_parent_listed = threading.Event()
    list_folder = subgen._list_folder

    def ordered_list_folder(path):
        if new_parent != "tv" and path.startswith(str(old.parent)) and not new_parent_listed.is_set():
            raise OSError(errno.EIO, "Input/output error")
        listing = list_folder(path)
        if path == str(new.parent) and new.name in listing[1]:
            new_parent_listed.set()
        return listing

    monkeypatch.setattr(subgen, "_list_folder", ordered_list_folder)
    old.rename(new)
    _wait_for(new_parent_listed.is_set)
    time.sleep(TEST_POLL_SECONDS * 10)

    episode = new / "Season 01" / "e01.mkv"
    episode.write_bytes(b"media")
    _wait_for(lambda: admitted, timeout=TEST_SETTLE_SECONDS + 5)
    assert admitted == [str(episode)]


@pytest.mark.parametrize("checked_first", ["old path", "new parent"])
def test_folder_scanner_follows_a_folder_moved_out_of_an_unreadable_parent(
    watcher, monkeypatch, tmp_path, checked_first
):
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("needs a user that permissions apply to")
    old, new = tmp_path / "tv" / "Show", tmp_path / "kids" / "Show"
    old.mkdir(parents=True)
    new.parent.mkdir()
    admitted = _watch_and_record(monkeypatch, tmp_path)
    first, second = (old, new.parent) if checked_first == "old path" else (new.parent, old)
    moved, first_checked = threading.Event(), threading.Event()
    list_folder = subgen._list_folder

    def ordered_list_folder(path):
        if path == str(second) and not first_checked.is_set():
            raise OSError(errno.EIO, "Input/output error")
        after_move = moved.is_set()
        try:
            return list_folder(path)
        finally:
            if path == str(first) and after_move:
                first_checked.set()

    monkeypatch.setattr(subgen, "_list_folder", ordered_list_folder)
    old.rename(new)
    old.parent.chmod(0o111)  # its folders can be opened by name but not listed
    moved.set()
    try:
        _wait_for(first_checked.is_set)
        episode = new / "e01.mkv"
        episode.write_bytes(b"media")
        _wait_for(lambda: admitted, timeout=TEST_SETTLE_SECONDS + 5)
        assert admitted == [str(episode)]
    finally:
        old.parent.chmod(0o755)


def test_folder_scanner_reports_the_other_files_when_one_fails(watcher, monkeypatch, tmp_path, caplog):
    root, outside = tmp_path / "library", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    for i in range(3):
        (outside / f"e0{i}.mkv").write_bytes(b"media")
    admitted = _watch_and_record(monkeypatch, root)
    failed = []
    on_created = subgen.NewFileHandler.on_created

    def fail_once(self, event):
        if not failed:
            failed.append(event.src_path)
            raise RuntimeError("unexpected")
        on_created(self, event)

    monkeypatch.setattr(subgen.NewFileHandler, "on_created", fail_once)
    outside.rename(root / "Show")  # so one listing finds all of them
    _wait_for(lambda: len(admitted) == 2, timeout=TEST_SETTLE_SECONDS + 5)
    assert sorted(admitted + failed) == [str(root / "Show" / f"e0{i}.mkv") for i in range(3)]
    assert f"Failed to handle a change to {failed[0]}" in caplog.text


def test_folder_scanner_picks_up_a_folder_it_could_not_read_at_startup(watcher, monkeypatch, tmp_path):
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("needs a user that permissions apply to")
    locked = tmp_path / "locked"
    (locked / "Season 01").mkdir(parents=True)
    (locked / "Season 01" / "e01.mkv").write_bytes(b"media")
    locked.chmod(0)
    try:
        admitted = _watch_and_record(monkeypatch, tmp_path)
        time.sleep(TEST_POLL_SECONDS * 10)
        assert not admitted
    finally:
        locked.chmod(0o755)
    (locked / "e02.mkv").write_bytes(b"media")
    # Neither the startup scan nor the watcher has seen what was in it, so all of it is reported.
    expected = [str(locked / "Season 01" / "e01.mkv"), str(locked / "e02.mkv")]
    _wait_for(lambda: len(admitted) == 2, timeout=TEST_SETTLE_SECONDS + 5)
    assert sorted(admitted) == expected


@pytest.mark.parametrize("failing", ["root", "subfolder"])
@pytest.mark.parametrize("error", [FileNotFoundError(errno.ENOENT, "gone"), OSError(errno.ESTALE, "stale"),
                                   RuntimeError("unexpected")], ids=["ENOENT", "ESTALE", "unexpected"])
def test_folder_scanner_survives_a_failed_check(watcher, monkeypatch, tmp_path, failing, error):
    season = tmp_path / "Show" / "Season 01"
    season.mkdir(parents=True)
    (season / "e01.mkv").write_bytes(b"media")
    admitted = _watch_and_record(monkeypatch, tmp_path)
    broken = str(tmp_path if failing == "root" else tmp_path / "Show")
    failed = threading.Event()
    list_folder = subgen._list_folder

    def failing_list_folder(path):
        if path == broken and not failed.is_set():
            failed.set()
            raise error
        return list_folder(path)

    monkeypatch.setattr(subgen, "_list_folder", failing_list_folder)
    _wait_for(failed.is_set)
    time.sleep(TEST_POLL_SECONDS * 4)

    new = [season / "e02.mkv", tmp_path / "Show" / "extra.mkv", tmp_path / "film.mkv"]
    for path in new:
        path.write_bytes(b"media")
    _wait_for(lambda: len(admitted) >= 3, timeout=TEST_SETTLE_SECONDS + 5)
    time.sleep(TEST_SETTLE_SECONDS * 2)
    assert sorted(admitted) == sorted(map(str, new))  # the episode from before the failure isn't


def test_folder_scanner_survives_its_root_going_away_for_a_while(watcher, monkeypatch, tmp_path):
    root, away = tmp_path / "library", tmp_path / "away"
    (root / "Show").mkdir(parents=True)
    (root / "Show" / "e01.mkv").write_bytes(b"media")
    admitted = _watch_and_record(monkeypatch, root)
    root.rename(away)
    time.sleep(TEST_POLL_SECONDS * 10)
    away.rename(root)

    episode = root / "Show" / "e02.mkv"
    episode.write_bytes(b"media")
    _wait_for(lambda: admitted, timeout=TEST_SETTLE_SECONDS + 5)
    time.sleep(TEST_SETTLE_SECONDS * 2)
    assert admitted == [str(episode)]


def test_folder_scanner_follows_another_link_when_the_scanned_one_is_removed(watcher, monkeypatch, tmp_path):
    root, target = tmp_path / "library", tmp_path / "target"
    root.mkdir()
    target.mkdir()
    links = {str(root / name) for name in ("one", "two")}
    for link in links:
        os.symlink(target, link)
    admitted = _watch_and_record(monkeypatch, root)
    (target / "e01.mkv").write_bytes(b"media")
    _wait_for(lambda: admitted, timeout=TEST_SETTLE_SECONDS + 5)
    time.sleep(TEST_SETTLE_SECONDS * 2)
    assert len(admitted) == 1  # scanned through one of the links only

    scanned = os.path.dirname(admitted[0])
    (other,) = links - {scanned}
    os.unlink(scanned)
    time.sleep(TEST_POLL_SECONDS * 10)
    (target / "e02.mkv").write_bytes(b"media")
    _wait_for(lambda: os.path.join(other, "e02.mkv") in admitted, timeout=TEST_SETTLE_SECONDS + 5)
