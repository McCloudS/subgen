"""Integration tests for the probe cache using real media generated with ffmpeg and a real sqlite file."""
import importlib
import importlib.machinery
import logging
import os
import shutil
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
    pytest.skip("ffmpeg/ffprobe not available", allow_module_level=True)


def _import_real(name):
    """Import the real package that conftest replaces with MagicMock, without leaving it in sys.modules."""
    def family():
        return [k for k in sys.modules if k == name or k.startswith(name + ".")]

    saved = {k: sys.modules.pop(k) for k in family()}
    try:
        return importlib.import_module(name)
    except ImportError:
        return None
    finally:
        for k in family():
            del sys.modules[k]
        sys.modules.update(saved)


real_ffmpeg = _import_real("ffmpeg")
if real_ffmpeg is None:
    pytest.skip("real ffmpeg-python not installed", allow_module_level=True)

import subgen  # noqa: E402
from language_code import LanguageCode  # noqa: E402


def _make(path, audio=True, subs=(), forced=()):
    """Tiny mkv: optional eng audio, plus subtitle streams (language list), forced indexes get forced disposition."""
    srt = path.parent / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:00,500\nhi\n")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=d=1"]
    for _ in subs:
        cmd += ["-i", str(srt)]
    cmd += ["-map", "0:v"]
    n = 1
    if audio:
        cmd += ["-map", f"{n}:a", "-metadata:s:a:0", "language=eng"]
        n += 1
    for i, lang in enumerate(subs):
        cmd += ["-map", f"{n + i}:s", f"-metadata:s:s:{i}", f"language={lang}"]
        cmd += [f"-disposition:s:{i}", "forced" if i in forced else "0"]
    cmd += ["-c:v", "mpeg4", "-c:a", "aac", "-c:s", "srt", str(path)]
    subprocess.run(cmd, check=True)
    return str(path)


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Point subgen at the real ffmpeg, count probes, and give each test a fresh cache."""
    counts = {"probe": 0}
    orig_probe = real_ffmpeg.probe

    def probe(*a, **k):
        counts["probe"] += 1
        return orig_probe(*a, **k)

    monkeypatch.setattr(real_ffmpeg, "probe", probe)
    monkeypatch.setattr(subgen, "ffmpeg", real_ffmpeg)
    monkeypatch.setattr(subgen, "ignore_forced_subtitles", True)
    subgen.probe_cache.configure("")
    yield counts
    subgen.probe_cache.configure("")


def _answers(path):
    tracks = subgen.get_audio_tracks(path)
    return (
        subgen.has_audio(path),
        tracks,
        subgen.get_subtitle_languages(path),
        subgen.has_internal_subtitle_in_language(path, LanguageCode.ENGLISH),
        subgen.has_internal_subtitle_in_language(path, LanguageCode.FRENCH),
    )


_EN_TRACK = {"index": 1, "codec": "aac", "channels": 1, "language": LanguageCode.ENGLISH, "title": "None",
             "default": False, "forced": False, "original": False, "commentary": False}

# Answers of the original PyAV/ffprobe implementation (upstream 5b17647) for each generated file.
_STOCK_ANSWERS = {
    "plain": (True, [_EN_TRACK], [], False, False),
    "subs": (True, [_EN_TRACK], [LanguageCode.ENGLISH], True, False),
    "forced": (True, [_EN_TRACK], [LanguageCode.FRENCH], False, True),
    "noaudio": (False, [], [LanguageCode.FRENCH], False, True),
}


@pytest.mark.parametrize("kind", list(_STOCK_ANSWERS))
def test_results_match_stock(env, tmp_path, kind):
    path = _make(
        tmp_path / "m.mkv",
        audio=kind != "noaudio",
        subs={"plain": (), "subs": ("eng",), "forced": ("eng", "fre"), "noaudio": ("fre",)}[kind],
        forced={"forced": (0,)}.get(kind, ()),
    )
    assert _answers(path) == _STOCK_ANSWERS[kind]


def test_persistent_store_survives_restart(env, tmp_path):
    path = _make(tmp_path / "m.mkv", subs=("eng",))
    db = str(tmp_path / "cache.db")
    subgen.probe_cache.configure(db)
    first = _answers(path)
    assert env["probe"] == 1
    subgen.probe_cache.configure(db)  # simulates a process restart: memo cleared, file kept
    assert _answers(path) == first
    assert env["probe"] == 1


def test_modified_file_is_reprobed(env, tmp_path):
    path = _make(tmp_path / "m.mkv", subs=())
    subgen.probe_cache.configure(str(tmp_path / "cache.db"))
    assert subgen.get_subtitle_languages(path) == []
    _make(tmp_path / "other.mkv", subs=("eng",))
    shutil.copyfile(tmp_path / "other.mkv", path)
    assert subgen.get_subtitle_languages(path) == [LanguageCode.ENGLISH]
    assert env["probe"] == 2


def test_corrupt_db_warns_and_still_works(env, tmp_path, caplog):
    path = _make(tmp_path / "m.mkv", subs=("eng",))
    db = tmp_path / "cache.db"
    db.write_bytes(b"this is not a sqlite database" * 100)
    subgen.probe_cache.configure(str(db))
    with caplog.at_level(logging.WARNING):
        result = _answers(path)
        _answers(path)
    warnings = [r for r in caplog.records if "Probe cache" in r.getMessage()]
    assert len(warnings) == 1
    assert result[0] is True and result[2] == [LanguageCode.ENGLISH]
    assert env["probe"] == 1  # memo still works


def test_schema_mismatch_recreates_table(env, tmp_path):
    import sqlite3
    path = _make(tmp_path / "m.mkv", subs=("eng",))
    db = tmp_path / "cache.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT INTO meta VALUES ('schema_version', 'old')")
    con.execute("CREATE TABLE probe (junk TEXT)")
    con.commit()
    con.close()
    subgen.probe_cache.configure(str(db))
    assert subgen.get_subtitle_languages(path) == [LanguageCode.ENGLISH]


def test_ignore_forced_toggle_applies_without_clearing(env, tmp_path, monkeypatch):
    path = _make(tmp_path / "m.mkv", subs=("eng",), forced=(0,))
    assert subgen.get_subtitle_languages(path) == []
    assert subgen.has_internal_subtitle_in_language(path, LanguageCode.ENGLISH) is False
    monkeypatch.setattr(subgen, "ignore_forced_subtitles", False)
    assert subgen.get_subtitle_languages(path) == [LanguageCode.ENGLISH]
    assert subgen.has_internal_subtitle_in_language(path, LanguageCode.ENGLISH) is True
    assert env["probe"] == 1


def test_waiters_retry_in_parallel_after_a_failed_probe(env, tmp_path):
    import threading
    path = _make(tmp_path / "m.mkv")
    first_in, release = threading.Event(), threading.Event()
    retries_together = threading.Barrier(2, timeout=5)  # breaks if the two retries run one after the other
    calls, calls_lock = [], threading.Lock()

    def probe(p, **kwargs):
        with calls_lock:
            calls.append(p)
            first = len(calls) == 1
        if first:  # held open until both callers are waiting on it, then fails
            first_in.set()
            release.wait(5)
            raise OSError("transient read error")
        retries_together.wait()
        return real_ffmpeg.probe(p, **kwargs)

    results = []
    owner = threading.Thread(target=lambda: subgen.probe_cache.get_facts(path, probe))
    owner.start()
    first_in.wait(5)
    waiters = [threading.Thread(target=lambda: results.append(subgen.probe_cache.get_facts(path, probe)))
               for _ in range(2)]
    for t in waiters:
        t.start()
    time.sleep(0.2)  # let both reach the wait; a late one claims the retry itself, same outcome
    release.set()
    for t in (owner, *waiters):
        t.join(10)
    assert len(calls) == 3
    assert len(results) == 2 and all(r is not None for r in results)


@pytest.mark.parametrize("cause", ["corrupt_file", "missing_ffprobe"])
def test_probe_failure_is_logged_and_not_cached(env, tmp_path, caplog, monkeypatch, cause):
    if cause == "corrupt_file":
        path = tmp_path / "bad.mkv"
        path.write_bytes(b"\x00garbage" * 64)
        expected = None
    else:
        path = Path(_make(tmp_path / "m.mkv"))
        orig_probe = real_ffmpeg.probe
        monkeypatch.setattr(real_ffmpeg, "probe", lambda p, **k: orig_probe(p, cmd="/nonexistent/ffprobe"))
        expected = "FileNotFoundError"
    path = str(path)
    with caplog.at_level(logging.WARNING):
        assert subgen.has_audio(path) is False
        assert subgen.get_audio_tracks(path) == []
        assert subgen.get_subtitle_languages(path) == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and path in r.getMessage()]
    assert len(warnings) == 3  # one per call: the failure is not cached, so each call probes again
    assert expected is None or all(expected in r.getMessage() for r in warnings)
    assert env["probe"] == 3


def test_missing_codec_name_reads_as_unknown(env, tmp_path):
    path = _make(tmp_path / "m.mkv")
    data = (tmp_path / "m.mkv").read_bytes()
    assert b"A_AAC" in data
    (tmp_path / "m.mkv").write_bytes(data.replace(b"A_AAC", b"A_ZZZ"))
    assert subgen.get_audio_tracks(path)[0]["codec"] == "Unknown"
    assert subgen.has_audio(path) is False


def test_concurrent_requests_probe_once(env, tmp_path):
    import threading
    path = _make(tmp_path / "m.mkv", subs=("eng",))
    n = 8
    barrier = threading.Barrier(n)
    results = []

    def work():
        barrier.wait()
        results.append(subgen.probe_cache.get_facts(path, real_ffmpeg.probe))

    threads = [threading.Thread(target=work) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert env["probe"] == 1
    assert len(results) == n and all(r is not None and r == results[0] for r in results)


_COLD_START_CHILD = """
import logging, os, sys, time
import ffmpeg
import subgen

class Flag(logging.Handler):
    hit = False
    def emit(self, record):
        if "continuing without persistence" in record.getMessage():
            Flag.hit = True

logging.getLogger().addHandler(Flag())
db, start, *paths = sys.argv[1:]
while not os.path.exists(start):
    time.sleep(0.001)
cache = subgen._ProbeCache()
cache.configure(db)
for p in paths:
    if cache.get_facts(p, ffmpeg.probe) is None:
        sys.exit(2)
sys.exit(3 if Flag.hit else 0)
"""


def test_concurrent_cold_start_on_one_db(env, tmp_path):
    import sqlite3
    # The children do a real `import subgen`, which needs runtime deps that conftest stubs here.
    for dep in ("numpy", "watchdog"):
        if importlib.machinery.PathFinder.find_spec(dep) is None:  # looks past conftest's stubs
            pytest.skip(f"{dep} not installed; child processes cannot import subgen")
    root = Path(subgen.__file__).resolve().parent
    paths = [_make(tmp_path / f"m{i}.mkv") for i in range(3)]
    db, start = tmp_path / "cache.db", tmp_path / "go"
    child_env = {**os.environ, "MONITOR": "False", "CONCURRENT_TRANSCRIPTIONS": "0", "TRANSCRIBE_FOLDERS": ""}
    procs = [subprocess.Popen([sys.executable, "-c", _COLD_START_CHILD, str(db), str(start), *paths],
                              cwd=root, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
             for _ in range(8)]
    try:
        time.sleep(3)  # let every child finish importing subgen and reach the start gate
        start.touch()
        outputs = [(p.wait(timeout=120), p.stdout.read().decode()) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.stdout.close()
    assert [code for code, _ in outputs] == [0] * len(procs), outputs
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT path FROM probe").fetchall()
    assert sorted(r[0] for r in rows) == sorted(paths)


def _fake_mounts(monkeypatch, tmp_path, *lines):
    mounts = tmp_path / "mounts"
    mounts.write_bytes(b"".join(os.fsencode(line) + b"\n" for line in lines))  # fsencode: non-UTF-8 names
    monkeypatch.setattr(subgen, "_MOUNTS_FILE", str(mounts))


def test_default_location_is_created_and_survives_restart(env, tmp_path, monkeypatch):
    _fake_mounts(monkeypatch, tmp_path, "/dev/sda1 / ext4 rw 0 0")
    models = tmp_path / "models" / "nested"
    p = subgen._resolve_probe_cache_path("", str(models))
    assert p == str(models / "subgen_probe_cache.db")
    media = _make(tmp_path / "a.mkv", subs=("eng",))
    subgen.probe_cache.configure(p)
    first = _answers(media)
    assert env["probe"] == 1 and Path(p).exists()
    subgen.probe_cache.configure(p)  # restart
    assert _answers(media) == first
    assert env["probe"] == 1


@pytest.mark.parametrize("setting", ["none", " NONE "])
def test_none_disables_the_store(tmp_path, setting):
    assert subgen._resolve_probe_cache_path(setting, str(tmp_path)) == ""
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("fs_type", ["nfs4", "fuse.shfs"])
def test_unsafe_filesystem_default_falls_back_to_memory(tmp_path, monkeypatch, caplog, fs_type):
    models = tmp_path / "models"
    models.mkdir()
    _fake_mounts(monkeypatch, tmp_path, "/dev/sda1 / ext4 rw 0 0", f"srv:/export {models.resolve()} {fs_type} rw 0 0")
    unraid_hint = fs_type == "fuse.shfs"
    with caplog.at_level(logging.INFO):
        assert subgen._resolve_probe_cache_path("", str(models)) == ""
    [info] = [r.message for r in caplog.records if r.levelno == logging.INFO]
    assert fs_type in info and ("/mnt/cache/appdata" in info) == unraid_hint
    caplog.clear()
    explicit = str(models / "my.db")
    with caplog.at_level(logging.INFO):
        assert subgen._resolve_probe_cache_path(explicit, str(tmp_path)) == explicit
    [warning] = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert fs_type in warning and ("/mnt/cache/appdata" in warning) == unraid_hint


@pytest.mark.parametrize("path, expected", [
    ("/mnt/my media/x", "nfs"),
    ("/srv/media/x", "nfs"),
    ("/srv/other", "xfs"),
    ("/srv/media2/x", "xfs"),
    ("/srv/over", "nfs"),
    ("/etc", "ext4"),
    ("/mnt/bad\udcff/x", "btrfs"),
    ("/mnt/car\rriage/x", "zfs"),
])
def test_mount_fs_type_parsing(tmp_path, monkeypatch, path, expected):
    _fake_mounts(monkeypatch, tmp_path,
                 "/dev/sda1 / ext4 rw 0 0",
                 "/dev/sdb1 /srv xfs rw 0 0",
                 "srv:/m /srv/media nfs rw 0 0",
                 "srv:/s /mnt/my\\040media nfs rw 0 0",
                 "junk",
                 "/dev/sdb2 /srv/over ext4 rw 0 0",
                 "srv:/o /srv/over nfs rw 0 0",
                 "/dev/sdc1 /mnt/bad\udcff btrfs rw 0 0",  # a non-UTF-8 mountpoint byte
                 "tank/c /mnt/car\rriage zfs rw 0 0")  # the kernel escapes \n but not \r
    assert subgen._mount_fs_type(path) == expected


def test_default_cache_files_are_owner_only(env, tmp_path):
    old_umask = os.umask(0o022)
    try:
        db = tmp_path / "models" / "subgen_probe_cache.db"
        subgen.probe_cache.configure(str(db))
        assert subgen.probe_cache.get_facts(_make(tmp_path / "a.mkv"), real_ffmpeg.probe) is not None
        for f in (db, Path(f"{db}-wal"), Path(f"{db}-shm")):
            assert f.stat().st_mode & 0o777 == 0o600, f
    finally:
        os.umask(old_umask)
        subgen.probe_cache.configure("")


def test_mount_fs_type_without_mounts_file(tmp_path, monkeypatch):
    monkeypatch.setattr(subgen, "_MOUNTS_FILE", str(tmp_path / "missing"))
    assert subgen._mount_fs_type(str(tmp_path)) is None


@pytest.mark.skipif(not os.path.exists("/proc/self/mounts"), reason="no /proc/self/mounts")
def test_mount_fs_type_on_real_host(tmp_path):
    assert subgen._mount_fs_type(str(tmp_path))


@pytest.mark.parametrize("setting, expected", [
    (None, "default"), ("", "default"), ("none", ""), ("explicit", "explicit")])
def test_import_time_wiring(tmp_path, setting, expected):
    for dep in ("numpy", "watchdog"):
        if importlib.machinery.PathFinder.find_spec(dep) is None:
            pytest.skip(f"{dep} not installed; child processes cannot import subgen")
    root = Path(subgen.__file__).resolve().parent
    models = tmp_path / "models"
    expected = {"default": str(models / "subgen_probe_cache.db"),
                "explicit": str(tmp_path / "explicit.db")}.get(expected, expected)
    child_env = {**os.environ, "MONITOR": "False", "CONCURRENT_TRANSCRIPTIONS": "0", "TRANSCRIBE_FOLDERS": "",
                 "MODEL_PATH": str(models)}
    child_env.pop("PROBE_CACHE_PATH", None)
    if setting is not None:
        child_env["PROBE_CACHE_PATH"] = str(tmp_path / "explicit.db") if setting == "explicit" else setting
    out = subprocess.run([sys.executable, "-c", "import subgen; print(subgen.probe_cache._db_path)"],
                         cwd=root, env=child_env, capture_output=True, text=True, timeout=120, check=True).stdout
    assert out.splitlines()[-1] == expected
