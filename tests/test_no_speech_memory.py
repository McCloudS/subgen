"""A file where transcription found no speech is not queued again after a restart.

Real silent media made with ffmpeg, a real sqlite cache file, the real queue and worker threads.
Only the Whisper call is stubbed. The restart is a fresh Python process that imports subgen.
"""
import importlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
    pytest.skip("ffmpeg/ffprobe not available", allow_module_level=True)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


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
from subgen import DeduplicatedQueue, LanguageCode  # noqa: E402

SPEECH = [{"start": 0.0, "end": 1.0, "text": "Hi."}]
MODEL = "tiny"

# The "restart": a new process with its own queue, reading the same cache file.
# requirements-test.txt leaves out numpy (conftest stubs it). The child only queues, so a stub is enough there too.
_CHILD = """
import importlib.util, logging, sys
from unittest.mock import MagicMock
if importlib.util.find_spec("numpy") is None:
    sys.modules["numpy"] = MagicMock()
import subgen
logging.getLogger().setLevel(logging.INFO)
queued = subgen.gen_subtitles_queue(sys.argv[1], "transcribe")
print("QUEUED=%s ADMITTED=%d" % (queued, subgen.task_queue.counts()["admitted"]))
"""
SKIP_LINE = "no speech was found in it before. Touch the file"


def _silent_video(path, tagged=True, tracks=1):
    inputs = ["-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono"] * tracks
    maps = [a for i in range(tracks) for a in ("-map", str(i))]
    tag = ["-metadata:s:a:0", "language=eng"] if tagged else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, *maps, "-t", "1", *tag, "-c:a", "aac", str(path)], check=True)
    return str(path)


def _restart(path, db, **env):
    child_env = {**os.environ, "PROBE_CACHE_PATH": str(db), "WHISPER_MODEL": MODEL, "MONITOR": "False",
                 "TRANSCRIBE_BACKEND": "whispercpp", "COHERE_MODEL": "",
                 "CONCURRENT_TRANSCRIPTIONS": "0", "TRANSCRIBE_FOLDERS": "", "QUEUE_FILE": "",
                 "MODEL_PATH": str(Path(db).parent), "SKIP_IF_TARGET_SUBTITLES_EXIST": "True", **env}
    done = subprocess.run([sys.executable, "-c", _CHILD, path], cwd=ROOT, env=child_env, timeout=50,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert done.returncode == 0, done.stdout
    return done.stdout


def _rows(db, table="no_speech"):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(f"SELECT * FROM {table}").fetchall()


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    """Real queue and workers, a real cache file, the real ffprobe; only the Whisper call is stubbed."""
    db = tmp_path / "cache.db"
    q = DeduplicatedQueue()
    monkeypatch.setattr(subgen, "task_queue", q)  # the running workers read the global each loop
    monkeypatch.setattr(subgen, "ffmpeg", real_ffmpeg)
    monkeypatch.setattr(subgen, "transcribe_backend", "whispercpp")
    monkeypatch.setattr(subgen, "whisper_model", MODEL)
    monkeypatch.setattr(subgen, "skip_no_speech_files", True)
    monkeypatch.setattr(subgen, "start_model", lambda: None)
    monkeypatch.setattr(subgen, "delete_model", lambda: None)
    monkeypatch.setattr(subgen, "_media_file_to_wav", lambda path: b"RIFF")
    subgen.probe_cache.configure(str(db))
    q.db = db
    yield q
    subgen.probe_cache.configure("")


def _stub_whisper(monkeypatch, segments):
    monkeypatch.setattr(subgen, "_transcribe_whispercpp", lambda *a, **k: subgen.TranscriptionResult(
        segments=list(segments), language="en", engine="whispercpp"))


def _join(q):
    joined = threading.Thread(target=q.join, daemon=True)
    joined.start()
    joined.join(20)
    assert not joined.is_alive(), "worker did not finish the job"


def _queue(q, path, mode="transcribe", language=LanguageCode.ENGLISH):
    """Offer the file the way a scan does; returns whether it was queued, and waits for the job."""
    queued = subgen.gen_subtitles_queue(path, mode, language)
    if queued:
        _join(q)
    return queued


def _run(q, path):
    assert _queue(q, path)


def _recorded(pipeline, tmp_path, monkeypatch, name="quiet.mkv"):
    """A silent file that went through the worker and was recorded as having no speech."""
    _stub_whisper(monkeypatch, [])
    video = _silent_video(tmp_path / name)
    _run(pipeline, video)
    return video


def test_no_speech_is_recorded_and_a_restart_does_not_queue_the_file(pipeline, monkeypatch, tmp_path):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    [(path, size, mtime_ns, model, recorded_at)] = _rows(pipeline.db)
    st = os.stat(video)
    expected = subgen._no_speech_inputs({"transcribe_or_translate": "transcribe", "force_language": LanguageCode.ENGLISH})
    assert (path, size, mtime_ns, model) == (video, st.st_size, st.st_mtime_ns, expected) and recorded_at > 0
    assert model.startswith("engine=whispercpp;task=transcribe;lang=en;") and ";settings=" in model
    assert not list(tmp_path.glob("*.srt"))

    out = _restart(video, pipeline.db)
    assert "QUEUED=False ADMITTED=0" in out and SKIP_LINE in out, out


def test_touching_the_file_queues_it_again(pipeline, monkeypatch, tmp_path):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    st = os.stat(video)
    os.utime(video, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    out = _restart(video, pipeline.db)
    assert "QUEUED=True ADMITTED=1" in out and SKIP_LINE not in out, out
    assert _rows(pipeline.db) == [], "the stale record is deleted"


def test_a_different_model_does_not_bring_the_file_back(pipeline, monkeypatch, tmp_path):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    out = _restart(video, pipeline.db, WHISPER_MODEL="base")
    assert "QUEUED=False ADMITTED=0" in out and SKIP_LINE in out, out
    assert len(_rows(pipeline.db)) == 1


def test_setting_off_queues_the_file_and_records_nothing(pipeline, monkeypatch, tmp_path):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    out = _restart(video, pipeline.db, SKIP_NO_SPEECH_FILES="False")
    assert "QUEUED=True ADMITTED=1" in out, out
    assert len(_rows(pipeline.db)) == 1, "the record is left alone while the setting is off"

    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setattr(subgen, "skip_no_speech_files", False)
    off = _silent_video(other / "off.mkv")
    _run(pipeline, off)
    assert [r[0] for r in _rows(pipeline.db)] == [video]


def test_a_written_subtitle_clears_the_record_even_with_the_setting_off(pipeline, monkeypatch, tmp_path):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    assert len(_rows(pipeline.db)) == 1
    _stub_whisper(monkeypatch, SPEECH)
    monkeypatch.setattr(subgen, "skip_no_speech_files", False)  # the check is off, so the file is queued
    _run(pipeline, video)
    assert list(tmp_path.glob("quiet*.srt")) and _rows(pipeline.db) == []


def test_touching_then_batch_queues_it_again_through_the_http_route(pipeline, monkeypatch, tmp_path):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    client = TestClient(subgen.app)
    assert client.post("/batch", params={"directory": video}).json()["queued"] == 0
    st = os.stat(video)
    os.utime(video, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))  # what `touch` does
    assert client.post("/batch", params={"directory": video}).json()["queued"] == 1
    _join(pipeline)
    assert pipeline.counts()["admitted"] == 2


def test_a_file_replaced_while_the_job_ran_is_not_recorded(pipeline, monkeypatch, tmp_path):
    video = _silent_video(tmp_path / "swap.mkv")

    def transcribe(*a, **k):
        with open(video, "ab") as f:  # another tool replaces the file mid-job
            f.write(b"more")
        return subgen.TranscriptionResult(segments=[], language="en", engine="whispercpp")
    monkeypatch.setattr(subgen, "_transcribe_whispercpp", transcribe)
    _run(pipeline, video)
    assert pipeline.counts()["no_speech"] == 1
    assert _rows(pipeline.db) == []


def test_filtered_results_are_not_recorded(pipeline, monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "_transcribe_whispercpp", lambda *a, **k: subgen.TranscriptionResult(
        segments=[], language="en", raw_cues=3, engine="whispercpp"))
    video = _silent_video(tmp_path / "music.mkv")
    _run(pipeline, video)
    assert pipeline.counts()["filtered"] == 1
    assert _rows(pipeline.db) == []
    assert _queue(pipeline, video), "a filtered file is tried again"


_REAL_TRANSCRIBE = subgen._transcribe_whispercpp
_THANK_YOU = {"result": {"language": "en"}, "transcription": [
    {"offsets": {"from": 20000, "to": 22000}, "text": " Thank you.",
     "tokens": [{"text": " Thank", "offsets": {"from": 20000, "to": 21000}, "p": 0.9},
                {"text": " you.", "offsets": {"from": 21000, "to": 22000}, "p": 0.9}]}]}


def _whisper_cli_says_thank_you(monkeypatch, tmp_path, source):
    """The real whisper.cpp path and filters on real audio; only the whisper-cli run is stubbed."""
    wav = tmp_path / "audio.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", source, "-t", "60",
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)], check=True)
    monkeypatch.setattr(subgen, "_media_file_to_wav", lambda path: wav.read_bytes())
    monkeypatch.setattr(subgen, "_transcribe_whispercpp", _REAL_TRANSCRIBE)
    monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: str(tmp_path / "ggml-tiny.bin"))
    monkeypatch.setattr(subgen, "whisper_cpp_server", False)
    monkeypatch.setattr(subgen, "cohere_model", "")
    monkeypatch.setattr(subgen, "hallucination_filter", True)

    def run(cmd, timeout):
        with open(cmd[cmd.index("-of") + 1] + ".json", "w", encoding="utf-8") as f:
            json.dump(_THANK_YOU, f)
    monkeypatch.setattr(subgen, "_run_whispercpp", run)



@pytest.mark.parametrize("speech_check", [True, False])
def test_invented_line_over_silence_is_remembered_as_no_speech(pipeline, monkeypatch, tmp_path, speech_check):
    # With the speech check on (the default) it drops "Thank you." before the silence check sees it.
    monkeypatch.setattr(subgen, "speech_check", speech_check)
    monkeypatch.setattr(subgen, "_vad_speech_segments", lambda path: [])  # Silero hears nothing
    _whisper_cli_says_thank_you(monkeypatch, tmp_path, "anullsrc=r=16000:cl=mono")
    video = _silent_video(tmp_path / "silent.mkv")
    _run(pipeline, video)
    assert pipeline.counts()["no_speech"] == 1
    assert len(_rows(pipeline.db)) == 1
    assert not _queue(pipeline, video), "a silent file is not queued again"


def _silero_prints(monkeypatch, tmp_path, stdout):
    """A stand-in whisper-vad-speech-segments that prints stdout; the real _vad_speech_segments runs and parses it."""
    cli = tmp_path / "whisper-vad-speech-segments"
    cli.write_text("#!/bin/sh\ncat <<'OUT'\n" + stdout + "OUT\n")
    cli.chmod(0o755)
    monkeypatch.setattr(subgen, "_vad_cli_path", str(cli))
    monkeypatch.setattr(subgen, "_ensure_whispercpp_vad_model", lambda: str(tmp_path / "ggml-silero.bin"))
    monkeypatch.setattr(subgen, "speech_check", True)


NO_VOICE_LINE = "no voice was heard in it before (music or other sound only)"


def test_invented_line_over_sound_with_no_voice_anywhere_is_remembered_as_no_voice(pipeline, monkeypatch, tmp_path):
    _silero_prints(monkeypatch, tmp_path, "Detected 0 speech segments:\n")
    _whisper_cli_says_thank_you(monkeypatch, tmp_path, "sine=frequency=440:sample_rate=16000")
    video = _silent_video(tmp_path / "music.mkv")
    _run(pipeline, video)
    assert pipeline.counts()["no_speech"] == 1
    assert _rows(pipeline.db) == [], "kept apart from the silent records"
    [row] = _rows(pipeline.db, "no_voice")
    assert row[0] == video
    vad_env = {"WHISPER_VAD_CLI_PATH": subgen._vad_cli_path}  # part of the settings the record is keyed on
    out = _restart(video, pipeline.db, **vad_env)
    assert "QUEUED=False ADMITTED=0" in out and NO_VOICE_LINE in out, out

    # Retrying only these, as the README says: delete the no_voice rows; silent records stay.
    with closing(sqlite3.connect(pipeline.db)) as conn:
        conn.execute("INSERT INTO no_speech VALUES ('/tv/silent.mkv', 1, 2, 'x', 3)")
        conn.execute("DELETE FROM no_voice")
        conn.commit()
    assert [r[0] for r in _rows(pipeline.db)] == ["/tv/silent.mkv"]
    assert "QUEUED=True ADMITTED=1" in _restart(video, pipeline.db, **vad_env)


@pytest.mark.parametrize("silero", [
    "Detected 1 speech segments:\nSpeech segment 0: start = 4000.00, end = 4200.00\n",  # a voice somewhere else
    "",                                                                                 # output it can't read
    "Speech segments: none\n",                                                         # a changed format
], ids=["voice-elsewhere", "no-output", "unknown-format"])
def test_invented_line_over_sound_stays_filtered_unless_silero_says_no_speech(pipeline, monkeypatch, tmp_path, silero):
    _silero_prints(monkeypatch, tmp_path, silero)
    _whisper_cli_says_thank_you(monkeypatch, tmp_path, "sine=frequency=440:sample_rate=16000")
    video = _silent_video(tmp_path / "music.mkv")
    _run(pipeline, video)
    assert pipeline.counts()["filtered"] == 1
    assert _rows(pipeline.db) == []
    assert _queue(pipeline, video), "a file with sound under the removed line is tried again"


def test_no_voice_needs_the_speech_check(pipeline, monkeypatch, tmp_path):
    _silero_prints(monkeypatch, tmp_path, "Detected 0 speech segments:\n")
    monkeypatch.setattr(subgen, "speech_check", False)
    _whisper_cli_says_thank_you(monkeypatch, tmp_path, "sine=frequency=440:sample_rate=16000")
    monkeypatch.setattr(subgen, "_drop_silent_segments", lambda segs, *a: [])  # some filter removes the line
    video = _silent_video(tmp_path / "music.mkv")
    _run(pipeline, video)
    assert pipeline.counts()["filtered"] == 1 and _rows(pipeline.db) == []


@pytest.mark.parametrize("change", ["cohere_model", "forced_language", "mode"])
def test_changed_inputs_queue_the_file_again(pipeline, monkeypatch, tmp_path, change):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    assert not _queue(pipeline, video), "same file and inputs: skipped"
    kwargs = {}
    if change == "cohere_model":
        monkeypatch.setattr(subgen, "cohere_model", "cohere-transcribe-2")
        monkeypatch.setattr(subgen, "_try_cohere", lambda audio, task, language, name: (None, language))
    elif change == "forced_language":
        kwargs["language"] = LanguageCode.GERMAN
    else:
        monkeypatch.setattr(subgen, "transcribe_or_translate", "translate")  # TRANSCRIBE_OR_TRANSLATE=translate
        kwargs["mode"] = "translate"
    assert _queue(pipeline, video, **kwargs)


def test_memory_only_mode_honors_the_record_within_the_run(pipeline, monkeypatch, tmp_path):
    subgen.probe_cache.configure("")
    video = _recorded(pipeline, tmp_path, monkeypatch)
    assert not pipeline.db.exists()
    assert not _queue(pipeline, video)
    assert pipeline.counts()["admitted"] == 1, "only the first run was queued"


def _record_untagged(pipeline, monkeypatch, tmp_path, name="untagged.mkv", tracks=1):
    """An untagged silent file whose language is detected, then transcribed with no result."""
    monkeypatch.setattr(subgen, "should_whisper_detect_audio_language", True)
    monkeypatch.setattr(subgen, "extract_audio_segment_to_memory", lambda *a, **k: b"RIFF")
    monkeypatch.setattr(subgen, "detect_language_whispercpp", lambda audio: "en")
    _stub_whisper(monkeypatch, [])
    video = _silent_video(tmp_path / name, tagged=False, tracks=tracks)
    assert subgen.gen_subtitles_queue(video, "transcribe")  # queued as a detect job, then a transcribe job
    deadline = time.monotonic() + 20
    while not _rows(pipeline.db) and time.monotonic() < deadline:
        time.sleep(0.05)
    _join(pipeline)
    return video


@pytest.mark.parametrize("tracks", [1, 2])
def test_untagged_file_with_detected_language_is_skipped_after_a_restart(pipeline, monkeypatch, tmp_path, tracks):
    video = _record_untagged(pipeline, monkeypatch, tmp_path, tracks=tracks)
    [(path, _size, _mtime, inputs, _at)] = _rows(pipeline.db)
    assert path == video and "lang=;" in inputs and "detect=on:30:90;" in inputs
    assert f"track={'0' if tracks == 2 else ''};" in inputs, "the tracks probed at admission reach the transcribe job"
    out = _restart(video, pipeline.db, SHOULD_WHISPER_DETECT_AUDIO_LANGUAGE="True")
    assert "QUEUED=False ADMITTED=0" in out and SKIP_LINE in out, out


def test_toggling_language_detection_or_its_window_queues_the_file_again(pipeline, monkeypatch, tmp_path):
    video = _record_untagged(pipeline, monkeypatch, tmp_path)
    monkeypatch.setattr(subgen, "detect_language_offset", 10)
    assert subgen.gen_subtitles_queue(video, "transcribe")
    _join(pipeline)
    monkeypatch.setattr(subgen, "should_whisper_detect_audio_language", False)
    assert _queue(pipeline, video), "detection off is another key than detection on"


def test_a_cohere_result_is_not_recorded(pipeline, monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "cohere_model", "cohere-transcribe-2")
    monkeypatch.setattr(subgen, "_transcribe_whispercpp", lambda *a, **k: subgen.TranscriptionResult(
        segments=[], language="en", engine="cohere"))
    _run(pipeline, _silent_video(tmp_path / "quiet.mkv"))
    assert pipeline.counts()["no_speech"] == 1 and _rows(pipeline.db) == []


def test_a_job_cohere_may_take_ignores_an_existing_whisper_record(pipeline, monkeypatch, tmp_path):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    [row] = _rows(pipeline.db)
    monkeypatch.setattr(subgen, "cohere_model", "cohere-transcribe-2")
    assert _queue(pipeline, video), "Cohere may take it, and may fall back to Whisper: no record is used"
    assert _rows(pipeline.db) == [row], "and none is made or deleted"


def test_a_failed_track_extraction_is_not_recorded(pipeline, monkeypatch, tmp_path):
    video = _silent_video(tmp_path / "two.mkv", tracks=2)
    _stub_whisper(monkeypatch, [])
    monkeypatch.setattr(subgen, "extract_audio_track_to_memory", lambda *a, **k: None)  # falls back to the default track
    _run(pipeline, video)
    assert pipeline.counts()["no_speech"] == 1 and _rows(pipeline.db) == []


def test_a_detected_code_that_is_not_a_language_is_not_recorded(pipeline, monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "should_whisper_detect_audio_language", True)
    monkeypatch.setattr(subgen, "extract_audio_segment_to_memory", lambda *a, **k: b"RIFF")
    monkeypatch.setattr(subgen, "detect_language_whispercpp", lambda audio: "und")
    _stub_whisper(monkeypatch, [])
    assert subgen.gen_subtitles_queue(_silent_video(tmp_path / "untagged.mkv", tagged=False), "transcribe")
    _join(pipeline)
    assert pipeline.counts()["no_speech"] == 1 and _rows(pipeline.db) == []


def test_changing_cohere_settings_does_not_bring_back_a_translate_job_recorded_with_whisper(pipeline, monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "transcribe_or_translate", "translate")
    _stub_whisper(monkeypatch, [])
    video = _silent_video(tmp_path / "quiet.mkv")
    assert _queue(pipeline, video, mode="translate")
    assert len(_rows(pipeline.db)) == 1
    monkeypatch.setattr(subgen, "cohere_model", "cohere-transcribe-2")  # Cohere never takes translate jobs
    assert not _queue(pipeline, video, mode="translate")


def test_a_failed_language_detection_is_not_recorded(pipeline, monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "should_whisper_detect_audio_language", True)
    monkeypatch.setattr(subgen, "extract_audio_segment_to_memory", lambda *a, **k: b"RIFF")

    def fail(audio):
        raise RuntimeError("no model")
    monkeypatch.setattr(subgen, "detect_language_whispercpp", fail)
    _stub_whisper(monkeypatch, [])
    assert subgen.gen_subtitles_queue(_silent_video(tmp_path / "untagged.mkv", tagged=False), "transcribe")
    _join(pipeline)
    assert pipeline.counts()["no_speech"] == 1 and _rows(pipeline.db) == []


@pytest.mark.parametrize("engine", ["remote", "mermeow", ""])
def test_a_result_from_a_remote_or_unknown_engine_is_not_recorded(pipeline, monkeypatch, tmp_path, engine):
    monkeypatch.setattr(subgen, "_transcribe_whispercpp", lambda *a, **k: subgen.TranscriptionResult(
        segments=[], language="en", engine=engine))
    _run(pipeline, _silent_video(tmp_path / "quiet.mkv"))
    assert pipeline.counts()["no_speech"] == 1 and _rows(pipeline.db) == []


@pytest.mark.parametrize("mode", ["overflow", "cloud", "fallback"])
def test_nothing_is_recorded_or_consulted_while_mermeow_is_on(pipeline, monkeypatch, tmp_path, mode):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    assert len(_rows(pipeline.db)) == 1
    monkeypatch.setenv("MERMEOW_MODE", mode)
    monkeypatch.setattr(subgen, "_route_transcription", lambda local, *a, **k: local())  # stays local
    assert _queue(pipeline, video), "the record is not used"
    subgen.probe_cache.clear_no_speech(video)
    _run(pipeline, video)
    assert _rows(pipeline.db) == []


@pytest.mark.parametrize("change", ["vad_filter", "kwargs"])
def test_changed_inference_settings_queue_the_file_again(pipeline, monkeypatch, tmp_path, change):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    assert not _queue(pipeline, video)
    if change == "vad_filter":
        monkeypatch.setattr(subgen, "vad_filter", True)
    else:
        monkeypatch.setattr(subgen, "kwargs", {"beam_size": 1})  # SUBGEN_KWARGS
    assert _queue(pipeline, video)


def test_a_restored_job_is_checked_as_the_task_it_was_saved_with(pipeline, monkeypatch, tmp_path):
    video = _recorded(pipeline, tmp_path, monkeypatch)  # recorded as a transcribe job; the server setting is transcribe
    saved = tmp_path / "queue.json"
    saved.write_text(json.dumps([{"path": video, "type": "transcribe", "transcribe_or_translate": "translate",
                                  "force_language": "en"}]))
    restored = DeduplicatedQueue(persist_path=str(saved))
    monkeypatch.setattr(subgen, "task_queue", restored)
    assert subgen.transcribe_or_translate == "transcribe"
    assert subgen.restore_queue() == 1, "a translate job is not the transcribe job that has a record"
    _join(restored)
    assert restored.counts()["no_speech"] == 1


def test_a_stale_no_speech_version_rebuilds_only_that_table(pipeline, tmp_path):
    old = tmp_path / "old.db"
    with closing(sqlite3.connect(old)) as conn:
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO meta VALUES ('schema_version', ?)", (subgen._ProbeCache.SCHEMA_VERSION,))
        conn.execute("INSERT INTO meta VALUES ('no_speech_version', '0')")
        conn.execute("CREATE TABLE probe (path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, facts TEXT)")
        conn.execute("INSERT INTO probe VALUES ('/tv/a.mkv', 1, 2, '{\"streams\": []}')")
        conn.execute("CREATE TABLE no_speech (path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, model TEXT, recorded_at INTEGER)")
        conn.execute("INSERT INTO no_speech VALUES ('/tv/b.mkv', 1, 2, 'tiny', 3)")
        conn.commit()
    subgen.probe_cache.configure(str(old))
    subgen.probe_cache.clear_no_speech("/tv/none.mkv")  # opens the cache
    assert _rows(old) == []
    assert _rows(old, "probe") == [("/tv/a.mkv", 1, 2, '{"streams": []}')]
    with closing(sqlite3.connect(old)) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key='no_speech_version'").fetchone() == (
            subgen._ProbeCache.NO_SPEECH_VERSION,)
        assert "inputs" in [c[1] for c in conn.execute("PRAGMA table_info(no_speech)")]


def test_no_voice_records_leave_the_no_speech_table_as_the_previous_version_made_it(pipeline, monkeypatch, tmp_path):
    # A process running the release before no_voice may share this file (a rolling upgrade or a rollback).
    # It only knows no_speech at version 1, so that table and its version must not change.
    _silero_prints(monkeypatch, tmp_path, "Detected 0 speech segments:\n")
    _whisper_cli_says_thank_you(monkeypatch, tmp_path, "sine=frequency=440:sample_rate=16000")
    music = _silent_video(tmp_path / "music.mkv")
    _run(pipeline, music)
    quiet = _recorded(pipeline, tmp_path, monkeypatch)
    with closing(sqlite3.connect(pipeline.db)) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta"))
        columns = [c[1] for c in conn.execute("PRAGMA table_info(no_speech)")]
    assert meta["no_speech_version"] == "1" and meta["no_voice_version"] == "1"
    assert columns == ["path", "size", "mtime_ns", "inputs", "recorded_at"]
    assert [r[0] for r in _rows(pipeline.db)] == [quiet]
    assert [r[0] for r in _rows(pipeline.db, "no_voice")] == [music]


def test_a_file_has_one_record_whichever_reason_came_last(pipeline, tmp_path):
    video = _silent_video(tmp_path / "a.mkv")
    st = os.stat(video)
    subgen.probe_cache.record_no_speech(video, st.st_size, st.st_mtime_ns, "x", "no_voice")
    subgen.probe_cache.record_no_speech(video, st.st_size, st.st_mtime_ns, "x", "silent")
    assert [r[0] for r in _rows(pipeline.db)] == [video] and _rows(pipeline.db, "no_voice") == []
    subgen.probe_cache.configure(str(pipeline.db))  # a new process: read from the file, not the memo
    assert subgen.probe_cache.no_speech_recorded(video, "x") == "silent"
    subgen.probe_cache.clear_no_speech(video)
    assert _rows(pipeline.db) == [] and _rows(pipeline.db, "no_voice") == []


@pytest.mark.parametrize("valid, stale_table", [("no_voice", "no_speech"), ("silent", "no_voice")])
def test_a_stale_row_from_another_process_does_not_delete_the_valid_one(pipeline, tmp_path, valid, stale_table):
    # Mixed versions on one cache file: the other process wrote its own row for the path with other inputs.
    video = _silent_video(tmp_path / "a.mkv")
    st = os.stat(video)
    subgen.probe_cache.record_no_speech(video, st.st_size, st.st_mtime_ns, "current", valid)
    with closing(sqlite3.connect(pipeline.db)) as conn:
        conn.execute(f"INSERT INTO {stale_table} VALUES (?, ?, ?, 'other-settings', 3)", (video, st.st_size, st.st_mtime_ns))
        conn.commit()
    subgen.probe_cache.configure(str(pipeline.db))  # a fresh process reads both rows from the file
    assert subgen.probe_cache.no_speech_recorded(video, "current") == valid
    valid_table = "no_voice" if valid == "no_voice" else "no_speech"
    assert [r[0] for r in _rows(pipeline.db, valid_table)] == [video]
    assert _rows(pipeline.db, stale_table) == [], "only the stale row is deleted"


def test_a_cache_file_from_the_previous_release_keeps_its_probe_rows(pipeline, monkeypatch, tmp_path):
    old = tmp_path / "old.db"
    with closing(sqlite3.connect(old)) as conn:  # schema as the release without no_speech creates it
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO meta VALUES ('schema_version', ?)", (subgen._ProbeCache.SCHEMA_VERSION,))
        conn.execute("CREATE TABLE probe (path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, facts TEXT)")
        conn.execute("INSERT INTO probe VALUES ('/tv/a.mkv', 1, 2, '{\"streams\": []}')")
        conn.commit()
    subgen.probe_cache.configure(str(old))
    video = _recorded(pipeline, tmp_path, monkeypatch)
    assert ("/tv/a.mkv", 1, 2, '{"streams": []}') in _rows(old, "probe")
    assert [r[0] for r in _rows(old)] == [video]
    out = _restart(video, old)
    assert "QUEUED=False" in out and SKIP_LINE in out, out


def test_dequeue_recheck_ignores_the_no_speech_record(pipeline, monkeypatch, tmp_path):
    video = _recorded(pipeline, tmp_path, monkeypatch)
    assert not subgen._planned_subtitle_exists(video, LanguageCode.ENGLISH, "transcribe")
    # A job queued before the record existed (a restored one, say) is not second-guessed when dequeued.
    _stub_whisper(monkeypatch, SPEECH)
    pipeline.put({"path": video, "type": "transcribe", "transcribe_or_translate": "transcribe",
                  "force_language": LanguageCode.ENGLISH})
    deadline = time.monotonic() + 20
    while not list(tmp_path.glob("quiet*.srt")) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert list(tmp_path.glob("quiet*.srt")), "a job already in the queue still runs"
