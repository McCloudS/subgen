"""Cohere Transcribe 2 through CrispASR (COHERE_MODEL). A stub script stands in for the crispasr binary."""
import hashlib
import io
import json
import os
import stat
import sys
import tarfile
import wave

import pytest

import subgen


def wav(seconds=1, rate=16000):
    out = io.BytesIO()
    with wave.open(out, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b'\x10\x00' * int(seconds * rate))
    return out.getvalue()


def words_json(items):
    return {"transcription": [{"text": " ".join(t for t, _, _ in items), "offsets": {"from": 0, "to": 9000},
                               "words": [{"text": t, "offsets": {"from": a, "to": b}} for t, a, b in items]}]}


HELLO = words_json([("Hello", 1000, 1300), ("there.", 1350, 1900)])


@pytest.fixture
def cohere(monkeypatch, tmp_path):
    """COHERE_MODEL on, with a stub crispasr that records its arguments and returns a canned transcript."""
    model = tmp_path / "my-cohere.gguf"
    model.write_bytes(b"GGUF")
    stub = tmp_path / "crispasr"

    def reply(data=HELLO, code=0, stderr=""):
        stub.write_text(f"""#!{sys.executable}
import json, os, sys
json.dump({{"argv": sys.argv[1:], "ld": os.environ["LD_LIBRARY_PATH"]}}, open({str(tmp_path / 'call.json')!r}, "w"))
sys.stderr.write({stderr!r})
if {code}: sys.exit({code})
json.dump({data!r}, open(sys.argv[sys.argv.index("-of") + 1] + ".json", "w"))
""")
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

    reply()
    monkeypatch.setattr(subgen, "cohere_model", str(model))
    monkeypatch.setattr(subgen, "crispasr_path", str(stub))
    monkeypatch.setattr(subgen, "_cohere_retry_at", 0.0)
    monkeypatch.setattr(subgen, "whisper_cpp_device", "")
    reply.call = lambda: json.loads((tmp_path / "call.json").read_text()) if (tmp_path / "call.json").exists() else None
    reply.model, reply.stub = str(model), str(stub)
    return reply


def test_supported_language_is_transcribed_by_cohere(cohere, monkeypatch):
    monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: pytest.fail("Whisper must not run"))
    result = subgen._transcribe_whispercpp(wav(), "transcribe", "en", "a.mkv")
    assert [(s["text"], s["start"]) for s in result.segments] == [("Hello there.", 1.0)]
    assert result.language == "en" and result.model == "my-cohere"
    call = cohere.call()
    argv = call["argv"]
    assert argv[argv.index("-m") + 1] == cohere.model and argv[argv.index("-l") + 1] == "en" and "-ojf" in argv
    assert call["ld"].split(os.pathsep)[0] == os.path.dirname(os.path.realpath(cohere.stub))


@pytest.mark.parametrize("task,language", [("translate", "fr"), ("transcribe", "ru")])
def test_whisper_keeps_translation_and_other_languages(cohere, task, language):
    assert subgen._try_cohere(wav(), task, language, "a") == (None, language)
    assert cohere.call() is None


def test_off_by_default(cohere, monkeypatch):
    monkeypatch.setattr(subgen, "cohere_model", "")
    assert subgen._try_cohere(wav(), "transcribe", "en", "a") == (None, "en")
    assert cohere.call() is None


def test_crash_falls_back_to_whisper(cohere, caplog):
    cohere(code=3, stderr="CUDA out of memory")
    assert subgen._try_cohere(wav(), "transcribe", "en", "a") == (None, "en")
    assert "CUDA out of memory" in caplog.text and "using Whisper instead" in caplog.text


def test_text_without_word_times_falls_back(cohere):
    cohere(data={"transcription": [{"text": "Hello", "offsets": {"from": 0, "to": 5000}}]})
    assert subgen._try_cohere(wav(), "transcribe", "en", "a")[0] is None


def test_no_speech_is_an_empty_result_not_a_failure(cohere):
    cohere(data={"transcription": []})
    result, _ = subgen._try_cohere(wav(), "transcribe", "en", "a")
    assert result is not None and result.segments == []


@pytest.mark.parametrize("detected,used", [("es", True), ("ru", False)])
def test_unknown_language_is_detected_by_whisper_first(cohere, monkeypatch, detected, used):
    monkeypatch.setattr(subgen, "detect_language_whispercpp", lambda clip: detected)
    result, language = subgen._try_cohere(wav(), "transcribe", "", "a")
    assert language == detected and (result is not None) is used
    assert (cohere.call() is not None) is used


def test_detection_clip_uses_the_offset_and_stays_inside_the_file(monkeypatch):
    monkeypatch.setattr(subgen, "detect_language_length", 2)
    monkeypatch.setattr(subgen, "detect_language_offset", 90)
    assert subgen._wav_duration(subgen._detection_clip(wav(5))) == 2
    assert subgen._wav_duration(subgen._detection_clip(wav(1))) == 1
    assert subgen._detection_clip(b"fLaC....") == b"fLaC...."


def test_setup_failure_is_not_retried_for_every_job(cohere, monkeypatch):
    calls = []
    monkeypatch.setattr(subgen, "_ensure_crispasr", lambda: calls.append(1) or (_ for _ in ()).throw(OSError("no network")))
    for _ in range(3):
        assert subgen._try_cohere(wav(), "transcribe", "en", "a")[0] is None
    assert len(calls) == 1


@pytest.mark.parametrize("value,backend,machine,expected", [
    ("auto", "cuda", "x86_64", "cohere-transcribe-2-q8_0.gguf"),
    ("auto", "vulkan", "x86_64", "cohere-transcribe-2-q8_0.gguf"),
    ("auto", "cpu", "x86_64", "cohere-transcribe-2-nano-q8_0.gguf"),
    ("auto", "cuda", "aarch64", "cohere-transcribe-2-nano-q8_0.gguf"),
    ("cohere-transcribe-2-q5_k", "cuda", "x86_64", "cohere-transcribe-2-q5_k.gguf"),
    ("cohere-transcribe-2-nano", "cuda", "x86_64", "cohere-transcribe-2-nano-q8_0.gguf"),
])
def test_model_names(monkeypatch, value, backend, machine, expected):
    monkeypatch.setattr(subgen, "whisper_cpp_device", "")
    monkeypatch.setenv("GGML_BACKEND", backend)
    monkeypatch.setattr(subgen.platform, "machine", lambda: machine)
    assert subgen._cohere_model_file(value)[1] == expected


def test_unknown_model_name():
    with pytest.raises(ValueError, match="unknown COHERE_MODEL"):
        subgen._cohere_model_file("cohere-large")


@pytest.mark.parametrize("backend,machine,expected", [
    ("cuda", "x86_64", "crispasr-linux-x86_64-cuda"), ("vulkan", "x86_64", "crispasr-linux-x86_64-vulkan"),
    ("cpu", "x86_64", "crispasr-linux-x86_64"), ("cuda", "aarch64", "crispasr-linux-arm64"), ("cpu", "armv7l", ""),
])
def test_build_for_this_machine(monkeypatch, backend, machine, expected):
    monkeypatch.setattr(subgen.sys, "platform", "linux")
    monkeypatch.setenv("GGML_BACKEND", backend)
    monkeypatch.setattr(subgen.platform, "machine", lambda: machine)
    assert subgen._crispasr_build() == expected
    assert not expected or expected in subgen._CRISPASR_SHA256


@pytest.fixture
def release(monkeypatch, tmp_path):
    """A fake release download of the plain x86_64 build."""
    build = "crispasr-linux-x86_64"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(f"{build}/crispasr")
        info.size, info.mode = 4, 0o755
        tar.addfile(info, io.BytesIO(b"fake"))
    archive, requested = buf.getvalue(), []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield archive

    monkeypatch.setattr(subgen.requests, "get", lambda url, **k: requested.append(url) or Response())
    monkeypatch.setattr(subgen, "crispasr_path", "")
    monkeypatch.setattr(subgen.shutil, "which", lambda name: None)
    monkeypatch.setattr(subgen, "_crispasr_build", lambda: build)
    monkeypatch.setattr(subgen, "model_location", str(tmp_path / "models"))
    return build, hashlib.sha256(archive).hexdigest(), requested


def test_download_is_verified_installed_once_and_executable(release, monkeypatch):
    build, digest, requested = release
    monkeypatch.setitem(subgen._CRISPASR_SHA256, build, digest)
    path = subgen._ensure_crispasr()
    assert os.access(path, os.X_OK) and open(path, "rb").read() == b"fake"
    assert subgen._ensure_crispasr() == path and len(requested) == 1
    assert os.listdir(subgen.model_location) == [f"{build}-{subgen._CRISPASR_VERSION}"]


def test_download_with_the_wrong_checksum_is_thrown_away(release):
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        subgen._ensure_crispasr()
    assert os.listdir(subgen.model_location) == []


def test_chinese_and_japanese_have_no_spaces_and_split_at_punctuation(monkeypatch):
    monkeypatch.setattr(subgen, "max_line_length", 42)
    monkeypatch.setattr(subgen, "max_segment_secs", 5.0)
    chars = "千尋、もうすぐだよ。やっぱり田舎ね。"
    words = [{"word": c, "start": i * .1, "end": i * .1 + .1} for i, c in enumerate(chars)]
    assert [s["text"] for s in subgen._split_unspaced(words)] == ["千尋、もうすぐだよ。", "やっぱり田舎ね。"]
    long = [{"word": "あ", "start": i * .05, "end": i * .05 + .05} for i in range(90)]
    segs = subgen._split_unspaced(long)
    assert "".join(s["text"] for s in segs).replace("\n", "") == "あ" * 90
    assert all(len(line) <= 21 for s in segs for line in s["text"].split("\n"))
    assert all(s["text"].count("\n") <= 1 for s in segs)


def test_append_line_names_the_model_used(monkeypatch):
    monkeypatch.setattr(subgen, "append", True)
    result = subgen.TranscriptionResult(segments=[{"start": 0, "end": 1, "text": "Hi"}], model="cohere-transcribe-2")
    subgen.appendLine(result)
    assert "cohere-transcribe-2" in result.segments[-1]["text"]


# ── Keeping the model loaded (crispasr --server) ─────────────────────────────

SERVER_STUB = r'''#!%(python)s
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
d = %(dir)r
a = sys.argv
with open(os.path.join(d, "starts.jsonl"), "a") as f:
    f.write(json.dumps({"argv": a[1:], "key": os.getenv("CRISPASR_API_KEYS"), "ld": os.environ["LD_LIBRARY_PATH"]}) + "\n")
if "--server" not in a:
    json.dump(%(cli)r, open(a[a.index("-of") + 1] + ".json", "w")); sys.exit(0)
fails = os.path.join(d, "fail_starts")
n = int(open(fails).read()) if os.path.exists(fails) else 0
if n:
    open(fails, "w").write(str(n - 1)); print("CUDA out of memory", flush=True); sys.exit(1)
print("cohere_v2: encoder 24 x d=768, 14 languages, backend CUDA0", flush=True)
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def send(self, data):
        body = json.dumps(data).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self.send({"status": "ok"})
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        with open(os.path.join(d, "jobs.log"), "a") as f: f.write("in\n")
        time.sleep(0.2)
        with open(os.path.join(d, "jobs.log"), "a") as f: f.write("out\n")
        if os.path.exists(os.path.join(d, "die")): os._exit(1)
        assert self.path == "/v1/audio/transcriptions" and b"verbose_json" in body and b"timestamp_granularities[]" in body
        self.send({"segments": [{"text": "Hello there.", "words": [
            {"word": "Hello", "start": 1.0, "end": 1.3}, {"word": "there.", "start": 1.35, "end": 1.9}]}]})
ThreadingHTTPServer(("127.0.0.1", int(a[a.index("--port") + 1])), H).serve_forever()
'''


@pytest.fixture
def server(cohere, monkeypatch, tmp_path):
    with open(cohere.stub, "w") as f:
        f.write(SERVER_STUB % {"python": sys.executable, "dir": str(tmp_path), "cli": HELLO})
    monkeypatch.setattr(subgen, "whisper_cpp_server", True)
    monkeypatch.setattr(subgen, "transcribe_backend", "whispercpp")
    monkeypatch.setenv("CRISPASR_API_KEYS", "secret")

    class Server:
        dir = tmp_path

        @staticmethod
        def starts():
            path = tmp_path / "starts.jsonl"
            return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

        @staticmethod
        def job(language="en", audio=None):
            return subgen._try_cohere(audio or wav(), "transcribe", language, "a.mkv")[0]

    yield Server
    subgen.stop_cohere_server()


def test_server_keeps_the_model_loaded_between_jobs(server):
    first, second = server.job(), server.job("fr")
    assert [s["text"] for s in first.segments] == [s["text"] for s in second.segments] == ["Hello there."]
    assert first.segments[0]["start"] == 1.0
    start, = server.starts()
    assert "--server" in start["argv"] and "127.0.0.1" in start["argv"]
    assert start["key"] is None and start["ld"]  # its own libraries; no key that subgen would have to send


def test_jobs_wait_for_the_one_copy_of_the_model(server):
    import threading
    results = []
    threads = [threading.Thread(target=lambda: results.append(server.job())) for _ in range(3)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert len(results) == 3 and all(r.segments for r in results)
    assert len(server.starts()) == 1
    assert (server.dir / "jobs.log").read_text().split() == ["in", "out"] * 3


def test_out_of_memory_unloads_whisper_and_tries_once_more(server, monkeypatch, caplog):
    (server.dir / "fail_starts").write_text("1")
    freed = []
    monkeypatch.setattr(subgen, "stop_whisper_servers", lambda: freed.append(1) or 1)
    assert server.job().segments
    assert freed == [1] and len(server.starts()) == 2 and "Unloaded Whisper" in caplog.text


@pytest.mark.parametrize("idle_whisper,starts", [(0, 1), (1, 2)])
def test_whisper_takes_over_when_cohere_cannot_load(server, monkeypatch, idle_whisper, starts):
    (server.dir / "fail_starts").write_text("9")
    monkeypatch.setattr(subgen, "stop_whisper_servers", lambda: idle_whisper)
    assert server.job() is None
    assert len(server.starts()) == starts


def test_a_crashed_server_is_replaced_for_the_next_job(server, monkeypatch):
    monkeypatch.setattr(subgen, "stop_whisper_servers", lambda: 0)
    (server.dir / "die").touch()
    assert server.job() is None  # Whisper does this one
    (server.dir / "die").unlink()
    assert server.job().segments and len(server.starts()) == 2


def test_files_too_long_for_the_server_use_the_command(server, monkeypatch):
    server.job()
    proc = subgen._cohere_server.proc
    monkeypatch.setattr(subgen, "_CRISPASR_MAX_UPLOAD", 10)
    assert server.job().segments
    assert proc.poll() is not None  # not two copies of the model
    assert "--server" not in server.starts()[-1]["argv"]


def test_server_off_loads_the_model_for_each_job(server, monkeypatch):
    monkeypatch.setattr(subgen, "whisper_cpp_server", False)
    assert server.job().segments
    assert "--server" not in server.starts()[0]["argv"] and subgen._cohere_server is None


def test_cleanup_does_not_stop_a_busy_server(server):
    server.job()
    with subgen._cohere_lock:
        assert subgen.stop_cohere_server() is False
        assert subgen._cohere_server.alive()
    assert subgen.stop_cohere_server() is True and subgen._cohere_server is None


@pytest.mark.parametrize("clear,model,expected", [
    (True, "auto", {"whisper", "cohere"}),   # default: both unload when idle
    (False, "auto", {"whisper"}),            # Cohere stays loaded, its helper doesn't
    (False, "", set()),                      # Cohere off: Whisper stays loaded, as before
])
def test_what_unloads_when_idle(monkeypatch, clear, model, expected):
    stopped = set()
    monkeypatch.setattr(subgen, "transcribe_backend", "whispercpp")
    monkeypatch.setattr(subgen, "clear_vram_on_complete", clear)
    monkeypatch.setattr(subgen, "cohere_model", model)
    monkeypatch.setattr(subgen, "_cohere_retry_at", 0.0)
    monkeypatch.setattr(subgen, "stop_whisper_servers", lambda: stopped.add("whisper") or 1)
    monkeypatch.setattr(subgen, "stop_cohere_server", lambda: stopped.add("cohere") or True)
    monkeypatch.setattr(subgen, "task_queue", subgen.DeduplicatedQueue())
    scheduled = []
    monkeypatch.setattr(subgen, "schedule_model_cleanup", lambda: scheduled.append(1))
    subgen.delete_model()
    assert bool(scheduled) is bool(expected)
    subgen.perform_model_cleanup()
    assert stopped == expected


def test_whisper_stays_loaded_while_cohere_is_unavailable(monkeypatch):
    monkeypatch.setattr(subgen, "transcribe_backend", "whispercpp")
    monkeypatch.setattr(subgen, "cohere_model", "auto")
    monkeypatch.setattr(subgen, "_cohere_retry_at", subgen.time.monotonic() + 60)
    assert subgen._cohere_leads() is False


def test_startup_preloads_cohere_instead_of_whisper(server, monkeypatch):
    monkeypatch.setattr(subgen, "clear_vram_on_complete", False)
    monkeypatch.setattr(subgen, "_checkout_whisper_server", lambda path: pytest.fail("Whisper must not load"))
    subgen.preload_whisper_server()
    assert subgen._cohere_server.alive()


def test_startup_preloads_whisper_when_cohere_cannot_load(server, monkeypatch):
    (server.dir / "fail_starts").write_text("9")
    loaded = []
    monkeypatch.setattr(subgen, "clear_vram_on_complete", False)
    monkeypatch.setattr(subgen, "_whisper_server_binary", lambda: "whisper-server")
    monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: "m.bin")
    monkeypatch.setattr(subgen, "_checkout_whisper_server", lambda path: loaded.append(path))
    subgen.preload_whisper_server()
    assert loaded == ["m.bin"]


def test_cohere_uses_all_the_cores_because_it_runs_alone(monkeypatch):
    monkeypatch.setattr(subgen, "_available_cpus", lambda: 12)
    monkeypatch.setattr(subgen, "concurrent_transcriptions", 2)
    monkeypatch.setattr(subgen, "_whisper_threads_env", "")
    assert subgen._cohere_threads() == 12
    monkeypatch.setattr(subgen, "_whisper_threads_env", "3")
    assert subgen._cohere_threads() == 3
