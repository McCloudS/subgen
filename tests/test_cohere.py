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
