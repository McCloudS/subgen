"""
Tests for the whisper.cpp backend: backend selection, CLI arguments, device logging,
language detection and VAD. whisper-cli is mocked unless WHISPER_CPP_TEST_CLI and
WHISPER_CPP_TEST_MODEL point at a real binary and model (optional integration test).
"""
import io
import json
import logging
import os
import subprocess
import wave
from unittest.mock import MagicMock

import pytest

import subgen


_REAL_RUN = subprocess.run  # tests replace subprocess.run


def _fake_run_writing(json_payload, stderr="", returncode=0):
    """subprocess.run stand-in that writes `json_payload` to the -of prefix + .json."""
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        prefix = cmd[cmd.index('-of') + 1]
        with open(prefix + '.json', 'w', encoding='utf-8') as f:
            json.dump(json_payload, f)
        return MagicMock(returncode=returncode, stderr=stderr, stdout="")

    run.calls = calls
    return run


@pytest.fixture
def wcp(monkeypatch, tmp_path):
    model = tmp_path / "ggml-small.bin"
    model.write_bytes(b"x")
    monkeypatch.setattr(subgen, "transcribe_backend", "whispercpp")
    monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: str(model))
    monkeypatch.setattr(subgen, "whisper_cpp_device", "")
    monkeypatch.setattr(subgen, "vad_filter", False)
    monkeypatch.setattr(subgen, "_whispercpp_last_device", None)
    monkeypatch.setattr(subgen, "whisper_cpp_server", False)  # whisper-cli unless a test opts in
    return tmp_path


class TestBackendResolution:
    def test_auto_prefers_whispercpp_when_cli_present(self, monkeypatch):
        monkeypatch.setattr(subgen.shutil, "which", lambda p: "/usr/bin/whisper-cli")
        assert subgen.resolve_transcribe_backend("auto", "whisper-cli") == "whispercpp"

    def test_auto_falls_back_to_faster_whisper(self, monkeypatch):
        monkeypatch.setattr(subgen.shutil, "which", lambda p: None)
        assert subgen.resolve_transcribe_backend("auto", "whisper-cli") == "faster-whisper"

    @pytest.mark.parametrize("value", ["whispercpp", "whisper.cpp", "WHISPER-CPP"])
    def test_whispercpp_aliases(self, value):
        assert subgen.resolve_transcribe_backend(value, "x") == "whispercpp"

    def test_explicit_faster_whisper_wins_even_with_cli(self, monkeypatch):
        monkeypatch.setattr(subgen.shutil, "which", lambda p: "/usr/bin/whisper-cli")
        assert subgen.resolve_transcribe_backend("faster-whisper", "whisper-cli") == "faster-whisper"

    def test_faster_whisper_missing_falls_back_to_whispercpp(self, monkeypatch):
        # The whisper.cpp images don't ship faster-whisper; don't start a server that fails every request.
        monkeypatch.setattr(subgen.shutil, "which", lambda p: "/usr/bin/whisper-cli")
        monkeypatch.setattr(subgen, "_module_available", lambda name: False)
        assert subgen.resolve_transcribe_backend("faster-whisper", "whisper-cli") == "whispercpp"

    def test_faster_whisper_missing_without_cli_keeps_faster_whisper(self, monkeypatch):
        monkeypatch.setattr(subgen.shutil, "which", lambda p: None)
        monkeypatch.setattr(subgen, "_module_available", lambda name: False)
        assert subgen.resolve_transcribe_backend("faster-whisper", "whisper-cli") == "faster-whisper"

    def test_unknown_value_uses_auto(self, monkeypatch):
        monkeypatch.setattr(subgen.shutil, "which", lambda p: None)
        assert subgen.resolve_transcribe_backend("bogus", "whisper-cli") == "faster-whisper"


class TestDeviceArgs:
    def test_default_lets_whispercpp_use_gpu(self, wcp, monkeypatch):
        # TRANSCRIBE_DEVICE=cpu is common in existing compose files; it must not disable whisper.cpp's GPU
        monkeypatch.setattr(subgen, "transcribe_device", "cpu")
        assert subgen._whispercpp_device_args() == []

    def test_cpu_opt_out(self, wcp, monkeypatch):
        monkeypatch.setattr(subgen, "whisper_cpp_device", "cpu")
        assert subgen._whispercpp_device_args() == ["-ng"]

    def test_device_index(self, wcp, monkeypatch):
        monkeypatch.setattr(subgen, "whisper_cpp_device", "1")
        assert subgen._whispercpp_device_args() == ["-dev", "1"]

    def test_invalid_device_ignored(self, wcp, monkeypatch):
        # a non-integer reaches std::stoi in whisper-cli and aborts every job
        monkeypatch.setattr(subgen, "whisper_cpp_device", "nvidia")
        assert subgen._whispercpp_device_args() == []


class TestTranscribeCommand:
    def test_unknown_language_uses_auto_not_english(self, wcp, monkeypatch):
        run = _fake_run_writing({"result": {"language": "fr"}, "transcription": []})
        monkeypatch.setattr(subgen.subprocess, "run", run)
        result = subgen._transcribe_whispercpp(b"RIFF", "transcribe", "", "x.mkv")
        cmd = run.calls[0]
        assert cmd[cmd.index("-l") + 1] == "auto"
        assert result.language == "fr"

    def test_known_language_and_translate(self, wcp, monkeypatch):
        run = _fake_run_writing({"result": {"language": "de"}, "transcription": []})
        monkeypatch.setattr(subgen.subprocess, "run", run)
        subgen._transcribe_whispercpp(b"RIFF", "translate", "de", "x.mkv")
        cmd = run.calls[0]
        assert cmd[cmd.index("-l") + 1] == "de"
        assert "--translate" in cmd

    def test_no_previous_text_context(self, wcp, monkeypatch):
        """-mc 0 (like condition_on_previous_text=False) prevents repetition loops."""
        run = _fake_run_writing({"result": {"language": "en"}, "transcription": []})
        monkeypatch.setattr(subgen.subprocess, "run", run)
        subgen._transcribe_whispercpp(b"RIFF", "transcribe", "en", "x.mkv")
        cmd = run.calls[0]
        assert cmd[cmd.index("-mc") + 1] == "0"

    def _unsure_line_payload(self):
        # one low-confidence line over audio with no detected speech
        toks = [{"text": " Thank", "offsets": {"from": 1000, "to": 1400}, "p": 0.3},
                {"text": " you", "offsets": {"from": 1400, "to": 1800}, "p": 0.3},
                {"text": " all.", "offsets": {"from": 1800, "to": 2200}, "p": 0.3}]
        return {"result": {"language": "en"},
                "transcription": [{"offsets": {"from": 1000, "to": 2200}, "text": " Thank you all.", "tokens": toks}]}

    def _run_with_speech_check(self, wcp, monkeypatch, enabled):
        monkeypatch.setattr(subgen, "hallucination_filter", True)
        monkeypatch.setattr(subgen, "speech_check", enabled)
        calls = []
        def vad(path):
            calls.append(path)
            return []  # Silero heard nothing
        monkeypatch.setattr(subgen, "_vad_speech_segments", vad)
        monkeypatch.setattr(subgen.subprocess, "run", _fake_run_writing(self._unsure_line_payload()))
        loud = io.BytesIO()
        with wave.open(loud, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes((b"\x00\x40\x00\xc0") * 16000 * 2)
        result = subgen._transcribe_whispercpp(loud.getvalue(), "transcribe", "en", "x.mkv")
        return result, calls

    def test_speech_check_drops_unsure_line_without_speech(self, wcp, monkeypatch):
        result, calls = self._run_with_speech_check(wcp, monkeypatch, True)
        assert calls
        assert "Thank you all" not in " ".join(s["text"] for s in result.segments)

    def test_speech_check_off_keeps_line_and_skips_silero(self, wcp, monkeypatch):
        result, calls = self._run_with_speech_check(wcp, monkeypatch, False)
        assert calls == []
        assert "Thank you all" in " ".join(s["text"] for s in result.segments)

    def test_vad_ignored_while_unsupported(self, wcp, monkeypatch):
        # whisper.cpp --vad leaves token timestamps on the VAD-trimmed timeline; cues collapse to the start.
        monkeypatch.setattr(subgen, "vad_filter", True)
        monkeypatch.setattr(subgen, "_ensure_whispercpp_vad_model", lambda: "/m/vad.bin")
        run = _fake_run_writing({"result": {"language": "en"}, "transcription": []})
        monkeypatch.setattr(subgen.subprocess, "run", run)
        subgen._transcribe_whispercpp(b"RIFF", "transcribe", "en", "x.mkv")
        assert "--vad" not in run.calls[0]

    def test_vad_uses_real_flags(self, wcp, monkeypatch):
        vad = wcp / "ggml-silero-v5.1.2.bin"
        vad.write_bytes(b"x")
        monkeypatch.setattr(subgen, "_WHISPERCPP_VAD_SUPPORTED", True)
        monkeypatch.setattr(subgen, "vad_filter", True)
        monkeypatch.setattr(subgen, "vad_threshold", 0.6)
        monkeypatch.setattr(subgen, "whisper_cpp_vad_model", str(vad))
        run = _fake_run_writing({"result": {"language": "en"}, "transcription": []})
        monkeypatch.setattr(subgen.subprocess, "run", run)
        subgen._transcribe_whispercpp(b"RIFF", "transcribe", "en", "x.mkv")
        cmd = run.calls[0]
        assert "--vad-thold" not in cmd  # not a whisper-cli flag; it made whisper-cli exit without output
        assert cmd[cmd.index("--vad"):cmd.index("--vad") + 5] == ["--vad", "-vm", str(vad), "-vt", "0.6"]

    def test_vad_skipped_when_model_unavailable(self, wcp, monkeypatch):
        monkeypatch.setattr(subgen, "vad_filter", True)
        monkeypatch.setattr(subgen, "_ensure_whispercpp_vad_model", lambda: "")
        run = _fake_run_writing({"result": {"language": "en"}, "transcription": []})
        monkeypatch.setattr(subgen.subprocess, "run", run)
        subgen._transcribe_whispercpp(b"RIFF", "transcribe", "en", "x.mkv")
        assert "--vad" not in run.calls[0]

    def test_nonzero_exit_raises_with_stderr_tail(self, wcp, monkeypatch):
        run = _fake_run_writing({}, stderr="lots of logs\nfatal: boom", returncode=3)
        monkeypatch.setattr(subgen.subprocess, "run", run)
        with pytest.raises(RuntimeError, match="boom"):
            subgen._transcribe_whispercpp(b"RIFF", "transcribe", "en", "x.mkv")


class TestDtwArgs:
    TURBO = "/models/ggml-large-v3-turbo-q5_0.bin"

    def test_off_by_default(self):
        assert subgen.whisper_cpp_dtw is False
        assert subgen._whispercpp_dtw_args(self.TURBO) == []

    def test_dtw_turns_flash_attention_off(self, monkeypatch):
        monkeypatch.setattr(subgen, "whisper_cpp_dtw", True)
        assert subgen._whispercpp_dtw_args(self.TURBO) == ["--dtw", "large.v3.turbo", "-nfa"]

    def test_reaches_whisper_cli(self, wcp, monkeypatch):
        monkeypatch.setattr(subgen, "whisper_cpp_dtw", True)
        monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: self.TURBO)
        run = _fake_run_writing({"result": {"language": "en"}, "transcription": []})
        monkeypatch.setattr(subgen.subprocess, "run", run)
        subgen._transcribe_whispercpp(b"x", "transcribe", "en", "a.wav")
        assert "--dtw" in run.calls[0]

    @pytest.mark.parametrize("name,preset", [
        ("large-v3-turbo-q5_0", "large.v3.turbo"), ("large-v3-turbo", "large.v3.turbo"), ("large-v3-q5_0", "large.v3"),
        ("large-v2-q8_0", "large.v2"), ("medium-q8_0", "medium"), ("small.en-q5_1", "small.en"), ("tiny", "tiny"),
        ("distil-large-v3.5", ""), ("my-finetune", ""), ("large-v2-turbo", ""), ("large-v3.en", ""),
    ])
    def test_dtw_preset(self, name, preset):
        assert subgen._whispercpp_dtw_preset(f"/models/ggml-{name}.bin") == preset

    def test_model_without_preset_warns_once(self, monkeypatch, caplog):
        monkeypatch.setattr(subgen, "whisper_cpp_dtw", True)
        subgen._whispercpp_dtw_preset.cache_clear()
        for _ in range(2):
            assert subgen._whispercpp_dtw_args("/models/my-finetune.bin") == []
        assert caplog.text.count("WHISPER_CPP_DTW has no effect with my-finetune.bin") == 1

    def test_setting_comes_from_the_environment(self):
        import sys
        code = "import tests.conftest, subgen; print(subgen.whisper_cpp_dtw)"
        out = _REAL_RUN([sys.executable, "-c", code], capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(__file__)),
                        env={**os.environ, "WHISPER_CPP_DTW": "True"})
        assert out.stdout.split()[-1:] == ["True"], out.stderr

    def test_dtw_abort_is_retried_without_dtw(self, wcp, monkeypatch, caplog):
        monkeypatch.setattr(subgen, "whisper_cpp_dtw", True)
        monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: self.TURBO)
        ok = _fake_run_writing({"result": {"language": "en"}, "transcription": []})
        calls = []

        def run(cmd, **kwargs):
            calls.append(cmd)
            if "--dtw" in cmd:
                return subprocess.CompletedProcess(cmd, -6, "", "WHISPER_ASSERT: filter_width < a->ne[2]")
            return ok(cmd, **kwargs)
        monkeypatch.setattr(subgen.subprocess, "run", run)
        assert subgen._transcribe_whispercpp(b"x", "transcribe", "en", "a.wav").language == "en"
        assert len(calls) == 2 and "large.v3.turbo" not in calls[1]
        assert "without DTW timing" in caplog.text


class TestDtwTimes:
    @staticmethod
    def _tok(text, start, end, dtw=-1):
        return {"text": text, "offsets": {"from": start, "to": end}, "t_dtw": dtw, "p": 0.9}

    def test_word_stretched_over_a_pause_starts_at_the_speech(self):
        words = subgen._wcp_tokens_to_words([{"offsets": {"from": 0, "to": 5000}, "text": " Damn it.", "tokens": [
            self._tok(" Damn", 0, 4800, 450), self._tok(" it", 4800, 4900, 470), self._tok(".", 4900, 5000, 480)]}])
        assert [(w["word"], w["start"], w["end"]) for w in words] == [("Damn", 4.1, 4.5), ("it.", 4.5, 4.8)]

    def test_words_never_overlap_across_segments(self):
        words = subgen._wcp_tokens_to_words([
            {"offsets": {"from": 0, "to": 1000}, "text": " One", "tokens": [self._tok(" One", 0, 1000, 100)]},
            {"offsets": {"from": 1000, "to": 2000}, "text": " two", "tokens": [self._tok(" two", 1000, 2000, 120)]},
            {"offsets": {"from": 2000, "to": 3000}, "text": " three", "tokens": [self._tok(" three", 2000, 3000, 110)]}])
        assert all(a["end"] <= b["start"] for a, b in zip(words, words[1:]))
        assert all(w["start"] <= w["end"] for w in words)

    def test_punctuation_before_a_pause_does_not_hold_the_word(self):
        words = subgen._wcp_tokens_to_words([{"offsets": {"from": 0, "to": 2600}, "text": " Americans.", "tokens": [
            self._tok(" Americans", 1500, 2000, 196), self._tok(".", 2000, 2600, 836)]}])
        assert [(w["word"], w["end"]) for w in words] == [("Americans.", 2.36)]

    def test_word_is_not_timed_before_its_segment(self):
        words = subgen._wcp_tokens_to_words([{"offsets": {"from": 17000, "to": 27000}, "text": " And so", "tokens": [
            self._tok(" And", 17000, 17300, 1336), self._tok(" so", 17300, 17600, 1750)]}])
        assert [w["start"] for w in words] == [17.0, 17.1]

    def test_without_dtw_keeps_the_estimated_times(self):
        words = subgen._wcp_tokens_to_words([{"offsets": {"from": 0, "to": 900}, "text": " Hallo",
                                              "tokens": [self._tok(" Hallo", 100, 900)]}])
        assert (words[0]["start"], words[0]["end"]) == (0.1, 0.9)

    def test_server_reply_keeps_dtw_times(self):
        data = subgen._whisper_server_to_cli_json({"language": "english", "segments": [
            {"text": " Hi", "start": 0.0, "end": 1.0, "words": [{"word": " Hi", "start": 0.0, "end": 1.0, "t_dtw": 90}]}]})
        assert data["transcription"][0]["tokens"][0]["t_dtw"] == 90


class TestDeviceLogging:
    def test_logs_gpu_once(self, wcp, caplog):
        stderr = "whisper_backend_init_gpu: using Vulkan0 backend\n"
        with caplog.at_level(logging.INFO):
            subgen._log_whispercpp_device(stderr)
            subgen._log_whispercpp_device(stderr)
        assert [r.getMessage() for r in caplog.records].count("whisper.cpp is using GPU device: Vulkan0") == 1

    def test_warns_on_silent_cpu_fallback(self, wcp, caplog):
        with caplog.at_level(logging.WARNING):
            subgen._log_whispercpp_device("whisper_backend_init_gpu: no GPU found\n")
        assert any("no usable GPU" in r.getMessage() for r in caplog.records)

    def test_cpu_image_does_not_warn(self, wcp, monkeypatch, caplog):
        monkeypatch.setenv("GGML_BACKEND", "cpu")
        with caplog.at_level(logging.WARNING):
            subgen._log_whispercpp_device("whisper_backend_init_gpu: no GPU found\n")
        assert not any(r.levelno >= logging.WARNING for r in caplog.records)

    def test_failed_gpu_init_reported_as_cpu(self, wcp, caplog):
        stderr = ("whisper_backend_init_gpu: using Vulkan0 backend\n"
                  "whisper_backend_init_gpu: failed to initialize Vulkan0 backend\n")
        with caplog.at_level(logging.WARNING):
            subgen._log_whispercpp_device(stderr)
        assert any("no usable GPU" in r.getMessage() for r in caplog.records)

    def test_no_warning_when_cpu_requested(self, wcp, monkeypatch, caplog):
        monkeypatch.setattr(subgen, "whisper_cpp_device", "cpu")
        with caplog.at_level(logging.WARNING):
            subgen._log_whispercpp_device("whisper_backend_init_gpu: no GPU found\n")
        assert not any(r.levelno >= logging.WARNING for r in caplog.records)


class TestLanguageDetection:
    def test_reads_language_from_json(self, wcp, monkeypatch):
        run = _fake_run_writing({"result": {"language": "ja"}, "transcription": []})
        monkeypatch.setattr(subgen.subprocess, "run", run)
        assert subgen.detect_language_whispercpp(b"RIFF") == "ja"
        assert "-dl" in run.calls[0] and "-oj" in run.calls[0]

    def test_missing_language_raises(self, wcp, monkeypatch):
        monkeypatch.setattr(subgen.subprocess, "run", _fake_run_writing({"result": {}}))
        with pytest.raises(RuntimeError):
            subgen.detect_language_whispercpp(b"RIFF")

    def test_timeout_never_below_previous_3600(self, wcp, monkeypatch):
        seen = {}
        def run(cmd, **kw):
            seen.update(kw)
            with open(cmd[cmd.index('-of') + 1] + '.json', 'w') as f:
                json.dump({"result": {"language": "en"}, "transcription": []}, f)
            return MagicMock(returncode=0, stderr="")
        monkeypatch.setattr(subgen, "asr_timeout", 900)
        monkeypatch.setattr(subgen.subprocess, "run", run)
        subgen._transcribe_whispercpp(b"RIFF", "transcribe", "en", "x.mkv")
        assert seen["timeout"] == 3600

    @pytest.mark.parametrize("name", ["ggml-base.en.bin", "ggml-small.en-q5_1.bin"])
    def test_english_only_model_short_circuits(self, wcp, monkeypatch, name):
        monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: "/m/" + name)
        run = MagicMock()
        monkeypatch.setattr(subgen.subprocess, "run", run)
        assert subgen.detect_language_whispercpp(b"RIFF") == "en"
        run.assert_not_called()

    @pytest.mark.parametrize("name", ["ggml-large-v3-turbo.bin", "ggml-model.bin", "ggml-distil-large-v3.fp32.bin"])
    def test_multilingual_models_run_detection(self, wcp, monkeypatch, name):
        monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: "/m/" + name)
        monkeypatch.setattr(subgen.subprocess, "run", _fake_run_writing({"result": {"language": "it"}}))
        assert subgen.detect_language_whispercpp(b"RIFF") == "it"

    def test_file_detection_queues_transcription(self, wcp, monkeypatch):
        """Previously whisper.cpp returned early here and the file was never transcribed."""
        monkeypatch.setattr(subgen, "start_model", MagicMock())
        monkeypatch.setattr(subgen, "delete_model", MagicMock())
        monkeypatch.setattr(subgen, "extract_audio_segment_to_memory", MagicMock(return_value=b"WAV"))
        monkeypatch.setattr(subgen, "detect_language_whispercpp", MagicMock(return_value="es"))
        result = subgen.detect_language_task("/media/show.mkv")
        task = result if isinstance(result, dict) else None
        assert task is not None and task["force_language"] == subgen.LanguageCode.from_string("es")

    def test_pcm16_to_wav_roundtrip(self):
        pcm = b"\x01\x00\xff\x7f" * 8
        with wave.open(io.BytesIO(subgen.pcm16_to_wav_bytes(pcm))) as wf:
            assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (1, 2, 16000)
            assert wf.readframes(wf.getnframes()) == pcm


@pytest.mark.skipif(not (os.getenv("WHISPER_CPP_TEST_CLI") and os.getenv("WHISPER_CPP_TEST_MODEL")),
                    reason="set WHISPER_CPP_TEST_CLI and WHISPER_CPP_TEST_MODEL to run against a real whisper-cli")
class TestRealWhisperCli:
    @pytest.fixture
    def real(self, monkeypatch):
        monkeypatch.setattr(subgen, "whisper_cli_path", os.environ["WHISPER_CPP_TEST_CLI"])
        monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: os.environ["WHISPER_CPP_TEST_MODEL"])
        monkeypatch.setattr(subgen, "whisper_cpp_device", "")
        monkeypatch.setattr(subgen, "_whispercpp_last_device", None)
        sample = os.getenv("WHISPER_CPP_TEST_AUDIO")
        if not sample:
            pytest.skip("set WHISPER_CPP_TEST_AUDIO to a speech WAV")
        with open(sample, "rb") as f:
            return f.read()

    def test_detect_language(self, real):
        assert subgen.detect_language_whispercpp(real) == "en"

    def test_transcribe_auto_language_with_vad(self, real, monkeypatch):
        vad = os.getenv("WHISPER_CPP_TEST_VAD_MODEL")
        monkeypatch.setattr(subgen, "vad_filter", bool(vad))
        monkeypatch.setattr(subgen, "whisper_cpp_vad_model", vad or "")
        result = subgen._transcribe_whispercpp(real, "transcribe", "", "jfk.wav")
        assert result.language == "en"
        assert result.segments and "country" in " ".join(s["text"] for s in result.segments).lower()


# ── WHISPER_CPP_SERVER ───────────────────────────────────────────────────────

# A stand-in for whisper-server: /health, and /inference answering with verbose_json (or the detected
# language). It appends each request's form fields to $FAKE_SERVER_LOG and exits early if asked to.
_FAKE_SERVER = r'''
import json, os, sys, time
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
if os.environ.get("FAKE_SERVER_FAIL"):
    print("whisper_init_from_file_with_params_no_state: failed to load model", flush=True)
    sys.exit(1)
port = int(args[args.index("--port") + 1])
log = os.environ["FAKE_SERVER_LOG"]
with open(log + ".args", "a") as f:
    f.write(json.dumps(args) + "\n")
REPLY = {"task": "transcribe", "language": "english", "duration": 3.0, "text": " Ask not.",
         "segments": [{"id": 0, "text": " Ask not what your country", "start": 0.0, "end": 2.5,
                       "words": [{"word": " Ask", "start": 0.32, "end": 0.6, "probability": 0.9},
                                 {"word": " not", "start": 0.6, "end": 0.9, "probability": 0.95},
                                 {"word": " what", "start": 0.9, "end": 1.2, "probability": 0.9},
                                 {"word": " your", "start": 1.2, "end": 1.5, "probability": 0.9},
                                 {"word": " count", "start": 1.5, "end": 2.0, "probability": 0.9},
                                 {"word": "ry", "start": 2.0, "end": 2.5, "probability": 0.9}]}]}
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        msg = BytesParser().parsebytes(b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body)
        fields = {}
        for part in msg.get_payload():
            name, data = part.get_param("name", header="content-disposition"), part.get_payload(decode=True)
            fields[name] = len(data) if name == "file" else data.decode()
        fields["file_bytes"] = fields.pop("file")
        with open(log, "a") as f:
            f.write(json.dumps(fields) + "\n")
        if fields.get("detect_language") != "true":
            print("operator(): processing 'audio.wav' (960000 samples, 60.0 sec), 4 threads, 1 processors, lang = en ...", flush=True)
            print("whisper_print_progress_callback: progress =  50%", flush=True)
        if os.environ.get("FAKE_SERVER_SLOW"):
            time.sleep(float(os.environ["FAKE_SERVER_SLOW"]))
        body = {"text": "", "language": "english"} if fields.get("detect_language") == "true" else REPLY
        data = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
print("whisper_backend_init_gpu: no GPU found", flush=True)
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _wav(seconds=3.0):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x10\x20" * int(16000 * seconds))  # not silence, so no cue is dropped as silent
    return buf.getvalue()


@pytest.fixture
def fake_server(wcp, monkeypatch):
    import sys
    script = wcp / "whisper-server"
    script.write_text(f"#!{sys.executable}\n{_FAKE_SERVER}")
    script.chmod(0o755)
    log = wcp / "requests.log"
    monkeypatch.setenv("FAKE_SERVER_LOG", str(log))
    monkeypatch.setattr(subgen, "whisper_server_path", str(script))
    monkeypatch.setattr(subgen, "whisper_cpp_server", True)
    monkeypatch.setattr(subgen, "concurrent_transcriptions", 1)
    monkeypatch.setattr(subgen, "speech_check", False)
    monkeypatch.setattr(subgen, "_wcp_server_failed_at", None)
    monkeypatch.setattr(subgen, "_wcp_servers_idle", [])
    monkeypatch.setattr(subgen, "_wcp_servers_count", 0)
    cli = _fake_run_writing({"result": {"language": "de"}, "transcription": [
        {"text": " Hallo", "offsets": {"from": 0, "to": 900},
         "tokens": [{"text": " Hallo", "offsets": {"from": 0, "to": 900}, "p": 0.9}]}]})
    monkeypatch.setattr(subgen.subprocess, "run", cli)

    def requests_seen():
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def starts():
        path = str(log) + ".args"
        return [json.loads(line) for line in open(path)] if os.path.exists(path) else []

    yield type("Fake", (), {"requests": staticmethod(requests_seen), "starts": staticmethod(starts), "cli": cli})
    subgen.stop_whisper_servers()


class TestWhisperServer:
    def test_converts_verbose_json_to_cli_shape(self):
        data = {"language": "english", "segments": [
            {"text": " Hi there", "start": 1.0, "end": 2.37,
             "words": [{"word": " Hi", "start": 1.0, "end": 1.2, "probability": 0.5},
                       {"word": " there", "start": 1.2, "end": 2.37, "probability": 0.75}]}]}
        out = subgen._whisper_server_to_cli_json(data)
        assert out["result"]["language"] == "en"
        seg = out["transcription"][0]
        assert seg["offsets"] == {"from": 1000, "to": 2370}
        assert seg["tokens"][1] == {"text": " there", "p": 0.75, "offsets": {"from": 1200, "to": 2370}}

    @pytest.mark.parametrize("name,code", [("english", "en"), ("slovenian", "sl"), ("myanmar", "my"),
                                           ("cantonese", "yue"), ("", "")])
    def test_language_names(self, name, code):
        assert subgen._whisper_server_language(name) == code

    def test_converts_verbose_json_handles_none_fields(self):
        data = {
            "language": None,
            "segments": [
                {
                    "text": None,
                    "start": None,
                    "end": 1.5,
                    "words": [
                        {"word": None, "start": None, "end": 0.5, "probability": None},
                        {"word": "ok", "start": 0.5, "end": 1.5, "probability": 0.8},
                    ],
                }
            ],
        }
        out = subgen._whisper_server_to_cli_json(data)
        assert out["result"]["language"] == ""
        seg = out["transcription"][0]
        assert seg["text"] == ""
        assert seg["offsets"] == {"from": 0, "to": 1500}
        assert seg["tokens"][0] == {"text": "", "p": 0.0}
        assert seg["tokens"][1] == {"text": "ok", "p": 0.8, "offsets": {"from": 500, "to": 1500}}

    def test_detect_language_empty_server_reply_falls_back_to_cli(self, wcp, monkeypatch):
        monkeypatch.setattr(subgen, "_whisper_server_request", lambda wav, fields, timeout: {"text": "", "language": ""})
        cli = _fake_run_writing({"result": {"language": "fr"}, "transcription": []})
        monkeypatch.setattr(subgen.subprocess, "run", cli)
        assert subgen.detect_language_whispercpp(_wav()) == "fr"
        assert len(cli.calls) == 1

    def test_detect_language_valid_server_reply_skips_cli(self, wcp, monkeypatch):
        monkeypatch.setattr(subgen, "_whisper_server_request", lambda wav, fields, timeout: {"language": "spanish"})
        cli = _fake_run_writing({"result": {"language": "de"}, "transcription": []})
        monkeypatch.setattr(subgen.subprocess, "run", cli)
        assert subgen.detect_language_whispercpp(_wav()) == "es"
        assert cli.calls == []

    def test_transcribes_with_server_and_reuses_it(self, fake_server):
        first = subgen._transcribe_whispercpp(_wav(), "transcribe", "", "a.wav")
        second = subgen._transcribe_whispercpp(_wav(), "translate", "fr", "b.wav")
        assert first.language == "en"
        assert " ".join(s["text"] for s in first.segments) == "Ask not what your country"
        assert len(fake_server.starts()) == 1          # one process, model loaded once
        assert fake_server.cli.calls == []             # whisper-cli never ran
        reqs = fake_server.requests()
        assert reqs[0]["language"] == "auto" and "translate" not in reqs[0]
        assert reqs[1]["language"] == "fr" and reqs[1]["translate"] == "true"
        for key, value in {"response_format": "verbose_json", "beam_size": "5", "best_of": "5",
                           "max_context": "0", "max_len": "1000000"}.items():
            assert reqs[0][key] == value
        assert reqs[0]["file_bytes"] == len(_wav())
        args = fake_server.starts()[0]
        assert args[args.index("--host") + 1] == "127.0.0.1" and args[args.index("-mc") + 1] == "0"

    def test_dtw_args_reach_the_server(self, fake_server, monkeypatch):
        monkeypatch.setattr(subgen, "_whispercpp_dtw_args", lambda model_path: ["--dtw", "tiny", "-nfa"])
        subgen._transcribe_whispercpp(_wav(), "transcribe", "", "a.wav")
        assert "--dtw" in fake_server.starts()[0]

    def test_detects_language_with_server(self, fake_server):
        assert subgen.detect_language_whispercpp(_wav()) == "en"
        assert fake_server.requests()[0]["detect_language"] == "true"
        assert fake_server.cli.calls == []

    def test_server_that_fails_to_start_falls_back_to_cli(self, fake_server, monkeypatch, caplog):
        monkeypatch.setenv("FAKE_SERVER_FAIL", "1")
        result = subgen._transcribe_whispercpp(_wav(), "transcribe", "", "a.wav")
        assert result.language == "de" and len(fake_server.cli.calls) == 1
        assert "did not start" in caplog.text
        subgen._transcribe_whispercpp(_wav(), "transcribe", "", "b.wav")  # no second start attempt for a while
        assert len(fake_server.cli.calls) == 2 and subgen._wcp_servers_count == 0

    def test_busy_server_falls_back_to_cli(self, fake_server):
        held = subgen._checkout_whisper_server(subgen._ensure_whispercpp_model())
        try:
            result = subgen._transcribe_whispercpp(_wav(), "transcribe", "", "a.wav")
        finally:
            subgen._return_whisper_server(held)
        assert result.language == "de" and len(fake_server.cli.calls) == 1
        assert len(fake_server.starts()) == 1

    def test_timeout_stops_server_and_uses_cli(self, fake_server, monkeypatch):
        monkeypatch.setenv("FAKE_SERVER_SLOW", "5")
        monkeypatch.setattr(subgen, "asr_timeout", 1)
        real_inference = subgen._WhisperServer.inference
        monkeypatch.setattr(subgen._WhisperServer, "inference",
                            lambda self, wav, fields, timeout: real_inference(self, wav, fields, 1))
        result = subgen._transcribe_whispercpp(_wav(), "transcribe", "", "a.wav")
        assert result.language == "de" and len(fake_server.cli.calls) == 1
        assert subgen._wcp_servers_count == 0 and subgen._wcp_servers_idle == []

    @pytest.fixture
    def progress_lines(self, fake_server, monkeypatch, caplog):
        monkeypatch.setattr(subgen, "docker_status", "Docker")
        monkeypatch.setenv("FAKE_SERVER_SLOW", "0.5")  # time for the log thread to read the progress line
        caplog.set_level("DEBUG")
        return lambda: [r.message for r in caplog.records if "%" in r.message and "Jobs:" in r.message]

    def test_logs_progress_with_the_title(self, fake_server, progress_lines):
        subgen._transcribe_whispercpp(_wav(), "transcribe", "", "Show - S01E01.mkv")
        subgen._transcribe_whispercpp(_wav(), "transcribe", "", "Show - S01E02.mkv")  # same server
        assert "-pp" in fake_server.starts()[0] and len(fake_server.starts()) == 1
        first, second = progress_lines()
        assert "S01E01" in first and "S01E02" in second
        assert " 50% " in first and "30/60 " in first

    def test_progress_does_not_need_a_wav_header(self, fake_server, progress_lines):
        subgen._transcribe_whispercpp(b"ID3 an mp3 upload", "transcribe", "", "a.mp3")  # the length comes from whisper-server
        assert " 50% " in progress_lines()[0] and "30/60 " in progress_lines()[0]

    def test_language_detection_logs_no_progress(self, fake_server, progress_lines):
        subgen._transcribe_whispercpp(_wav(), "transcribe", "", "a.wav")
        subgen.detect_language_whispercpp(_wav())
        assert len(progress_lines()) == 1

    def test_failing_progress_does_not_stop_the_log_thread(self, fake_server, progress_lines, monkeypatch):
        monkeypatch.setattr(subgen.ProgressHandler, "__call__", MagicMock(side_effect=ValueError("boom")))
        for name in ("a.wav", "b.wav"):
            assert subgen._transcribe_whispercpp(_wav(), "transcribe", "", name).language == "en"
        assert subgen.ProgressHandler.__call__.call_count == 2  # still reading after the first failure

    def test_progress_never_exceeds_100_percent(self, monkeypatch, caplog):
        monkeypatch.setattr(subgen, "docker_status", "Docker")
        caplog.set_level("INFO")
        server = subgen._WhisperServer("m.bin")
        server.title = "a.wav"
        server.proc = MagicMock(stdout=["processing 'audio.wav' (3200000 samples, 200.0 sec), 4 threads\n",
                                        "whisper_print_progress_callback: progress = 105%\n"])
        server._read_output()
        assert "100% |   200/200" in caplog.text

    def test_idle_cleanup_stops_server(self, fake_server):
        subgen._transcribe_whispercpp(_wav(), "transcribe", "", "a.wav")
        server = subgen._wcp_servers_idle[0]
        proc = server.proc
        assert subgen.stop_whisper_servers() == 1
        assert proc.poll() is not None and subgen._wcp_servers_count == 0

    def test_starts_on_a_machine_booted_minutes_ago(self, fake_server, monkeypatch):
        # time.monotonic() counts from boot: a fresh VM or CI runner must not look like a recent failed start
        monkeypatch.setattr(subgen.time, "monotonic", lambda: 60.0)
        subgen._transcribe_whispercpp(_wav(), "transcribe", "", "a.wav")
        assert len(fake_server.starts()) == 1 and fake_server.cli.calls == []

    def test_missing_server_binary_uses_cli_quietly(self, fake_server, monkeypatch, caplog):
        monkeypatch.setattr(subgen, "whisper_server_path", "")
        monkeypatch.setattr(subgen.shutil, "which", lambda name: None)
        monkeypatch.setattr(subgen, "_wcp_server_missing_logged", False)
        subgen._transcribe_whispercpp(_wav(), "transcribe", "", "a.wav")
        subgen._transcribe_whispercpp(_wav(), "transcribe", "", "b.wav")
        assert len(fake_server.cli.calls) == 2 and subgen._wcp_server_failed_at is None
        assert caplog.text.count("whisper-server not found") == 1 and "did not start" not in caplog.text

    def test_turned_off_uses_cli(self, fake_server, monkeypatch):
        monkeypatch.setattr(subgen, "whisper_cpp_server", False)
        subgen._transcribe_whispercpp(_wav(), "transcribe", "", "a.wav")
        assert fake_server.starts() == [] and len(fake_server.cli.calls) == 1


@pytest.mark.skipif(not (os.getenv("WHISPER_CPP_TEST_CLI") and os.getenv("WHISPER_CPP_TEST_SERVER")
                         and os.getenv("WHISPER_CPP_TEST_MODEL") and os.getenv("WHISPER_CPP_TEST_AUDIO")),
                    reason="set WHISPER_CPP_TEST_CLI, WHISPER_CPP_TEST_SERVER, WHISPER_CPP_TEST_MODEL and "
                           "WHISPER_CPP_TEST_AUDIO to compare a real whisper-server with whisper-cli")
class TestRealWhisperServer:
    def test_server_matches_cli(self, monkeypatch):
        monkeypatch.setattr(subgen, "whisper_cli_path", os.environ["WHISPER_CPP_TEST_CLI"])
        monkeypatch.setattr(subgen, "whisper_server_path", os.environ["WHISPER_CPP_TEST_SERVER"])
        monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: os.environ["WHISPER_CPP_TEST_MODEL"])
        monkeypatch.setattr(subgen, "whisper_cpp_device", "")
        monkeypatch.setattr(subgen, "vad_filter", False)
        monkeypatch.setattr(subgen, "_wcp_server_failed_at", None)
        monkeypatch.setattr(subgen, "_wcp_servers_idle", [])
        monkeypatch.setattr(subgen, "_wcp_servers_count", 0)
        with open(os.environ["WHISPER_CPP_TEST_AUDIO"], "rb") as f:
            audio = f.read()
        monkeypatch.setattr(subgen, "whisper_cpp_server", False)
        cli = subgen._transcribe_whispercpp(audio, "transcribe", "", "cli")
        monkeypatch.setattr(subgen, "whisper_cpp_server", True)
        try:
            server = subgen._transcribe_whispercpp(audio, "transcribe", "", "server")
            assert subgen._wcp_servers_count == 1
            assert subgen.detect_language_whispercpp(audio) == "en"
        finally:
            subgen.stop_whisper_servers()
        assert server.language == cli.language == "en"
        assert server.segments == cli.segments


@pytest.mark.parametrize("backend,model_env,expected", [
    ("cpu", None, "medium-q8_0"),       # CPU-only image: 8-bit is faster on CPU and still translates
    ("cuda", None, "medium"),
    ("", None, "medium"),               # not in an image
    ("cpu", "large-v3-turbo-q5_0", "large-v3-turbo-q5_0"),  # an explicit choice always wins
    ("cpu", "", "medium-q8_0"),         # an empty WHISPER_MODEL means "not set"
])
def test_default_whisper_model(monkeypatch, backend, model_env, expected):
    import importlib.util
    monkeypatch.setenv("GGML_BACKEND", backend)
    if model_env is None:
        monkeypatch.delenv("WHISPER_MODEL", raising=False)
    else:
        monkeypatch.setenv("WHISPER_MODEL", model_env)
    src = open(subgen.__file__, encoding="utf-8").read()
    start = src.index("DEFAULT_WHISPER_MODEL = ")
    end = src.index("\n", src.index("whisper_model = ", start))
    ns = {"os": os}
    exec(src[start:end], ns)
    assert ns["whisper_model"] == expected
