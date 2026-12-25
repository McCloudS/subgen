"""Optional hosted inference. No real account, provider calls or model downloads."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
import subgen as sg


@pytest.fixture
def provider(tmp_path, monkeypatch):
    monkeypatch.setenv("MERMEOW_URL", "https://mermeow.com/t/sgh_fake")
    monkeypatch.setenv("MERMEOW_USAGE_DB", str(tmp_path / "usage.db"))
    monkeypatch.setenv("MERMEOW_MAX_HOURS_PER_MONTH", "1")
    monkeypatch.setenv("MERMEOW_QUEUE_THRESHOLD", "10")
    monkeypatch.setenv("MERMEOW_MAX_WAIT_MINUTES", "15")
    post = Mock()
    post.return_value.status_code = 200
    post.return_value.json.return_value = {
        "language": "en", "segments": [{"start": 0, "end": 1, "text": "hello"}]}
    monkeypatch.setattr(sg.requests, "post", post)
    return post


def route(local, **job):
    return sg._route_transcription(local, lambda: bytes(32000), "transcribe", "en", job)


@pytest.mark.parametrize("mode", ["disabled", "typo", "playback", "overflow", "fallback"])
def test_stays_local(monkeypatch, provider, mode):
    monkeypatch.setenv("MERMEOW_MODE", mode)
    assert route(lambda: "local") == "local"
    provider.assert_not_called()


@pytest.mark.parametrize("mode,job", [
    ("cloud", {}), ("playback", {"playback": True}),
    ("overflow", {"queued_at": 0}), ("fallback", {})])
def test_routing(monkeypatch, provider, mode, job):
    monkeypatch.setenv("MERMEOW_MODE", mode)
    local = Mock(side_effect=RuntimeError("local failed"))
    assert route(local, **job).segments[0]["text"] == "hello"
    assert local.call_count == (mode == "fallback")
    assert provider.call_count == 1
    kwargs = provider.call_args.kwargs
    assert kwargs["files"]["audio_file"] == ("audio.raw", bytes(32000), "application/octet-stream")
    assert kwargs["allow_redirects"] is False
    assert kwargs["params"]["output"] == "json"


def test_queue_threshold(monkeypatch, provider):
    monkeypatch.setenv("MERMEOW_MODE", "overflow")
    monkeypatch.setattr(sg, "task_queue", Mock(qsize=lambda: 10))
    assert route(lambda: None).language == "en"


def test_no_paid_retry_or_secret_in_logs(monkeypatch, provider, caplog):
    monkeypatch.setenv("MERMEOW_MODE", "cloud")
    provider.side_effect = TimeoutError("sgh_fake")
    for _ in range(2):
        assert route(lambda: "local") == "local"
    assert provider.call_count == 1
    assert "sgh_fake" not in caplog.text


def test_atomic_monthly_cap_and_rollover(monkeypatch, provider):
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(lambda n: sg._mermeow_reserve(1800, str(n)), range(8))) == 2
    assert not sg._mermeow_reserve(1, "over")
    monkeypatch.setattr(sg.time, "gmtime", lambda: sg.time.struct_time((2099, 1, 1, 0, 0, 0, 0, 1, 0)))
    assert sg._mermeow_reserve(3600, "new")


def test_account_errors_and_invalid_config_stay_local(monkeypatch, provider):
    monkeypatch.setenv("MERMEOW_MODE", "cloud")
    provider.return_value.status_code = 402
    assert route(lambda: "local") == "local"
    monkeypatch.setenv("MERMEOW_URL", "http://mermeow.com/t/sgh_fake")
    assert route(lambda: "local") == "local"
    assert provider.call_count == 1


def test_encoded_media_never_passes_through(monkeypatch, provider):
    monkeypatch.setattr(sg, "_media_file_to_wav", lambda path: sg.pcm16_to_wav_bytes(bytes(32000)))
    assert sg._mermeow_upload_pcm(b"video", True) == bytes(32000)
    monkeypatch.setattr(sg, "_media_file_to_wav", lambda path: None)
    with pytest.raises((EOFError, TypeError)):
        sg._mermeow_upload_pcm(b"video", True)


def test_cloud_asr_skips_local_model(monkeypatch, provider):
    monkeypatch.setenv("MERMEOW_MODE", "cloud")
    start = Mock()
    monkeypatch.setattr(sg, "start_model", start)
    result = sg._join_result("upload")
    sg.asr_task_worker(dict(path="upload", audio_content=bytes(32000), encode=False,
                            task="transcribe", language="en"))
    sg._leave_result("upload", result)
    start.assert_not_called()
    assert result.result.language == "en"
