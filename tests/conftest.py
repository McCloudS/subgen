"""
conftest.py — patches heavy ML/AV dependencies before any test module imports subgen.

The mock setup must happen here, at collection time, before subgen.py is imported.
subgen.py starts worker threads at import time; they're daemon threads and are harmless.
"""
import os
import sys
from unittest.mock import MagicMock

# Keep tests hermetic: with TRANSCRIBE_BACKEND=auto, a whisper-cli on PATH would select
# whisper.cpp and download real models. Tests that need whisper.cpp set it explicitly.
os.environ["MERMEOW_MODE"] = "disabled"  # Tests never use a real paid provider.
os.environ.pop("MERMEOW_URL", None)
os.environ.setdefault("TRANSCRIBE_BACKEND", "faster-whisper")
os.environ.setdefault("QUEUE_FILE", "")  # tests that want persistence pass their own path
os.environ.setdefault("PROBE_CACHE_PATH", "none")  # the default would create a db under ./models
os.environ.setdefault("WHISPER_CPP_SERVER", "False")  # never start a real whisper-server unless a test opts in

# ---------------------------------------------------------------------------
# Mock heavy dependencies that are not installed in CI
# ---------------------------------------------------------------------------
_MOCKED_MODULES = [
    "faster_whisper",
    "torch",
    "av",
    "ffmpeg",
    "numpy",
]

for _mod in _MOCKED_MODULES:
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()

# subgen catches ffmpeg.Error, which must be a real exception class even when ffmpeg is stubbed
if isinstance(sys.modules["ffmpeg"], MagicMock):
    class _FfmpegError(Exception):
        def __init__(self, cmd="ffprobe", stdout=b"", stderr=b""):
            super().__init__(f"{cmd} error")
            self.stdout, self.stderr = stdout, stderr

    sys.modules["ffmpeg"].Error = _FfmpegError

# Give the version mock a usable string so /status doesn't blow up
sys.modules["faster_whisper"].__version__ = "1.0.0"
