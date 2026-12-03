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
os.environ.setdefault("TRANSCRIBE_BACKEND", "faster-whisper")
os.environ.setdefault("QUEUE_FILE", "")  # tests that want persistence pass their own path
os.environ.setdefault("PROBE_CACHE_PATH", "none")  # the default would create a db under ./models

# ---------------------------------------------------------------------------
# Mock heavy dependencies that are not installed in CI
# ---------------------------------------------------------------------------
_MOCKED_MODULES = [
    "faster_whisper",
    "torch",
    "av",
    "ffmpeg",
    "watchdog",
    "watchdog.observers",
    "watchdog.observers.polling",
    "watchdog.events",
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

# Ensure watchdog attribute imports work
# e.g. `from watchdog.observers.polling import PollingObserver as Observer`
sys.modules["watchdog.observers.polling"].PollingObserver = MagicMock()
# e.g. `from watchdog.events import FileSystemEventHandler`
sys.modules["watchdog.events"].FileSystemEventHandler = object
