"""#405: a job that starts while perform_model_cleanup() is unloading the model must not be handed that model."""
import os
import sys
import threading
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import subgen


class _Model:
    def __init__(self, name, unload_secs=0.0):
        self.name, self.unloaded, self.model, self._secs = name, False, self, unload_secs

    def unload_model(self):
        time.sleep(self._secs)
        self.unloaded = True


def test_start_model_waits_for_a_running_unload(monkeypatch):
    old = _Model("old", unload_secs=0.5)
    monkeypatch.setattr(subgen, "model", old)
    monkeypatch.setattr(subgen, "transcribe_backend", "faster-whisper")
    monkeypatch.setattr(subgen, "transcribe_device", "cpu")
    monkeypatch.setattr(subgen, "clear_vram_on_complete", True)
    monkeypatch.setattr(subgen, "active_direct_tasks", 0)
    monkeypatch.setattr(subgen.task_queue, "is_idle", lambda: True)
    monkeypatch.setattr(subgen, "_preload_cuda_libraries", lambda: None)
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=lambda *a, **k: _Model("new")))

    cleanup = threading.Thread(target=subgen.perform_model_cleanup)
    cleanup.start()
    deadline = time.time() + 2
    while not subgen.model_cleanup_lock.locked() and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.1)  # the cleanup has read "idle" and is inside the unload
    subgen.start_model()  # what a worker does first
    got = subgen.model
    cleanup.join()

    assert old.unloaded
    assert got is not old and got.name == "new"
    assert subgen.model is got
