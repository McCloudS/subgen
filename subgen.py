subgen_version = '2026.12.21'

"""
ENVIRONMENT VARIABLES DOCUMENTATION

This application supports both new standardized environment variable names and legacy names for backwards compatibility. The new names follow a consistent naming convention: 

STANDARDIZED NAMING CONVENTION:
- Use UPPERCASE with underscores for separation
- Group related variables with consistent prefixes: 
  * PLEX_* for Plex server integration
  * JELLYFIN_* for Jellyfin server integration
  * PROCESS_* for media processing triggers
  * SKIP_* for all skip conditions
  * SUBTITLE_* for subtitle-related settings
  * WHISPER_* for Whisper model settings
  * TRANSCRIBE_* for transcription settings

BACKWARDS COMPATIBILITY: 
Legacy environment variable names are still supported. If both new and old names are set,
the new standardized name takes precedence. 

NEW NAME → OLD NAME (for backwards compatibility):
- PLEX_TOKEN → PLEXTOKEN
- PLEX_SERVER → PLEXSERVER
- JELLYFIN_TOKEN → JELLYFINTOKEN
- JELLYFIN_SERVER → JELLYFINSERVER
- PROCESS_ADDED_MEDIA → PROCADDEDMEDIA
- PROCESS_MEDIA_ON_PLAY → PROCMEDIAONPLAY
- SUBTITLE_LANGUAGE_NAME → NAMESUBLANG
- WEBHOOK_PORT → WEBHOOKPORT
- SKIP_IF_EXTERNAL_SUBTITLES_EXIST → SKIPIFEXTERNALSUB
- SKIP_IF_TARGET_SUBTITLES_EXIST → SKIP_IF_TO_TRANSCRIBE_SUB_ALREADY_EXIST
- SKIP_IF_INTERNAL_SUBTITLES_LANGUAGE → SKIPIFINTERNALSUBLANG
- SKIP_SUBTITLE_LANGUAGES → SKIP_LANG_CODES
- SKIP_IF_AUDIO_LANGUAGES → SKIP_IF_AUDIO_TRACK_IS
- SKIP_ONLY_SUBGEN_SUBTITLES → ONLY_SKIP_IF_SUBGEN_SUBTITLE
- SKIP_IF_NO_LANGUAGE_BUT_SUBTITLES_EXIST → SKIP_IF_LANGUAGE_IS_NOT_SET_BUT_SUBTITLES_EXIST

MIGRATION GUIDE:
Users can gradually migrate to the new names. Both will work simultaneously during the
transition period. The old names may be deprecated in future versions. 
"""

import ast
import asyncio
import ctypes
import ctypes.util
import errno
import functools
import gc
import hashlib
import heapq
import io
import json
import logging
import math
import os
import platform
import queue
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unicodedata
import wave
import xml.etree.ElementTree as ET
import zlib
from collections import OrderedDict, deque
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from threading import Event, Lock, Timer
from typing import NamedTuple, Optional, Union

import ffmpeg
import numpy as np
import requests
from fastapi import (
    Body,
    FastAPI,
    File,
    Form,
    Header,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import StreamingResponse
from watchdog.events import (
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
    FileMovedEvent,
    FileSystemEventHandler,
)
from watchdog.observers import Observer as EventObserver

from language_code import LanguageCode


def convert_to_bool(in_bool):
    # Convert the input to string and lower case, then check against true values
    return str(in_bool).lower() in ('true', 'on', '1', 'y', 'yes')

def get_env_with_fallback(new_name: str, old_name: str, default_value=None, convert_func=None):
    """
    Get environment variable with backwards compatibility fallback.
    
    Args:
        new_name: The new standardized environment variable name
        old_name: The legacy environment variable name for backwards compatibility
        default_value: Default value if neither variable is set
        convert_func: Optional function to convert the value (e.g., convert_to_bool, int)
    
    Returns:
        The environment variable value, converted if convert_func is provided
    """
    # Try new name first, then fall back to old name
    value = os.getenv(new_name) or os.getenv(old_name)
    
    if value is None:
        value = default_value
    
    # Apply conversion function if provided
    if convert_func and value is not None:
        return convert_func(value)
    
    return value
    
# Server Integration - with backwards compatibility
plextoken = get_env_with_fallback('PLEX_TOKEN', 'PLEXTOKEN', 'token here')
plexserver = get_env_with_fallback('PLEX_SERVER', 'PLEXSERVER', 'http://192.168.1.111:32400')
jellyfintoken = get_env_with_fallback('JELLYFIN_TOKEN', 'JELLYFINTOKEN', 'token here')
jellyfinserver = get_env_with_fallback('JELLYFIN_SERVER', 'JELLYFINSERVER', 'http://192.168.1.111:8096')

# Whisper Configuration
# The CPU-only image defaults to the 8-bit medium model: on CPU it's faster than the 16-bit one (whisper.cpp
# runs 8-bit math natively, 16-bit has to be converted) and practically as accurate, and it still translates.
DEFAULT_WHISPER_MODEL = 'medium-q8_0' if os.getenv('GGML_BACKEND', '').lower() == 'cpu' else 'medium'
whisper_model = os.getenv('WHISPER_MODEL', '').strip() or DEFAULT_WHISPER_MODEL
_whisper_threads_env = os.getenv('WHISPER_THREADS', '').strip()
# faster-whisper keeps its historical default of 4; whisper.cpp sizes itself (see whispercpp_threads()).
whisper_threads = int(_whisper_threads_env) if _whisper_threads_env.isdigit() else 4
concurrent_transcriptions = int(os.getenv('CONCURRENT_TRANSCRIPTIONS', 2))
transcribe_device = os.getenv('TRANSCRIBE_DEVICE', 'cpu')

# Processing Control - with backwards compatibility
procaddedmedia = get_env_with_fallback('PROCESS_ADDED_MEDIA', 'PROCADDEDMEDIA', True, convert_to_bool)
procmediaonplay = get_env_with_fallback('PROCESS_MEDIA_ON_PLAY', 'PROCMEDIAONPLAY', True, convert_to_bool)

# Subtitle Configuration - with backwards compatibility
subtitle_language_name = get_env_with_fallback('SUBTITLE_LANGUAGE_NAME', 'NAMESUBLANG', '')

# System Configuration - with backwards compatibility
webhookport = get_env_with_fallback('WEBHOOK_PORT', 'WEBHOOKPORT', 9000, int)
debug = convert_to_bool(os.getenv('DEBUG', True))
use_path_mapping = convert_to_bool(os.getenv('USE_PATH_MAPPING', False))
path_mapping_from = os.getenv('PATH_MAPPING_FROM', r'/tv')
path_mapping_to = os.getenv('PATH_MAPPING_TO', r'/Volumes/TV')
model_location = os.getenv('MODEL_PATH', './models')
monitor = convert_to_bool(os.getenv('MONITOR', False))
skip_startup_scan = convert_to_bool(os.getenv('SKIP_STARTUP_SCAN', False))
# File-based jobs (folder scans, Plex/Jellyfin/Emby/Tautulli webhooks) are saved here so a restart
# picks them up again. Uploads (Bazarr /asr, /detect-language) aren't: their client is gone after a
# restart. Set QUEUE_FILE to an empty value to keep the queue in memory only.
queue_file = os.getenv('QUEUE_FILE', os.path.join(model_location, 'subgen_queue.json'))
transcribe_folders = os.getenv('TRANSCRIBE_FOLDERS', '')
transcribe_or_translate = os.getenv('TRANSCRIBE_OR_TRANSLATE', 'transcribe').lower()
# transcribe_only also refuses translations that a request asks for; everywhere else it means transcribe
allow_translation = transcribe_or_translate != 'transcribe_only'
if not allow_translation:
    transcribe_or_translate = 'transcribe'
clear_vram_on_complete = convert_to_bool(os.getenv('CLEAR_VRAM_ON_COMPLETE', True))
compute_type = os.getenv('COMPUTE_TYPE', 'auto')
append = convert_to_bool(os.getenv('APPEND', False))
reload_script_on_change = convert_to_bool(os.getenv('RELOAD_SCRIPT_ON_CHANGE', False))
lrc_for_audio_files = convert_to_bool(os.getenv('LRC_FOR_AUDIO_FILES', True))
max_line_length = int(os.getenv('MAX_LINE_LENGTH', '42'))
gap_split_secs = float(os.getenv('GAP_SPLIT_SECS', '0.4'))
max_segment_secs = float(os.getenv('MAX_SEGMENT_SECS', '5.0'))
vad_filter = convert_to_bool(os.getenv('VAD_FILTER', False))
hallucination_filter = convert_to_bool(os.getenv('HALLUCINATION_FILTER', True))
speech_check = convert_to_bool(os.getenv('SPEECH_CHECK', True))
whisper_cpp_dtw = convert_to_bool(os.getenv('WHISPER_CPP_DTW', False))
whisper_cpp_model = os.getenv('WHISPER_CPP_MODEL', '')
ggml_backend = os.getenv('GGML_BACKEND', '').lower()  # which build of whisper.cpp this image runs
whisper_cpp_repo = os.getenv('WHISPER_CPP_REPO', '')
whisper_cli_path = os.getenv('WHISPER_CLI_PATH', 'whisper-cli')
# Keep the whisper.cpp model loaded in a long-running whisper-server instead of starting whisper-cli
# (and loading the model) for every job. CLEAR_VRAM_ON_COMPLETE then decides whether it stops when idle.
# On by default; installs without a whisper-server binary use whisper-cli as before.
whisper_cpp_server = convert_to_bool(os.getenv('WHISPER_CPP_SERVER', True))
whisper_server_path = os.getenv('WHISPER_SERVER_PATH', '')
# whisper.cpp GPU selection: '' = first GPU (automatic), a number = that GPU (-dev N), 'cpu' = no GPU (-ng).
# Deliberately separate from TRANSCRIBE_DEVICE, which defaults to 'cpu' for faster-whisper and is set to
# 'cpu' in many existing compose files; honouring it here would silently disable the GPU.
whisper_cpp_device = os.getenv('WHISPER_CPP_DEVICE', '').strip().lower()
# Silero VAD model for whisper.cpp; auto-downloaded to MODEL_PATH when VAD_FILTER is on.
whisper_cpp_vad_model = os.getenv('WHISPER_CPP_VAD_MODEL', '')
vad_threshold = float(os.getenv('VAD_THRESHOLD', '0.5'))
# Cohere Transcribe 2 for the languages it knows, run by CrispASR; Whisper does everything else. '' = off.
cohere_model = os.getenv('COHERE_MODEL', '').strip()
# A CrispASR binary to use instead of the build subgen downloads.
crispasr_path = os.getenv('CRISPASR_PATH', '').strip()


def resolve_transcribe_backend(requested: str, cli_path: str) -> str:
    """Map TRANSCRIBE_BACKEND to 'whispercpp' or 'faster-whisper'.

    'auto' (the default) prefers whisper.cpp when the whisper-cli binary is on PATH,
    which covers every GPU vendor, and falls back to faster-whisper otherwise.
    """
    value = (requested or 'auto').strip().lower()
    has_cli = bool(shutil.which(cli_path))
    if value in ('whispercpp', 'whisper.cpp', 'whisper-cpp', 'whisper_cpp'):
        return 'whispercpp'
    if value in ('faster-whisper', 'faster_whisper', 'fasterwhisper'):
        if _module_available('faster_whisper') or not has_cli:
            return 'faster-whisper'
        # The whisper.cpp images don't include faster-whisper. Without this, the server
        # would start and then fail every request with "No module named 'faster_whisper'".
        logging.warning("TRANSCRIBE_BACKEND=faster-whisper, but faster-whisper isn't installed in this "
                        "image; using whisper.cpp instead.")
        return 'whispercpp'
    if value != 'auto':
        logging.warning(f"Unknown TRANSCRIBE_BACKEND '{requested}'; using auto-detection")
    return 'whispercpp' if has_cli else 'faster-whisper'


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return True
    try:
        import importlib.util
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


transcribe_backend = resolve_transcribe_backend(os.getenv('TRANSCRIBE_BACKEND', 'auto'), whisper_cli_path)
detect_language_length = int(os.getenv('DETECT_LANGUAGE_LENGTH', 30))
# 90 s skips most opening themes, which Whisper can mistake for another language;
# audio shorter than offset + length falls back to its last DETECT_LANGUAGE_LENGTH seconds.
detect_language_offset = int(os.getenv('DETECT_LANGUAGE_OFFSET', 90))
model_cleanup_delay = int(os.getenv('MODEL_CLEANUP_DELAY', 30))
asr_timeout = int(os.getenv('ASR_TIMEOUT', 18000))
webhook_url_completed = os.getenv('WEBHOOK_URL_COMPLETED', '')

# Skip Configuration - with backwards compatibility
skip_if_external_sub_exists = get_env_with_fallback('SKIP_IF_EXTERNAL_SUBTITLES_EXIST', 'SKIPIFEXTERNALSUB', False, convert_to_bool)
skip_if_target_subtitle_exists = get_env_with_fallback('SKIP_IF_TARGET_SUBTITLES_EXIST', 'SKIP_IF_TO_TRANSCRIBE_SUB_ALREADY_EXIST', True, convert_to_bool)
skip_if_internal_sub_language = LanguageCode.from_string(get_env_with_fallback('SKIP_IF_INTERNAL_SUBTITLES_LANGUAGE', 'SKIPIFINTERNALSUBLANG', ''))
ignore_forced_subtitles = convert_to_bool(os.getenv('IGNORE_FORCED_SUBTITLES', True))
queue_next_episode = get_env_with_fallback('QUEUE_NEXT_EPISODE', 'PLEX_QUEUE_NEXT_EPISODE', False, convert_to_bool)
queue_season = get_env_with_fallback('QUEUE_SEASON', 'PLEX_QUEUE_SEASON', False, convert_to_bool)
queue_series = get_env_with_fallback('QUEUE_SERIES', 'PLEX_QUEUE_SERIES', False, convert_to_bool)
# Language and Skip Configuration - with backwards compatibility
skip_subtitle_languages = ([LanguageCode.from_string(code) for code in get_env_with_fallback('SKIP_SUBTITLE_LANGUAGES', 'SKIP_LANG_CODES', '').split("|")]
        if get_env_with_fallback('SKIP_SUBTITLE_LANGUAGES', 'SKIP_LANG_CODES')
    else[]
)
force_detected_language_to = LanguageCode.from_string(os.getenv('FORCE_DETECTED_LANGUAGE_TO', ''))
preferred_audio_languages =[
    LanguageCode.from_string(code) 
    for code in os.getenv('PREFERRED_AUDIO_LANGUAGES', 'eng').split("|")
] # in order of preference
limit_to_preferred_audio_languages = convert_to_bool(os.getenv('LIMIT_TO_PREFERRED_AUDIO_LANGUAGE', False))
skip_audio_languages = ([LanguageCode.from_string(code) for code in get_env_with_fallback('SKIP_IF_AUDIO_LANGUAGES', 'SKIP_IF_AUDIO_TRACK_IS', '').split("|")]
    if get_env_with_fallback('SKIP_IF_AUDIO_LANGUAGES', 'SKIP_IF_AUDIO_TRACK_IS')
    else[]
)

# Additional Subtitle Configuration - with backwards compatibility
subtitle_language_naming_type = os.getenv('SUBTITLE_LANGUAGE_NAMING_TYPE', 'ISO_639_2_B')
only_match_subgen_subtitles = get_env_with_fallback('SKIP_ONLY_SUBGEN_SUBTITLES', 'ONLY_SKIP_IF_SUBGEN_SUBTITLE', False, convert_to_bool)
skip_unknown_language = convert_to_bool(os.getenv('SKIP_UNKNOWN_LANGUAGE', False))
skip_no_speech_files = convert_to_bool(os.getenv('SKIP_NO_SPEECH_FILES', True))
skip_if_no_audio_language_but_subtitles_exist = get_env_with_fallback('SKIP_IF_NO_LANGUAGE_BUT_SUBTITLES_EXIST', 'SKIP_IF_LANGUAGE_IS_NOT_SET_BUT_SUBTITLES_EXIST', False, convert_to_bool)
ignore_forced_subtitles = convert_to_bool(os.getenv('IGNORE_FORCED_SUBTITLES', True))
should_whisper_detect_audio_language = convert_to_bool(os.getenv('SHOULD_WHISPER_DETECT_AUDIO_LANGUAGE', False))
show_in_subname_subgen = convert_to_bool(os.getenv('SHOW_IN_SUBNAME_SUBGEN', True))
show_in_subname_model = convert_to_bool(os.getenv('SHOW_IN_SUBNAME_MODEL', True))

# Advanced Configuration
try:
    kwargs = ast.literal_eval(os.getenv('SUBGEN_KWARGS', '{}') or '{}')
except ValueError:
    kwargs = {}
    logging.info("kwargs (SUBGEN_KWARGS) is an invalid dictionary, defaulting to empty '{}'")
    
if transcribe_device == "gpu":
    transcribe_device = "cuda"

VIDEO_EXTENSIONS = (
    ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm", ".mpg", ".mpeg", 
    ".3gp", ".ogv", ".vob", ".rm", ".rmvb", ".ts", ".m4v", ".f4v", ".svq3", 
    ".asf", ".m2ts", ".divx", ".xvid"
)

AUDIO_EXTENSIONS = (
    ".mp3", ".wav", ".aac", ".flac", ".ogg", ".wma", ".alac", ".m4a", ".opus", 
    ".aiff", ".aif", ".pcm", ".ra", ".ram", ".mid", ".midi", ".ape", ".wv", 
    ".amr", ".vox", ".tak", ".spx", ".m4b", ".mka"
)

def _startup_jobs():
    if monitor and transcribe_folders:
        # Watch first, on its own thread: watchdog's baseline snapshot of a large share can take
        # minutes, and it should overlap the queue restore and the scan instead of following them.
        # A file that lands after the scan has passed its folder is then reported by the watcher,
        # unless it arrived before the watcher's first snapshot reached that folder (a much shorter
        # window than before). Files reported by both are dropped by the queue's dedupe.
        threading.Thread(target=_watch_folders, args=(transcribe_folders.split("|"),), daemon=True,
                         name="watcher-start").start()
    restore_queue()  # jobs left over from the last run go first
    if transcribe_folders:
        if skip_startup_scan:
            logging.info("SKIP_STARTUP_SCAN is enabled — skipping the startup scan of existing files.")
        else:
            transcribe_existing(transcribe_folders)

@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_startup_jobs, daemon=True).start()
    threading.Thread(target=preload_whisper_server, daemon=True, name='whisper-server-preload').start()
    try:
        yield
    finally:
        stop_watching()
        task_queue.save_soon()
        stop_whisper_servers()
        stop_cohere_server()

app = FastAPI(lifespan=lifespan)

model = None
model_cleanup_timer = None
model_cleanup_lock = Lock()

# Locks to ensure thread-safety during concurrent AI operations
model_load_lock = Lock()
active_direct_tasks = 0
active_direct_tasks_lock = Lock()

in_docker = os.path.exists('/.dockerenv')
docker_status = "Docker" if in_docker else "Standalone"

# ============================================================================
# TASK RESULT STORAGE (for blocking endpoints)
# ============================================================================

class TaskResult:
    """Stores the result of a queued task for blocking retrieval"""
    def __init__(self):
        self.result = None
        self.error = None
        self.done = Event()
        self.waiters = 0  # requests waiting on it; changed under task_results_lock
    
    def set_result(self, result):
        self.result = result
        self.done.set()
    
    def set_error(self, error):
        self.error = error
        self.done.set()
    
    def wait(self, timeout=None):
        """Block until result is ready. Returns True if completed, False if timeout."""
        return self.done.wait(timeout)

# Dictionary to store task results keyed by task_id
# An entry lives while a request waits on it: the last waiter to leave removes it.
task_results = {}
task_results_lock = Lock()


def _join_result(task_id) -> TaskResult:
    """Wait on task_id's result with any other request already waiting on it."""
    with task_results_lock:
        task_result = task_results.setdefault(task_id, TaskResult())
        task_result.waiters += 1
        return task_result


def _leave_result(task_id, task_result: TaskResult):
    """Stop waiting. The last waiter removes the entry, unless a newer one has replaced it."""
    with task_results_lock:
        task_result.waiters -= 1
        if task_result.waiters == 0 and task_results.get(task_id) is task_result:
            del task_results[task_id]


def _result_awaited(task_id) -> bool:
    """Is a request (an /asr upload with video_file) waiting on task_id's result?"""
    with task_results_lock:
        return task_id in task_results


def _publish_result(task_id, result=None, error=None):
    """Give a finished job's result (or error) to the requests waiting on task_id now. Looked up
    at the end, not when the job was queued, so a request that joined later still gets it. The lock
    is held until it is set, so a waiter leaving and a new one joining can't swap the entry between."""
    with task_results_lock:
        task_result = task_results.get(task_id)
        if task_result is None:
            return
        if error is not None:
            task_result.set_error(error)
        else:
            task_result.set_result(result)

_RESULT_CHECK_SECONDS = 1.0


def _wait_for_result(task_result: TaskResult, task_data: dict, timeout: float) -> bool:
    """Wait for the job task_data['path'], which this upload queued or joined. False on timeout.

    An upload can join a job in the moment between it handing out its result and leaving the queue.
    Nothing would answer that upload, so it queues its own audio once the job is gone."""
    deadline = time.monotonic() + timeout
    gone = 0
    while True:
        remaining = deadline - time.monotonic()
        if task_result.wait(max(0.0, min(_RESULT_CHECK_SECONDS, remaining))):
            return True
        if remaining <= _RESULT_CHECK_SECONDS:
            return False
        # Two checks in a row: a detect-language job leaves the queue just before its transcription enters it.
        gone = 0 if task_queue.is_active(task_data['path']) else gone + 1
        if gone >= 2 and not task_result.done.is_set():
            gone = 0
            if task_queue.put(task_data):
                logging.info(f"The job {task_data['path']} was waiting on had already finished; queued it again")


# ============================================================================
# HASH GENERATION FOR DEDUPLICATION
# ============================================================================

def generate_audio_hash(audio_content: bytes, task: str = None, language: str = None) -> str:
    """
    Generate a deterministic hash from audio content and optional parameters. 
    
    Same audio + same task + same language = always same hash. 
    This ensures duplicate requests are caught by the queue. 
    
    Args:
        audio_content: Raw audio bytes from uploaded file
        task: Optional task type ('transcribe' or 'translate')
        language: Optional target language code
        
    Returns: 
        SHA256 hash (first 16 chars for brevity in logs)
    """
    hash_input = audio_content
    
    # Include task and language for fine-grained deduplication
    if task:
        hash_input += task.encode('utf-8')
    if language:
        hash_input += language.encode('utf-8')
    
    full_hash = hashlib.sha256(hash_input).hexdigest()
    return full_hash[:16] # Use first 16 chars for shorter IDs in logs

# ============================================================================
# REFACTORED DEDUPLICATED QUEUE WITH BETTER TRACKING
# ============================================================================

_PERSIST_TYPES = ("transcribe", "detect_language")


def _persist_record(item: dict):
    """The JSON-safe part of a file-based job, or None for jobs that can't be resumed (uploads)."""
    if "audio_content" in item or item.get("type", "transcribe") not in _PERSIST_TYPES:
        return None
    rec = {}
    for k, v in item.items():
        if k == "audio_tracks" or k.endswith("_token"):
            continue  # re-probed when the job is queued again; tokens are re-read from settings
        if k == "force_language":
            v = v.to_iso_639_1() if isinstance(v, LanguageCode) and v else None
        if v is None or isinstance(v, (str, int, float, bool)):
            rec[k] = v
    return rec


# How a file job ended. Counted in /status; nothing is persisted.
OUTCOME_WRITTEN = "written"      # subtitle file written
OUTCOME_NO_SPEECH = "no_speech"  # transcribed, no speech found (no cues, or every cue over silence), nothing written
OUTCOME_FILTERED = "filtered"    # the backend heard text over sound but the hallucination filters removed all of it
OUTCOME_SKIPPED = "skipped"      # planned subtitle already existed when the job was dequeued
OUTCOME_FAILED = "failed"        # an error ended the job

# Why a no-speech result was remembered (no_speech.reason), so each kind can be retried on its own.
NO_SPEECH_SILENT = "silent"      # no text, or every line Whisper returned was over silent audio
NO_SPEECH_NO_VOICE = "no_voice"  # every line was removed and Silero heard no speech in the whole file (music, noise)
_FILE_OUTCOMES = (OUTCOME_WRITTEN, OUTCOME_NO_SPEECH, OUTCOME_FILTERED, OUTCOME_SKIPPED, OUTCOME_FAILED)


class DeduplicatedQueue(queue.PriorityQueue):
    """Queue that prevents duplicates, handles priority, and tracks status.

    With persist_path, file-based jobs (queued or in progress) are written to that JSON file so
    restore_queue() can queue them again after a restart."""
    def __init__(self, persist_path: str = None):
        super().__init__()
        self._queued = set()     # Tracks task IDs waiting in queue
        self._processing = set() # Tracks task IDs currently being handled
        self._lock = Lock()
        self._seq = 0
        self._persist_path = persist_path or None
        self._persisted = {}     # path -> record, in queue order
        self._persist_warned = False
        self._persist_generation = 0
        self._persist_saved_generation = 0
        self._persist_delay = 1.0
        self._persist_dirty = threading.Event()
        self._persist_now = threading.Event()
        self._persist_saved = threading.Condition(self._lock)
        self._persist_writer = None
        # Totals since start, for /status.
        self._counts = dict.fromkeys(("admitted", "joined", "completed", "saves", "save_failures", *_FILE_OUTCOMES), 0)
        # Read the previous run's jobs now and keep them in _persisted until restore_queue() has
        # handled each one, so a save before or during restore (watcher, HTTP request) keeps them.
        # _persist_record also drops any token an older queue file still holds.
        self._saved = self._read_saved()
        self._persisted = {r["path"]: rec for r in self._saved if (rec := _persist_record(r))}

    def _read_saved(self) -> list:
        if not self._persist_path or not os.path.isfile(self._persist_path):
            return []
        try:
            with open(self._persist_path, encoding="utf-8") as f:
                saved = json.load(f)
        except Exception as e:
            logging.warning(f"Ignoring unreadable queue file {self._persist_path}: {e}")
            return []
        return [r for r in saved if isinstance(r, dict) and r.get("path")]

    def _schedule_save_locked(self):
        if not self._persist_path:
            return
        self._persist_generation += 1
        if self._persist_writer is None:
            self._persist_writer = threading.Thread(target=self._write_loop, daemon=True, name="queue-file-writer")
            self._persist_writer.start()
        self._persist_dirty.set()

    def _write_loop(self):
        while True:
            self._persist_dirty.wait()
            # A crash can lose jobs queued during this one-second coalescing delay.
            self._persist_now.wait(self._persist_delay)
            self._persist_now.clear()
            self._persist_dirty.clear()
            with self._lock:
                generation = self._persist_generation
                records = list(self._persisted.values())
            try:
                # Disk I/O stays outside the queue lock so puts and completions keep moving.
                os.makedirs(os.path.dirname(os.path.abspath(self._persist_path)), exist_ok=True)
                tmp = self._persist_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(records, f)
                os.replace(tmp, self._persist_path)
                with self._lock:
                    self._counts["saves"] += 1
                    self._persist_saved_generation = generation
                    self._persist_warned = False
                    self._persist_saved.notify_all()
            except Exception as e:
                with self._lock:
                    self._counts["save_failures"] += 1
                    if not self._persist_warned:
                        logging.warning(f"Can't save the queue to {self._persist_path} ({e}); queued files won't survive a restart")
                        self._persist_warned = True
                self._persist_dirty.set()

    def save_soon(self, timeout=1.0):
        """Ask the writer to save now and wait up to timeout seconds. Returns whether the latest changes were saved."""
        if not self._persist_path:
            return False
        with self._lock:
            if self._persist_generation == self._persist_saved_generation:
                return True
            generation = self._persist_generation
            self._persist_now.set()
            return self._persist_saved.wait_for(
                lambda: self._persist_saved_generation >= generation, timeout=timeout
            )

    def put(self, item, block=True, timeout=None):
        with self._lock:
            task_id = item["path"]
            if task_id not in self._queued and task_id not in self._processing:
                # Priority: 0 (Detect), 1 (ASR), 2 (Transcribe)
                task_type = item.get("type", "transcribe")
                priority = 0 if task_type == "detect_language" else (1 if task_type == "asr" else 2)
                
                if _mermeow_mode() == "overflow":
                    item.setdefault("queued_at", time.time())
                if _mermeow_mode() == "playback" and item.get("playback"):
                    priority = 0
                # PriorityQueue needs a strictly unique tie-breaker so dicts are never
                # compared when consecutive puts share the same clock tick.
                seq = self._seq
                self._seq += 1
                super().put((priority, seq, item), block, timeout)
                self._queued.add(task_id)
                self._counts["admitted"] += 1
                rec = _persist_record(item) if self._persist_path else None
                if rec is not None:
                    self._persisted[task_id] = rec
                    self._schedule_save_locked()
                return True
            # Already queued or running: the caller joins that job.
            self._counts["joined"] += 1
            return False

    def get(self, block=True, timeout=None):
        # PriorityQueue returns the tuple, we want just the item
        _priority, _seq, item = super().get(block, timeout)
        with self._lock:
            task_id = item["path"]
            self._queued.discard(task_id)
            self._processing.add(task_id)
        return item

    def mark_done(self, item, keep_record=False, outcome=None):
        """keep_record: a follow-up job for the same path (detect, then transcribe) is put next and
        replaces the saved record, so the file is never left without either job.
        outcome: a file job's OUTCOME_*, counted next to "completed"."""
        with self._lock:
            task_id = item["path"]
            self._processing.discard(task_id)
            self._counts["completed"] += 1
            if outcome in _FILE_OUTCOMES:
                self._counts[outcome] += 1
            if not keep_record and self._persisted.pop(task_id, None) is not None:
                self._schedule_save_locked()

    def take_saved(self) -> list:
        """Return the jobs saved by a previous run, once. Each stays in the queue file until it is
        queued again or dropped with drop_saved(), so a stop partway through restore keeps the rest."""
        with self._lock:
            saved, self._saved = self._saved, []
        return saved

    def drop_saved(self, task_id):
        """Remove a saved job that wasn't queued again, unless a newer job for the path is active."""
        with self._lock:
            if task_id not in self._queued and task_id not in self._processing \
                    and self._persisted.pop(task_id, None) is not None:
                self._schedule_save_locked()

    def is_idle(self):
        # unfinished_tasks only drops at task_done(), so it also covers a job that get() has
        # popped but the worker hasn't registered in _processing yet.
        with self.mutex:
            return self.unfinished_tasks == 0

    def is_active(self, task_id, joining=False):
        """Checks if a task_id is currently queued or processing. joining=True counts a hit as a
        join, for a caller that skips its own put() because the job already exists."""
        with self._lock:
            active = task_id in self._queued or task_id in self._processing
            if active and joining:
                self._counts["joined"] += 1
            return active

    def get_queued_tasks(self):
        with self._lock:
            return list(self._queued)

    def get_processing_tasks(self):
        with self._lock:
            return list(self._processing)

    def counts(self):
        with self._lock:
            return dict(self._counts)

# Start queue
task_queue = DeduplicatedQueue(persist_path=queue_file)

# ============================================================================
# TRANSCRIPTION WORKER
# ============================================================================

def _log_worker_finish(task_type, display_name, start_time, outcome):
    m, s = divmod(int(time.time() - start_time), 60)
    remaining_queued = len(task_queue.get_queued_tasks())
    logging.info(f"WORKER FINISH: [{task_type.upper():<10}] {display_name:^40} in {m}m {s}s | {outcome + ' | ' if outcome else ''}Remaining: {remaining_queued} queued")


def transcription_worker():
    """Main worker thread with centralized logging and status tracking."""
    while True:
        task = None
        next_task = None
        outcome = None
        start_time = None
        finish_logged = False
        try:
            task = task_queue.get(block=True, timeout=1)
            task_type = task.get("type", "transcribe")
            path = task.get("path", "unknown")
            display_name = os.path.basename(path) if ("/" in str(path) or "\\" in str(path)) else path
            
            # Status for START log
            proc_count = len(task_queue.get_processing_tasks())
            queue_count = len(task_queue.get_queued_tasks())
            logging.info(f"WORKER START :[{task_type.upper():<10}] {display_name:^40} | Jobs: {proc_count} processing, {queue_count} queued")
            
            start_time = time.time()
            if task_type == "detect_language": 
                if "audio_content" in task: 
                    detect_language_from_upload(task)
                else: 
                    outcome = OUTCOME_FAILED  # a file job; cleared below once the hand-off task exists
                    # Capture the transcription task to queue later
                    next_task = detect_language_task(task['path'], original_task_data=task)
                    outcome = None
            elif task_type == "asr":
                asr_task_worker(task)
            else: # transcribe
                outcome = OUTCOME_FAILED  # replaced below unless an exception escapes
                identity = None
                # An upload waiting on this path asked for a transcription: run it even if a subtitle appeared.
                if not _result_awaited(task['path']) and _planned_subtitle_exists(task['path'], task['force_language'], task['transcribe_or_translate']):
                    outcome = OUTCOME_SKIPPED
                    logging.info(f"Skipping {display_name}: a subtitle appeared while the job waited in the queue.")
                else:
                    if skip_no_speech_files:
                        identity = _file_identity(task['path'])  # the file the job transcribes
                    outcome = gen_subtitles(task['path'], task['transcribe_or_translate'], task['force_language'], audio_tracks=task.get('audio_tracks'), job=task)
                
                if outcome == OUTCOME_WRITTEN:
                    probe_cache.clear_no_speech(task['path'])  # whatever the setting: the file has speech now
                elif outcome == OUTCOME_NO_SPEECH and identity is not None:
                    # Only an empty result from a local engine is remembered (not "filtered"), keyed by the
                    # engine that produced it, and only for the file as it was before the job.
                    engine = task.get('engine')
                    inputs = _no_speech_inputs(task, engine) if engine in _LOCAL_ENGINES else None
                    if inputs is None:
                        logging.debug(f"Not recording no speech for {display_name}: the run can't be identified (engine '{engine}').")
                    elif _file_identity(task['path']) != identity:
                        logging.debug(f"Not recording no speech for {display_name}: the file changed during the job.")
                    else:
                        probe_cache.record_no_speech(task['path'], *identity, inputs,
                                                     task.get('no_speech_reason', NO_SPEECH_SILENT))

                # --- METADATA REFRESH LOGIC ---
                # Also runs for a skipped job: the subtitle that appeared is new to the media server.
                if 'plex_item_id' in task:
                    try:
                        logging.info(f"Refreshing Plex Metadata for item {task['plex_item_id']}")
                        refresh_plex_metadata(task['plex_item_id'], task['plex_server'], task['plex_token'])
                    except Exception as e:
                        logging.error(f"Failed to refresh Plex metadata: {e}")
                
                if 'jellyfin_item_id' in task:
                    try:
                        logging.info(f"Refreshing Jellyfin Metadata for item {task['jellyfin_item_id']}")
                        refresh_jellyfin_metadata(task['jellyfin_item_id'], task['jellyfin_server'], task['jellyfin_token'])
                    except Exception as e:
                        logging.error(f"Failed to refresh Jellyfin metadata: {e}")
                # ------------------------------
            
            # Status for FINISH log
            finish_logged = True
            _log_worker_finish(task_type, display_name, start_time, outcome)

        except queue.Empty:
            continue
        except Exception as e:
            logging.error(f"Error processing task: {e}", exc_info=True)
        finally:
            if task:
                if start_time is not None and not finish_logged:
                    # An exception escaped the job; the finish line still goes out.
                    _log_worker_finish(task_type, display_name, start_time, OUTCOME_FAILED)
                task_queue.mark_done(task, keep_record=bool(next_task), outcome=outcome)

                # Now that the detect task is removed from processing, it's safe to queue the transcription
                if next_task:
                    if task_queue.put(next_task):
                        logging.debug(f"Queued transcription for detected language: {next_task['path']}")
                    else:
                        logging.debug(f"Transcription already queued/processing for: {next_task['path']}")

                task_queue.task_done()
                delete_model()

# Create worker threads
for _ in range(concurrent_transcriptions):
    threading.Thread(target=transcription_worker, daemon=True).start()

# Define a filter class to hide common logging we don't want to see
class MultiplePatternsFilter(logging.Filter):
    def filter(self, record):
        # Define the patterns to search for
        patterns =[
            "Compression ratio threshold is not met",
            "Processing segment at",
            "Log probability threshold is",
            "Reset prompt",
            "Attempting to release",
            "released on ",
            "Attempting to acquire",
            "acquired on",
            "header parsing failed",
            "timescale not set",
            "misdetection possible",
            "srt was added",
            "doesn't have any audio to transcribe",
            "Calling on_",
            "VAD filter kept the following audio segments"
        ]
        # Return False if any of the patterns are found, True otherwise
        return not any(pattern in record.getMessage() for pattern in patterns)

# Configure logging
if debug:
    level = logging.DEBUG
else:
    level = logging.INFO

logging.basicConfig(
    stream=sys.stderr, 
    level=level, 
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S" # This removes the ,123 part
)

# Get the root logger
logger = logging.getLogger()
logger.setLevel(level) # Set the logger level

for handler in logger.handlers:
    handler.addFilter(MultiplePatternsFilter())

logging.getLogger("multipart").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("watchfiles").setLevel(logging.WARNING)
logging.getLogger("asyncio").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)


class ProgressHandler:
    def __init__(self, filename):
        self.filename = filename
        self.start_time = time.time()
        self.last_print_time = 0
        self.interval = 5

    @staticmethod
    def _fmt_t(seconds):
        """Format seconds as [H:]MM:SS without milliseconds."""
        m, s = divmod(int(seconds), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    def __call__(self, seek, total):
        if docker_status == 'Docker' or debug:
            current_time = time.time()
            if self.last_print_time == 0 or (current_time - self.last_print_time) >= self.interval:
                self.last_print_time = current_time

                pct = int((seek / total) * 100) if total > 0 else 0
                elapsed = current_time - self.start_time
                speed = seek / elapsed if elapsed > 0 else 0
                eta = (total - seek) / speed if speed > 0 else 0

                proc = len(task_queue.get_processing_tasks())
                queued = len(task_queue.get_queued_tasks())

                clean_name = (self.filename[:37] + '..') if len(self.filename) > 40 else self.filename

                logging.info(
                    f"[ {clean_name:<40}] {pct:>3}% | "
                    f"{int(seek):>5}/{int(total):<5}s "
                    f"[{self._fmt_t(elapsed):>5}<{self._fmt_t(eta):>5}, {speed:>5.2f}s/s] | "
                    f"Jobs: {proc} processing, {queued} queued"
                )
                
TIME_OFFSET = 5

# ============================================================================
# TRANSCRIPTION RESULT + SUBTITLE SEGMENTATION
# Replaces stable-ts WhisperResult, Segment, and regroup machinery.
# Segmenter ported from bazarr-openai-whisperbridge (Netflix-style guidelines).
# ============================================================================

def _consume_segments_with_progress(gen, info, display_name: str) -> list:
    """
    Drain a faster-whisper segment generator, logging progress through
    ProgressHandler (same format as main-branch: %, seek/total s, ETA,
    speed, queue status — throttled to once every 5 wall-clock seconds).

    Uses info.duration (original timeline) as the denominator so the
    percentage reflects the full audio position even when VAD is enabled.
    """
    progress = ProgressHandler(display_name)
    total = info.duration or 0.0
    segments = []
    for seg in gen:
        segments.append(seg)
        progress(seg.end, total)
    return segments

@dataclass
class TranscriptionResult:
    """Lightweight result container replacing stable-ts WhisperResult."""
    segments: list = field(default_factory=list)  # list of {"start", "end", "text"}
    language: str = ""
    quality: dict = None  # whisper.cpp only: per-job summary from _quality_report()
    model: str = ""       # set when the model isn't WHISPER_MODEL (Cohere Transcribe)
    engine: str = ""      # what produced this result: whispercpp, faster-whisper, cohere or mermeow
    raw_cues: int = 0     # cues the backend produced before filtering; segments empty with raw_cues > 0 means filtered out
    over_silence: bool = False  # whisper.cpp only: every cue the backend produced sat on silent audio
    no_voice: bool = False      # whisper.cpp only: every cue was removed and Silero heard no speech in the whole file

_SENTENCE_END     = re.compile(r'[.!?][\'")\]]*$')
_ABBREV           = re.compile(r'^(?:Mr|Mrs|Ms|Dr|Prof|St|Ave|vs|etc|Jr|Sr|Lt|Sgt|Cpl|Pfc|Pvt|Cpt|Col|Gen|Adm|Rev|Hon|Gov|Sen|Rep|Pres|Mt|Ft|Dept|Assoc|Corp|Inc|Ltd|Co|Bros|Blvd|Rd|Ln|Pkwy|Sq|Bldg|Apt|Ste|No|Vol|Fig|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.$', re.IGNORECASE)
_INITIAL          = re.compile(r'^[A-Z]\.$')
_SOFT_BREAK   = re.compile(r'[,;:]$')
_CONJUNCTIONS = frozenset({
    'and', 'but', 'or', 'so', 'yet', 'for', 'nor',
    'as', 'if', 'when', 'then', 'because', 'although',
})

def seconds_to_srt_timestamp(seconds: float) -> str:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        return "00:00:00,000"
    millis = max(0, int(round(seconds * 1000)))
    hours,  millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs,   millis = divmod(millis, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

_cue_logger = logging.getLogger(__name__)


def _cue_millis(seconds):
    """A cue time as the whole milliseconds the subtitle formats write: negative -> 0, not a number -> None."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
        return None
    return max(0, int(round(seconds * 1000)))


def timed_segments(segments: list) -> list:
    """The segments that make valid timed cues: real numbers, ending after they start once rounded to milliseconds.

    Zero-length, backwards, rounds-to-zero and NaN cues make some players and API clients reject the whole
    file, so they are dropped (with a warning) instead of written. A slightly negative start is kept as 0.
    """
    valid = []
    for seg in segments:
        start, end = _cue_millis(seg.get("start")), _cue_millis(seg.get("end"))
        if start is not None and end is not None and end > start:
            valid.append(seg)
    dropped = len(segments) - len(valid)
    if dropped:
        _cue_logger.warning("Dropped %d of %d subtitle cue(s) that did not end after they start", dropped, len(segments))
    return valid


def segments_to_srt(segments: list, filepath: str = None) -> str:
    """Serialise subtitle segment dicts to SRT.  Writes file if filepath given."""
    segments = timed_segments(segments)
    lines = []
    for i, seg in enumerate(segments, start=1):
        lines.append(
            f"{i}\n"
            f"{seconds_to_srt_timestamp(seg['start'])} --> {seconds_to_srt_timestamp(seg['end'])}\n"
            f"{seg['text']}\n"
        )
    content = "\n".join(lines)
    if filepath:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
    return content

def format_transcription(result, fmt: str, task: str = "transcribe") -> str:
    """Render a TranscriptionResult in an /asr or OpenAI output format.

    /asr (whisper-asr-webservice compatible): srt, vtt, txt, tsv, json.
    OpenAI: json ({"text"} only), text, srt, vtt, verbose_json.
    """
    segments = result.segments
    if fmt in ("vtt", "tsv", "asr_json", "verbose_json"):
        segments = timed_segments(segments)   # srt is checked in segments_to_srt
    full_text = " ".join(seg["text"].replace("\n", " ") for seg in segments)
    if fmt == "vtt":
        cues = ["WEBVTT\n"]
        for seg in segments:
            start = seconds_to_srt_timestamp(seg["start"]).replace(",", ".")
            end = seconds_to_srt_timestamp(seg["end"]).replace(",", ".")
            cues.append(f"{start} --> {end}\n{seg['text']}\n")
        return "\n".join(cues)
    if fmt in ("txt", "text"):
        return "\n".join(seg["text"].replace("\n", " ") for seg in segments) + "\n" if fmt == "txt" else full_text
    if fmt == "tsv":
        rows = ["start\tend\ttext"]
        rows += [f"{_cue_millis(seg['start'])}\t{_cue_millis(seg['end'])}\t{seg['text'].replace(chr(10), ' ').replace(chr(9), ' ')}"
                 for seg in segments]
        return "\n".join(rows) + "\n"
    if fmt == "asr_json":
        return json.dumps({
            "text": full_text,
            "language": result.language,
            "segments": [{"id": i, "start": round(max(0.0, seg["start"]), 3), "end": round(max(0.0, seg["end"]), 3), "text": seg["text"]}
                         for i, seg in enumerate(segments)],
        })
    if fmt == "json":
        return json.dumps({"text": full_text})
    if fmt == "verbose_json":
        lang = LanguageCode.from_string(result.language)
        return json.dumps({
            "task": task,
            # OpenAI (and subgen main) report the language name in lowercase, e.g. "english"
            "language": lang.to_name().lower() if lang != LanguageCode.NONE else (result.language or ""),
            "duration": round(max(0.0, segments[-1]["end"]), 3) if segments else 0.0,
            "text": full_text,
            "segments": [{"id": i, "seek": 0, "start": round(max(0.0, seg["start"]), 3), "end": round(max(0.0, seg["end"]), 3),
                          "text": seg["text"], "tokens": [], "temperature": 0.0, "avg_logprob": 0.0,
                          "compression_ratio": 1.0, "no_speech_prob": 0.0}
                         for i, seg in enumerate(segments)],
        })
    return segments_to_srt(segments)


_ASR_MEDIA_TYPES = {"json": "application/json", "vtt": "text/vtt", "srt": "text/plain", "txt": "text/plain",
                    "tsv": "text/tab-separated-values"}


def _find_line_split(words: list) -> int:
    texts = [w["word"] for w in words]
    n = len(texts)
    best_idx, best_score = max(1, n // 2), float("inf")
    for i in range(1, n):
        line1 = " ".join(texts[:i])
        line2 = " ".join(texts[i:])
        if len(line1) > max_line_length or len(line2) > max_line_length:
            continue
        balance      = abs(len(line1) - len(line2))
        punct_bonus  = -20 if _SENTENCE_END.search(texts[i - 1]) else \
                       -10 if _SOFT_BREAK.search(texts[i - 1]) else 0
        conj_penalty =  6 if texts[i].lower().rstrip(".,!?;:") in _CONJUNCTIONS else 0
        score = balance + punct_bonus + conj_penalty
        if score < best_score:
            best_score, best_idx = score, i
    return best_idx

def _join(words: list) -> str:
    return " ".join(w["word"] for w in words)

def _fits_two_lines(words: list) -> bool:
    """True if the words fit in at most two lines of max_line_length.

    Fills the first line greedily; that leaves the shortest possible second line,
    so if this fails no split works."""
    if len(_join(words)) <= max_line_length:
        return True
    length, i = -1, 0
    while i < len(words) and length + 1 + len(words[i]["word"]) <= max_line_length:
        length += 1 + len(words[i]["word"])
        i += 1
    return i > 0 and len(_join(words[i:])) <= max_line_length

def _format_subtitle(words: list) -> dict:
    text  = _join(words)
    start = words[0]["start"]
    end   = min(words[-1]["end"], start + max_segment_secs)
    if len(text) > max_line_length and len(words) >= 2:
        idx  = _find_line_split(words)
        text = f"{_join(words[:idx])}\n{_join(words[idx:])}"
    seg = {"start": start, "end": end, "text": text}
    ps = [w["p"] for w in words if "p" in w]
    if ps:
        seg["p"] = sum(ps) / len(ps)  # mean word confidence (whisper.cpp), used by the hallucination checks
    return seg

_DANGLING = frozenset({'i', 'a', 'an', 'the', 'to', 'of', 'in', 'on', 'at', 'by',
                       'and', 'but', 'or', 'so', 'yet', 'for', 'nor'})
_MERGE_GAP_SECS = 1.0   # never pack text across a pause longer than this into one cue
_MIN_CUE_SECS   = 1.0   # extend shorter cues (into the following silence) when possible
_MAX_CPS        = 20.0  # extend cues read faster than this, if the next cue allows

def _is_sentence_end(word: str) -> bool:
    return bool(_SENTENCE_END.search(word)) and not _ABBREV.match(word) and not _INITIAL.match(word)

def _bare(word: str) -> str:
    return word.lower().rstrip(".,!?;:")

def _split_units(words: list) -> list:
    """Split words into units at sentence ends and at pauses (gap_split_secs).

    A pause doesn't split inside parentheses or right after a dangling word
    ("the", "to", single letters)."""
    units, cur = [], []
    for w in words:
        if cur and (w["start"] - cur[-1]["end"]) >= gap_split_secs:
            text, last = _join(cur), _bare(cur[-1]["word"])
            if text.count("(") <= text.count(")") and last not in _DANGLING and len(last) > 1:
                units.append(cur)
                cur = []
        cur.append(w)
        if _is_sentence_end(w["word"]):
            units.append(cur)
            cur = []
    if cur:
        units.append(cur)
    return units

def _fits_cue(words: list) -> bool:
    return _fits_two_lines(words) and (words[-1]["end"] - words[0]["start"]) <= max_segment_secs

def _split_long_unit(unit: list) -> list:
    """Cut a unit that doesn't fit one cue into pieces that do.

    Scores every way of cutting the whole unit and keeps the cheapest: few pieces,
    cuts after a comma/semicolon (or before a conjunction), no piece ending on a
    dangling word ("the", "to", ...) and no tiny leftover pieces."""
    n = len(unit)
    if _fits_cue(unit):
        return [unit]

    def cut_cost(i: int, j: int) -> float:
        piece = unit[i:j]
        cost = 10.0                                   # every extra cue costs something
        last_word = piece[-1]["word"]
        if (len(_join(piece)) < max_line_length // 3 and not _SOFT_BREAK.search(last_word)
                and not _is_sentence_end(last_word)):
            cost += 12                                # stray fragment (not a natural phrase like "Oh, Nina,")
        if j < n:                                     # quality of the cut after this piece
            last = piece[-1]["word"]
            if _SOFT_BREAK.search(last):
                pass
            elif _bare(unit[j]["word"]) in _CONJUNCTIONS:
                cost += 3
            else:
                cost += 8
            if _bare(last) in _DANGLING:
                cost += 15
        return cost

    best = [0.0] + [float("inf")] * n   # best[j] = cheapest way to cut unit[:j]
    back = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            if not _fits_cue(unit[i:j]):
                if j - i > 1:
                    break                 # longer pieces ending at j won't fit either
            c = best[i] + cut_cost(i, j)
            if c < best[j]:
                best[j], back[j] = c, i
    pieces, j = [], n
    while j > 0:
        pieces.append(unit[back[j]:j])
        j = back[j]
    return pieces[::-1]

def _sentence_count(words: list) -> int:
    return sum(1 for w in words if _is_sentence_end(w["word"]))

def _can_merge(cur: list, piece: list) -> bool:
    """Whether piece can join the cue being built (cur) without breaking the rules."""
    if not _fits_cue(cur + piece):
        return False
    if _sentence_count(cur + piece) > 2:
        return False  # one or two sentences per cue, like professional subtitles
    ends_sentence = _is_sentence_end(cur[-1]["word"])
    if ends_sentence and not _is_sentence_end(piece[-1]["word"]):
        return False  # don't start a sentence at the end of a cue and finish it in the next one
    gap = piece[0]["start"] - cur[-1]["end"]
    fragment = not ends_sentence and not _SOFT_BREAK.search(cur[-1]["word"])
    limit = _MERGE_GAP_SECS * (2 if fragment and len(_join(cur)) < max_line_length // 2 else 1)
    return gap <= limit

def _extend_short_cues(segments: list) -> None:
    """Keep very short or fast cues on screen longer, without overlapping the next cue."""
    for i, seg in enumerate(segments):
        chars = len(seg["text"].replace("\n", ""))
        target = max(_MIN_CUE_SECS, chars / _MAX_CPS)
        limit = segments[i + 1]["start"] if i + 1 < len(segments) else seg["start"] + target
        new_end = min(seg["start"] + target, limit, seg["start"] + max_segment_secs)
        if new_end > seg["end"]:
            seg["end"] = new_end

# Whisper hallucination filter (HALLUCINATION_FILTER, on by default).
# Over music or non-speech Whisper can loop one phrase ("I'm sorry, I can't help it." 16 times in
# 30 s) or emit credits from its training subtitles ("Transcription by CastingWords").
_REPEAT_MIN_WORDS  = 3    # shorter phrases ("No! No! No!") are often real speech, never collapsed
_REPEAT_MIN_CHARS  = 8    # the same in Chinese and Japanese, where each "word" is about one character
_REPEAT_MAX_WORDS  = 25
_REPEAT_MIN_COPIES = 3    # a phrase said twice is left alone
_REPEAT_MAX_GAP    = 2.0  # copies must follow each other without a real pause (seconds)
# Matched against the whole cue (lowercase, punctuation removed), never a part of it.
_CREDIT_PATTERNS = [re.compile(p) for p in (
    r'(?:transcription|transcribed|subtitles|captions?) by castingwords(?: com)?',
    r'.{0,50}\bamara ?org\b.{0,20}',
    r'(?:sub(?:title)?s|captions?) by .{1,40}',
    r'thanks? (?:you )?for watching',
    r'please (?:like and )?subscribe.{0,40}',
    r'untertitel (?:im auftrag des zdf|der amara|von)\b.{0,40}',
    # seen on the P4 over music and noise: "Transcription by ESO", "For more information visit www.fema.org"
    r'(?:transcription|transcribed|translation|translated|captioning|captioned) by .{1,40}',
    r'.{0,40}\bwww [a-z0-9-]+(?: [a-z0-9-]+)? (?:com|org|net|gov|edu|co uk)\b.{0,40}',
    r'(?:for more information,? )?(?:please )?visit (?:us at |our website at )?[a-z0-9-]+ (?:com|org|net|gov)\b.{0,30}',
)]
# Phrases Whisper invents over music or noise but people also say. Only dropped with another signal:
# the cue has no detected speech under it, or Whisper itself was unsure (low word confidence).
_SUSPECT_PATTERNS = [re.compile(p) for p in (
    r'(?:thank you|thanks)(?: (?:so|very) much)?(?: (?:for watching|everyone|guys))?',
    r'you', r'bye(?: bye)?', r'oh', r'hmm+', r'mm+ hmm',
    r'(?:we ll|well) be (?:right )?back', r'to be continued',
    r'(?:(?:dramatic|upbeat|soft|gentle|suspenseful|tense|ominous|sad|cheerful|eerie|intense|mellow) )?music(?: (?:playing|continues|swells|fades))?',
    r'(?:applause|laughter|laughing|crickets(?: chirping)?|silence|throwing(?: throwing)*|sighs|gasps)',
)]


def _norm_word(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def _collapse_repeated_phrases(words: list, min_words: int = _REPEAT_MIN_WORDS) -> tuple:
    """Keep the first copy of a phrase repeated back to back 3+ times. Returns (words, phrases_removed)."""
    norm = [_norm_word(w["word"]) for w in words]
    out, removed, i, n = [], 0, 0, len(words)
    while i < n:
        best_p, best_k = 0, 1
        for p in range(min_words, min(_REPEAT_MAX_WORDS, (n - i) // _REPEAT_MIN_COPIES) + 1):
            phrase = norm[i:i + p]
            if not all(phrase):
                continue
            k = 1
            while (i + (k + 1) * p <= n and norm[i + k * p:i + (k + 1) * p] == phrase
                   and words[i + k * p]["start"] - words[i + k * p - 1]["end"] <= _REPEAT_MAX_GAP):
                k += 1
            if k >= _REPEAT_MIN_COPIES and k * p > best_k * best_p:
                best_p, best_k = p, k
        if best_p:
            out.extend(words[i:i + best_p])
            removed += best_k - 1
            i += best_p * best_k
        else:
            out.append(words[i])
            i += 1
    return out, removed


def _is_credit(text: str) -> bool:
    t = " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
    return any(p.fullmatch(t) for p in _CREDIT_PATTERNS)


def _drop_credit_cues(segments: list) -> tuple:
    """Drop cues that are only a known invented credit, also when it is split over two cues."""
    keep, removed, i = [], 0, 0
    while i < len(segments):
        if _is_credit(segments[i]["text"]):
            removed, i = removed + 1, i + 1
        elif (i + 1 < len(segments) and len(segments[i]["text"].split()) <= 3
              and not _is_credit(segments[i + 1]["text"])
              and _is_credit(segments[i]["text"] + " " + segments[i + 1]["text"])):
            removed, i = removed + 2, i + 2
        else:
            keep.append(segments[i])
            i += 1
    return keep, removed


def _is_suspect(text: str) -> bool:
    t = " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
    if not t:
        return bool(text.strip())  # only symbols, e.g. "♪ ♪"
    return any(p.fullmatch(t) for p in _SUSPECT_PATTERNS)


# Loop check: a raw whisper.cpp segment whose text compresses this well is a phrase repeating itself
# ("I didn't know what I was going to do" x4), the same test OpenAI's Whisper uses to reject a window.
# It also catches loops broken by pauses, which the back-to-back phrase rule (_collapse_repeated_phrases) misses.
_LOOP_COMPRESSION = 2.4
_LOOP_MIN_CHARS   = 40


def _compression_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / max(1, len(zlib.compress(b)))


def _drop_loop_segments(transcription: list) -> tuple:
    """Remove whisper.cpp segments whose text is a loop. Returns (segments, removed)."""
    kept = [seg for seg in transcription
            if not (len(seg.get('text', '').strip()) >= _LOOP_MIN_CHARS
                    and _compression_ratio(seg.get('text', '').strip()) > _LOOP_COMPRESSION)]
    return kept, len(transcription) - len(kept)


# Speech check: cues with no speech under them (Silero VAD) are dropped when Whisper was also unsure
# of them, or when they are a phrase it typically invents. Music-only stretches are where Whisper
# makes things up; Silero ignores most instrumental music.
_SPEECH_PAD_SECS  = 0.3    # cue/speech overlap tolerance
_NOSPEECH_MAX_P   = 0.60   # mean word confidence below this, with no speech, drops the cue
_SUSPECT_MAX_P    = 0.50   # a suspect phrase is dropped below this confidence even over speech


def _speech_overlap(start: float, end: float, speech: list) -> float:
    """Seconds of detected speech within [start, end] (padded)."""
    lo, hi = start - _SPEECH_PAD_SECS, end + _SPEECH_PAD_SECS
    return sum(max(0.0, min(hi, e) - max(lo, s)) for s, e in speech if e > lo and s < hi)


def _drop_unsupported_cues(segments: list, speech: list) -> tuple:
    """Drop cues that only Whisper heard. speech: [(start, end)] from Silero VAD. Returns (segments, removed)."""
    kept = []
    for seg in segments:
        p = seg.get("p")
        no_speech = _speech_overlap(seg["start"], seg["end"], speech) <= 0
        suspect = _is_suspect(seg["text"])
        if (no_speech and (suspect or (p is not None and p < _NOSPEECH_MAX_P))) or \
           (suspect and p is not None and p < _SUSPECT_MAX_P):
            logging.debug(f"Dropped unsupported cue at {seg['start']:.1f}s (p={p}, speech={not no_speech}): {seg['text']!r}")
            continue
        kept.append(seg)
    return kept, len(segments) - len(kept)


def _quality_report(segments: list, duration: float, removed: dict, display_name: str = "") -> dict:
    """Summarize a finished job and log a warning when the result looks wrong."""
    words = sum(len(s["text"].split()) for s in segments)
    ps = [s["p"] for s in segments if "p" in s]
    minutes = max(duration, 1.0) / 60
    q = {"cues": len(segments), "words": words, "words_per_min": round(words / minutes, 1),
         "mean_p": round(sum(ps) / len(ps), 3) if ps else None,
         "low_conf_cues": sum(p < 0.5 for p in ps), "removed": {k: v for k, v in removed.items() if v}}
    flags = []
    if duration >= 120 and not segments:
        flags.append("no subtitles")
    elif duration >= 600 and q["words_per_min"] < 10:
        flags.append(f"very few words ({q['words_per_min']}/min)")
    if q["mean_p"] is not None and q["mean_p"] < 0.55:
        flags.append(f"low confidence (mean {q['mean_p']})")
    if removed.get("loops", 0) >= 5:
        flags.append(f"{removed['loops']} looping passages removed")
    q["flags"] = flags
    where = f" for {display_name}" if display_name else ""
    removed_txt = ", ".join(f"{v} {k}" for k, v in q["removed"].items()) or "nothing"
    logging.info(f"Quality{where}: {q['cues']} cues, {q['words_per_min']} words/min, mean confidence "
                 f"{q['mean_p'] if q['mean_p'] is not None else 'n/a'}, removed {removed_txt}")
    if flags:
        logging.warning(f"Check the subtitles{where}: {'; '.join(flags)} (wrong language, music-only audio, or a bad file)")
    return q


def _log_hallucinations(repeats: int, credits: int, display_name: str) -> None:
    if repeats or credits:
        parts = ([f"{repeats} repeated phrase(s)"] if repeats else []) + ([f"{credits} credit cue(s)"] if credits else [])
        where = f" in {display_name}" if display_name else ""
        logging.info(f"Removed {' and '.join(parts)}{where} (Whisper hallucinations; HALLUCINATION_FILTER=False keeps them)")


def split_segments(words: list, display_name: str = "", language: str = "") -> list:
    """Convert flat word list → subtitle segment dicts (Netflix-style guidelines).

    1. Split into units at sentence ends and pauses.
    2. Cut units too long for one cue (two lines of max_line_length, max_segment_secs).
    3. Pack consecutive pieces into cues while they fit, so short sentences share a
       two-line cue and stray fragments join their sentence.
    4. Extend cues that would flash by too quickly.
    With HALLUCINATION_FILTER, phrases looped 3+ times keep one copy and invented credits are dropped.
    language is the language of the text: Chinese and Japanese are written without spaces."""
    if not words:
        return []
    unspaced = language in _UNSPACED_LANGUAGES
    repeats = credits = 0
    if hallucination_filter:
        words, repeats = _collapse_repeated_phrases(words, _REPEAT_MIN_CHARS if unspaced else _REPEAT_MIN_WORDS)
    if unspaced:
        segments = _split_unspaced(words)
    else:
        cues, cur = [], []
        for unit in _split_units(words):
            for piece in _split_long_unit(unit):
                if cur and _can_merge(cur, piece):
                    cur = cur + piece
                else:
                    if cur:
                        cues.append(cur)
                    cur = list(piece)
        if cur:
            cues.append(cur)
        segments = [_format_subtitle(c) for c in cues]
    if hallucination_filter:
        segments, credits = _drop_credit_cues(segments)
    _log_hallucinations(repeats, credits, display_name)
    _extend_short_cues(segments)
    return segments

def extract_words(fw_segments: list) -> list:
    """Flatten faster-whisper segments into word dicts for split_segments()."""
    words = []
    for seg in fw_segments:
        if seg.words:
            for w in seg.words:
                words.append({"word": w.word.strip(), "start": w.start, "end": w.end, "space": w.word[:1] == " "})
        else:
            # No word timestamps — treat segment as single unit
            words.append({"word": seg.text.strip(), "start": seg.start, "end": seg.end})
    return words

def wav_bytes_to_numpy(audio_bytes: bytes) -> np.ndarray:
    """Convert WAV bytes (16 kHz PCM s16le) → float32 numpy array for faster-whisper."""
    try:
        with wave.open(io.BytesIO(audio_bytes)) as wf:
            frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        return frames.astype(np.float32) / 32768.0
    except Exception:
        return np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

# Kwargs that are stable-ts-specific and must not be forwarded to faster-whisper
_STABLE_TS_KWARGS = frozenset({'regroup', 'input_sr', 'progress_callback'})

def appendLine(result):
    if append and result.segments:
        last = result.segments[-1]
        date_time_str = datetime.now().strftime("%d %b %Y - %H:%M:%S")
        result.segments.append({
            "start": last["start"] + TIME_OFFSET,
            "end":   last["end"]   + TIME_OFFSET,
            "text":  f"Transcribed by whisperAI with {transcribe_backend} ({result.model or whisper_model}) on {date_time_str}",
        })

@app.get("/plex")
@app.get("/webhook")
@app.get("/jellyfin")
@app.get("/asr")
@app.get("/emby")
@app.get("/detect-language")
@app.get("/tautulli")
def handle_get_request(request: Request):
    return {"You accessed this request incorrectly via a GET request. See https://github.com/McCloudS/subgen for proper configuration"}

@app.get("/")
def webui():
    return {"The webui for configuration was removed on 1 October 2024, please configure via environment variables or in your Docker settings. "}

@app.get("/status")
def status():
    if transcribe_backend == 'whispercpp':
        return {"version": f"Subgen {subgen_version}, whisper.cpp ({docker_status})", "queue": task_queue.counts()}
    import faster_whisper
    return {"version": f"Subgen {subgen_version}, faster-whisper {faster_whisper.__version__} ({docker_status})",
            "queue": task_queue.counts()}

@app.post("/tautulli")
def receive_tautulli_webhook(
        source: Union[str, None] = Header(None),
        event: str = Body(None),
        file: str = Body(None),
):
    if source == "Tautulli":
        logging.debug(f"Tautulli event detected is: {event}")
        if((event == "added" and procaddedmedia) or (event == "played" and procmediaonplay)):
            fullpath = file
            logging.debug(f"Full file path: {fullpath}")

            gen_subtitles_queue(path_mapping(fullpath), transcribe_or_translate, playback=event == "played")
    else:
        return {
            "message": "This doesn't appear to be a properly configured Tautulli webhook, please review the instructions again!"}

    return ""

@app.post("/plex")
def receive_plex_webhook(
        user_agent: Union[str] = Header(None),
        payload: Union[str] = Form(),
):
    try:
        plex_json = json.loads(payload)
        if "PlexMediaServer" not in user_agent:
            return {"message": "This doesn't appear to be a properly configured Plex webhook, please review the instructions again"}

        event = plex_json["event"]
        logging.debug(f"Plex event detected is: {event}")

        if (event == "library.new" and procaddedmedia) or (event == "media.play" and procmediaonplay):
            rating_key = plex_json['Metadata']['ratingKey']
            fullpath = get_plex_file_name(rating_key, plexserver, plextoken)
            logging.debug(f"Full file path: {fullpath}")

            # Queue the current item with its specific ID for refreshing
            gen_subtitles_queue(
                path_mapping(fullpath), 
                transcribe_or_translate, 
                playback=event == "media.play",
                plex_item_id=rating_key,
                plex_server=plexserver, 
                plex_token=plextoken
            )
            
            # Note: refresh_plex_metadata is removed here; it is now handled by the worker thread.

            if queue_next_episode:
                next_key = get_next_plex_episode(plex_json['Metadata']['ratingKey'], stay_in_season=False)
                if next_key:
                    next_file = get_plex_file_name(next_key, plexserver, plextoken)
                    gen_subtitles_queue(
                        path_mapping(next_file), 
                        transcribe_or_translate,
                        plex_item_id=next_key, # Pass the NEXT ID so it refreshes when done
                        plex_server=plexserver,
                        plex_token=plextoken
                    )

            if queue_series or queue_season:
                current_rating_key = plex_json['Metadata']['ratingKey']
                stay_in_season = queue_season # Determine if we're staying in the season or not

                while current_rating_key is not None:
                    try:
                        # Queue the current episode
                        file_path = path_mapping(get_plex_file_name(current_rating_key, plexserver, plextoken))
                        
                        gen_subtitles_queue(
                            file_path, 
                            transcribe_or_translate,
                            plex_item_id=current_rating_key, # Pass the specific loop ID for refreshing
                            plex_server=plexserver,
                            plex_token=plextoken
                        )
                        
                        logging.debug(f"Queued episode with ratingKey {current_rating_key}")

                        # Get the next episode
                        next_episode_rating_key = get_next_plex_episode(current_rating_key, stay_in_season=stay_in_season)
                        if next_episode_rating_key is None:
                            break # Exit the loop if no next episode
                        current_rating_key = next_episode_rating_key

                    except Exception as e:
                        logging.error(f"Error processing episode with ratingKey {current_rating_key} or reached end of series: {e}")
                        break # Stop processing on error

                logging.info("All episodes in the series (or season) have been queued.")

    except Exception as e:
        logging.error(f"Failed to process Plex webhook: {e}")

    return ""
 
@app.post("/jellyfin")
def receive_jellyfin_webhook(
        user_agent: str = Header(None),
        NotificationType: str = Body(None),
        file: str = Body(None),
        ItemId: str = Body(None),
):
    if "Jellyfin-Server" in user_agent:
        logging.debug(f"Jellyfin event detected is: {NotificationType}")
        logging.debug(f"itemid is: {ItemId}")

        if (NotificationType == "ItemAdded" and procaddedmedia) or (NotificationType == "PlaybackStart" and procmediaonplay):
            for item_id, fullpath in get_jellyfin_webhook_files(ItemId, jellyfinserver, jellyfintoken):
                logging.debug(f"Full file path: {fullpath}")
                gen_subtitles_queue(
                    path_mapping(fullpath),
                    transcribe_or_translate,
                    playback=NotificationType == "PlaybackStart" and item_id == ItemId,
                    jellyfin_item_id=item_id,
                    jellyfin_server=jellyfinserver,
                    jellyfin_token=jellyfintoken
                )
    else:
        return {
            "message": "This doesn't appear to be a properly configured Jellyfin webhook, please review the instructions again!"}

    return ""

@app.post("/emby")
def receive_emby_webhook(
        user_agent: Union[str, None] = Header(None),
        data: Union[str, None] = Form(None),
):
    if not data:
        return ""

    data_dict = json.loads(data)
    event = data_dict['Event']
    logging.debug("Emby event detected is: " + event)

    # Check if it's a notification test event
    if event == "system.notificationtest":
        logging.info("Emby test message received!")
        return {"message": "Notification test received successfully!"}

    if (event == "library.new" and procaddedmedia) or (event == "playback.start" and procmediaonplay):
        fullpath = data_dict['Item']['Path']
        logging.debug(f"Full file path: {fullpath}")
        gen_subtitles_queue(path_mapping(fullpath), transcribe_or_translate, playback=event == "playback.start")

    return ""
    
@app.post("/batch")
def batch(
        directory: str = Query(...),
        forceLanguage: Union[str, None] = Query(default=None)
):
    return transcribe_existing(directory, LanguageCode.from_string(forceLanguage))

# ============================================================================
# REFACTORED /ASR ENDPOINT WITH HASH-BASED DEDUPLICATION AND BLOCKING
# ============================================================================

@app.post("/asr")
async def asr(
    task: Union[str, None] = Query(default="transcribe", json_schema_extra={"enum": ["transcribe", "translate"]}),
    language: Union[str, None] = Query(default=None),
    video_file: Union[str, None] = Query(default=None),
    initial_prompt: Union[str, None] = Query(default=None),
    audio_file: UploadFile = File(...),
    encode: bool = Query(default=True, description="Encode audio first through ffmpeg"),
    output: Union[str, None] = Query(default="srt", json_schema_extra={"enum": ["txt", "vtt", "srt", "tsv", "json"]}),
    word_timestamps: bool = Query(default=False, description="Word-level timestamps"),
):
    """
    ASR endpoint that uses audio content hash for deduplication. 
    BLOCKS until processing is complete, then returns the result.
    
    If identical audio + task + language is already being processed,
    waits for that task to complete and returns the same result.
    """
    task_id = None
    task_result = None
    
    try:
        # Unknown values are tolerated rather than rejected (main returned an error for an unknown task).
        if task not in ("transcribe", "translate"):
            logging.warning(f"ASR: unknown task '{task}', transcribing")
            task = "transcribe"
        if output not in _ASR_MEDIA_TYPES:
            logging.warning(f"ASR: unknown output '{output}', returning srt")
            output = "srt"
        logging.info(
            f"ASR {task.capitalize()} received for file '{video_file}'" 
            if video_file 
            else f"ASR {task.capitalize()} received"
        )
        
        # Read audio file content into memory
        file_content = await audio_file.read()
        
        if not file_content:
            await audio_file.close()
            return {
                "status": "error",
                "message": "Audio file is empty"
            }
        
        # Generate deterministic hash from audio (and optionally task/language)
        audio_hash = generate_audio_hash(file_content, task, language)
        
        # FIX: Use video file path if available to match TRANSCRIBE tasks
        if video_file:
            task_id = path_mapping(video_file)
            logging.debug(f"Using mapped video file path as task ID for ASR request: {task_id}")
        else:
            task_id = f"asr-{audio_hash}"
            logging.debug(f"Generated audio hash: {audio_hash} for ASR request")
        
        # Handle forced language
        final_language = language
        if force_detected_language_to: 
            final_language = force_detected_language_to.to_iso_639_1()
            logging.info(f"Forcing detected language to {force_detected_language_to}")
        
        # Create result container for this task
        task_result = _join_result(task_id)
        
        # Queue the ASR task
        asr_task_data = {
            'path': task_id, # DeduplicatedQueue uses this for dedup
            'type': 'asr',
            'task': task,
            'language': final_language,
            'video_file': video_file,
            'initial_prompt': initial_prompt,
            'audio_content': file_content,
            'encode': encode,
            'output': output,
            'word_timestamps': word_timestamps,
        }
        
        # Try to queue (returns False if already queued/processing)
        if task_queue.put(asr_task_data):
            logging.info(f"ASR task {task_id} queued")
        else:
            logging.info(f"ASR task {task_id} already queued/processing - waiting for result")
        
        # EVENT LOOP BLOCK FIX: Use asyncio.to_thread so FastAPI can still respond to /status
        if await asyncio.to_thread(_wait_for_result, task_result, asr_task_data, asr_timeout):
            if task_result.error:
                logging.error(f"ASR task {task_id} failed: {task_result.error}")
                return {
                    "status": "error",
                    "task_id": task_id,
                    "message": f"ASR processing failed: {task_result.error}"
                }
            else:
                logging.info(f"ASR task {task_id} completed")
                return StreamingResponse(
                    iter([format_transcription(task_result.result, "asr_json" if output == "json" else output, task)]),
                    media_type=_ASR_MEDIA_TYPES[output],
                    headers={'Source': f'{task.capitalize()}d using {transcribe_backend} from Subgen!'}
                )
        else:
            logging.error(f"ASR task {task_id} timed out")
            return {
                "status": "timeout",
                "task_id": task_id,
                "message": f"ASR processing timed out after {asr_timeout} seconds"
            }

    except Exception as e:
        logging.error(f"Error in ASR endpoint: {e}", exc_info=True)
        return {"status": "error", "message": f"Error: {str(e)}"}
    finally:
        await audio_file.close()
        if task_result is not None:
            _leave_result(task_id, task_result)

_OPENAI_MEDIA_TYPES = {
    "json": "application/json",
    "verbose_json": "application/json",
    "text": "text/plain",
    "srt": "text/plain",
    "vtt": "text/vtt",
}


@app.post("/v1/audio/transcriptions")
async def openai_transcriptions(
    file: UploadFile = File(...),
    model: str = Form(default="whisper-1"),
    language: Union[str, None] = Form(default=None),
    prompt: Union[str, None] = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
):
    """OpenAI-compatible transcription endpoint (/v1/audio/transcriptions)."""
    task_id = None
    task_result = None
    valid_formats = {"json", "text", "srt", "vtt", "verbose_json"}
    if response_format not in valid_formats:
        return {"error": f"response_format must be one of {sorted(valid_formats)}"}

    try:
        file_content = await file.read()
        if not file_content:
            return {"error": "Audio file is empty"}

        audio_hash = generate_audio_hash(file_content, "transcribe", language)
        task_id = f"oai-{audio_hash}"

        final_language = language
        if force_detected_language_to:
            final_language = force_detected_language_to.to_iso_639_1()

        task_result = _join_result(task_id)

        asr_task_data = {
            'path': task_id,
            'type': 'asr',
            'task': 'transcribe',
            'language': final_language,
            'video_file': None,
            'initial_prompt': prompt,
            'audio_content': file_content,
            'encode': True,
            'word_timestamps': response_format == 'verbose_json',
        }

        if task_queue.put(asr_task_data):
            logging.info(f"OpenAI transcription task {task_id} queued")
        else:
            logging.info(f"OpenAI transcription task {task_id} already queued/processing - waiting")

        if await asyncio.to_thread(_wait_for_result, task_result, asr_task_data, asr_timeout):
            if task_result.error:
                return {"error": task_result.error}
            return StreamingResponse(
                iter([format_transcription(task_result.result, response_format, "transcribe")]),
                media_type=_OPENAI_MEDIA_TYPES.get(response_format, "text/plain"),
            )
        else:
            return {"error": f"Transcription timed out after {asr_timeout} seconds"}

    except Exception as e:
        logging.error(f"Error in OpenAI transcriptions endpoint: {e}", exc_info=True)
        return {"error": str(e)}
    finally:
        await file.close()
        if task_result is not None:
            _leave_result(task_id, task_result)


@app.post("/v1/audio/translations")
async def openai_translations(
    file: UploadFile = File(...),
    model: str = Form(default="whisper-1"),
    prompt: Union[str, None] = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
):
    """OpenAI-compatible translation endpoint (/v1/audio/translations). Always translates to English."""
    task_id = None
    task_result = None
    valid_formats = {"json", "text", "srt", "vtt", "verbose_json"}
    if response_format not in valid_formats:
        return {"error": f"response_format must be one of {sorted(valid_formats)}"}

    try:
        file_content = await file.read()
        if not file_content:
            return {"error": "Audio file is empty"}

        audio_hash = generate_audio_hash(file_content, "translate", None)
        task_id = f"oai-{audio_hash}"

        task_result = _join_result(task_id)

        asr_task_data = {
            'path': task_id,
            'type': 'asr',
            'task': 'translate',
            'language': None,
            'video_file': None,
            'initial_prompt': prompt,
            'audio_content': file_content,
            'encode': True,
            'word_timestamps': response_format == 'verbose_json',
        }

        if task_queue.put(asr_task_data):
            logging.info(f"OpenAI translation task {task_id} queued")
        else:
            logging.info(f"OpenAI translation task {task_id} already queued/processing - waiting")

        if await asyncio.to_thread(_wait_for_result, task_result, asr_task_data, asr_timeout):
            if task_result.error:
                return {"error": task_result.error}
            return StreamingResponse(
                iter([format_transcription(task_result.result, response_format, "translate")]),
                media_type=_OPENAI_MEDIA_TYPES.get(response_format, "text/plain"),
            )
        else:
            return {"error": f"Translation timed out after {asr_timeout} seconds"}

    except Exception as e:
        logging.error(f"Error in OpenAI translations endpoint: {e}", exc_info=True)
        return {"error": str(e)}
    finally:
        await file.close()
        if task_result is not None:
            _leave_result(task_id, task_result)


# ============================================================================
# ASR WORKER FUNCTION
# ============================================================================

def get_audio_start_time(video_path: str) -> float:
    """
    Use ffprobe to detect the audio stream start_time offset from a video file.
    
    Some containers (especially Amazon WEB-DL) have audio streams that start
    later than the video stream. Bazarr compensates with adelay silence padding,
    but Whisper ignores digital silence, causing all timestamps to be early by
    the start_time offset.
    
    Returns the audio start_time in seconds, or 0.0 if not detectable.
    """
    if not video_path or not os.path.isfile(video_path):
        return 0.0
    
    try:
        result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
             '-show_entries', 'stream=start_time',
             '-of', 'json', video_path],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return 0.0
        
        data = json.loads(result.stdout)
        streams = data.get('streams')
        if isinstance(streams, list) and streams and isinstance(streams[0], dict):
            raw_start = streams[0].get('start_time', 0)
            if not isinstance(raw_start, bool) and raw_start is not None:
                start_time = float(raw_start)
                if math.isfinite(start_time) and start_time > 0.1:  # only apply for significant offsets
                    logging.info(f"Detected audio start_time offset: {start_time:.3f}s for {os.path.basename(video_path)}")
                    return start_time
    except (subprocess.TimeoutExpired, json.JSONDecodeError, ValueError, TypeError, OSError) as e:
        logging.debug(f"Could not detect audio start_time for {video_path}: {e}")
    
    return 0.0


def apply_timestamp_offset(result: TranscriptionResult, offset: float) -> None:
    """
    Shift all subtitle segment timestamps forward by the given offset.

    Used to compensate for audio containers where the audio stream begins
    after the video stream (e.g. Amazon WEB-DL files with ~4 s of silence
    prepended by Bazarr). Whisper ignores that silence, so its timestamps
    are 'offset' seconds early relative to the container.
    """
    if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(offset) or offset <= 0:
        return
    for seg in result.segments:
        if not isinstance(seg, dict):
            continue
        start, end = seg.get("start"), seg.get("end")
        if isinstance(start, (int, float)) and not isinstance(start, bool) and math.isfinite(start):
            seg["start"] = start + offset
        if isinstance(end, (int, float)) and not isinstance(end, bool) and math.isfinite(end):
            seg["end"] = end + offset
    logging.info(f"Applied +{offset:.3f}s timestamp offset to {len(result.segments)} segments")


def _mermeow_mode():
    return os.getenv("MERMEOW_MODE", "disabled").strip().lower()


def _mermeow_reserve(seconds, fingerprint):
    """Reserve before POST. A lost reply must not let another worker spend the same allowance."""
    hours = float(os.getenv("MERMEOW_MAX_HOURS_PER_MONTH", "20"))
    if not math.isfinite(hours) or hours <= 0 or seconds <= 0:
        return False
    path = os.getenv("MERMEOW_USAGE_DB") or os.path.join(model_location, "mermeow-usage.sqlite3")
    if path == ":memory:":
        return False
    month = time.strftime("%Y-%m", time.gmtime())
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS usage(month TEXT, fingerprint TEXT, seconds INTEGER, "
                   "PRIMARY KEY(month, fingerprint))")
        db.execute("DELETE FROM usage WHERE month < ?", (month,))
        used = db.execute("SELECT COALESCE(SUM(seconds),0) FROM usage WHERE month=?", (month,)).fetchone()[0]
        if used + seconds > hours * 3600:
            return False
        return db.execute("INSERT OR IGNORE INTO usage VALUES(?,?,?)", (month, fingerprint, seconds)).rowcount == 1


def _mermeow_pcm(wav):
    # ffmpeg pipe WAVs can have an unknown frame count. Measure actual PCM, never forward a container.
    with wave.open(io.BytesIO(wav), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM")
        return stream.readframes(len(wav) // 2)


def _mermeow_upload_pcm(content, encode):
    if not encode:
        return content
    with tempfile.NamedTemporaryFile(prefix="subgen_audio_") as tmp:
        tmp.write(content)
        tmp.flush()
        return _mermeow_pcm(_media_file_to_wav(tmp.name))


def _mermeow_request(audio, task, language):
    url = os.getenv("MERMEOW_URL", "").strip().rstrip("/")
    if not re.fullmatch(r"https://(?:www[.])?mermeow[.]com/t/sgh_[A-Za-z0-9_-]+", url):
        logging.warning("mermeow requires a personal HTTPS provider URL. Keeping this job local.")
        return None
    pcm = audio()
    if not pcm or len(pcm) % 2:
        return None
    params = {"task": task, "encode": "false", "output": "json"}
    if language:
        params["language"] = language
    digest = hashlib.sha256(pcm)
    digest.update(json.dumps(params, sort_keys=True).encode())
    if not _mermeow_reserve(math.ceil(len(pcm) / 32000), digest.hexdigest()):
        logging.info("mermeow budget exhausted or audio already submitted this month. Using local processing.")
        return None
    response = requests.post(url + "/asr", params=params, timeout=(10, 600), allow_redirects=False,
                             files={"audio_file": ("audio.raw", pcm, "application/octet-stream")})
    if response.status_code != 200:
        logging.warning("mermeow returned HTTP %s. No cloud retry.", response.status_code)
        return None
    body = response.json()
    segments = body["segments"]
    if not isinstance(segments, list) or not isinstance(body["language"], str):
        raise ValueError("Invalid transcription")
    for cue in segments:
        if not (isinstance(cue["text"], str) and math.isfinite(cue["end"]) and
                0 <= cue["start"] < cue["end"]):
            raise ValueError("Invalid subtitle cue")
    return TranscriptionResult(segments=segments, language=body["language"], raw_cues=len(segments), engine="mermeow")


def _route_transcription(local, audio, task, language, job):
    """Only inference errors trigger fallback. Never retry a paid job for a failed subtitle write."""
    mode = _mermeow_mode()
    if mode not in ("fallback", "overflow", "cloud", "playback"):
        return local()

    def remote():
        try:
            return _mermeow_request(audio, task, language)
        except Exception as exc:
            # HTTP exceptions can contain the account URL.
            logging.warning("mermeow unavailable (%s). No cloud retry.", type(exc).__name__)
            return None

    if mode == "fallback":
        try:
            return local()
        except Exception:
            result = remote()
            if result is None:
                raise
            return result
    if mode == "playback" and not job.get("playback"):
        return local()
    if mode == "overflow":
        try:
            threshold = int(os.getenv("MERMEOW_QUEUE_THRESHOLD", "10"))
            minutes = float(os.getenv("MERMEOW_MAX_WAIT_MINUTES", "15"))
            if threshold < 0 or not math.isfinite(minutes) or minutes < 0:
                return_local = True
            else:
                waited = time.time() - job.get("queued_at", time.time())
                return_local = task_queue.qsize() < threshold and (minutes == 0 or waited < minutes * 60)
        except ValueError:
            return_local = True
        if return_local:
            return local()
    result = remote()
    return result if result is not None else local()


_NO_TRANSLATION_MODEL = re.compile(r'turbo|distil', re.IGNORECASE)


def _check_translation_allowed(task: str, language: str) -> None:
    """Raise when TRANSCRIBE_OR_TRANSLATE=transcribe_only and this job would translate. English audio needs no translation."""
    if task == 'translate' and not allow_translation and (language or '').lower() != 'en':
        raise RuntimeError(f"translation is turned off (TRANSCRIBE_OR_TRANSLATE=transcribe_only); not translating '{language or 'unknown'}' audio")


def _check_model_can_translate(task: str, language: str) -> None:
    """Raise when the model can't translate this audio to English.

    Turbo and distilled models were trained on transcription only and ignore the translate task: they
    return text in the spoken language, or fragments of both. English audio needs no translation, and
    when the language isn't known yet, it may turn out to be English."""
    if task != 'translate' or (language or '').lower() == 'en':
        return
    name = os.path.basename(whisper_cpp_model) if transcribe_backend == 'whispercpp' and whisper_cpp_model else whisper_model
    if not _NO_TRANSLATION_MODEL.search(name):
        return
    if language:
        raise RuntimeError(f"{name} can't translate '{language}' audio to English; use a model that can, such as large-v3 or medium")
    logging.warning(f"{name} can't translate; audio that isn't English will come back in the spoken language")


def asr_task_worker(task_data: dict) -> None:
    """
    Worker function that processes ASR tasks from the queue. 
    Called by transcription_worker when task type is 'asr'.
    """
    result = None
    task_id = task_data.get('path', 'unknown')
    
    try:
        task = task_data['task']
        language = task_data['language']
        video_file = task_data.get('video_file')
        _initial_prompt = task_data.get('initial_prompt')
        file_content = task_data['audio_content']
        encode = task_data['encode']
        

        display_name = os.path.basename(video_file) if video_file else task_id

        _check_translation_allowed(task, language)

        # Detect audio start_time offset from source file (if accessible)
        audio_offset = get_audio_start_time(video_file) if video_file else 0.0

        def local():
            _check_model_can_translate(task, language)
            start_model()
            if transcribe_backend == 'whispercpp':
                audio = _audio_for_whispercpp(file_content, encode)
                result = _transcribe_whispercpp(audio, task, language or '', display_name)
            else:
                # Build faster-whisper kwargs; strip any stable-ts-specific keys from SUBGEN_KWARGS.
                # Merge so caller-supplied values win over the defaults (restores main-branch behaviour
                # where args.update(kwargs) meant user kwargs overrode defaults rather than colliding).
                fw_kwargs = {k: v for k, v in kwargs.items() if k not in _STABLE_TS_KWARGS}
                fw_call = {
                    "task": task,
                    "language": language or None,
                    "word_timestamps": True,
                    "vad_filter": vad_filter,
                    "condition_on_previous_text": False,
                    **fw_kwargs,
                }

                # Prepare audio: encoded bytes → BytesIO (in-memory); raw PCM → numpy float32
                if encode:
                    audio = io.BytesIO(file_content)
                else:
                    audio = np.frombuffer(file_content, np.int16).flatten().astype(np.float32) / 32768.0

                fw_segments_gen, info = model.transcribe(audio, **fw_call)
                fw_segments = _consume_segments_with_progress(fw_segments_gen, info, display_name)
                words = extract_words(fw_segments)
                result = TranscriptionResult(
                    segments=split_segments(words, display_name, 'en' if task == 'translate' else info.language),
                    language=info.language,
                )
            return result

        result = _route_transcription(
            local, lambda: _mermeow_upload_pcm(file_content, encode), task, language, task_data)

        # Apply audio start_time offset to compensate for container timing
        if audio_offset > 0:
            apply_timestamp_offset(result, audio_offset)

        appendLine(result)

        # Hand the transcription to the waiting request(s); each formats it as it asked.
        _publish_result(task_id, result)

    except Exception as e:
        logging.error(f"Error processing ASR (ID: {task_id}): {e}", exc_info=True)
        _publish_result(task_id, error=str(e))
    
    finally:
        delete_model()

def detect_start(total_secs, offset, length) -> float:
    """Where language detection starts. The offset (default 90 s) skips intro music, but a clip
    shorter than offset + length uses its last `length` seconds instead (or all of it from the
    start), so short uploads such as Bazarr samples still get detected."""
    offset = max(0, offset or 0)
    if total_secs is None or total_secs >= offset + length:
        return offset
    return max(0.0, total_secs - length)


def _pcm_window(content: bytes, offset, length) -> bytes:
    """The detection window of raw 16 kHz mono s16le PCM (offset and length in seconds)."""
    start = detect_start(len(content) / 32000, offset, length)
    first = int(start * 16000) * 2
    return content[first:first + int(length * 16000) * 2]


def _media_duration(path):
    """Duration in seconds from ffprobe, or None if it can't be read."""
    try:
        return float(ffmpeg.probe(path)["format"]["duration"])
    except Exception:
        return None


# ============================================================================
# REFACTORED /DETECT-LANGUAGE ENDPOINT WITH HASH-BASED DEDUPLICATION AND BLOCKING
# ============================================================================

@app.post("/detect-language")
async def detect_language(
    audio_file: UploadFile = File(...),
    encode: bool = Query(default=True),
    video_file: Union[str, None] = Query(default=None),
    detect_lang_length: int = Query(default=detect_language_length),
    detect_lang_offset: int = Query(default=detect_language_offset)
):
    global active_direct_tasks
    
    if force_detected_language_to: 
        await audio_file.close()
        return {"detected_language": force_detected_language_to.to_name(), "language_code": force_detected_language_to.to_iso_639_1()}
    
    task_started = False
    try:
        file_content = await audio_file.read()
        if not file_content:
            return {"detected_language": "Unknown", "language_code": "und", "status": "error"}
            
        logging.info("Immediate language detection (Queue Bypass)" + (f" for {video_file}" if video_file else ""))
        
        # Track that we are directly using the model outside the queue
        with active_direct_tasks_lock:
            active_direct_tasks += 1
        task_started = True
        
        # --- RUN IMMEDIATELY ---
        # EVENT LOOP BLOCK FIX: Offload heavy ops to background thread
        await asyncio.to_thread(start_model)
        
        if encode:
            audio_bytes = await asyncio.to_thread(
                extract_audio_segment_from_content,
                file_content,
                detect_lang_offset,
                detect_lang_length
            )
        else:
            audio_bytes = None

        # Offload the heavy AI inference to a background thread
        if transcribe_backend == 'whispercpp':
            if audio_bytes is None:
                audio_bytes = pcm16_to_wav_bytes(_pcm_window(file_content, detect_lang_offset, detect_lang_length))
            lang_code = await asyncio.to_thread(detect_language_whispercpp, audio_bytes)
        else:
            if audio_bytes is not None:
                audio_data = wav_bytes_to_numpy(audio_bytes)
            else:
                audio_data = np.frombuffer(_pcm_window(file_content, detect_lang_offset, detect_lang_length),
                                           np.int16).astype(np.float32) / 32768.0
            lang_code = _fw_language(await asyncio.to_thread(model.detect_language, audio_data))

        detected = LanguageCode.from_string(lang_code)
        
        logging.info(f"Detect Language Result: {detected.to_name()} ({detected.to_iso_639_1()})")
        
        return {
            "detected_language": detected.to_name(),
            "language_code": detected.to_iso_639_1()
        }

    except Exception as e: 
        logging.error(f"Error in API detect-language: {e}", exc_info=True)
        return {"detected_language": "Unknown", "language_code": "und", "status": "error"}
    finally: 
        await audio_file.close()
        # Decrement counter so delete_model() knows we are done
        if task_started:
            with active_direct_tasks_lock:
                active_direct_tasks -= 1
            delete_model() # Schedules VRAM cleanup if system is idle

# ============================================================================
# DETECT LANGUAGE WORKER FOR UPLOADED AUDIO
# ============================================================================

def detect_language_from_upload(task_data: dict) -> None:
    """
    Worker function that processes detect-language tasks from uploaded audio. 
    Sets the result in the result_container when complete.
    """
    detected_language = LanguageCode.NONE
    task_id = task_data.get('path', 'unknown')
    result_container = task_data.get('result_container')
    
    try:
        video_file = task_data.get('video_file')
        file_content = task_data['audio_content']
        encode = task_data['encode']
        detect_lang_length = task_data['detect_lang_length']
        detect_lang_offset = task_data['detect_lang_offset']
        
        logging.info(
            f"Detecting language for '{video_file}' ({detect_lang_length}s starting at {detect_lang_offset}s) - ID: {task_id}"
            if video_file
            else f"Detecting language ({detect_lang_length}s starting at {detect_lang_offset}s) - ID: {task_id}"
        )
        
        start_model()

        if transcribe_backend == 'whispercpp':
            if encode:
                wav = extract_audio_segment_from_content(file_content, detect_lang_offset, detect_lang_length)
            else:
                wav = pcm16_to_wav_bytes(_pcm_window(file_content, detect_lang_offset, detect_lang_length))
            lang_code = detect_language_whispercpp(wav)
        else:
            # Prepare audio as numpy float32 for detect_language
            if encode:
                audio_bytes = extract_audio_segment_from_content(
                    file_content,
                    detect_lang_offset,
                    detect_lang_length
                )
                audio = wav_bytes_to_numpy(audio_bytes)
            else:
                audio = np.frombuffer(_pcm_window(file_content, detect_lang_offset, detect_lang_length),
                                      np.int16).astype(np.float32) / 32768.0
            lang_code = _fw_language(model.detect_language(audio))
        detected_language = LanguageCode.from_string(lang_code)
        language_code = detected_language.to_iso_639_1()

        logging.info(f"Detected language: {detected_language.to_name()} ({language_code}) - ID: {task_id}")
        
        # Set the result for the blocking endpoint
        if result_container:
            result_container.set_result({
                "detected_language": detected_language.to_name(),
                "language_code": language_code
            })

    except Exception as e:
        logging.error(
            f"Error detecting language (ID: {task_id}) for '{task_data.get('video_file')}': {e}"
            if task_data.get('video_file')
            else f"Error detecting language (ID: {task_id}): {e}",
            exc_info=True
        )
        if result_container: 
            result_container.set_error(str(e))
    
    finally:
        delete_model()

# ============================================================================
# HELPER: Extract audio segment from in-memory content
# ============================================================================

def extract_audio_segment_from_content(audio_content: bytes, start_time: int, duration: int) -> bytes:
    """
    Extract a segment of audio from in-memory content using FFmpeg.
    
    Args:
        audio_content: Raw audio bytes
        start_time: Start time in seconds
        duration: Duration in seconds
        
    Returns:
        Audio bytes of the extracted segment
    """
    try: 
        # Read from a temp file, not stdin: from a pipe ffmpeg returned ~25 s of a 30 s
        # request, and MP4/MOV with the index at the end can't be decoded from a pipe at all.
        with tempfile.NamedTemporaryFile(prefix='subgen_detect_') as tmp:
            tmp.write(audio_content)
            tmp.flush()
            start_time = detect_start(_media_duration(tmp.name), start_time, duration)
            logging.info(f"Extracting audio segment: start_time={start_time:g}s, duration={duration}s")
            out, _ = (
                ffmpeg
                .input(tmp.name, ss=start_time, t=duration)
                .output('pipe:1', format='wav', acodec='pcm_s16le', ac=1, ar=16000)  # mono: callers read raw samples
                .run(capture_stdout=True, capture_stderr=True)
            )
        
        if not out:
            raise ValueError("FFmpeg output is empty")
        
        return out

    except ffmpeg.Error as e:
        logging.error(f"FFmpeg error: {e.stderr.decode()}")
        return audio_content # Fallback to original if extraction fails
    except Exception as e:
        logging.error(f"Error extracting audio segment: {str(e)}")
        return audio_content # Fallback to original

def detect_language_task(path, original_task_data=None):
    """
    Worker function that detects language for a local file.
    Returns the task data to be queued for transcription.
    """
    detected_language = LanguageCode.NONE
    detect_failed = False
    
    try:
        logging.info(
            f"Detecting language of file: {path} "
            f"({detect_language_length}s starting at {detect_language_offset}s)"
        )
        
        start_model()
        
        audio_segment = extract_audio_segment_to_memory(
            path, 
            detect_language_offset, 
            int(detect_language_length)
        )
        
        if transcribe_backend == 'whispercpp':
            lang_code = detect_language_whispercpp(audio_segment)
        else:
            audio = wav_bytes_to_numpy(audio_segment)
            lang_code = _fw_language(model.detect_language(audio))
        detected_language = LanguageCode.from_string(lang_code)

        logging.info(f"Detected language: {detected_language.to_name()}")

    except Exception as e:
        logging.error(f"Error detecting language for file: {e}", exc_info=True)
        detect_failed = True
        
    finally:
        delete_model()
        
    # Create transcription task with detected language
    task_data = {
        'path': path,
        'type': 'transcribe',
        'transcribe_or_translate': transcribe_or_translate,
        'force_language': detected_language,
        'language_detected': True,  # the language came from detection, not from the file's tags or a request
    }
    if detect_failed or not detected_language:  # raised, or came back as a code that isn't a language
        task_data['detect_failed'] = True  # no language was found; a no-speech result isn't remembered
    
    # Carry over metadata (Plex IDs, etc.) from the original task
    if original_task_data:
        for key, value in original_task_data.items():
            if key not in task_data:
                task_data[key] = value
                
    return task_data

def extract_audio_segment_to_memory(input_file, start_time, duration):
    """
    Extract a segment of audio from input_file, starting at start_time for duration seconds.
    
    :param input_file: UploadFile object or path to the input audio file
    :param start_time: Start time in seconds (e.g., 60 for 1 minute)
    :param duration: Duration in seconds (e.g., 30 for 30 seconds)
    :return: bytes containing the audio segment, or None on error
    
    Changed to return bytes directly instead of BytesIO to prevent memory leak.
    Previously returned BytesIO objects were never closed, causing 480KB-10MB leak per call.
    """
    try:
        if hasattr(input_file, 'file') and hasattr(input_file.file, 'read'): # Handling UploadFile
            input_file.file.seek(0) # Ensure the file pointer is at the beginning
            input_stream = 'pipe:0'
            input_kwargs = {'input': input_file.file.read()}
        elif isinstance(input_file, str): # Handling local file path
            input_stream = input_file
            input_kwargs = {}
            start_time = detect_start(_media_duration(input_file), start_time, duration)
        else:
            raise ValueError("Invalid input: input_file must be a file path or an UploadFile object.")

        logging.info(f"Extracting audio from: {input_stream}, start_time: {start_time}, duration: {duration}")

        # Run FFmpeg to extract the desired segment
        out, _ = (
            ffmpeg
            .input(input_stream, ss=start_time, t=duration) # Set start time and duration
            .output('pipe:1', format='wav', acodec='pcm_s16le', ac=1, ar=16000)  # mono: faster-whisper reads raw samples
            .run(capture_stdout=True, capture_stderr=True, **input_kwargs)
        )

        # Check if the output is empty or null
        if not out:
            raise ValueError("FFmpeg output is empty, possibly due to invalid input.")
        
        # Return bytes directly instead of BytesIO to prevent memory leak
        return out

    except ffmpeg.Error as e:
        logging.error(f"FFmpeg error: {e.stderr.decode()}")
        return None
    except Exception as e: 
        logging.error(f"Error: {str(e)}")
        return None

_WCP_SPECIAL_TOKEN = re.compile(r'^\[.*\]$|^<\|.*\|>$')
_WCP_SPEAKER_DASH  = re.compile(r'^\s*-\s*')


_DTW_MAX_TOKEN_MS = 400


def _apply_dtw_times(tokens: list, seg_start: int = 0, prev: int = 0) -> int:
    """Replace estimated token times with DTW ones where whisper.cpp gives them.

    t_dtw is where the alignment moves on to the next token, in hundredths of a second (-1: none).
    A token starts where the previous one ended, but at most _DTW_MAX_TOKEN_MS earlier, so it never
    reaches back over a pause. For punctuation before a pause, t_dtw is often the end of the pause,
    so it adds at most _DTW_MAX_TOKEN_MS to its word. No token is timed before its segment starts.
    prev is where the last token before these ended; returns the same for the next call."""
    for tok in tokens:
        t = tok.get('t_dtw', -1)
        if t < 0:
            continue
        end = max(prev, seg_start, int(t) * 10)
        if any(c.isalnum() for c in tok.get('text') or ''):
            start = max(prev, seg_start, end - _DTW_MAX_TOKEN_MS)
        else:
            start, end = prev, min(end, prev + _DTW_MAX_TOKEN_MS)
        tok['offsets'] = {'from': start, 'to': end}
        prev = end
    return prev


def _wcp_tokens_to_words(transcription: list, language: str = "") -> list:
    """Extract word-level dicts from whisper.cpp full-JSON transcription array.

    whisper.cpp uses BPE tokens: continuation tokens (e.g. 'ingo' in 'B'+'ingo')
    have no leading space; word-boundary tokens do (' Bingo', ' Mom').
    We merge continuations into the previous word so split_segments() sees real words.
    Chinese and Japanese have no spaces, so there only Latin letters, digits and closing punctuation are merged.
    """
    unspaced = language in _UNSPACED_LANGUAGES
    words = []
    dtw_end = 0
    for seg in transcription:
        seg_start = seg.get('offsets', {}).get('from', 0) / 1000.0
        seg_end   = seg.get('offsets', {}).get('to',   0) / 1000.0
        tokens = seg.get('tokens', [])
        if not tokens:
            # No token-level data — treat whole segment text as one word
            text = _WCP_SPEAKER_DASH.sub('', seg.get('text', '').strip()).strip()
            if text:
                words.append({'word': text, 'start': seg_start, 'end': seg_end})
            continue

        dtw_end = _apply_dtw_times(tokens, int(seg_start * 1000), dtw_end)
        force_new = True  # the first real token of a segment always starts a word
        for tok in tokens:
            raw = tok.get('text', '')
            if not raw:
                continue
            stripped = raw.strip()
            if not stripped or _WCP_SPECIAL_TOKEN.match(stripped):
                continue
            has_space = raw[0] == ' '  # leading space = word boundary in GPT-2 tokenizer

            t_from = tok.get('offsets', {}).get('from', seg_start * 1000) / 1000.0
            t_to   = tok.get('offsets', {}).get('to',   seg_end   * 1000) / 1000.0
            # cap single-token duration so a sound-effect token spanning 25s
            # can't produce a cue that exceeds the hard segment limit
            t_to = min(t_to, t_from + max_segment_secs)

            if set(stripped) == {'-'}:
                if (has_space or force_new) or not words:
                    # speaker-change dash (" -" or at segment start): drop it, and make
                    # sure the next token starts a new word instead of gluing onto the last
                    force_new = True
                else:
                    # attached to the previous word: a hyphen ("C" "-" "note") or an
                    # interruption ("I'm--"); keep it so the next token continues the word
                    words[-1]['word'] += stripped
                    words[-1]['end'] = max(words[-1]['end'], t_to)
                continue

            if has_space or force_new or not words or (unspaced and not _continues_unspaced(words[-1]['word'], stripped)):
                # new word: strip a speaker dash glued to its front (" -Ew")
                text = _WCP_SPEAKER_DASH.sub('', stripped).strip()
                if text:
                    words.append({'word': text, 'start': t_from, 'end': t_to})
                    if unspaced:
                        words[-1]['space'] = has_space
                    if 'p' in tok:
                        words[-1]['_ps'] = [tok['p']]
                    force_new = False
            else:
                # continuation token: keep it verbatim (it may start with a hyphen, "-note")
                words[-1]['word'] += stripped
                # a token can be timed earlier than the one before it; never let it shrink the word
                words[-1]['end'] = max(words[-1]['end'], t_to)
                if 'p' in tok and '_ps' in words[-1]:
                    words[-1]['_ps'].append(tok['p'])

    # a word's confidence is the mean probability of its tokens (whisper.cpp "p")
    for w in words:
        ps = w.pop('_ps', None)
        if ps:
            w['p'] = sum(ps) / len(ps)
    return words


# whisper-cli's --vad maps segment times back to the original audio but not the per-token
# times subgen builds subtitles from (v1.9.5: a 15-minute clip came out squeezed into its first
# 17 seconds), and it merges minutes of audio into one segment. Keep it off until that's fixed.
_WHISPERCPP_VAD_SUPPORTED = False
_WHISPERCPP_VAD_FILENAME = "ggml-silero-v5.1.2.bin"
_WHISPERCPP_VAD_REPO = "ggml-org/whisper-vad"
_WCP_DEVICE_RE = re.compile(r"whisper_backend_init_gpu: (?:using (?P<dev>.+?) backend|(?P<none>no GPU found))")
_WCP_DEVICE_FAIL_RE = re.compile(r"whisper_backend_init_gpu: failed to initialize")
_whispercpp_last_device = None
_whispercpp_device_lock = Lock()


def _ensure_whispercpp_vad_model() -> str:
    """Return a path to the Silero VAD model, downloading it on first use. '' if unavailable."""
    path = whisper_cpp_vad_model or os.path.join(model_location, _WHISPERCPP_VAD_FILENAME)
    if os.path.isfile(path):
        return path
    try:
        from huggingface_hub import hf_hub_download
        logging.info(f"Downloading whisper.cpp VAD model {_WHISPERCPP_VAD_FILENAME} from {_WHISPERCPP_VAD_REPO}...")
        return hf_hub_download(repo_id=_WHISPERCPP_VAD_REPO, filename=os.path.basename(path),
                               local_dir=os.path.dirname(os.path.abspath(path)) or model_location)
    except Exception as e:
        logging.warning(f"VAD_FILTER is on but the whisper.cpp VAD model is unavailable ({e}); continuing without VAD")
        return ''


_vad_cli_path = os.getenv('WHISPER_VAD_CLI_PATH', 'whisper-vad-speech-segments')
_VAD_SEGMENT_RE = re.compile(r"start = ([\d.]+), end = ([\d.]+)")
_VAD_COUNT_RE = re.compile(r"Detected (\d+) speech segments")


class _SpeechSegments(list):
    """Speech stretches [(start, end)] from Silero. heard_none is True only when the tool itself said it
    found no speech, so output it can't parse never passes for a file with no voice."""
    heard_none = False


def _vad_speech_segments(audio_path: str):
    """Speech stretches [(start, end)] in seconds from Silero VAD (whisper-vad-speech-segments).
    None when the tool or model isn't available, so callers skip the speech check."""
    cli = shutil.which(_vad_cli_path)
    if not cli:
        return None
    model = _ensure_whispercpp_vad_model()
    if not model:
        return None
    try:
        r = subprocess.run([cli, '-vm', model, '-f', audio_path, '-t', str(min(4, whispercpp_threads())), '-np'],
                           capture_output=True, text=True, timeout=900)
    except Exception as e:
        logging.warning(f"Speech detection failed ({e}); skipping the speech check")
        return None
    if r.returncode != 0:
        logging.warning(f"Speech detection failed (exit {r.returncode}); skipping the speech check")
        return None
    # the tool prints centiseconds
    speech = _SpeechSegments((float(a) / 100, float(b) / 100) for a, b in _VAD_SEGMENT_RE.findall(r.stdout))
    count = _VAD_COUNT_RE.search(r.stdout)
    speech.heard_none = not speech and count is not None and int(count.group(1)) == 0
    return speech


def _whispercpp_device_args() -> list:
    """GPU selection flags. whisper.cpp uses a GPU automatically when one is present."""
    if whisper_cpp_device == 'cpu':
        return ['-ng']
    if whisper_cpp_device.isdigit():
        return ['-dev', whisper_cpp_device]
    if whisper_cpp_device:
        logging.warning(f"Ignoring WHISPER_CPP_DEVICE='{whisper_cpp_device}': use a GPU index like 0 or 1, or 'cpu'")
    return []


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 4


def whispercpp_threads() -> int:
    """CPU threads per whisper-cli job.

    WHISPER_THREADS wins when set. Otherwise share the available cores between the
    CONCURRENT_TRANSCRIPTIONS jobs (min 4, max 16). On a 24-core CPU, one job on 16 threads
    ran 2.4x faster than on the old fixed 4; with a GPU the setting barely matters.
    The floor of 4 never exceeds the cores there are: on a 1-core machine 4 threads made the
    speech check (Silero) about 3x slower than 1 thread.
    """
    if _whisper_threads_env.isdigit():
        return int(_whisper_threads_env)
    cpus = _available_cpus()
    return max(min(4, cpus), min(16, cpus // max(1, concurrent_transcriptions)))


_WCP_DTW_MODEL = re.compile(r'^ggml-((?:tiny|base|small|medium)(?:\.en)?|large-v[123]|large-v3-turbo)(?:-q\d_\w+)?\.bin$')


@functools.lru_cache(maxsize=None)
def _whispercpp_dtw_preset(model_path: str) -> str:
    """whisper.cpp's --dtw preset for a model file, or '' (with one warning) when it has none."""
    m = _WCP_DTW_MODEL.match(os.path.basename(model_path))
    if not m:
        logging.warning(f"WHISPER_CPP_DTW has no effect with {os.path.basename(model_path)}: "
                        "whisper.cpp has no DTW preset for it, or the file isn't named ggml-<model>.bin")
        return ''
    return m.group(1).replace('-', '.')


def _whispercpp_dtw_args(model_path: str) -> list:
    """Options for whisper-cli and whisper-server. DTW doesn't work with flash attention."""
    preset = _whispercpp_dtw_preset(model_path) if whisper_cpp_dtw else ''
    return ['--dtw', preset, '-nfa'] if preset else []


def _whispercpp_base_cmd(model_path: str, audio_path: str, output_prefix: str) -> list:
    cli = shutil.which(whisper_cli_path) or whisper_cli_path
    # -mc 0: don't feed previously decoded text back in as context. Same as
    # condition_on_previous_text=False on the faster-whisper path; without it whisper.cpp
    # falls into repetition loops (re-transcribing whole passages), which in testing on a
    # 22-minute episode raised WER from 7.5% to 10.6% and made it 25% slower.
    return [cli, '-m', model_path, '-f', audio_path, '-of', output_prefix,
            '-t', str(whispercpp_threads()), '-mc', '0'] + _whispercpp_dtw_args(model_path) + _whispercpp_device_args()


def _log_whispercpp_device(stderr: str) -> None:
    """whisper.cpp silently falls back to CPU, so surface which device it actually used."""
    global _whispercpp_last_device
    match = _WCP_DEVICE_RE.search(stderr or '')
    if not match:
        return
    device = match.group('dev') or 'CPU'
    if _WCP_DEVICE_FAIL_RE.search(stderr):
        device = 'CPU'  # "using X backend" is logged before init; init failed so it fell back to CPU
    with _whispercpp_device_lock:
        if device == _whispercpp_last_device:
            return
        _whispercpp_last_device = device
    if device != 'CPU':
        logging.info(f"whisper.cpp is using GPU device: {device}")
    elif whisper_cpp_device == 'cpu':
        logging.info("whisper.cpp is running on CPU (WHISPER_CPP_DEVICE=cpu)")
    elif os.getenv('GGML_BACKEND', '').lower() == 'cpu':
        logging.info("whisper.cpp is running on CPU (CPU-only image)")
    else:
        logging.warning("whisper.cpp found no usable GPU and is running on CPU. "
                        "Check that the GPU is passed into the container (/dev/dri for Intel/AMD Vulkan, "
                        "--gpus for NVIDIA) and that you are using the image for your GPU.")


_DAMAGED_MODEL = re.compile(r"not all tensors loaded|failed to load model|invalid model|bad magic", re.IGNORECASE)


def _run_whispercpp(cmd: list, timeout: int) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    _log_whispercpp_device(proc.stderr)
    if proc.returncode != 0:
        if _DAMAGED_MODEL.search(proc.stderr or "") and "-m" in cmd:
            _handle_damaged_model(cmd[cmd.index("-m") + 1])
        raise RuntimeError(f"whisper-cli exited {proc.returncode}: {(proc.stderr or '')[-500:]}")
    return proc


def _handle_damaged_model(path: str) -> None:
    """A model file whisper-cli can't load (e.g. an interrupted copy) would fail every job forever.

    If subgen downloaded it (WHISPER_CPP_MODEL not set), move it aside so the next job downloads
    it again; a file the user configured is never touched."""
    if not os.getenv("WHISPER_CPP_MODEL") and os.path.isfile(path):
        try:
            os.replace(path, path + ".damaged")
            logging.error(f"The whisper.cpp model {path} is damaged (incomplete or corrupt). Moved it to "
                          f"{os.path.basename(path)}.damaged; it will be downloaded again on the next job.")
            return
        except OSError as e:
            logging.debug(f"Could not move damaged model {path}: {e}")
    logging.error(f"The whisper.cpp model {path} is damaged (incomplete or corrupt). Replace or delete it "
                  f"(WHISPER_CPP_MODEL points at it) and restart subgen.")


# ── whisper-server (WHISPER_CPP_SERVER) ─────────────────────────────────────
# whisper-server is whisper.cpp's own HTTP server. It loads the model once and keeps it in (V)RAM, so
# a job skips the model load and GPU start-up that whisper-cli repeats for every job. Each server
# handles one request at a time; up to CONCURRENT_TRANSCRIPTIONS are started, and a job that finds
# them all busy (or a server that can't start) uses whisper-cli as before.

# Request fields that make whisper-server decode exactly like subgen's whisper-cli command: beam search
# 5/5 (the server defaults to greedy), no previous-text context (-mc 0), and no 60-character segment
# wrapping (the server forces it when max_len is 0 and token timestamps are on).
_WCP_SERVER_FIELDS = {
    'response_format': 'verbose_json', 'beam_size': '5', 'best_of': '5', 'max_context': '0',
    'max_len': '1000000', 'no_language_probabilities': 'true', 'temperature': '0.0',
    'temperature_inc': '0.2',
}
_WCP_SERVER_START_SECONDS = 300  # a large model on a slow disk, or Vulkan compiling its shaders
_WCP_SERVER_RETRY_SECONDS = 300  # after a server fails to start, use whisper-cli for this long
# whisper-server reports the language by its English name; a few differ from LanguageCode's names.
_WCP_LANGUAGE_NAMES = {'slovenian': 'sl', 'myanmar': 'my'}


def _whisper_server_binary() -> str:
    """Path to whisper-server, or '' when there is none (a standalone install with only whisper-cli)."""
    if whisper_server_path:
        return shutil.which(whisper_server_path) or (whisper_server_path if os.path.isfile(whisper_server_path) else '')
    cli = shutil.which(whisper_cli_path)
    if cli:
        beside = os.path.join(os.path.dirname(os.path.realpath(cli)), 'whisper-server')
        if os.path.isfile(beside):
            return beside
    return shutil.which('whisper-server') or ''


def _whisper_server_language(name: str) -> str:
    """ISO 639-1 code for whisper-server's language name ('english' -> 'en')."""
    name = (name or '').strip().lower()
    if not name:
        return ''
    if name in _WCP_LANGUAGE_NAMES:
        return _WCP_LANGUAGE_NAMES[name]
    lang = LanguageCode.from_name(name)
    if lang is LanguageCode.NONE:
        lang = LanguageCode.from_string(name)  # a code, in case a later version returns one
    return lang.to_iso_639_1() if lang is not LanguageCode.NONE else name


def _whisper_server_to_cli_json(data: dict) -> dict:
    """whisper-server's verbose_json in the shape of whisper-cli's -ojf output, which the rest of the
    whisper.cpp path reads. Times go from seconds to milliseconds; 'words' are whisper.cpp's tokens."""
    transcription = []
    for seg in data.get('segments') or []:
        tokens = []
        for w in seg.get('words') or []:
            prob = w.get('probability')
            tok = {'text': w.get('word') or '', 'p': 0.0 if prob is None else prob}
            w_start, w_end = w.get('start'), w.get('end')
            if w_start is not None and w_end is not None:
                tok['offsets'] = {'from': int(round(w_start * 1000)), 'to': int(round(w_end * 1000))}
            if w.get('t_dtw') is not None:
                tok['t_dtw'] = w['t_dtw']
            tokens.append(tok)
        seg_start = seg.get('start')
        seg_end = seg.get('end')
        transcription.append({
            'text': seg.get('text') or '',
            'offsets': {
                'from': int(round((0.0 if seg_start is None else seg_start) * 1000)),
                'to': int(round((0.0 if seg_end is None else seg_end) * 1000)),
            },
            'tokens': tokens,
        })
    return {'result': {'language': _whisper_server_language(data.get('language') or '')},
            'transcription': transcription}


_WCP_PROCESSING_RE = re.compile(r"processing '.*' \(\d+ samples, ([\d.]+) sec\)")
_WCP_PROGRESS_RE = re.compile(r"whisper_print_progress_callback: progress = *(\d+)%")


class _WhisperServer:
    """One whisper-server process with one model loaded, bound to localhost on a free port."""
    name = 'whisper-server'

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.proc = None
        self.url = ''
        self.output = deque(maxlen=200)
        self.title = None  # log progress under this name; None: don't log it

    def _read_output(self):
        progress, duration = None, 0.0
        for line in self.proc.stdout:
            line = line.rstrip()
            started = _WCP_PROCESSING_RE.search(line)
            if started:
                progress, duration = ProgressHandler(self.title) if self.title else None, float(started.group(1))
            percent = _WCP_PROGRESS_RE.search(line) if progress else None
            if percent:
                try:
                    progress(duration * min(int(percent.group(1)), 100) / 100, duration)
                except Exception as e:  # this thread must keep reading, or the server blocks on a full pipe
                    logging.debug(f"Could not log progress: {e}")
                continue
            self.output.append(line)
            logging.debug(f"{self.name}: {line}")

    def _command(self, port: int) -> list:
        return [_whisper_server_binary(), '-m', self.model_path, '--host', '127.0.0.1', '--port', str(port),
                '-t', str(whispercpp_threads()), '-mc', '0', '-pp'] + _whispercpp_dtw_args(self.model_path) + _whispercpp_device_args()

    def _env(self):
        return None  # subgen's own

    def _started(self):
        _log_whispercpp_device('\n'.join(self.output))

    def _start_failed(self, output: str):
        if _DAMAGED_MODEL.search(output):
            _handle_damaged_model(self.model_path)

    def start(self):
        import socket
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.proc = subprocess.Popen(self._command(port), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     errors='replace', start_new_session=True, env=self._env())
        threading.Thread(target=self._read_output, daemon=True, name=f'{self.name}-log').start()
        self.url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + _WCP_SERVER_START_SECONDS
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                if requests.get(self.url + '/health', timeout=2).ok:
                    self._started()
                    logging.info(f"{self.name} started with {os.path.basename(self.model_path)} (model stays loaded)")
                    return
            except requests.RequestException:
                pass
            time.sleep(0.25)
        self.stop()
        tail = '\n'.join(list(self.output)[-20:])
        self._start_failed(tail)
        raise RuntimeError(f"{self.name} did not start: {tail[-500:]}")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None

    def inference(self, wav_bytes: bytes, fields: dict, timeout: int, path: str = '/inference') -> dict:
        try:
            resp = requests.post(self.url + path, files={'file': ('audio.wav', wav_bytes)},
                                 data=fields, timeout=(10, timeout))
        except requests.Timeout:
            self.stop()  # still busy with this job, and it can only run one at a time
            raise RuntimeError(f"{self.name} took longer than {timeout}s")
        except requests.RequestException as e:
            died = not self.alive()
            self.stop()
            tail = '\n'.join(list(self.output)[-10:])
            raise RuntimeError(f"{self.name} request failed{' (it exited)' if died else ''}: {e} {tail[-300:]}")
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if not resp.ok or 'error' in data:
            raise RuntimeError(f"{self.name} returned {resp.status_code}: {str(data.get('error') or resp.text)[:300]}")
        return data


_wcp_servers_idle = []          # started servers not handling a job
_wcp_servers_count = 0          # started servers, busy or idle
_wcp_servers_lock = Lock()
_wcp_server_failed_at = None  # monotonic time of the last failed start; None if none failed


def _checkout_whisper_server(model_path: str):
    """An idle whisper-server for model_path, starting one if fewer than CONCURRENT_TRANSCRIPTIONS run.
    None when they are all busy or one just failed to start: the caller uses whisper-cli instead."""
    global _wcp_servers_count, _wcp_server_failed_at
    with _wcp_servers_lock:
        while _wcp_servers_idle:
            server = _wcp_servers_idle.pop()
            if server.alive() and server.model_path == model_path:
                return server
            server.stop()
            _wcp_servers_count -= 1
        if (_wcp_servers_count >= max(1, concurrent_transcriptions)
                or (_wcp_server_failed_at is not None
                    and time.monotonic() - _wcp_server_failed_at < _WCP_SERVER_RETRY_SECONDS)):
            return None
        _wcp_servers_count += 1
    server = _WhisperServer(model_path)
    try:
        server.start()
        return server
    except Exception as e:
        with _wcp_servers_lock:
            _wcp_servers_count -= 1
            _wcp_server_failed_at = time.monotonic()
        logging.warning(f"{e}. Using whisper-cli for the next {_WCP_SERVER_RETRY_SECONDS // 60} minutes.")
        return None


def _return_whisper_server(server) -> None:
    global _wcp_servers_count
    with _wcp_servers_lock:
        if server.alive():
            _wcp_servers_idle.append(server)
            return
        _wcp_servers_count -= 1
    server.stop()


def stop_whisper_servers() -> int:
    """Stop the idle whisper-servers (busy ones finish their job first). Returns how many stopped."""
    global _wcp_servers_count
    with _wcp_servers_lock:
        servers = list(_wcp_servers_idle)
        _wcp_servers_idle.clear()
        _wcp_servers_count -= len(servers)
    for server in servers:
        server.stop()
    return len(servers)


_wcp_server_missing_logged = False


def _whisper_server_request(wav_bytes: bytes, fields: dict, timeout: int, title: str = None):
    """Run one request on a whisper-server; None if no server is available (use whisper-cli)."""
    global _wcp_server_missing_logged
    if not whisper_cpp_server:
        return None
    if not _whisper_server_binary():
        if not _wcp_server_missing_logged:
            _wcp_server_missing_logged = True
            logging.info("whisper-server not found (WHISPER_SERVER_PATH); using whisper-cli, which loads the model for every job")
        return None
    model_path = _ensure_whispercpp_model()
    server = _checkout_whisper_server(model_path)
    if server is None:
        return None
    server.title = title
    try:
        return server.inference(wav_bytes, dict(fields), timeout)
    finally:
        _return_whisper_server(server)


def preload_whisper_server() -> None:
    """With WHISPER_CPP_SERVER on and CLEAR_VRAM_ON_COMPLETE off, load the model at startup so even the
    first job doesn't wait for it."""
    if not (whisper_cpp_server and transcribe_backend == 'whispercpp' and not clear_vram_on_complete):
        return
    if _cohere_leads() and _preload_cohere():
        return  # Whisper only helps out then: it loads when a job needs it
    if not _whisper_server_binary():
        return
    try:
        server = _checkout_whisper_server(_ensure_whispercpp_model())
    except Exception as e:
        logging.warning(f"Could not preload whisper-server: {e}")
        return
    if server is not None:
        _return_whisper_server(server)


def pcm16_to_wav_bytes(pcm: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw mono s16le PCM in a WAV header so whisper-cli can read it."""
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _audio_for_whispercpp(content: bytes, encode: bool) -> bytes:
    """Make an /asr upload readable by whisper-cli, which only reads WAV, FLAC, MP3 and OGG.

    encode=False is raw 16 kHz mono s16le PCM (what Bazarr sends by default): add a WAV
    header. encode=True is an encoded file: pass formats whisper-cli reads through, and
    convert anything else (AAC, MP4, MKV, ...) to 16 kHz mono WAV with ffmpeg."""
    if not encode:
        return pcm16_to_wav_bytes(content)
    head = content[:12]
    if (head[:4] == b'RIFF' and head[8:12] == b'WAVE') or head[:4] in (b'fLaC', b'OggS') \
            or head[:3] == b'ID3' or (len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return content
    # Through a temp file, not stdin: MP4/MOV often keep their index at the end and can't be
    # decoded from a pipe.
    with tempfile.NamedTemporaryFile(prefix='subgen_upload_') as tmp:
        tmp.write(content)
        tmp.flush()
        out = _media_file_to_wav(tmp.name)
    return out or content


def _media_file_to_wav(path: str) -> Union[bytes, None]:
    """16 kHz mono WAV of a media file's default audio track, via ffmpeg. None on failure.

    whisper-cli can't read video containers (MKV, MP4, ...), and reading a whole movie into
    memory to hand it over would cost gigabytes; this keeps only the audio (~32 KB/s)."""
    try:
        out, _ = (
            ffmpeg
            .input(path)
            .output('pipe:1', format='wav', acodec='pcm_s16le', ac=1, ar=16000)
            .run(capture_stdout=True, capture_stderr=True)
        )
        return out or None
    except ffmpeg.Error as e:
        logging.warning(f"ffmpeg could not extract audio from {os.path.basename(path)}: "
                        f"{(e.stderr or b'').decode(errors='ignore')[-300:]}")
        return None


def detect_language_whispercpp(wav_bytes: bytes) -> str:
    """Detect the spoken language with `whisper-cli -dl`. Returns an ISO 639-1 code; raises on failure."""
    model_path = _ensure_whispercpp_model()
    if re.search(r'\.en(?:[.-]|$)', os.path.basename(model_path)):
        return 'en'  # English-only model (e.g. ggml-base.en.bin) can't detect other languages
    tmp_dir = tempfile.mkdtemp(prefix='subgen_wcp_dl_')
    try:
        audio_path = os.path.join(tmp_dir, 'audio.wav')
        output_prefix = os.path.join(tmp_dir, 'out')
        with open(audio_path, 'wb') as f:
            f.write(wav_bytes)
        language = None
        try:
            data = _whisper_server_request(wav_bytes, {'detect_language': 'true', 'response_format': 'json'}, 600)
            if data is not None:
                language = _whisper_server_language(data.get('language') or '')
                if not language:
                    logging.warning("whisper-server did not report a language; detecting the language with whisper-cli instead")
        except RuntimeError as e:
            logging.warning(f"{e}; detecting the language with whisper-cli instead")
        if not language:
            cmd = _whispercpp_base_cmd(model_path, audio_path, output_prefix) + ['-dl', '-oj']
            _run_whispercpp(cmd, timeout=600)
            with open(output_prefix + '.json', encoding='utf-8') as f:
                language = json.load(f).get('result', {}).get('language', '')
        if not language:
            raise RuntimeError("whisper-cli did not report a language")
        return language
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# -70 dBFS. Quiet film mixes have real dialogue well below -55 dBFS: on 36 films and episodes a -55 cut
# removed 62 lines that were really said, 27 of them in one film; -70 removed one, already mistimed.
_SILENCE_RMS = 10 ** (-70 / 20)


def _wav_duration(audio_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(audio_bytes)) as wf:
            # ffmpeg can't fill in the sizes in the header when it writes to a pipe, so don't trust them
            # beyond the audio that is there
            frames = min(wf.getnframes(), len(audio_bytes) // (wf.getnchannels() * wf.getsampwidth()))
            return frames / float(wf.getframerate())
    except Exception:
        return 0.0


def _silent_windows(windows: list, audio_bytes: bytes, display_name: str = "") -> Optional[list]:
    """For each (start, end) in seconds, whether the audio there is effectively silent.

    Only 16-bit WAV input is checked (what subgen produces for whisper.cpp); for anything else, or
    audio that can't be read, returns None. Every 16th sample is enough to tell silence from sound
    and keeps a feature-length film to about a second."""
    import array
    if not audio_bytes or audio_bytes[:4] != b'RIFF':
        return None
    try:
        with wave.open(io.BytesIO(audio_bytes)) as wf:
            rate, width, channels = wf.getframerate(), wf.getsampwidth(), wf.getnchannels()
            if width != 2:
                return None
            samples = array.array('h')
            samples.frombytes(wf.readframes(wf.getnframes()))
        if sys.byteorder == 'big':
            samples.byteswap()
    except Exception as e:
        logging.debug(f"Silence check skipped for {display_name}: {e}")
        return None
    step = 16 * channels
    threshold = (_SILENCE_RMS * 32768.0) ** 2
    silent = []
    for start, end in windows:
        lo = int(start * rate) * channels
        hi = max(int(end * rate) * channels, lo + 1)
        window = samples[lo:hi:step]
        silent.append(bool(len(window)) and sum(x * x for x in window) / len(window) < threshold)
    return silent


def _drop_silent_segments(segments: list, audio_bytes: bytes, display_name: str = "") -> list:
    """Drop cues whose stretch of audio is effectively silent.

    Whisper reliably invents text over silence ("Thank you.", "you"): a 60-second silent clip
    came back as two "Thank you." cues."""
    if not segments:
        return segments
    silent = _silent_windows([(seg["start"], seg["end"]) for seg in segments], audio_bytes, display_name)
    if silent is None:
        return segments
    kept = []
    for seg, quiet in zip(segments, silent):
        if quiet:
            logging.debug(f"Dropped cue over silence in {display_name}: {seg['text']!r}")
            continue
        kept.append(seg)
    if len(kept) < len(segments):
        logging.info(f"Removed {len(segments) - len(kept)} cue(s) over silence in {display_name} (Whisper hallucinations)")
    return kept


# ── Cohere Transcribe 2 (COHERE_MODEL) ───────────────────────────────────────
# A transcription-only model for 14 languages, run by CrispASR (a whisper.cpp fork; whisper.cpp itself
# doesn't support it). Whisper stays in charge of translation, language detection and every other
# language, and takes over any job where Cohere fails.
_COHERE_LANGUAGES = frozenset({'en', 'fr', 'de', 'it', 'es', 'pt', 'el', 'nl', 'pl', 'zh', 'ja', 'ko', 'vi', 'ar'})
# WHISPER_MODEL-style name -> (GGUF file prefix, Hugging Face repo, pinned revision)
_COHERE_MODELS = {
    'cohere-transcribe-2': ('cohere-transcribe-2', 'cstr/cohere-transcribe-2.0-GGUF',
                            '22225efed010d41d55c7b6e188111088fab07be4'),
    'cohere-transcribe-2-nano': ('cohere-transcribe-2-nano', 'cstr/cohere-transcribe-2.0-nano-GGUF',
                                 'e6ea048e799a67d0d41085ccb48d72f34a6aaecb'),
}
_COHERE_QUANTS = ('f16', 'q8_0', 'q6_k', 'q5_k', 'q5_0', 'q4_k')

# CrispASR is downloaded on first use rather than shipped in every image. The checksums pin the exact files.
_CRISPASR_VERSION = '0.8.61'
_CRISPASR_URL = 'https://github.com/CrispStrobe/CrispASR/releases/download/v{version}/{name}.tar.gz'
_CRISPASR_SHA256 = {
    'crispasr-linux-x86_64-cuda':   '52f59ba938dffcf8283b050ab70e3c8825115ea0836395adce8754d528bb050d',
    'crispasr-linux-x86_64-vulkan': '479b57c950200bd191a06682e1b08a46b99c21768c23bc0984a88ca9a20b33c3',
    'crispasr-linux-x86_64':        'f1ada06d9b60820d5367df9b1b4f53aca3197000c2228821a9faa93cc8de474b',
    'crispasr-linux-arm64':         'fb5bf3d8f1e7f31d6975a41fb6d03a27859d27018e195eee296d90b182ffa00c',
}
_COHERE_RETRY_SECONDS = 300  # after setup fails (no network, disk full), use Whisper for this long
_cohere_setup_lock = Lock()
_cohere_retry_at = 0.0
_cohere_last_device = None
_cohere_server = None            # the running server, if any
_cohere_lock = Lock()            # held for a whole job: one at a time, others wait
_CRISPASR_MAX_UPLOAD = 500 * 1024 * 1024  # its server refuses more than 512 MB, about 4.6 hours of audio
_CRISPASR_DEVICE_RE = re.compile(r'cohere_v2: encoder .*backend (\S+)')


def _is_arm64() -> bool:
    return platform.machine().lower() in ('aarch64', 'arm64')


def _cohere_model_file(name: str) -> tuple:
    """(display name, GGUF file name, Hugging Face repo, revision) for a COHERE_MODEL value.

    'auto' picks the 2B model with a GPU and the much smaller Nano on CPU. There is no GPU build of
    CrispASR for arm64, so 'auto' is Nano there too."""
    name = name.lower()
    if name in ('auto', 'true', '1', 'yes', 'on'):
        cpu = whisper_cpp_device == 'cpu' or os.getenv('GGML_BACKEND', '').lower() not in ('cuda', 'vulkan') or _is_arm64()
        name = 'cohere-transcribe-2-nano' if cpu else 'cohere-transcribe-2'
    base, quant = name, 'q8_0'
    for q in _COHERE_QUANTS:
        if name.endswith(f'-{q}'):
            base, quant = name[:-len(q) - 1], q
    if base not in _COHERE_MODELS:
        raise ValueError(f"unknown COHERE_MODEL '{name}'. Use auto, {' or '.join(_COHERE_MODELS)}, optionally ending in "
                         f"one of {', '.join('-' + q for q in _COHERE_QUANTS)}, or the path of a .gguf file")
    prefix, repo, revision = _COHERE_MODELS[base]
    return base, f'{prefix}-{quant}.gguf', repo, revision


def _ensure_cohere_model() -> tuple:
    """(display name, local path) of the Cohere model, downloading it if missing."""
    if cohere_model.lower().endswith('.gguf'):
        if not os.path.isfile(cohere_model):
            raise FileNotFoundError(f"COHERE_MODEL file not found: {cohere_model}")
        return os.path.splitext(os.path.basename(cohere_model))[0], cohere_model
    name, filename, repo, revision = _cohere_model_file(cohere_model)
    path = os.path.join(model_location, filename)
    if not os.path.isfile(path):
        os.makedirs(model_location, exist_ok=True)
        logging.info(f"Cohere model not found at {path}; downloading {filename} from {repo} on HuggingFace...")
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=repo, filename=filename, revision=revision, local_dir=model_location)
        logging.info(f"Cohere model downloaded to {path}")
    return name, path


def _crispasr_build() -> str:
    """Name of the CrispASR release build for this machine, or '' when there is none."""
    if not sys.platform.startswith('linux'):
        return ''
    if _is_arm64():
        return 'crispasr-linux-arm64'
    if platform.machine().lower() not in ('x86_64', 'amd64'):
        return ''
    backend = os.getenv('GGML_BACKEND', '').lower()
    return f'crispasr-linux-x86_64-{backend}' if backend in ('cuda', 'vulkan') else 'crispasr-linux-x86_64'


def _ensure_crispasr() -> str:
    """Path to the crispasr binary: CRISPASR_PATH, one on PATH, or the pinned release build (downloaded once)."""
    if crispasr_path or shutil.which('crispasr'):
        found = shutil.which(crispasr_path or 'crispasr')
        if not found:
            raise FileNotFoundError(f"CRISPASR_PATH is not an executable file: {crispasr_path}")
        return found
    build = _crispasr_build()
    if not build:
        raise RuntimeError("there is no CrispASR download for this system; install CrispASR and set CRISPASR_PATH")
    folder = os.path.join(model_location, f'{build}-{_CRISPASR_VERSION}')
    binary = os.path.join(folder, 'crispasr')
    if os.path.isfile(binary):
        return binary

    url = _CRISPASR_URL.format(version=_CRISPASR_VERSION, name=build)
    logging.info(f"CrispASR {_CRISPASR_VERSION} (runs Cohere Transcribe) not found; downloading {url}")
    os.makedirs(model_location, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix='.crispasr_', dir=model_location)  # same disk, so the final rename is atomic
    try:
        archive, digest = os.path.join(tmp, 'crispasr.tar.gz'), hashlib.sha256()
        with requests.get(url, stream=True, timeout=60) as r, open(archive, 'wb') as f:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 20):
                digest.update(chunk)
                f.write(chunk)
        if digest.hexdigest() != _CRISPASR_SHA256[build]:
            raise RuntimeError(f"checksum mismatch for {url}; not using the download")
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter='data')
        shutil.rmtree(folder, ignore_errors=True)  # a folder without the binary
        os.rename(os.path.join(tmp, build), folder)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    logging.info(f"CrispASR installed in {folder}")
    return binary


def _cohere_setup():
    """(crispasr path, model name, model path), or None while Cohere can't be set up."""
    global _cohere_retry_at
    with _cohere_setup_lock:
        if time.monotonic() < _cohere_retry_at:
            return None
        try:
            return (_ensure_crispasr(), *_ensure_cohere_model())
        except Exception as e:
            _cohere_retry_at = time.monotonic() + _COHERE_RETRY_SECONDS
            logging.warning(f"Cohere Transcribe is not available ({e}). Using Whisper for the next "
                            f"{_COHERE_RETRY_SECONDS // 60} minutes.")
            return None


def _detection_clip(audio_bytes: bytes) -> bytes:
    """The part of a WAV to detect the language on (DETECT_LANGUAGE_OFFSET/LENGTH); other formats unchanged."""
    if audio_bytes[:4] != b'RIFF':
        return audio_bytes
    try:
        with wave.open(io.BytesIO(audio_bytes)) as wf:
            rate, frame = wf.getframerate(), wf.getnchannels() * wf.getsampwidth()
            pcm, params = wf.readframes(wf.getnframes()), wf.getparams()
        length = detect_language_length * rate * frame
        start = min(int(detect_language_offset) * rate * frame, max(0, len(pcm) - length))
        out = io.BytesIO()
        with wave.open(out, 'wb') as wf:
            wf.setparams(params)
            wf.writeframes(pcm[start:start + length])
        return out.getvalue()
    except Exception as e:
        logging.debug(f"Could not cut a language detection clip ({e}); using the whole file")
        return audio_bytes


def _cohere_words(data: dict) -> list:
    """Word dicts for split_segments() from CrispASR's full JSON."""
    words = []
    for seg in data.get('transcription', []):
        for w in seg.get('words') or []:
            text = w.get('text', '').strip()
            if text:
                start, end = w['offsets']['from'] / 1000.0, w['offsets']['to'] / 1000.0
                words.append({'word': text, 'start': start, 'end': min(max(end, start), start + max_segment_secs)})
    return words


_UNSPACED_LANGUAGES = ('zh', 'ja', 'yue')
_CJK_SENTENCE_END = re.compile(r'[。！？!?…][」』）)"”]*$')
_CJK_SOFT_BREAK = re.compile(r'[、，,；;：:]$')


def _is_wide(char: str) -> bool:
    """Whether a character is Chinese or Japanese (kanji, kana, full-width punctuation), not Latin, accented or not."""
    return unicodedata.east_asian_width(char) in ('W', 'F', 'H')


def _continues_unspaced(word: str, token: str) -> bool:
    """Whether a token without a leading space belongs to the word before it in Chinese or Japanese text."""
    if all(c.isalnum() and not _is_wide(c) for c in (word[-1], token[0])):
        return True
    return all(unicodedata.category(c) in ('Po', 'Pe', 'Pf') for c in token)


def _split_unspaced(words: list) -> list:
    """Cues for Chinese and Japanese, where the words are single characters or short pieces and are written
    without spaces. A line is half as many characters as MAX_LINE_LENGTH, since each is twice as wide."""
    line = max(8, max_line_length // 2)

    def text(ws):
        out = ''
        for w in ws:
            # a space only separates Latin words ("New York", "Café Lumière")
            spaced = w.get('space') and out and w['word'] and not _is_wide(out[-1]) and not _is_wide(w['word'][0])
            out += ' ' + w['word'] if spaced else w['word']
        return out

    def soft_cut(ws, limit):
        """Words to put before a cut: up to the last comma in the second half of the limit, else all that fit."""
        fit = best = 0
        for i, w in enumerate(ws, 1):
            length = len(text(ws[:i]))
            if length > limit:
                break
            fit = i
            if _CJK_SOFT_BREAK.search(w['word']) and length >= limit // 2:
                best = i
        return best or max(fit, 1)

    units, cur = [], []
    for w in words:
        if cur and (w['start'] - cur[-1]['end'] >= gap_split_secs or w['start'] - cur[0]['start'] >= max_segment_secs):
            units.append(cur)
            cur = []
        cur.append(w)
        if _CJK_SENTENCE_END.search(w['word']):
            units.append(cur)
            cur = []
    if cur:
        units.append(cur)

    segments = []
    for unit in units:
        while unit:
            n = len(unit) if len(text(unit)) <= 2 * line else soft_cut(unit, 2 * line)
            piece, unit = unit[:n], unit[n:]
            body = text(piece)
            if len(body) > line:
                i = soft_cut(piece, line)
                body = f"{text(piece[:i])}\n{text(piece[i:])}"
            segments.append({'start': piece[0]['start'], 'end': min(piece[-1]['end'], piece[0]['start'] + max_segment_secs),
                             'text': body})
            ps = [w['p'] for w in piece if 'p' in w]
            if ps:
                segments[-1]['p'] = sum(ps) / len(ps)
    _extend_short_cues(segments)
    return segments


def _cohere_leads() -> bool:
    """Is Cohere the main model? Whisper then only helps out, and is unloaded when idle even with
    CLEAR_VRAM_ON_COMPLETE=False. Not while Cohere is unavailable and Whisper does its jobs."""
    return bool(cohere_model) and transcribe_backend == 'whispercpp' and time.monotonic() >= _cohere_retry_at


def _cohere_threads() -> int:
    """CPU threads for Cohere. It runs one job at a time, so it doesn't share the cores between
    CONCURRENT_TRANSCRIPTIONS as whispercpp_threads() does."""
    if _whisper_threads_env.isdigit():
        return int(_whisper_threads_env)
    return max(1, min(16, _available_cpus()))


def _crispasr_env(cli: str) -> dict:
    # Its libraries have the same names as whisper.cpp's, which ldconfig would find first.
    folder = os.path.dirname(os.path.realpath(cli))
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(p for p in (folder, os.getenv('LD_LIBRARY_PATH', '')) if p))
    env.pop('CRISPASR_API_KEYS', None)  # the server would ask subgen for a key
    return env


def _log_cohere_device(output: str):
    global _cohere_last_device
    match = _CRISPASR_DEVICE_RE.search(output)
    if match and match.group(1) != _cohere_last_device:
        _cohere_last_device = match.group(1)
        logging.info(f"Cohere Transcribe is running on {_cohere_last_device}")


class _CohereServer(_WhisperServer):
    """One `crispasr --server` process with the Cohere model loaded."""
    name = 'Cohere server'

    def __init__(self, cli: str, model_path: str):
        super().__init__(model_path)
        self.cli = cli

    def _command(self, port: int) -> list:
        return [self.cli, '--server', '-m', self.model_path, '--host', '127.0.0.1', '--port', str(port),
                '-t', str(_cohere_threads())] + _whispercpp_device_args()

    def _env(self):
        return _crispasr_env(self.cli)

    def _started(self):
        _log_cohere_device('\n'.join(self.output))

    def _start_failed(self, output: str):
        pass

    def transcribe(self, wav_bytes: bytes, language: str, timeout: int) -> dict:
        """The same shape as the crispasr command's JSON. (/inference has no word times.)"""
        data = self.inference(wav_bytes, {'language': language, 'response_format': 'verbose_json',
                                          'timestamp_granularities[]': 'word'}, timeout, '/v1/audio/transcriptions')
        return {'transcription': [{
            'text': seg.get('text') or '',
            'words': [{'text': w.get('word') or '', 'offsets': {'from': round(w['start'] * 1000), 'to': round(w['end'] * 1000)}}
                      for w in seg.get('words') or []],
        } for seg in data.get('segments') or []]}


def _get_cohere_server(cli: str, model_path: str) -> _CohereServer:
    """The running Cohere server, started if needed. Call with _cohere_lock held."""
    global _cohere_server
    if _cohere_server is not None and not (_cohere_server.alive() and _cohere_server.model_path == model_path):
        _drop_cohere_server()
    if _cohere_server is None:
        server = _CohereServer(cli, model_path)
        server.start()
        _cohere_server = server
    return _cohere_server


def _drop_cohere_server() -> bool:
    global _cohere_server
    server, _cohere_server = _cohere_server, None
    if server is None:
        return False
    server.stop()
    return True


def stop_cohere_server() -> bool:
    """Stop the Cohere server unless a job is using it. Returns whether one stopped."""
    if not _cohere_lock.acquire(blocking=False):
        return False
    try:
        return _drop_cohere_server()
    finally:
        _cohere_lock.release()


def _preload_cohere() -> bool:
    """Load Cohere at startup. False if it can't be (then Whisper is preloaded instead)."""
    setup = _cohere_setup()
    if setup is None:
        return False
    cli, _, model_path = setup
    try:
        with _cohere_lock:
            _get_cohere_server(cli, model_path)
        return True
    except Exception as e:
        logging.warning(f"Could not preload Cohere: {e}")
        return False


def _run_crispasr(cli: str, model_path: str, audio_bytes: bytes, language: str, timeout: int) -> dict:
    """Run the crispasr command on one file, which loads the model for it, and return its full JSON."""
    tmp_dir = tempfile.mkdtemp(prefix='subgen_cohere_')
    try:
        audio_path, output_prefix = os.path.join(tmp_dir, 'audio.wav'), os.path.join(tmp_dir, 'out')
        with open(audio_path, 'wb') as f:
            f.write(audio_bytes)
        cmd = [cli, '-m', model_path, '-f', audio_path, '-of', output_prefix, '-ojf', '-l', language,
               '-t', str(_cohere_threads())] + _whispercpp_device_args()
        proc = subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=timeout, env=_crispasr_env(cli))
        _log_cohere_device(proc.stderr or '')
        if proc.returncode != 0:
            raise RuntimeError(f"crispasr exited {proc.returncode}: {(proc.stderr or '').strip()[-500:]}")
        with open(output_prefix + '.json', encoding='utf-8', errors='replace') as f:
            return json.load(f)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _cohere_transcribe(cli: str, model_path: str, audio_bytes: bytes, language: str, timeout: int) -> dict:
    """One job on the loaded model, or with the command when the server is off or the file is too long for it."""
    with _cohere_lock:
        if not whisper_cpp_server or len(audio_bytes) > _CRISPASR_MAX_UPLOAD:
            _drop_cohere_server()  # so there is never a second copy of the model
            return _run_crispasr(cli, model_path, audio_bytes, language, timeout)
        try:
            return _get_cohere_server(cli, model_path).transcribe(audio_bytes, language, timeout)
        except RuntimeError as e:
            # Most likely out of memory. An idle Whisper is the only thing here to free, so try again once without it.
            died = _cohere_server is None or not _cohere_server.alive()
            if not died or 'took longer' in str(e) or not stop_whisper_servers():
                raise
            logging.warning(f"{e}. Unloaded Whisper to make room; trying Cohere again.")
            return _get_cohere_server(cli, model_path).transcribe(audio_bytes, language, timeout)


def _cohere_may_take(task: str, language: str) -> bool:
    """Would Cohere try this job? Whether it succeeds, or detects a language it doesn't know, is only seen later."""
    return bool(cohere_model) and task == 'transcribe' and not (language and language not in _COHERE_LANGUAGES)


def _try_cohere(audio_bytes: bytes, task: str, language: str, display_name: str) -> tuple:
    """(TranscriptionResult or None, language). None means Whisper should do this job: Cohere is off, doesn't
    know the language, can't translate, or failed. The language comes back so it isn't detected twice."""
    if not _cohere_may_take(task, language):
        return None, language
    setup = _cohere_setup()
    if setup is None:
        return None, language
    cli, name, model_path = setup
    try:
        if not language:
            # Cohere can guess the language but doesn't say which one it heard
            language = detect_language_whispercpp(_detection_clip(audio_bytes))
            logging.info(f"Detected language '{language}' for {display_name}")
            if language not in _COHERE_LANGUAGES:
                return None, language
        logging.info(f"Cohere Transcribe: transcribing {display_name} with {name}")
        data = _cohere_transcribe(cli, model_path, audio_bytes, language, max(asr_timeout, 3600))
        words = _cohere_words(data)
        if not words and any(seg.get('text', '').strip() for seg in data.get('transcription', [])):
            raise RuntimeError("crispasr returned text without word times")
        segments = _split_unspaced(words) if language in ('zh', 'ja') else split_segments(words, display_name)
        # None of Whisper's other checks: Cohere stays quiet over silence and music
        quality = _quality_report(segments, _wav_duration(audio_bytes), {}, display_name)
        for seg in segments:
            seg.pop('p', None)
        # A segment counts as heard if it has text or decoded words, which the filters can drop.
        raw_cues = sum(1 for seg in data.get('transcription', [])
                       if seg.get('text', '').strip() or any(w.get('text', '').strip() for w in seg.get('words') or []))
        return TranscriptionResult(segments=segments, language=language, quality=quality, model=name, raw_cues=raw_cues,
                                   engine="cohere"), language
    except Exception as e:
        logging.warning(f"Cohere Transcribe failed for {display_name} ({e}); using Whisper instead")
        return None, language


def _transcribe_whispercpp(audio_bytes: bytes, task: str, language: str, display_name: str) -> "TranscriptionResult":
    """Transcribe via whisper.cpp CLI subprocess. Returns a TranscriptionResult."""
    cohere_result, language = _try_cohere(audio_bytes, task, language, display_name)
    if cohere_result is not None:
        return cohere_result

    model_path = _ensure_whispercpp_model()

    tmp_dir = tempfile.mkdtemp(prefix='subgen_wcp_')
    audio_path = os.path.join(tmp_dir, 'audio')
    output_prefix = os.path.join(tmp_dir, 'out')
    json_path = output_prefix + '.json'

    try:
        with open(audio_path, 'wb') as f:
            f.write(audio_bytes)

        cmd = _whispercpp_base_cmd(model_path, audio_path, output_prefix) + [
            '-ojf',          # full JSON — includes per-token timestamps
            # whisper-cli defaults to English; 'auto' makes it detect the language instead
            '-l', language or 'auto',
        ]
        if vad_filter and _WHISPERCPP_VAD_SUPPORTED:
            vad_model = _ensure_whispercpp_vad_model()
            if vad_model:
                cmd += ['--vad', '-vm', vad_model, '-vt', str(vad_threshold)]
        if task == 'translate':
            cmd += ['--translate']

        # Never shorter than the previous fixed 3600s; ASR_TIMEOUT=900 for fast Bazarr failures must not kill long files
        timeout = max(asr_timeout, 3600)
        data = None
        if whisper_cpp_server:
            fields = dict(_WCP_SERVER_FIELDS, language=language or 'auto')
            if task == 'translate':
                fields['translate'] = 'true'
            try:
                server_json = _whisper_server_request(audio_bytes, fields, timeout, display_name)
                if server_json is not None:
                    logging.info(f"whisper.cpp: transcribed {display_name} with whisper-server")
                    data = _whisper_server_to_cli_json(server_json)
                    if language and not data['result']['language']:
                        data['result']['language'] = language
            except RuntimeError as e:
                logging.warning(f"{e}; transcribing {display_name} with whisper-cli instead")
        if data is None:
            logging.info(f"whisper.cpp: transcribing {display_name}")
            try:
                _run_whispercpp(cmd, timeout=timeout)
            except RuntimeError as e:
                # whisper.cpp's DTW aborts when a decoding window has under about 160 ms of audio
                if '--dtw' not in cmd:
                    raise
                logging.warning(f"{e}; transcribing {display_name} without DTW timing")
                i = cmd.index('--dtw')
                _run_whispercpp(cmd[:i] + cmd[i + 2:], timeout=timeout)
            with open(json_path, encoding='utf-8') as f:
                data = json.load(f)

        detected_language = data.get('result', {}).get('language', language or '')
        transcription = data.get('transcription', [])
        removed, speech = {}, None
        # A segment counts as heard if it has text or real (non-special) tokens, which the filters can drop.
        heard = [seg for seg in transcription
                 if seg.get('text', '').strip()
                 or any(t.get('text', '').strip() and not _WCP_SPECIAL_TOKEN.match(t['text'].strip())
                        for t in seg.get('tokens') or [])]
        raw_cues = len(heard)
        if hallucination_filter:
            transcription, removed["loops"] = _drop_loop_segments(transcription)
            if speech_check:
                speech = _vad_speech_segments(audio_path)
        text_language = 'en' if task == 'translate' else detected_language
        words = _wcp_tokens_to_words(transcription, text_language)

        if words:
            segments = split_segments(words, display_name, text_language)
            logging.info(f"whisper.cpp: {len(transcription)} raw segments → {len(segments)} after Netflix split for {display_name}")
        else:
            # Fallback: raw segment text (no word timestamps available)
            segments = []
            for seg in transcription:
                offsets = seg.get('offsets', {})
                text = _WCP_SPEAKER_DASH.sub('', seg.get('text', '').strip()).strip()
                if text:
                    segments.append({
                        'start': offsets.get('from', 0) / 1000.0,
                        'end':   offsets.get('to',   0) / 1000.0,
                        'text':  text,
                    })
            logging.info(f"whisper.cpp: {len(segments)} segments (no token data) for {display_name}")
            if hallucination_filter:
                segments, credits = _drop_credit_cues(segments)
                _log_hallucinations(0, credits, display_name)

        if speech is not None:
            segments, removed["unsupported"] = _drop_unsupported_cues(segments, speech)
            if removed["unsupported"]:
                logging.info(f"Removed {removed['unsupported']} cue(s) with no speech under them in {display_name} (Whisper hallucinations)")
        if removed.get("loops"):
            logging.info(f"Removed {removed['loops']} looping passage(s) in {display_name} (Whisper hallucinations)")
        before = len(segments)
        segments = _drop_silent_segments(segments, audio_bytes, display_name)
        removed["silent"] = before - len(segments)
        quality = _quality_report(segments, _wav_duration(audio_bytes), removed, display_name)
        for seg in segments:
            seg.pop("p", None)  # internal; outputs carry only start/end/text
        # When every cue was removed, check the audio under each cue Whisper returned, whichever filter
        # removed it (the speech check usually takes "Thank you." over silence before the silence check
        # sees it). If all of it is silent, the file has no speech; text invented over sound stays filtered.
        over_silence = False
        if heard and not segments:
            windows = [(seg.get('offsets', {}).get('from', 0) / 1000.0, seg.get('offsets', {}).get('to', 0) / 1000.0)
                       for seg in heard]
            silent = _silent_windows(windows, audio_bytes, display_name)
            over_silence = bool(silent) and all(silent)
        # Music or other sound with no voice: Silero ran on the whole track and said it found no speech at all.
        no_voice = bool(heard) and not segments and not over_silence and getattr(speech, 'heard_none', False)
        return TranscriptionResult(segments=segments, language=detected_language, quality=quality, raw_cues=raw_cues,
                                   over_silence=over_silence, no_voice=no_voice, engine="whispercpp")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


_WHISPERCPP_DEFAULT_REPO = "ggerganov/whisper.cpp"

# Map WHISPER_MODEL friendly names → (gguf_filename, hf_repo).
# Used to auto-derive WHISPER_CPP_MODEL when it isn't set explicitly.
_D = _WHISPERCPP_DEFAULT_REPO  # shorthand
_DISTIL35 = "distil-whisper/distil-large-v3.5-ggml"
_DISTIL3  = "distil-whisper/distil-large-v3-ggml"

_WHISPER_MODEL_TO_GGUF = {
    # distil models
    "distil-large-v3.5":       ("ggml-model.bin",                _DISTIL35),
    "distil-large-v3":         ("ggml-distil-large-v3.bin",      _DISTIL3),
    "distil-large-v3.fp32":    ("ggml-distil-large-v3.fp32.bin", _DISTIL3),
    # large
    "large-v3-turbo":          ("ggml-large-v3-turbo.bin",       _D),
    "large-v3-turbo-q5_0":     ("ggml-large-v3-turbo-q5_0.bin", _D),
    "large-v3-turbo-q8_0":     ("ggml-large-v3-turbo-q8_0.bin", _D),
    "large-v3":                ("ggml-large-v3.bin",             _D),
    "large-v3-q5_0":           ("ggml-large-v3-q5_0.bin",       _D),
    "large-v2":                ("ggml-large-v2.bin",             _D),
    "large-v2-q5_0":           ("ggml-large-v2-q5_0.bin",       _D),
    "large-v2-q8_0":           ("ggml-large-v2-q8_0.bin",       _D),
    "large-v1":                ("ggml-large-v1.bin",             _D),
    # medium
    "medium":                  ("ggml-medium.bin",               _D),
    "medium-q5_0":             ("ggml-medium-q5_0.bin",          _D),
    "medium-q8_0":             ("ggml-medium-q8_0.bin",          _D),
    "medium.en":               ("ggml-medium.en.bin",            _D),
    "medium.en-q5_0":          ("ggml-medium.en-q5_0.bin",       _D),
    "medium.en-q8_0":          ("ggml-medium.en-q8_0.bin",       _D),
    # small
    "small":                   ("ggml-small.bin",                _D),
    "small-q5_1":              ("ggml-small-q5_1.bin",           _D),
    "small-q8_0":              ("ggml-small-q8_0.bin",           _D),
    "small.en":                ("ggml-small.en.bin",             _D),
    "small.en-q5_1":           ("ggml-small.en-q5_1.bin",        _D),
    "small.en-q8_0":           ("ggml-small.en-q8_0.bin",        _D),
    # base
    "base":                    ("ggml-base.bin",                 _D),
    "base-q5_1":               ("ggml-base-q5_1.bin",            _D),
    "base-q8_0":               ("ggml-base-q8_0.bin",            _D),
    "base.en":                 ("ggml-base.en.bin",              _D),
    "base.en-q5_1":            ("ggml-base.en-q5_1.bin",         _D),
    "base.en-q8_0":            ("ggml-base.en-q8_0.bin",         _D),
    # tiny
    "tiny":                    ("ggml-tiny.bin",                 _D),
    "tiny-q5_1":               ("ggml-tiny-q5_1.bin",            _D),
    "tiny-q8_0":               ("ggml-tiny-q8_0.bin",            _D),
    "tiny.en":                 ("ggml-tiny.en.bin",              _D),
    "tiny.en-q5_1":            ("ggml-tiny.en-q5_1.bin",         _D),
    "tiny.en-q8_0":            ("ggml-tiny.en-q8_0.bin",         _D),
}

# For users who set WHISPER_CPP_MODEL to an explicit filename path.
# Only needed for filenames that can't be looked up via _WHISPER_MODEL_TO_GGUF.
_WHISPERCPP_REPO_BY_FILENAME = {
    f: repo for (f, repo) in _WHISPER_MODEL_TO_GGUF.values()
}


def _ensure_whispercpp_model() -> str:
    """Return the local path to the whisper.cpp GGUF model, downloading from HuggingFace if missing."""
    global whisper_cpp_model

    # Auto-derive from WHISPER_MODEL when WHISPER_CPP_MODEL is not explicitly set.
    if not whisper_cpp_model:
        entry = _WHISPER_MODEL_TO_GGUF.get(whisper_model)
        if not entry:
            raise RuntimeError(
                f"WHISPER_CPP_MODEL is not set and WHISPER_MODEL='{whisper_model}' has no "
                f"known GGUF mapping. Set WHISPER_CPP_MODEL to the path of your .bin file."
            )
        derived_filename, derived_repo = entry
        whisper_cpp_model = os.path.join(model_location, derived_filename)
        logging.info(f"WHISPER_CPP_MODEL not set; derived '{derived_filename}' from WHISPER_MODEL={whisper_model}")

    if os.path.isfile(whisper_cpp_model):
        return whisper_cpp_model

    filename = os.path.basename(whisper_cpp_model)
    dest_dir = os.path.dirname(os.path.abspath(whisper_cpp_model)) or model_location
    os.makedirs(dest_dir, exist_ok=True)

    # Repo priority: explicit env override > filename map > WHISPER_MODEL map > default
    derived_repo = _WHISPER_MODEL_TO_GGUF.get(whisper_model, (None, None))[1]
    repo_id = whisper_cpp_repo or _WHISPERCPP_REPO_BY_FILENAME.get(filename) or derived_repo or _WHISPERCPP_DEFAULT_REPO
    logging.info(f"whisper.cpp model not found at {whisper_cpp_model}; downloading {filename} from {repo_id} on HuggingFace...")
    try:
        from huggingface_hub import hf_hub_download
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=dest_dir,
        )
        whisper_cpp_model = downloaded
        logging.info(f"whisper.cpp model downloaded to {whisper_cpp_model}")
    except Exception as exc:
        raise RuntimeError(f"Failed to download whisper.cpp model '{filename}' from {repo_id}: {exc}") from exc

    return whisper_cpp_model


def start_model():
    global model
    if transcribe_backend == 'whispercpp':
        _ensure_whispercpp_model()
        return
    # Let a cleanup that is already unloading finish first (#405): otherwise this sees the model that is
    # being unloaded as still loaded. Callers are counted as busy before they get here, so a cleanup that
    # starts later finds the system not idle and skips. Not held across the load.
    with model_cleanup_lock:
        pass
    with model_load_lock:
        if model is None:
            logging.debug("Model was purged, need to re-create")
            _preload_cuda_libraries()
            import faster_whisper
            model = faster_whisper.WhisperModel(whisper_model, download_root=model_location, device=transcribe_device, cpu_threads=whisper_threads, num_workers=concurrent_transcriptions, compute_type=compute_type)

def _fw_language(detected) -> str:
    """Language code from faster-whisper's detect_language().

    It returns (language, probability) in older releases and
    (language, probability, all_language_probs) in 1.2+, so take the first item."""
    return detected[0]


def _preload_cuda_libraries() -> None:
    """Load torch's bundled CUDA libraries before faster-whisper uses the GPU.

    CTranslate2 dlopens libcublas.so.12 at the first CUDA call. In images where cuBLAS
    only ships inside torch's pip wheels it isn't on the loader path, and faster-whisper
    fails with "Library libcublas.so.12 is not found or cannot be loaded". main imported
    torch at startup, which loaded them as a side effect; do the same, only when needed.
    """
    if transcribe_device.lower() not in ('cuda', 'gpu'):
        return
    try:
        import torch  # noqa: F401
    except ImportError:
        pass


def schedule_model_cleanup():
    """Schedule model cleanup with a delay to allow concurrent requests.
    
    Properly joins cancelled timers to prevent thread accumulation."""
    global model_cleanup_timer, model_cleanup_lock
    
    previous_timer = None
    with model_cleanup_lock:
        # Cancel any existing timer
        if model_cleanup_timer is not None:
            model_cleanup_timer.cancel()
            logging.debug("Cancelled previous model cleanup timer")
            previous_timer = model_cleanup_timer

        # Schedule a new cleanup timer
        model_cleanup_timer = Timer(model_cleanup_delay, perform_model_cleanup)
        model_cleanup_timer.daemon = True
        model_cleanup_timer.start()
        logging.debug(f"Model cleanup scheduled in {model_cleanup_delay} seconds")

    # Join outside the lock to avoid deadlock if the callback already started
    if previous_timer is not None:
        previous_timer.join(timeout=1)

def perform_model_cleanup():
    """Actually perform the model cleanup."""
    global model, model_cleanup_timer, model_cleanup_lock, active_direct_tasks
    
    with model_cleanup_lock: 
        logging.debug("Executing scheduled model cleanup")
        
        with active_direct_tasks_lock:
            system_is_idle = task_queue.is_idle() and active_direct_tasks == 0
            
        if system_is_idle and not clear_vram_on_complete and _cohere_leads():
            if stop_whisper_servers():
                logging.info("whisper-server stopped; Cohere stays loaded")
        elif clear_vram_on_complete and system_is_idle:
            logging.debug("Queue and direct tasks idle; clearing model from memory.")
            if model: 
                try:
                    model.model.unload_model()
                    del model
                    model = None
                    logging.info("Model unloaded from memory")
                except Exception as e:
                    logging.error(f"Error unloading model: {e}")
            
            if transcribe_backend == 'whispercpp' and stop_whisper_servers():
                logging.info("whisper-server stopped; the model is unloaded until the next job")
            if stop_cohere_server():
                logging.info("Cohere server stopped; the model is unloaded until the next job")
            if transcribe_backend != 'whispercpp' and transcribe_device.lower() == 'cuda':
                try:
                    import torch
                    torch.cuda.empty_cache()
                    logging.debug("CUDA cache cleared.")
                except Exception as e:
                    logging.error(f"Error clearing CUDA cache: {e}")
        else:
            logging.debug("Queue not idle or clear_vram disabled; skipping model cleanup")
        
        if os.name != 'nt': # don't garbage collect on Windows
            gc.collect()
            if sys.platform == 'linux':  # malloc_trim is glibc-only
                ctypes.CDLL(ctypes.util.find_library('c')).malloc_trim(0)
        
        model_cleanup_timer = None

def delete_model():
    """
    Only schedules a cleanup timer if the system is actually idle.
    This prevents unnecessary timer resets when a large batch is being processed.
    """
    global active_direct_tasks
    # 1. If we aren't supposed to clear VRAM, don't bother with timers at all, unless Whisper is only
    # helping Cohere: then it still unloads when idle.
    if not clear_vram_on_complete and not _cohere_leads():
        return

    # 2. Only schedule cleanup if the queue is empty AND no other workers are processing.
    with active_direct_tasks_lock:
        system_is_idle = task_queue.is_idle() and active_direct_tasks == 0

    if system_is_idle:
        schedule_model_cleanup()
    else:
        # If there are 10 items left in the queue, we simply do nothing. 
        # The very last worker to finish the last item will trigger the timer.
        logging.debug("Tasks still in queue or processing; skipping model cleanup scheduling.")

def is_audio_file_extension(file_extension):
    return file_extension.casefold() in AUDIO_EXTENSIONS

def write_lrc(result, file_path):
    with open(file_path, "w", encoding="utf-8") as file:
        for segment in result.segments:
            start_ms = _cue_millis(segment.get("start"))
            if start_ms is None:
                continue
            if "end" in segment:
                end_ms = _cue_millis(segment.get("end"))
                if end_ms is None or end_ms <= start_ms:
                    continue
            centis = round(start_ms / 10)
            minutes, rem = divmod(centis, 6000)
            secs, fraction = divmod(rem, 100)
            # One line per cue, since some players ignore text after a newline. Wrapped subtitle
            # lines become a space, not nothing ("of\na pony" must not become "ofa pony").
            text = " ".join(str(segment.get("text") or "").split())
            file.write(f"[{minutes:02d}:{secs:02d}.{fraction:02d}]{text}\n")

def send_completion_webhook(source_file_path: str, subtitle_file_path: str, language: LanguageCode, task_type: str):
    """Sends a JSON POST request to a configured webhook URL upon task completion."""
    if not webhook_url_completed:
        return
        
    # Dynamically make it past-tense (transcribe -> transcribed, translate -> translated)
    event_status = f"{task_type}d" if task_type in["transcribe", "translate"] else task_type
        
    payload = {
        "event": event_status,
        "file": os.path.abspath(source_file_path),
        "subtitle": os.path.abspath(subtitle_file_path),
        "language": language.to_iso_639_1()
    }
    
    try:
        logging.info(f"Sending completion webhook ({event_status}) to {webhook_url_completed}")
        response = requests.post(webhook_url_completed, json=payload, timeout=10)
        response.raise_for_status()
        logging.debug(f"Webhook successfully delivered. Status code: {response.status_code}")
    except Exception as e:
        logging.error(f"Failed to send completion webhook: {e}")

def gen_subtitles(file_path: str, transcription_type: str, force_language: LanguageCode = LanguageCode.NONE, audio_tracks=None, job=None) -> str:
    """Generates subtitles for a video file.

    Args:
        file_path: str - The path to the video file.
        transcription_type: str - The type of transcription or translation to perform.
        force_language: LanguageCode - The language to force for transcription or translation.
        audio_tracks: Pre-fetched audio track list; fetched from file if not provided.

    Returns:
        OUTCOME_WRITTEN once the subtitle file exists (a failing completion webhook does not
        change that), OUTCOME_NO_SPEECH if the backend returned no cues at all or every cue
        sat on silent audio, OUTCOME_FILTERED if the filters removed every cue and some were
        over sound, or
        OUTCOME_FAILED if an error ended the job.
    """

    try:
        _check_translation_allowed(transcription_type, force_language.to_iso_639_1())

        # Check if the file is an audio file before trying to extract audio
        file_name, file_extension = os.path.splitext(file_path)
        is_audio_file = is_audio_file_extension(file_extension)

        extracted_audio_file = handle_multiple_audio_tracks(file_path, force_language, audio_tracks=audio_tracks)
        if job is not None:
            # A no-speech result is only remembered for the audio track the key names. With several tracks,
            # that is the track chosen without the detected language, and extraction must have worked.
            tracks = audio_tracks if audio_tracks is not None else get_audio_tracks(file_path)
            chosen = _chosen_audio_track(tracks, force_language)
            keyed = _chosen_audio_track(tracks, LanguageCode.NONE if job.get('language_detected') else force_language)
            if chosen is not None and (not extracted_audio_file or keyed is None or keyed['index'] != chosen['index']):
                job['track_fallback'] = True
        display_name = os.path.basename(file_path)

        def local():
            _check_model_can_translate(transcription_type, force_language.to_iso_639_1())
            start_model()
            if transcribe_backend == 'whispercpp':
                # A chosen track arrives as WAV bytes; otherwise extract the default audio track.
                audio_bytes = extracted_audio_file or _media_file_to_wav(file_path)
                if not audio_bytes:
                    raise RuntimeError(f"could not extract audio from {display_name}")
                result = _transcribe_whispercpp(
                    audio_bytes, transcription_type, force_language.to_iso_639_1() or '', display_name,
                )
            else:
                data = file_path
                if extracted_audio_file:
                    # handle_multiple_audio_tracks returns WAV bytes; wrap in BytesIO for faster-whisper
                    data = io.BytesIO(extracted_audio_file)

                fw_kwargs = {k: v for k, v in kwargs.items() if k not in _STABLE_TS_KWARGS}
                fw_call = {
                    "language": force_language.to_iso_639_1() or None,
                    "task": transcription_type,
                    "word_timestamps": True,
                    "vad_filter": vad_filter,
                    "condition_on_previous_text": False,
                    **fw_kwargs,
                }

                fw_segments_gen, info = model.transcribe(data, **fw_call)
                fw_segments = _consume_segments_with_progress(fw_segments_gen, info, display_name)
                words = extract_words(fw_segments)
                result = TranscriptionResult(
                    segments=split_segments(words, display_name, 'en' if transcription_type == 'translate' else info.language),
                    language=info.language,
                    raw_cues=sum(1 for seg in fw_segments if seg.text.strip() or any(w.word.strip() for w in seg.words or [])),
                    engine="faster-whisper",
                )
            return result

        result = _route_transcription(
            local, lambda: _mermeow_pcm(extracted_audio_file or _media_file_to_wav(file_path)),
            transcription_type, force_language.to_iso_639_1() or None, job or {})

        if job is not None:
            job['engine'] = result.engine  # for the worker, which records a no-speech result by engine

        if not result.segments:
            # No speech: the backend returned nothing, or every cue it returned sat on silent audio
            # (Whisper's "Thank you." over silence). Text the filters removed over sound, such as loops
            # or invented credits over music, is a different result and must not be remembered as silence.
            reason = NO_SPEECH_SILENT
            if result.raw_cues and result.no_voice:
                logging.info(f"No voice heard in {display_name}: speech detection found no speech anywhere and all "
                             f"{result.raw_cues} cues Whisper returned were removed; no subtitle written.")
                outcome, reason = OUTCOME_NO_SPEECH, NO_SPEECH_NO_VOICE
            elif result.raw_cues and not result.over_silence:
                logging.info(f"All {result.raw_cues} cues in {display_name} were removed by the subtitle filters; no subtitle written.")
                outcome = OUTCOME_FILTERED
            elif result.raw_cues:
                logging.info(f"No speech found in {display_name}: all {result.raw_cues} cues Whisper returned were over silence; "
                             "no subtitle written.")
                outcome = OUTCOME_NO_SPEECH
            else:
                logging.info(f"No speech found in {display_name}; no subtitle written.")
                outcome = OUTCOME_NO_SPEECH
            if job is not None:
                job['no_speech_reason'] = reason  # for the worker, which records it with the no-speech result
            _publish_result(file_path, result)
            return outcome

        appendLine(result)

        output_language = LanguageCode.from_string(result.language)
        subtitle_file_path = ""

        # If it is an audio file, write the LRC file
        if is_audio_file and lrc_for_audio_files:
            subtitle_file_path = file_name + '.lrc'
            write_lrc(result, subtitle_file_path)
        else:
            subtitle_file_path = name_subtitle(file_path, output_language)
            segments_to_srt(result.segments, filepath=subtitle_file_path)

        # Trigger the downstream webhook
        send_completion_webhook(file_path, subtitle_file_path, output_language, transcription_type)

        # Provide the generated subtitle result to any waiting ASR endpoint requests
        _publish_result(file_path, result)
        return OUTCOME_WRITTEN

    except Exception as e:
        logging.error(f"Error processing or transcribing {file_path} in {force_language}: {e}")
        # FIX: Inform waiting ASR endpoint requests of the error so they don't hang
        _publish_result(file_path, error=str(e))
        return OUTCOME_FAILED

    finally:
        delete_model()
        
def define_subtitle_language_naming(language: LanguageCode, type):
    """
    Determines the naming format for a subtitle language based on the given type. 

    Args:
        language (LanguageCode): The language code object containing methods to get different formats of the language name.
        type (str): The type of naming format desired, such as 'ISO_639_1', 'ISO_639_2_T', 'ISO_639_2_B', 'NAME', or 'NATIVE'.

    Returns:
        str: The language name in the specified format. If an invalid type is provided, it defaults to the language's name.
    """
    if subtitle_language_name:
        return subtitle_language_name
    # If we are translating, then we ALWAYS output an english file.
    # This MUST come before switch_dict is built: its values are bound methods,
    # captured against whatever `language` refers to at construction time. Rebinding
    # `language` afterwards would leave them pointing at the original language.
    if transcribe_or_translate == 'translate':
        language = LanguageCode.ENGLISH
    switch_dict = {
        "ISO_639_1": language.to_iso_639_1,
        "ISO_639_2_T": language.to_iso_639_2_t,
        "ISO_639_2_B": language.to_iso_639_2_b,
        "NAME": language.to_name,
        "NATIVE": lambda: language.to_name(in_english=False)
    }
    return switch_dict.get(type, language.to_name)()

def name_subtitle(file_path: str, language: LanguageCode) -> str:
    """
    Name the subtitle file to be written, based on the source file and the language of the subtitle. 
    
    Args: 
        file_path: The path to the source file.
        language: The language of the subtitle.
    
    Returns:
        The name of the subtitle file to be written.
    """
    subgen_part = ".subgen" if show_in_subname_subgen else ""
    model_part = f".{whisper_model}" if show_in_subname_model else ""
    lang_part = define_subtitle_language_naming(language, subtitle_language_naming_type)
    
    return f"{os.path.splitext(file_path)[0]}{subgen_part}{model_part}.{lang_part}.srt"
    
def _chosen_audio_track(audio_tracks, language):
    """The track handle_multiple_audio_tracks extracts: None for a file with at most one audio track
    (the default track is used), else the track of the language, falling back to the first non-commentary one."""
    if len(audio_tracks) <= 1:
        return None
    audio_track = get_audio_track_by_language(audio_tracks, language) if language is not None else None
    return audio_track or next((t for t in audio_tracks if not t.get('commentary')), audio_tracks[0])

def handle_multiple_audio_tracks(file_path: str, language: LanguageCode | None = None, audio_tracks=None) -> bytes | None:
    """
    Handles the possibility of a media file having multiple audio tracks.

    Returns bytes directly instead of BytesIO to prevent memory leak.
    If the media file has multiple audio tracks, extracts the audio track of
    the selected language; otherwise extracts the first audio track.

    Parameters:
    file_path (str): The path to the media file.
    language (LanguageCode | None): The language of the audio track to search for.
    audio_tracks: Pre-fetched audio track list; fetched from file if not provided.

    Returns:
    bytes | None: The audio data as bytes, or None if no audio track was extracted.
    """
    audio_bytes = None
    if audio_tracks is None:
        audio_tracks = get_audio_tracks(file_path)

    if len(audio_tracks) > 1:
        logging.debug(f"Handling multiple audio tracks from {file_path} and planning to extract audio track of language {language}")
        logging.debug(
            "Audio tracks:\n"
            + "\n".join([f"  - {track['index']}: {track['codec']} {track['language']} {('default' if track['default'] else '')}" for track in audio_tracks])
        )

        audio_track = _chosen_audio_track(audio_tracks, language)
        lang = audio_track['language']
        logging.info(f"Using audio track {audio_track['index']} ({lang.to_name() if hasattr(lang, 'to_name') else lang}, "
                     f"{audio_track.get('codec', '?')}) of {len(audio_tracks)} for {os.path.basename(file_path)}")

        audio_bytes = extract_audio_track_to_memory(file_path, audio_track["index"])
        if audio_bytes is None:
            logging.error(f"Failed to extract audio track {audio_track['index']} from {file_path}")
            return None
    return audio_bytes

def extract_audio_track_to_memory(input_video_path, track_index) -> bytes | None:
    """
    Extract a specific audio track from a video file to memory using FFmpeg. 

    Args:
        input_video_path (str): The path to the video file.
        track_index (int): The index of the audio track to extract. If None, skip extraction.

    Returns:
        bytes | None: The audio data as bytes, or None if extraction failed.
        
        Changed to return bytes directly instead of BytesIO to prevent memory leak.
        Previously returned BytesIO objects were never closed, causing memory leaks.
    """
    if track_index is None:
        logging.warning(f"Skipping audio track extraction for {input_video_path} because track index is None")
        return None

    try:
        output_args = dict(
            map=f"0:{track_index}",  # Select the specific audio track
            format="wav",
            ac=1,
            ar=16000,
            loglevel="quiet",
        )
        # Mapping one track makes ffmpeg start the output at that track's first sample, so a
        # track that starts after the rest of the file (common in WEB-DLs) loses its lead-in and
        # every subtitle comes out early by that much. Pad it back with silence.
        lead = _track_lead_seconds(input_video_path, track_index)
        if lead > 0.02:
            output_args["af"] = f"adelay={round(lead * 1000)}:all=1"
        out, _ = (
            ffmpeg.input(input_video_path)
            .output("pipe:", **output_args)
            .run(capture_stdout=True, capture_stderr=True)
        )
        # Return bytes directly instead of BytesIO to prevent memory leak
        return out

    except ffmpeg.Error as e:
        logging.error(f"FFmpeg error: {e.stderr.decode()}")
        return None

def _track_lead_seconds(path: str, track_index) -> float:
    """How much later a stream starts than the file as a whole (stream start_time - format start_time)."""
    try:
        probe = ffmpeg.probe(path)
        stream = next((st for st in probe.get("streams", []) if st.get("index") == int(track_index)), None)
        if stream is None:
            return 0.0
        return max(0.0, float(stream.get("start_time") or 0) - float(probe.get("format", {}).get("start_time") or 0))
    except Exception as e:
        logging.debug(f"Could not read start times for {path}: {e}")
        return 0.0


def get_audio_track_by_language(audio_tracks, language):
    """
    Returns the first audio track with the given language. 
    
    Args:
        audio_tracks (list): A list of dictionaries containing information about each audio track.
        language (str): The language of the audio track to search for. 
    
    Returns:
        dict: The first audio track with the given language, or None if no match is found.
    """
    matches = [track for track in audio_tracks if track['language'] == language]
    # Prefer the main track over a commentary track in the same language.
    return next((t for t in matches if not t.get('commentary')), matches[0] if matches else None)

def choose_transcribe_language(file_path, forced_language, audio_tracks=None):
    """
    Determines the language to be used for transcription based on the provided
    file path and language preferences.

    Args:
        file_path: The path to the file for which the audio tracks are analyzed.
        forced_language: The language to force for transcription if specified.
        audio_tracks: Pre-fetched audio track list; if None, fetched from file.

    Returns:
        The language code to be used for transcription. It prioritizes the
        `forced_language`, then the environment variable `force_detected_language_to`,
        then the preferred audio language if available, and finally the default
        language of the audio tracks. Returns LanguageCode.NONE if undetermined.
    """
    if forced_language:
        logging.debug(f"ENV FORCE_LANGUAGE is set: Forcing language to {forced_language}")
        return forced_language

    if force_detected_language_to:
        logging.debug(f"ENV FORCE_DETECTED_LANGUAGE_TO is set: Forcing detected language to {force_detected_language_to}")
        return force_detected_language_to

    if audio_tracks is None:
        audio_tracks = get_audio_tracks(file_path)

    preferred_track_language = find_language_audio_track(audio_tracks, preferred_audio_languages)

    if preferred_track_language:
        return preferred_track_language

    default_language = find_default_audio_track_language(audio_tracks)
    if default_language:
        logging.debug(f"Default language found: {default_language}")
        return default_language

    return LanguageCode.NONE
    

def _file_identity(path: str):
    """(size, mtime_ns) of path, or None if it can't be stat'ed."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


# Settings that change what an engine returns for the same audio. A no-speech record is only valid while all
# of these are unchanged. Found by following _route_transcription into _transcribe_whispercpp (command line,
# whisper-server fields, DTW, VAD and the speech check), _try_cohere/_run_crispasr, and the faster-whisper
# model load and transcribe() call in gen_subtitles (including SUBGEN_KWARGS). The Cohere settings are not here:
# a job Cohere may take never uses a record (_cohere_may_take). Left out because they only
# change speed or limits: WHISPER_THREADS, CONCURRENT_TRANSCRIPTIONS, timeouts, model cleanup and
# the subtitle layout settings (line length, cue length), which never turn a result with cues into none.
# The model (WHISPER_MODEL, WHISPER_CPP_MODEL, MODEL_PATH) is left out on purpose: a new model doesn't bring
# back files that have a record; see SKIP_NO_SPEECH_FILES for how to run them again.
_NO_SPEECH_SETTINGS = (
    'whisper_cpp_dtw', 'whisper_cpp_server', 'whisper_cpp_device',
    'whisper_cli_path', 'whisper_server_path', 'whisper_cpp_vad_model', '_vad_cli_path', 'ggml_backend',
    'transcribe_device', 'compute_type', 'kwargs', 'vad_filter', 'vad_threshold', 'hallucination_filter',
    'speech_check',
)
# Cohere is left out: it can fall back to Whisper at run time, so what ran can't be told from what was planned.
_LOCAL_ENGINES = ('whispercpp', 'faster-whisper')


def _no_speech_inputs(task: dict, engine: str = None):
    """What decides the transcription of a job, as a string: a no-speech record only holds for the same inputs.
    task has the job's transcribe_or_translate, force_language, audio_tracks, language_detected, detect_failed
    and track_fallback, which a queued job and the admission check in gen_subtitles_queue both know (the last
    is only set once the job has run). engine is the engine that produced the result when recording.

    None means a record can't be trusted for this job, so none is made or used: MERMEOW_MODE is on (a job may
    go to a service whose settings aren't visible), Cohere may take the job (it can fall back to Whisper), the
    language detection failed, or a different audio track than the keyed one was transcribed. The model is not
    part of the key: changing it doesn't bring back files that have a record (see SKIP_NO_SPEECH_FILES)."""
    mode = task.get('transcribe_or_translate') or transcribe_or_translate
    # A detected language is keyed as no language: admission can't know it, and sees the untagged file.
    language = LanguageCode.NONE if task.get('language_detected') else task.get('force_language') or LanguageCode.NONE
    lang = language.to_iso_639_1() or ''
    if (_mermeow_mode() != 'disabled' or _cohere_may_take(mode, lang) or task.get('detect_failed')
            or task.get('track_fallback')):
        return None
    track = _chosen_audio_track(task.get('audio_tracks') or [], language)
    if lang:
        detect = 'none'
    else:
        detect = f"on:{detect_language_length}:{detect_language_offset}" if should_whisper_detect_audio_language else 'off'
    values = {name: globals()[name] for name in _NO_SPEECH_SETTINGS}
    digest = hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:16]
    engine = engine or ('whispercpp' if transcribe_backend == 'whispercpp' else 'faster-whisper')
    return (f"engine={engine};task={mode};lang={lang};track={track['index'] if track else ''};"
            f"detect={detect};settings={digest}")


class _ProbeCache:
    """
    Probes each media file once with ffprobe and caches the stream facts the skip checks read.

    Only raw stream facts are cached (type, codec, channels, language/title tags, disposition flags),
    never skip decisions, so config changes (e.g. IGNORE_FORCED_SUBTITLES) apply immediately.
    Entries are keyed by the path as given plus st_size and st_mtime_ns; any mismatch re-probes.
    Layer 1 is a bounded in-process LRU memo (always on). Layer 2 is a sqlite store at the path given
    to configure(), next to the models by default (PROBE_CACHE_PATH, see _resolve_probe_cache_path).
    Any sqlite error logs one warning and falls back to the memo for the rest of the process.
    Failed probes are never cached.

    The same store also remembers files where a transcription found no speech (no_speech table, or
    no_voice for files where Silero heard no voice at all), keyed
    like the probe rows and valid only for the same size, mtime_ns and inputs (see _no_speech_inputs), with
    the reason it was recorded (NO_SPEECH_SILENT or NO_SPEECH_NO_VOICE). Those records are kept in
    memory too, so with no store (PROBE_CACHE_PATH=none, an unreliable filesystem, or a sqlite error)
    they last for the run only.
    """
    SCHEMA_VERSION = "1"
    NO_SPEECH_VERSION = "1"  # versioned apart from probe, so rebuilding one table never costs the other's rows
    # no_voice rows live in their own table, so code that only knows no_speech never drops or misreads them.
    NO_VOICE_VERSION = "1"
    _REASON_TABLES = {NO_SPEECH_SILENT: "no_speech", NO_SPEECH_NO_VOICE: "no_voice"}
    MEMO_SIZE = 4096

    def __init__(self):
        self._lock = threading.Lock()
        self._memo = OrderedDict()
        self._inflight = {}  # path -> Event set when the probe running in some thread finishes
        self._no_speech = {}  # path -> (size, mtime_ns, inputs, reason); mirrors the no_speech table
        self._db_path = ""
        self._db = None
        self._db_failed = False

    def configure(self, db_path: str = "") -> None:
        """Set the persistent store path ('' disables it) and reset in-process state."""
        with self._lock:
            self._close_db()
            self._db_path, self._db_failed = db_path or "", False
            self._memo.clear()
            self._no_speech.clear()

    def _close_db(self) -> None:
        if self._db is not None:
            try:
                self._db.close()
            except Exception:
                pass
        self._db = None

    def _disable_db(self, e: Exception) -> None:
        if not self._db_failed:
            logging.warning(f"Probe cache at {self._db_path} unavailable, continuing without persistence: {e}")
        self._db_failed = True
        self._close_db()

    def _get_db(self):
        """Lazily open the store. Caller holds self._lock. Returns None when disabled or broken."""
        if not self._db_path or self._db_failed:
            return None
        if self._db is None:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self._db_path)), exist_ok=True)
                # Owner-only, since it lists media paths and titles; SQLite gives -wal/-shm the same mode.
                # O_CREAT without O_EXCL leaves a file another process just created alone.
                os.close(os.open(self._db_path, os.O_RDWR | os.O_CREAT, 0o600))
                db = sqlite3.connect(self._db_path, timeout=5, check_same_thread=False, isolation_level=None)
                try:
                    db.execute("PRAGMA journal_mode=WAL")
                except sqlite3.OperationalError:
                    pass  # another process is converting the file right now; it ignores the busy timeout
                # A lost write only means a re-probe, so skip the per-commit fsync (costly on ZFS/NFS).
                db.execute("PRAGMA synchronous=NORMAL")
                # IMMEDIATE makes concurrent cold starts queue on the busy timeout instead of racing.
                db.execute("BEGIN IMMEDIATE")
                try:
                    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
                    row = db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
                    if row is None or row[0] != self.SCHEMA_VERSION:
                        db.execute("DROP TABLE IF EXISTS probe")
                        db.execute("CREATE TABLE probe (path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, facts TEXT)")
                        db.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)", (self.SCHEMA_VERSION,))
                    # Added without a SCHEMA_VERSION bump so a cache file from an older release keeps its probe rows.
                    for table, version in (("no_speech", self.NO_SPEECH_VERSION), ("no_voice", self.NO_VOICE_VERSION)):
                        row = db.execute("SELECT value FROM meta WHERE key=?", (f"{table}_version",)).fetchone()
                        if row is None or row[0] != version:
                            db.execute(f"DROP TABLE IF EXISTS {table}")
                            db.execute(f"CREATE TABLE {table} "
                                       "(path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, inputs TEXT, recorded_at INTEGER)")
                            db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (f"{table}_version", version))
                    db.execute("COMMIT")
                except Exception:
                    db.execute("ROLLBACK")
                    raise
                self._db = db
            except Exception as e:
                self._disable_db(e)
                return None
        return self._db

    @staticmethod
    def _extract(probe_result: dict) -> dict:
        """Reduce ffprobe output to the raw per-stream facts the skip helpers read."""
        streams = []
        for s in probe_result.get("streams", []):
            tags = s.get("tags", {}) or {}
            disp = s.get("disposition", {}) or {}
            streams.append({
                "index": s.get("index", 0),
                "codec_type": s.get("codec_type"),
                "codec_name": s.get("codec_name"),
                "channels": s.get("channels", 0),
                "tags": {k: tags[k] for k in ("language", "title") if k in tags},
                "disposition": {k: disp[k] for k in ("default", "forced", "original", "comment") if k in disp},
            })
        return {"streams": streams}

    def get_facts(self, path: str, probe, speculative: bool = False):
        """
        Return {'streams': [...]} for path, probing with `probe(path)` (ffmpeg.probe) on a miss.
        Returns None if the file cannot be stat'ed or probed. speculative=True is for prefetch: it
        skips a file another thread is already probing and logs failures at debug level, since the
        real lookup retries and reports them.
        """
        log_failure = logging.debug if speculative else logging.warning
        try:
            st = os.stat(path)
            size, mtime_ns = st.st_size, st.st_mtime_ns
        except OSError as e:
            log_failure(f"Could not stat {path}: {e}")
            return None

        # Several threads can ask for the same path (scan prefetch vs. the decision loop). One probes
        # and the others wait for it, then look again; looking up and claiming under one lock means
        # no caller starts a second probe after the first has stored its result. A caller waits for
        # at most one probe: if that one failed, it retries straight away like everyone else.
        waited = False
        while True:
            with self._lock:
                hit = self._memo.get(path)
                if hit and hit[0] == size and hit[1] == mtime_ns:
                    self._memo.move_to_end(path)
                    return hit[2]
                db = self._get_db()
                if db is not None:
                    try:
                        row = db.execute("SELECT size, mtime_ns, facts FROM probe WHERE path=?", (path,)).fetchone()
                        if row and row[0] == size and row[1] == mtime_ns:
                            facts = json.loads(row[2])
                            self._remember(path, size, mtime_ns, facts)
                            return facts
                    except Exception as e:
                        self._disable_db(e)
                waiting_on = self._inflight.get(path)
                if waiting_on is None or waited:
                    done = threading.Event()
                    self._inflight.setdefault(path, done)
                    break
                if speculative:
                    return None
            waiting_on.wait()
            waited = True

        try:
            try:
                facts = self._extract(probe(path))
            except Exception as e:
                stderr = getattr(e, "stderr", None)  # ffmpeg.Error carries ffprobe's stderr as bytes
                if isinstance(stderr, bytes) and stderr.strip():
                    cause = stderr.decode(errors="replace").strip().splitlines()[-1][-300:]
                else:
                    cause = f"{type(e).__name__}: {e}"
                log_failure(f"Probe failed for {path}, not caching: {cause}")
                return None

            with self._lock:
                self._remember(path, size, mtime_ns, facts)
                db = self._get_db()
                if db is not None:
                    try:
                        db.execute("INSERT OR REPLACE INTO probe VALUES (?, ?, ?, ?)", (path, size, mtime_ns, json.dumps(facts)))
                        db.commit()
                    except Exception as e:
                        self._disable_db(e)
            return facts
        finally:
            with self._lock:
                if self._inflight.get(path) is done:
                    del self._inflight[path]
            done.set()

    def record_no_speech(self, path: str, size: int, mtime_ns: int, inputs: str, reason: str = NO_SPEECH_SILENT) -> None:
        """Remember that transcribing path with these inputs (see _no_speech_inputs) found no speech, and why
        (NO_SPEECH_SILENT or NO_SPEECH_NO_VOICE). size and mtime_ns are the file's identity from before the job ran."""
        with self._lock:
            self._no_speech[path] = (size, mtime_ns, inputs, reason)
            db = self._get_db()
            if db is not None:
                try:
                    db.execute("BEGIN")
                    for r, table in self._REASON_TABLES.items():  # a path has at most one record
                        if r == reason:
                            db.execute(f"INSERT OR REPLACE INTO {table} VALUES (?, ?, ?, ?, ?)",
                                       (path, size, mtime_ns, inputs, int(time.time())))
                        else:
                            db.execute(f"DELETE FROM {table} WHERE path=?", (path,))
                    db.execute("COMMIT")
                except Exception as e:
                    self._disable_db(e)

    def clear_no_speech(self, path: str) -> None:
        """Forget any no-speech record for path."""
        with self._lock:
            self._clear_no_speech_locked(path)

    def _clear_no_speech_locked(self, path: str) -> None:
        self._no_speech.pop(path, None)
        db = self._get_db()
        if db is not None:
            try:
                db.execute("BEGIN")
                for table in self._REASON_TABLES.values():
                    db.execute(f"DELETE FROM {table} WHERE path=?", (path,))
                db.execute("COMMIT")
            except Exception as e:
                self._disable_db(e)

    def no_speech_recorded(self, path: str, inputs: str) -> Optional[str]:
        """The recorded reason if path was transcribed with the same inputs before and had no speech, and is
        still the same file (size and mtime_ns); otherwise None. A record for a changed file or other inputs
        is deleted."""
        identity = _file_identity(path)
        if identity is None:
            return None
        with self._lock:
            key = (*identity, inputs)
            rec = self._no_speech.get(path)
            if rec is not None and rec[:3] == key:
                return rec[3]
            # Check each table's row on its own: a process running the release before no_voice may have
            # written a no_speech row next to a valid no_voice row, and only the stale one is deleted.
            found = [rec] if rec is not None else []
            db = self._get_db()
            if db is not None:
                found = []
                try:
                    for reason, table in self._REASON_TABLES.items():
                        row = db.execute(f"SELECT size, mtime_ns, inputs FROM {table} WHERE path=?", (path,)).fetchone()
                        if row:
                            found.append((*row, reason))
                except Exception as e:
                    self._disable_db(e)
            match = next((r for r in found if r[:3] == key), None)
            stale = [r[3] for r in found if r is not match]
            if match is None:
                self._no_speech.pop(path, None)
            else:
                self._no_speech[path] = match
            db = self._get_db() if stale else None
            if db is not None:
                try:
                    db.execute("BEGIN")
                    for reason in stale:
                        db.execute(f"DELETE FROM {self._REASON_TABLES[reason]} WHERE path=?", (path,))
                    db.execute("COMMIT")
                except Exception as e:
                    self._disable_db(e)
            return match[3] if match else None

    def _remember(self, path, size, mtime_ns, facts) -> None:
        self._memo[path] = (size, mtime_ns, facts)
        self._memo.move_to_end(path)
        while len(self._memo) > self.MEMO_SIZE:
            self._memo.popitem(last=False)


_PROBE_CACHE_FILENAME = 'subgen_probe_cache.db'
_MOUNTS_FILE = '/proc/self/mounts'
# sqlite WAL needs working file locks and shared memory, which network filesystems don't reliably provide.
# fuse.shfs is Unraid's /mnt/user layer, which has a long record of sqlite corruption; exclusive shares
# and direct pool paths (/mnt/cache/...) bypass it and report the pool's own filesystem instead.
_SQLITE_UNSAFE_FS_TYPES = frozenset({'nfs', 'nfs4', 'cifs', 'smb3', 'smbfs', 'ncpfs', 'afs', 'ceph', '9p',
                                     'glusterfs', 'fuse.glusterfs', 'fuse.sshfs', 'fuse.rclone', 'fuse.s3fs',
                                     'fuse.shfs'})
_UNRAID_SHFS_HINT = (" On Unraid, make the appdata share exclusive to one pool or map the pool path "
                     "(e.g. /mnt/cache/appdata) instead of /mnt/user.")


def _mount_fs_type(path: str) -> Optional[str]:
    """Filesystem type of the mount holding path, or None if /proc/self/mounts can't be read."""
    path = os.path.realpath(path)
    try:
        # Bytes: mountpoints can hold any non-UTF-8 name, and os.fsdecode() matches how realpath() decodes them.
        with open(_MOUNTS_FILE, 'rb') as f:
            lines = f.read().split(b'\n')
    except OSError:
        return None
    best_mountpoint, best_type = '', None
    for line in lines:
        fields = line.split(b' ')
        if len(fields) < 3:
            continue
        # Mountpoints escape space, tab, newline and backslash as octal (e.g. \040).
        mountpoint = os.fsdecode(re.sub(rb'\\([0-7]{3})', lambda m: bytes([int(m.group(1), 8)]), fields[1]))
        prefix = mountpoint.rstrip('/') + '/'
        # >= so a later line for the same mountpoint (an overmount) wins
        if (path == mountpoint or path.startswith(prefix)) and len(mountpoint) >= len(best_mountpoint):
            best_mountpoint, best_type = mountpoint, os.fsdecode(fields[2])
    return best_type


def _resolve_probe_cache_path(setting: str, models_dir: str) -> str:
    """Map PROBE_CACHE_PATH to a path for probe_cache.configure(); '' means memory only."""
    setting = setting.strip()
    if setting.lower() == 'none':
        return ''
    path = setting or os.path.join(models_dir, _PROBE_CACHE_FILENAME)
    fs_type = _mount_fs_type(os.path.dirname(os.path.abspath(path)))
    if fs_type not in _SQLITE_UNSAFE_FS_TYPES:
        return path
    hint = _UNRAID_SHFS_HINT if fs_type == 'fuse.shfs' else ''
    if setting:  # an explicit path is the user's call
        logging.warning(f"PROBE_CACHE_PATH {setting} is on a filesystem where sqlite is unreliable ({fs_type}); "
                        f"the cache may fail or get corrupted there.{hint}")
        return setting
    logging.info(f"MODEL_PATH is on a filesystem where sqlite is unreliable ({fs_type}), so the probe cache "
                 f"stays in memory. Set PROBE_CACHE_PATH to a file on local disk to keep it across restarts.{hint}")
    return ''


probe_cache = _ProbeCache()
probe_cache.configure(_resolve_probe_cache_path(os.getenv('PROBE_CACHE_PATH', ''), model_location))

def get_audio_tracks(video_file):
    """
    Extracts information about the audio tracks in a file.

    Returns:
        List of dictionaries with information about each audio track.
        Each dictionary has the following keys:
            index (int): The stream index of the audio track.
            codec (str): The name of the audio codec.
            channels (int): The number of audio channels.
            language (LanguageCode): The language of the audio track.
            title (str): The title of the audio track.
            default (bool): Whether the audio track is the default for the file.
            forced (bool): Whether the audio track is forced.
            original (bool): Whether the audio track is the original.
            commentary (bool): Whether the audio track is a commentary.
    """
    try:
        # Probe the file to get audio stream metadata
        facts = probe_cache.get_facts(video_file, ffmpeg.probe)
        if facts is None:
            return []
        audio_streams = [s for s in facts['streams'] if s.get('codec_type') == 'audio']
        
        # Extract information for each audio track
        audio_tracks =[]
        for stream in audio_streams:
            audio_track = {
                "index": int(stream.get("index", 0)),
                "codec": stream.get("codec_name") or "Unknown",
                "channels": int(stream.get("channels", 0)),
                "language": LanguageCode.from_iso_639_2(stream.get("tags", {}).get("language", "Unknown")),
                "title": stream.get("tags", {}).get("title", "None"),
                "default": stream.get("disposition", {}).get("default", 0) == 1,
                "forced": stream.get("disposition", {}).get("forced", 0) == 1,
                "original": stream.get("disposition", {}).get("original", 0) == 1,
                "commentary": ("commentary" in stream.get("tags", {}).get("title", "").lower()
                               or stream.get("disposition", {}).get("comment", 0) == 1)
            }
            audio_tracks.append(audio_track) 
        return audio_tracks

    except ffmpeg.Error as e:
        logging.error(f"FFmpeg error: {e.stderr}")
        return[]
    except Exception as e:
        logging.error(f"An error occurred while reading audio track information: {str(e)}")
        return[]

def find_language_audio_track(audio_tracks, find_languages):
    """
    Checks if an audio track with any of the given languages is present in the list of audio tracks.
    Returns the first language from `find_languages` that matches.
    
    Args:
        audio_tracks (list): A list of dictionaries containing information about each audio track.
        find_languages (list): A list language codes to search for.
    
    Returns:
        str or None: The first language found from `find_languages`, or None if no match is found.
    """
    for language in find_languages:
        for track in audio_tracks:
            if track['language'] == language:
                return language
    return None

def find_default_audio_track_language(audio_tracks): 
    """
    Finds the language of the default audio track in the given list of audio tracks.

    Args:
        audio_tracks (list): A list of dictionaries containing information about each audio track.
            Must contain the key "default" which is a boolean indicating if the track is the default track.

    Returns:
        str: The ISO 639-2 code of the language of the default audio track, or None if no default track was found.
    """
    for track in audio_tracks:
        if track['default'] is True:
            return track['language']
    return None
    
def gen_subtitles_queue(file_path: str, transcription_type: str, force_language: LanguageCode = LanguageCode.NONE, **task_kwargs) -> bool:
    global task_queue

    # Check if this file is already in the queue or being processed
    if task_queue.is_active(file_path, joining=True):
        logging.debug(f"Ignored: {os.path.basename(file_path)} is already queued or processing.")
        return False

    if not has_audio(file_path):
        logging.debug(f"{file_path} doesn't have any audio to transcribe!")
        return False

    # Probe audio tracks once and pass to both helpers to avoid triple ffprobe
    audio_tracks = get_audio_tracks(file_path)
    audio_langs = [track['language'] for track in audio_tracks]

    force_language = choose_transcribe_language(file_path, force_language, audio_tracks=audio_tracks)

    if should_skip_file(file_path, force_language, audio_langs=audio_langs, transcription_type=transcription_type):
        return False

    # Detect audio language via Whisper if no language is known and detection is enabled
    if not force_language and should_whisper_detect_audio_language:
        detect_task = {'path': file_path, 'type': "detect_language", 'audio_tracks': audio_tracks}
        detect_task.update(task_kwargs)
        return task_queue.put(detect_task)

    task = {
        'path': file_path,
        'transcribe_or_translate': transcription_type,
        'force_language': force_language,
        'audio_tracks': audio_tracks,  # cached — avoids re-probing in gen_subtitles
    }
    task.update(task_kwargs)

    return task_queue.put(task)

def restore_queue() -> int:
    """Queue again the file jobs saved before the last shutdown. Normal skip rules apply, so a file
    that got subtitles meanwhile (or no longer exists) is left alone. Returns how many were queued."""
    saved = task_queue.take_saved()
    queued = 0
    for rec in saved:
        path = rec.pop("path")
        rec.pop("type", None)
        ttype = rec.pop("transcribe_or_translate", None) or transcribe_or_translate
        lang = LanguageCode.from_string(rec.pop("force_language", None) or "")
        # Tokens aren't saved: use the current settings, as a new webhook job would.
        for server, token in (("plex", plextoken), ("jellyfin", jellyfintoken)):
            if f"{server}_item_id" in rec:
                rec[f"{server}_token"] = token
        try:
            if os.path.isfile(path) and gen_subtitles_queue(path, ttype, lang, **rec):
                queued += 1
                continue
        except Exception as e:
            logging.warning(f"Couldn't restore queued job {path}: {e}")
        task_queue.drop_saved(path)
    if saved:
        logging.info(f"Restored {queued} of {len(saved)} queued file(s) from the last run")
    return queued

def _target_subtitle_exists(file_path: str, target_language: LanguageCode) -> bool:
    """Check 4 of should_skip_file(): does a subtitle in the target language already exist?

    Also used when a job is dequeued (_planned_subtitle_exists)."""
    base_name = os.path.basename(file_path)
    # When audio language is unknown but SUBTITLE_LANGUAGE_NAME is explicitly set, we know
    # exactly what file we intend to write — skip the generic "any subtitle → skip" check
    # and only look for the specifically named output below.
    named_output_configured = subtitle_language_name and LanguageCode.is_valid_language(subtitle_language_name)
    if not (target_language == LanguageCode.NONE and named_output_configured):
        if subtitle_exists_in_language(file_path, target_language):
            if target_language == LanguageCode.NONE:
                logging.info(f"Skipping {base_name}: Subtitles already exist and audio language could not be detected from file metadata.")
            else:
                lang_name = target_language.to_name()
                logging.info(f"Skipping {base_name}: Subtitles already exist in {lang_name}.")
            return True

    # Since SUBTITLE_LANGUAGE_NAME overrides the output filename, check if it exists in the folder.
    if named_output_configured:
        external_lang = LanguageCode.from_string(subtitle_language_name)
        if has_external_subtitle_in_language(file_path, external_lang, recursion=True, only_match_subgen_subtitles=only_match_subgen_subtitles):
            logging.info(f"Skipping {base_name}: Subtitles already exist in custom name '{subtitle_language_name}'.")
            return True

    # Check: Does the exact file Subgen intends to create already exist?
    expected_output = name_subtitle(file_path, target_language)
    if os.path.exists(expected_output):
        logging.info(f"Skipping {base_name}: Generated subtitle '{os.path.basename(expected_output)}' already exists.")
        return True
    return False


def _planned_subtitle_exists(file_path: str, language: LanguageCode, mode: str) -> bool:
    """Has a subtitle covering this job appeared since it was admitted?

    Workers can wait hours behind a backlog, so another tool or a previous run may have
    written one in the meantime. Only while SKIP_IF_TARGET_SUBTITLES_EXIST is on, and only
    the existing-subtitle checks of should_skip_file() (1 and 4) run again: the other skip
    rules stay at admission so an explicit request is not second-guessed. mode is the job's own
    transcribe_or_translate, which a restored job keeps even if the server setting changed.
    """
    if not skip_if_target_subtitle_exists:
        return False
    base_name, file_ext = os.path.splitext(os.path.basename(file_path))
    if is_audio_file_extension(file_ext) and lrc_for_audio_files and \
            os.path.exists(os.path.join(os.path.dirname(file_path), f"{base_name}.lrc")):
        return True
    if mode == 'translate':
        language = LanguageCode.ENGLISH  # as in should_skip_file()
    return _target_subtitle_exists(file_path, language)


def should_skip_file(file_path: str, target_language: LanguageCode, audio_langs=None, transcription_type=None) -> bool:
    """
    Determines if subtitle generation should be skipped for a file.

    Args:
        file_path: Path to the media file.
        target_language: The desired language for transcription.
        audio_langs: Pre-fetched list of audio LanguageCodes; fetched if not provided.
        transcription_type: The job's transcribe or translate, for check 7; the server setting if None.

    Returns:
        True if the file should be skipped, False otherwise.
    """
    base_name = os.path.basename(file_path)
    file_name, file_ext = os.path.splitext(base_name)
    job_language = target_language  # the language the job would transcribe in, for check 7
    if transcribe_or_translate == 'translate':
        target_language = LanguageCode.ENGLISH  # Force our target language as english if we are translating

    # 1. Skip if it's an audio file and an LRC file already exists.
    if is_audio_file_extension(file_ext) and lrc_for_audio_files:
        lrc_path = os.path.join(os.path.dirname(file_path), f"{file_name}.lrc")
        if os.path.exists(lrc_path):
            logging.info(f"Skipping {base_name}: LRC file already exists.")
            return True

    # 2. Audio language is unknown — two independent skip conditions for this case.
    if target_language == LanguageCode.NONE:
        if skip_unknown_language:
            logging.info(f"Skipping {base_name}: Audio language unknown and SKIP_UNKNOWN_LANGUAGE is enabled.")
            return True
        if skip_if_no_audio_language_but_subtitles_exist and get_subtitle_languages(file_path):
            logging.info(f"Skipping {base_name}: Audio language unknown but internal subtitles already exist.")
            return True

    # 3. Audio track checks (cheap — audio_langs pre-fetched by caller).
    if audio_langs is None:
        audio_langs = get_audio_languages(file_path)

    # 3a. Skip if audio language is not in the preferred list.
    if limit_to_preferred_audio_languages:
        if not any(lang in preferred_audio_languages for lang in audio_langs):
            preferred_names = [lang.to_name() for lang in preferred_audio_languages]
            logging.info(f"Skipping {base_name}: No preferred audio tracks found (looking for {', '.join(preferred_names)})")
            return True

    # 3b. Skip if audio language is in the explicit skip list.
    if any(lang in skip_audio_languages for lang in audio_langs):
        logging.info(f"Skipping {base_name}: Contains a skipped audio language.")
        return True

    # 4. Skip if a subtitle already exists in the target language.
    if skip_if_target_subtitle_exists and _target_subtitle_exists(file_path, target_language):
        return True

    # 5. Internal subtitle checks (grouped — both examine streams inside the container).

    # 5a. Skip if an internal subtitle exists in the specifically configured language.
    if skip_if_internal_sub_language and has_internal_subtitle_in_language(file_path, skip_if_internal_sub_language):
        lang_name = skip_if_internal_sub_language.to_name()
        logging.info(f"Skipping {base_name}: Internal subtitles in {lang_name} already exist.")
        return True

    # 5b. Skip if any embedded subtitle language is in the skip list.
    if skip_subtitle_languages and any(lang in skip_subtitle_languages for lang in get_subtitle_languages(file_path)):
        logging.info(f"Skipping {base_name}: Contains a skipped subtitle language.")
        return True

    # 6. Skip if an external subtitle exists matching the custom subtitle_language_name.
    #    Note: this overlaps with check 4b when skip_if_target_subtitle_exists is also True;
    #    it only adds distinct behaviour when skip_if_target_subtitle_exists is False.
    if skip_if_external_sub_exists and subtitle_language_name and LanguageCode.is_valid_language(subtitle_language_name):
        external_lang = LanguageCode.from_string(subtitle_language_name)
        if has_external_subtitle_in_language(file_path, external_lang, recursion=True, only_match_subgen_subtitles=only_match_subgen_subtitles):
            lang_name = external_lang.to_name()
            logging.info(f"Skipping {base_name}: External subtitles in {lang_name} already exist.")
            return True

    # 7. Skip if no speech was found in this exact file before.
    #    The inputs are built as for the job: the server's mode, the chosen language, and the tracks from the probe cache.
    inputs = _no_speech_inputs({'transcribe_or_translate': transcription_type or transcribe_or_translate,
                                'force_language': job_language, 'audio_tracks': get_audio_tracks(file_path)}) \
        if skip_no_speech_files else None
    reason = probe_cache.no_speech_recorded(file_path, inputs) if inputs is not None else None
    if reason:
        found = ("no voice was heard in it before (music or other sound only)" if reason == NO_SPEECH_NO_VOICE
                 else "no speech was found in it before")
        logging.info(f"Skipping {base_name}: {found}. Touch the file or set SKIP_NO_SPEECH_FILES=False to retry.")
        return True

    return False
    
def get_subtitle_languages(video_path):
    """
    Extract language codes from each subtitle stream in the video file.
    Forced subtitle tracks are excluded when ignore_forced_subtitles is enabled,
    because a forced track only covers a small portion of dialogue and should not
    be treated as full subtitle coverage.
    :param video_path: Path to the video file
    :return: List of language codes for each subtitle stream
    """
    languages = []

    facts = probe_cache.get_facts(video_path, ffmpeg.probe)
    if facts is None:
        return languages

    for stream in facts['streams']:
        if stream.get('codec_type') != 'subtitle':
            continue
        if ignore_forced_subtitles and stream['disposition'].get('forced', 0) == 1:
            logging.debug(f"Skipping forced subtitle stream (language={stream['tags'].get('language', 'unknown')}) in {video_path}")
            continue
        lang_code = stream['tags'].get('language')
        languages.append(LanguageCode.from_iso_639_2(lang_code) if lang_code else LanguageCode.NONE)
    return languages

def get_audio_languages(video_path):
    """
    Extract language codes from each audio stream in the video file.

    :param video_path: Path to the video file
    :return: List of language codes for each audio stream
    """
    audio_tracks = get_audio_tracks(video_path)
    return [track['language'] for track in audio_tracks] 

def subtitle_exists_in_language(video_file, target_language: LanguageCode):
    """
    Determines if a subtitle file with the target language is available for a specified video file.

    This function checks both within the video file and in its associated folder for subtitles
    matching the specified language.

    Args:
        video_file: The path to the video file.
        target_language: The language of the subtitle file to search for.

    Returns:
        bool: True if a subtitle file with the target language is found, False otherwise.
    """
    # Embedded tracks can never be subgen-created files, so when only_match_subgen_subtitles
    # is set, internal subtitle streams should not count as coverage.
    internal = (not only_match_subgen_subtitles) and has_internal_subtitle_in_language(video_file, target_language)
    external = has_external_subtitle_in_language(video_file, target_language, recursion=True, only_match_subgen_subtitles=only_match_subgen_subtitles)
    return internal or external

def has_internal_subtitle_in_language(video_file: str, target_language: LanguageCode) -> bool:
    """
    Checks whether a video container has an embedded subtitle track in the given language.
    Forced subtitle tracks are excluded when ignore_forced_subtitles is enabled,
    because a forced track only covers a small portion of dialogue and should not
    be treated as full subtitle coverage.

    Args:
        video_file: Path to the video file.
        target_language: The language to search for.

    Returns:
        True if a matching embedded subtitle stream is found, False otherwise.
    """
    facts = probe_cache.get_facts(video_file, ffmpeg.probe)
    if facts is None:
        return False

    for stream in facts['streams']:
        is_forced = stream['disposition'].get('forced', 0) == 1
        logging.debug(
            f"has_internal_subtitle_in_language: stream #{stream['index']} "
            f"type={stream['codec_type']!r} lang={stream['tags'].get('language', '')!r} forced={is_forced} "
            f"target={target_language}"
        )
        if stream.get('codec_type') == 'subtitle' and 'language' in stream['tags']:
            lang_tag = stream['tags']['language']
            if ignore_forced_subtitles and is_forced:
                logging.debug(f"Skipping forced subtitle stream (language={lang_tag}) in {video_file}")
                continue
            if LanguageCode.from_string(lang_tag.lower()) == target_language:
                return True
    return False

_SUBTITLE_EXTENSIONS = ('.srt', '.vtt', '.sub', '.ass', '.ssa', '.idx', '.sbv', '.pgs', '.ttml', '.lrc')

class _SubtitleDir(NamedTuple):
    """What the external subtitle check needs from one directory listing."""
    error: Optional[OSError]  # set when the directory could not be listed
    files: list[str]          # names of subtitle-extension files
    subdirs: list[str]        # names of subdirectories

def _read_subtitle_dir(folder: str) -> _SubtitleDir:
    """One os.scandir of `folder`, keeping only subtitle-extension files and subdirectories."""
    try:
        with os.scandir(folder) as it:
            dir_entries = list(it)
    except OSError as e:
        return _SubtitleDir(e, [], [])
    files, subdirs = [], []
    for entry in dir_entries:
        try:
            # is_file()/is_dir() follow symlinks, like os.path.isfile/isdir.
            if entry.name.endswith(_SUBTITLE_EXTENSIONS) and entry.is_file():
                files.append(entry.name)
            elif entry.is_dir():
                subdirs.append(entry.name)
        except OSError:
            pass  # os.path.isfile/isdir report unreadable entries as False
    return _SubtitleDir(None, files, subdirs)

class _ScanDirCache:
    """Directory listings shared by every subtitle check during one startup scan.

    A scan checks each media file against its folder and that folder's subdirectories, so
    uncached, a folder with N media files and M subdirectories takes N * (M + 1) listings.
    """
    def __init__(self):
        self._listings = {}
        self._subdirs_to_search = {}

    def listing(self, folder: str) -> _SubtitleDir:
        if folder not in self._listings:
            self._listings[folder] = _read_subtitle_dir(folder)
        return self._listings[folder]

    def subdirs_to_search(self, folder: str) -> list:
        """Subdirectories that hold subtitle files or could not be listed; the others can neither
        match nor log a warning, so the search skips them."""
        if folder not in self._subdirs_to_search:
            self._subdirs_to_search[folder] = [
                name for name in self.listing(folder).subdirs
                if (child := self.listing(os.path.join(folder, name))).error is not None or child.files
            ]
        return self._subdirs_to_search[folder]

# Thread-local, so webhook, watcher and worker threads never see a scan's cache and always list
# directories afresh.
_scan_dir_cache = threading.local()

@contextmanager
def _dir_cache_scan():
    _scan_dir_cache.cache = _ScanDirCache()
    try:
        yield
    finally:
        _scan_dir_cache.cache = None

def has_external_subtitle_in_language(video_file: str, target_language: LanguageCode, recursion: bool = True, only_match_subgen_subtitles: bool = False) -> bool:
    """Checks if the given folder has a subtitle file with the given language.
    Args:
        video_file (str): The path of the video file.
        target_language (LanguageCode): The language of the subtitle file to search for.
        recursion (bool): If True, search subfolders. If False, only the current folder.
        only_match_subgen_subtitles (bool): If True, only skip if subtitles are auto-generated ("subgen").
    Returns:
        bool: True if a matching subtitle file is found, False otherwise.
    """
    video_folder = os.path.dirname(video_file)
    video_name = os.path.splitext(os.path.basename(video_file))[0]

    cache = getattr(_scan_dir_cache, "cache", None)
    listing = cache.listing(video_folder) if cache is not None else _read_subtitle_dir(video_folder)
    if listing.error is not None:
        logging.warning(f"Could not list directory {video_folder}: {listing.error}")
        return False

    for file_name in listing.files:
        subtitle_name, ext = os.path.splitext(file_name)

        # The subtitle must belong to this video: the exact stem, or the stem followed by a dot.
        # A bare startswith() would let "episode2.eng.srt" count for "episode.mkv".
        if subtitle_name != video_name and not subtitle_name.startswith(video_name + "."):
            continue

        # Extract parts after video filename
        subtitle_parts = subtitle_name[len(video_name):].lstrip(".").split(".")

        # Forced subtitles only cover a small portion of dialogue, so (as with
        # embedded forced tracks) they don't count as full coverage. Check the
        # parts list rather than the raw name so both "Movie.en.forced.srt" and
        # "Movie.forced.en.srt" match, and a title containing "forced" doesn't.
        if ignore_forced_subtitles and any(part.lower() == "forced" for part in subtitle_parts):
            logging.debug(f"Skipping forced subtitle file {file_name} for {video_file}")
            continue

        # Check for "subgen"
        has_subgen = "subgen" in subtitle_parts

        # When audio language is unknown, decide based on whether this subtitle counts.
        if target_language == LanguageCode.NONE:
            if only_match_subgen_subtitles:
                if has_subgen:
                    return True   # Subgen subtitle exists → counts as covered → skip
                continue          # Non-subgen subtitle → ignore, keep looking
            return True           # Any subtitle found → skip

        # Check if the subtitle file matches the target language
        if is_valid_subtitle_language(subtitle_parts, target_language):
            if only_match_subgen_subtitles and not has_subgen:
                continue  # Ignore non-subgen subtitles if flag is set
            logging.debug(f"Found matching subtitle: {file_name} for language {target_language.name} (subgen={has_subgen})")
            return True

    # Search one level of subfolders, as for e.g. a "Subs" folder next to the video
    if recursion:
        subdirs = cache.subdirs_to_search(video_folder) if cache is not None else listing.subdirs
        for name in subdirs:
            if has_external_subtitle_in_language(os.path.join(video_folder, name, os.path.basename(video_file)), target_language, False, only_match_subgen_subtitles):
                return True

    return False

def is_valid_subtitle_language(subtitle_parts: list[str], target_language: LanguageCode) -> bool:
    """Checks if any part of the subtitle name matches the target language."""
    return any(LanguageCode.from_string(part) == target_language for part in subtitle_parts)

_MEDIA_ITEM_ID = re.compile(r"[A-Za-z0-9_-]+")


def _media_item_id(item_id) -> str:
    """Return item_id for use as one segment of a Plex or Jellyfin URL, or raise ValueError.

    IDs come from webhook bodies, and these requests carry the media server token. An ID holding
    "../", "?" or "#" would send the token to an endpoint the webhook's sender chose. Escaping is
    not enough: ".." has nothing to escape and is still resolved as a parent path.
    """
    item_id = str(item_id)
    if not _MEDIA_ITEM_ID.fullmatch(item_id):
        raise ValueError(f"Invalid media item ID: {item_id!r}")
    return item_id


def get_next_plex_episode(current_episode_rating_key, stay_in_season: bool = False):
    """
    Get the next episode's ratingKey based on the current episode in Plex.
    Args:
        current_episode_rating_key (str): The ratingKey of the current episode.
        stay_in_season (bool): If True, only find the next episode within the current season.
                              If False, find the next episode in the series.
    Returns:
        str: The ratingKey of the next episode, or None if it's the last episode.
    """
    try:
        # Get current episode's metadata to fetch parent (season) ratingKey
        url = f"{plexserver}/library/metadata/{_media_item_id(current_episode_rating_key)}"
        headers = {"X-Plex-Token": plextoken}
        response = requests.get(url, headers=headers)
        response.raise_for_status()

        # Parse XML response
        root = ET.fromstring(response.content)

        # Find the show ID
        grandparent_rating_key = root.find(".//Video").get("grandparentRatingKey")
        if grandparent_rating_key is None:
            logging.debug(f"Show not found for episode {current_episode_rating_key}")
            return None

        # Find the parent season ratingKey
        parent_rating_key = root.find(".//Video").get("parentRatingKey")
        if parent_rating_key is None:
            logging.debug(f"Parent season not found for episode {current_episode_rating_key}")
            return None

        # Get the list of seasons
        url = f"{plexserver}/library/metadata/{grandparent_rating_key}/children"
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        seasons = ET.fromstring(response.content).findall(".//Directory[@type='season']")

        # Get the list of episodes in the parent season
        url = f"{plexserver}/library/metadata/{parent_rating_key}/children"
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        #print(response.content)

        # Parse XML response for the list of episodes
        episodes = ET.fromstring(response.content).findall(".//Video")
        episodes_in_season = len(episodes) #episodes.get('size') # changed from episodes.get("size") because size is not available

        # Find the current episode index and get the next one
        current_episode_number = None
        current_season_number = None
        next_season_number = None
        for episode in episodes:
            if episode.get("ratingKey") == current_episode_rating_key:
                ep_index = episode.get("index")
                if ep_index is None:
                    logging.warning(f"Episode ratingKey {current_episode_rating_key} has no index attribute")
                    return None
                current_episode_number = int(ep_index)
                current_season_number = episode.get("parentIndex")
                break
            #if rating_key_element is None:
            #    logging.warning(f"ratingKey not found for episode at index")
            #    continue

        # Logic to find the next episode
        if stay_in_season:
          if current_episode_number == episodes_in_season:
              return None # End of season
          for episode in episodes:
            ep_index = episode.get("index")
            if ep_index is not None and int(ep_index) == int(current_episode_number)+1:
                return episode.get("ratingKey")
        else: # Not staying in season, find the next overall episode
          # Find next season if it exists
          for season in seasons:
              s_index = season.get("index")
              if s_index is not None and int(s_index) == int(current_season_number)+1:
                  #print(f"next season is: {episode.get('ratingKey')}")
                  #print(season.get("title"))
                  next_season_number = season.get("ratingKey")
                  break

          if current_episode_number == episodes_in_season: # changed to episodes_in_season from int(episodes_in_season)
              if next_season_number is not None:
                logging.debug("At end of season, try to find next season and first episode.")
                url = f"{plexserver}/library/metadata/{next_season_number}/children"
                response = requests.get(url, headers=headers)
                response.raise_for_status()
                episodes = ET.fromstring(response.content).findall(".//Video")
                current_episode_number = 0
              else:
                return None
          for episode in episodes:
            ep_index = episode.get("index")
            if ep_index is not None and int(ep_index) == int(current_episode_number)+1:
                return episode.get("ratingKey")

        logging.debug(f"No next episode found for {get_plex_file_name(current_episode_rating_key, plexserver, plextoken)}, possibly end of season or series")
        return None

    except requests.exceptions.RequestException as e:
        logging.error(f"Error fetching data from Plex: {e}")
        return None
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")
        return None

def get_plex_file_name(itemid: str, server_ip: str, plex_token: str) -> str:
    """Gets the full path to a file from the Plex server.
    Args:
        itemid: The ID of the item in the Plex library.
        server_ip: The IP address of the Plex server.
        plex_token: The Plex token.
    Returns:
        The full path to the file.
    """

    url = f"{server_ip}/library/metadata/{_media_item_id(itemid)}"

    headers = {
        "X-Plex-Token": plex_token,
    }

    response = requests.get(url, headers=headers)

    if response.status_code == 200:
        root = ET.fromstring(response.content)
        part = root.find(".//Part")
        if part is None:
            raise Exception("No Part element found in Plex XML response")
        fullpath = part.attrib['file']
        return fullpath
    else:
        raise Exception(f"Error: {response.status_code}")

def refresh_plex_metadata(itemid: str, server_ip: str, plex_token: str) -> None:
    """
    Refreshes the metadata of a Plex library item.
    
    Args:
        itemid: The ID of the item in the Plex library whose metadata needs to be refreshed.
        server_ip: The IP address of the Plex server.
        plex_token: The Plex token used for authentication.
        
    Raises:
        Exception: If the server does not respond with a successful status code.
    """

    # Plex API endpoint to refresh metadata for a specific item
    url = f"{server_ip}/library/metadata/{_media_item_id(itemid)}/refresh"

    # Headers to include the Plex token for authentication
    headers = {
        "X-Plex-Token": plex_token,
    }

    # Sending the PUT request to refresh metadata
    response = requests.put(url, headers=headers)

    # Check if the request was successful
    if response.status_code == 200:
        logging.info("Metadata refresh initiated successfully.")
    else:
        raise Exception(f"Error refreshing metadata: {response.status_code}")

def refresh_jellyfin_metadata(itemid: str, server_ip: str, jellyfin_token: str) -> None:
    """
    Refreshes the metadata of a Jellyfin library item.
    
    Args:
        itemid: The ID of the item in the Jellyfin library whose metadata needs to be refreshed.
        server_ip: The IP address of the Jellyfin server.
        jellyfin_token: The Jellyfin token used for authentication.
        
    Raises:
        Exception: If the server does not respond with a successful status code.
    """

    # Jellyfin API endpoint to refresh metadata for a specific item
    url = f"{server_ip}/Items/{_media_item_id(itemid)}/Refresh?MetadataRefreshMode=FullRefresh"

    # Headers to include the Jellyfin token for authentication
    headers = {
        "Authorization": f"MediaBrowser Token={jellyfin_token}",
    }

    response = requests.post(url, headers=headers)

    # Check if the request was successful
    if response.status_code == 204:
        logging.info("Metadata refresh queued successfully.")
    else:
        raise Exception(f"Error refreshing metadata: {response.status_code}")


def get_jellyfin_item(item_id: str, jellyfin_url: str, headers: dict) -> tuple[dict, str]:
    """Return a Jellyfin item and the ID of the admin user it was read as."""
    item_id = _media_item_id(item_id)  # before any request goes out: the ID comes from the webhook and these
    # requests carry the Jellyfin token, so an ID with "../" could point the token at another endpoint.
    users = json.loads(requests.get(f"{jellyfin_url}/Users", headers=headers).content)
    jellyfin_admin = get_jellyfin_admin(users)

    response = requests.get(f"{jellyfin_url}/Users/{jellyfin_admin}/Items/{item_id}", headers=headers)
    if response.status_code == 404:
        # Jellyfin's current API only documents /Items/{itemId}.
        response = requests.get(f"{jellyfin_url}/Items/{item_id}", headers=headers, params={"userId": jellyfin_admin})

    if response.status_code == 200:
        return json.loads(response.content), jellyfin_admin
    raise Exception(f"Error: {response.status_code}")

def get_jellyfin_webhook_files(item_id: str, jellyfin_url: str, jellyfin_token: str):
    """Yield (item ID, path) for the item, then for the later episodes the QUEUE_* settings ask for."""
    headers = {"Authorization": f"MediaBrowser Token={jellyfin_token}"}
    item, jellyfin_admin = get_jellyfin_item(item_id, jellyfin_url, headers)
    yield item_id, item['Path']

    if item.get('Type') != 'Episode' or not (queue_next_episode or queue_season or queue_series):
        return

    try:
        response = requests.get(f"{jellyfin_url}/Shows/{item['SeriesId']}/Episodes", headers=headers,
                                params={"userId": jellyfin_admin, "fields": "Path", "isMissing": "false"})
        response.raise_for_status()
        episodes = iter(response.json()['Items'])  # in aired order
    except (requests.RequestException, KeyError) as e:
        logging.warning(f"Failed to list Jellyfin episodes for {item_id}: {e}")
        return

    # The listing can hold another version of this episode, under that version's ID.
    current_ids = {item_id, *(source['Id'] for source in item.get('MediaSources') or [])}
    for episode in episodes:
        if episode['Id'] in current_ids:
            break

    # What is left of the iterator comes after the current episode.
    for position, episode in enumerate(episodes):
        in_scope = episode.get('SeasonId') == item.get('SeasonId') if queue_season else queue_series
        if (in_scope or (queue_next_episode and position == 0)) and episode.get('Path'):
            yield episode['Id'], episode['Path']

def get_jellyfin_admin(users):
    for user in users:
        if user["Policy"]["IsAdministrator"]:
            return user["Id"]

    raise Exception("Unable to find administrator user in Jellyfin")

def has_audio(file_path):
    if not (has_video_extension(file_path) or has_audio_extension(file_path)):
        return False

    if not is_valid_path(file_path):
        return False

    facts = probe_cache.get_facts(file_path, ffmpeg.probe)
    if facts is None:
        logging.debug(f"Error processing file {file_path}")
        return False

    for stream in facts['streams']:
        if stream.get('codec_type') == 'audio':
            if stream.get('codec_name') not in (None, 'none'):
                return True
            logging.debug(f"Unsupported or missing codec for audio stream in {file_path}")
    return False

def is_valid_path(file_path):
    # Check if the path is a file
    if not os.path.isfile(file_path):
        # If it's not a file, check if it's a directory
        if not os.path.isdir(file_path):
            logging.warning(f"{file_path} is neither a file nor a directory. Are your volumes correct?")
            return False
        else:
            logging.debug(f"{file_path} is a directory, skipping processing as a file.")
            return False
    else:
        return True    

def has_video_extension(file_name):
    file_extension = os.path.splitext(file_name)[1].lower() # Get the file extension
    return file_extension in VIDEO_EXTENSIONS

def has_audio_extension(file_name):
    file_extension = os.path.splitext(file_name)[1].lower() # Get the file extension
    return file_extension in AUDIO_EXTENSIONS


def path_mapping(fullpath):
    if use_path_mapping:
        logging.debug("Updated path: " + fullpath.replace(path_mapping_from, path_mapping_to))
        return fullpath.replace(path_mapping_from, path_mapping_to)
    return fullpath

SKIP_MARKER = ".subgen_skip"


def _is_in_skipped_dir(file_path: str) -> bool:
    """Return True if any ancestor directory of file_path contains a .subgen_skip marker."""
    check = os.path.dirname(os.path.abspath(file_path))
    while True:
        if os.path.exists(os.path.join(check, SKIP_MARKER)):
            return True
        parent = os.path.dirname(check)
        if parent == check:
            return False
        check = parent


class NewFileHandler(FileSystemEventHandler):
    """Watchdog handler that queues newly created or modified media files."""

    def create_subtitle(self, file_path):
        if _is_in_skipped_dir(file_path):
            logging.info(f"Skipping (skip marker present): {file_path}")
            return
        mapped_path = path_mapping(file_path)
        if gen_subtitles_queue(mapped_path, transcribe_or_translate):
            logging.info(f"File: {mapped_path} was added")

    def handle_event(self, event, file_path):
        """Record a wanted media path for the settle worker."""
        if event.is_directory or not (has_video_extension(file_path) or has_audio_extension(file_path)):
            return
        try:
            state = _file_state(file_path)
        except OSError:
            with _settling_lock:
                _settling.pop(file_path, None)
            return
        now = time.monotonic()
        with _settling_lock:
            if _watcher_stopped:
                return
            previous = _settling.get(file_path)
            if previous is None:
                _settling[file_path] = _Settling(now, state, now, 0)
            else:
                _settling[file_path] = _Settling(
                    now, state, previous.first_seen, previous.changes + (state != previous.state)
                )

    def on_created(self, event):
        self.handle_event(event, event.src_path)

    def on_modified(self, event):
        self.handle_event(event, event.src_path)

    def on_moved(self, event):
        with _settling_lock:
            _settling.pop(event.src_path, None)
        self.handle_event(event, event.dest_path)

    def on_deleted(self, event):
        with _settling_lock:
            _settling.pop(event.src_path, None)


_observer = None
_event_observer = None
_watched_roots = set()
_watcher_lock = threading.Lock()
_watcher_start_lock = threading.Lock()
_watcher_stopped = False
WATCH_POLL_SECONDS = 1.0  # how soon a polled folder that just changed is checked again
_SCAN_BUDGET = 50  # folder checks per second, for each polled root
_SCAN_MAX_SECONDS = 30.0  # longest wait for a quiet folder, unless the budget needs longer
_REPOLL_MAX_SECONDS = 300.0  # longest wait before trying again to poll a root that outgrew inotify
_MOUNTS_FILE = "/proc/self/mounts"
_INOTIFY_LIMIT_FILE = "/proc/sys/fs/inotify/max_user_watches"
_inotify_folders = 0  # folders of the roots already chosen for events; reset by stop_watching()
_event_watches = {}  # events root -> its watchdog watch; reset by stop_watching()
_unwatched_folders = {}  # events root -> folders watchdog could not add an inotify watch for
# Use events only on known local filesystems. Other mounts can miss remote changes.
_LOCAL_FILESYSTEMS = frozenset({
    "ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "f2fs", "jfs", "reiserfs", "bcachefs", "tmpfs",
})


def _watch_mode():
    value = os.getenv("WATCH_MODE", "auto")
    mode = value.strip().lower()
    if mode in ("auto", "events", "poll"):
        return mode
    logging.warning(f"Invalid WATCH_MODE={value!r}, using auto")
    return "auto"


def _read_watch_mounts():
    mounts = {}
    try:
        with open(_MOUNTS_FILE, "rb") as f:
            for line in f:
                fields = line.split()
                if len(fields) >= 3:
                    mount = re.sub(rb"\\([0-3][0-7]{2})", lambda m: bytes([int(m[1], 8)]), fields[1])
                    mounts[os.fsdecode(mount)] = os.fsdecode(fields[2])
    except OSError:
        return {}
    return mounts


def _within_watch_root(path, root):
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _scan_tree(path, max_folders):
    """Walk `path` without following links. Returns (has a symlinked folder, folders counted).

    Stops at the first symlinked folder or once more than `max_folders` folders are seen;
    unreadable folders are skipped."""
    folders = 0
    for folder, dirs, files in os.walk(path):
        folders += 1
        # os.walk lists a symlinked folder in dirs (and doesn't descend into it).
        if any(os.path.islink(os.path.join(folder, name)) for name in dirs):
            return True, folders
        if folders > max_folders:
            break
    return False, folders


def _inotify_watch_limit():
    try:
        with open(_INOTIFY_LIMIT_FILE) as f:
            return int(f.read())
    except (OSError, ValueError):
        return None


def _watch_backend(path, mode, mounts):
    """Returns (use_events, reason, folders). folders counts against the shared inotify budget, which
    the caller charges only once the events watch is scheduled."""
    if mode != "auto":
        return mode == "events", f"WATCH_MODE={mode}", 0
    real_path = os.path.realpath(path)
    mount = max((point for point in mounts if _within_watch_root(real_path, point)),
                key=len, default=None)
    fs_type = mounts.get(mount, "unknown filesystem")
    if fs_type not in _LOCAL_FILESYSTEMS:
        return False, fs_type, 0
    for point, kind in mounts.items():
        if kind not in _LOCAL_FILESYSTEMS and point != real_path and _within_watch_root(point, real_path):
            return False, f"{kind} submount", 0
    # The polling observer follows symlinked folders but recursive inotify does not.
    # watchdog also skips folders silently once the inotify watch limit is reached, so keep
    # a tree on polling when it would use over half the limit (roots share one limit).
    # Folders added past the limit later are caught by _InotifyLimitHandler.
    limit = _inotify_watch_limit()
    symlinked, folders = _scan_tree(path, limit // 2 - _inotify_folders if limit else float("inf"))
    if symlinked:
        return False, "symlinked folder", 0
    if limit and _inotify_folders + folders > limit // 2:
        logging.warning(f"{path} has too many folders for fs.inotify.max_user_watches={limit}, polling it. "
                        f"Raise fs.inotify.max_user_watches to watch it with events.")
        return False, "too many folders for the inotify watch limit", 0
    return True, fs_type, folders


def _watch_settle_seconds(default=15.0):
    """WATCH_SETTLE_SECONDS: how long a file's size must stay unchanged before it is queued."""
    value = os.getenv('WATCH_SETTLE_SECONDS')
    if not value:
        return default
    try:
        seconds = float(value)
    except ValueError:
        seconds = None
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        logging.warning(f"Invalid WATCH_SETTLE_SECONDS={value!r}, using {default}")
        return default
    return seconds

WATCH_SETTLE_SECONDS = _watch_settle_seconds()
WATCH_TICK_SECONDS = 1


class _Settling(NamedTuple):
    last_event: float  # monotonic time of the latest event or change
    state: tuple  # _file_state() recorded at that point
    first_seen: float  # monotonic time of the first event for this path
    changes: int  # how many times the state differed from the previous record


def _file_state(file_path):
    """(size, modification time): what the settle worker watches for changes. A download that is
    created at its full size and filled in place (qBittorrent and other libtorrent clients, with
    sparse or preallocated files) never changes size, but every write moves its modification time."""
    st = os.stat(file_path)
    return st.st_size, st.st_mtime_ns


_settling = {}
_settling_lock = threading.Lock()
_settle_stop = threading.Event()
_settle_worker = None
_admit_jobs = None  # queue of (path, settle record) for the admit threads
_admit_threads = []
_admitting = set()  # paths queued for or being checked by an admit thread; guarded by _settling_lock


def _still_being_written(file_path):
    """True if another program has the file open and won't let anyone else read it yet.

    A Windows copy to a Samba share sets the file to its full size before it writes the data,
    so the size stops changing long before the copy ends. Windows keeps the file locked until
    the copy is done, and the Linux CIFS client reports that lock as EBUSY on open."""
    try:
        with open(file_path, "rb"):
            return False
    except OSError as e:
        return e.errno == errno.EBUSY


def _admit_settled(file_path, record):
    try:
        # The job may have waited for a free admit thread while the file grew again.
        with _settling_lock:
            if file_path in _settling:
                return  # a newer event arrived since it settled; that record settles again
        try:
            state = _file_state(file_path)
        except OSError:
            return  # the file is gone
        if state != record.state:
            logging.debug(f"{file_path} changed while waiting to be checked, "
                          f"waiting another {WATCH_SETTLE_SECONDS:g}s")
            with _settling_lock:
                if not _watcher_stopped and file_path not in _settling:
                    _settling[file_path] = _Settling(time.monotonic(), state, record.first_seen, record.changes + 1)
            return
        if _still_being_written(file_path):
            logging.debug(f"{file_path} is still locked by the program writing it, "
                          f"waiting another {WATCH_SETTLE_SECONDS:g}s")
            with _settling_lock:
                # An event since it settled has already put it back; keep that record.
                if not _watcher_stopped and file_path not in _settling:
                    _settling[file_path] = record._replace(last_event=time.monotonic())
            return
        NewFileHandler().create_subtitle(file_path)
    except Exception:
        logging.exception(f"Failed to process settled file {file_path}")


def _admit_files(jobs):
    """Admit thread: checks settled files from `jobs` until it gets None.

    These are daemon threads rather than a ThreadPoolExecutor, whose workers are joined at
    interpreter exit: a probe stuck on a slow network share must not hold up shutdown."""
    while True:
        job = jobs.get()
        if job is None:
            return
        file_path, record = job
        try:
            _admit_settled(file_path, record)
        finally:
            with _settling_lock:
                _admitting.discard(file_path)


def _settle_files(stop_event):
    while not stop_event.wait(WATCH_TICK_SECONDS):
        now = time.monotonic()
        with _settling_lock:
            pending = tuple(_settling.items())
        for file_path, (last_event, state_at_event, first_seen, changes) in pending:
            if stop_event.is_set():
                return
            # Read every waiting file's size and time each tick, not only when its window runs out.
            # Polling can miss a file growing (over Samba, watchdog reported no change for files
            # that grew after they were first seen), and the folder scanner doesn't report writes
            # at all. Finding a change only at the end of the window restarts the whole window from
            # then instead of from the change.
            try:
                try:
                    state = _file_state(file_path)
                except OSError:
                    state = None
                with _settling_lock:
                    current = _settling.get(file_path)
                    if current is None or current[0] != last_event:
                        continue
                    if state is None:
                        _settling.pop(file_path, None)
                        continue
                    if state != state_at_event:
                        _settling[file_path] = _Settling(time.monotonic(), state, first_seen, changes + 1)
                        continue
                    if now - last_event < WATCH_SETTLE_SECONDS:
                        continue
                    if file_path in _admitting:
                        # An earlier check of this file is still running. Keep it settling and
                        # look again next tick, so a change made since isn't lost.
                        continue
                    jobs = _admit_jobs
                    if jobs is None:  # stop_watching() is tearing down
                        return
                    _admitting.add(file_path)
                    record = _settling.pop(file_path)
                logging.debug(
                    f"Settled {file_path} after {time.monotonic() - first_seen:.1f}s "
                    f"({changes} change{'' if changes == 1 else 's'}), checking it"
                )
                jobs.put((file_path, record))
            except Exception:
                logging.exception(f"Failed to process settled file {file_path}")


def _stop_observer_nonblocking(observer):
    """Stops a watchdog observer without letting a slow callback or snapshot hold up the caller."""
    try:
        # observer.stop() takes the lock that a running callback holds, so stop it from a
        # helper thread: a slow callback must not hold up shutdown. The watcher's threads
        # are daemons and end with the process.
        stopper = threading.Thread(target=observer.stop, daemon=True, name="watcher-stop")
        stopper.start()
        stopper.join(timeout=1)
        # A stop during startup can reach an observer whose start() hasn't run yet: there is
        # nothing to join then, and join() would raise.
        if not stopper.is_alive() and observer.ident is not None:
            observer.join(timeout=1)
        if observer.is_alive():
            logging.debug("File watcher is still finishing a file check; it stops when the process exits")
    except Exception:
        logging.exception("Failed to stop file watcher observer")


class _ScannedFolder:
    __slots__ = ("handler", "identity", "names", "interval", "due")

    def __init__(self, handler, identity, names, interval):
        self.handler, self.identity, self.names = handler, identity, names
        self.interval = interval
        self.due = time.monotonic()


def _list_folder(path):
    """(identity, {name: (inode, is_dir)}) of one folder."""
    st = os.stat(path)
    names = {}
    with os.scandir(path) as entries:
        for entry in entries:
            try:
                names[entry.name] = (entry.inode(), entry.is_dir())  # is_dir() follows symlinks
            except OSError:
                pass  # gone already
    return (st.st_dev, st.st_ino), names


class _FolderScanner(threading.Thread):
    """Polls folders instead of files, for roots that can't use filesystem events. Each check lists
    one folder and compares the names in it with the last listing; files that grow are left to the
    settle worker. The folder's own time is no help: it ticks coarsely, and an SMB client can keep
    serving a cached one while the listing changes. A folder that changed is checked
    again after WATCH_POLL_SECONDS, and each quiet check doubles the wait, up to _SCAN_MAX_SECONDS or
    as long as _SCAN_BUDGET checks a second take to cover every folder. Quiet folders use the whole
    budget in a big tree, so folders that changed lately, and new ones, are checked first. A folder
    that can't be listed keeps its last listing and is tried again; it is dropped once its parent's
    listing lacks it or it is found under another path. One scanner serves one root; _FolderScanners
    runs them."""

    def __init__(self):
        super().__init__(daemon=True, name="watcher-scan")
        self._stopping = threading.Event()
        self._lock = threading.Lock()  # guards _folders, _identities and the heaps
        self._folders = {}  # path -> _ScannedFolder
        self._root = None  # never dropped: nothing would add it again
        self._identities = {}  # (st_dev, st_ino) -> path of every scanned folder
        self._recent = []  # heap of (due, path): folders below the longest wait
        self._quiet = []  # heap of (due, path): the rest

    def _cap(self):
        return max(_SCAN_MAX_SECONDS, len(self._folders) / _SCAN_BUDGET)

    def _push(self, folder, path):
        heapq.heappush(self._recent if folder.interval < self._cap() else self._quiet, (folder.due, path))

    def _add(self, path, handler, listing, interval=WATCH_POLL_SECONDS):
        """Add a folder unless it is already scanned under another path (a symlink loop)."""
        folder = _ScannedFolder(handler, *listing, interval)
        with self._lock:
            owner = self._identities.get(folder.identity)
        if owner is not None and self._moved_away(owner, folder.identity):
            self._drop(owner)
        with self._lock:
            if folder.identity in self._identities:
                return False
            self._identities[folder.identity] = path
            self._folders[path] = folder
            self._push(folder, path)
        return True

    def _moved_away(self, path, identity):
        """Whether a scanned folder is no longer at its path. Its old parent may not be listable, so
        that can't be left to the parent's next check."""
        if path == self._root:
            return False
        try:
            st = os.stat(path)
        except (FileNotFoundError, NotADirectoryError):
            return True
        except OSError:
            return False
        return (st.st_dev, st.st_ino) != identity

    def _drop(self, path):
        pending = [path]
        with self._lock:
            while pending:
                path = pending.pop()
                folder = self._folders.pop(path, None)
                if folder is None:
                    continue
                if self._identities.get(folder.identity) == path:
                    del self._identities[folder.identity]
                pending.extend(os.path.join(path, n) for n, (_, is_dir) in folder.names.items() if is_dir)

    def schedule(self, handler, path, recursive=True):
        # Record what exists now, like watchdog's first snapshot, so existing files aren't reported.
        # A folder that can't be listed is left to its parent's first check, which adds it as new.
        self._root = path
        pending = [path]
        while pending:
            folder = pending.pop()
            try:
                listing = _list_folder(folder)
            except OSError:
                if folder == path:
                    raise
                continue
            if self._add(folder, handler, listing, math.inf):  # just listed: start at the longest wait
                pending.extend(os.path.join(folder, n) for n, (_, is_dir) in listing[1].items() if is_dir)

    def _check(self, path):
        with self._lock:
            folder = self._folders.get(path)
        if folder is None:
            return
        changed = False
        try:
            try:
                identity, names = _list_folder(path)
            except OSError:
                return  # deleted, locked or on a share that is briefly unreachable: try again later
            changed = names != folder.names
            self._compare(path, folder, identity, names, changed)
        finally:
            with self._lock:
                if self._folders.get(path) is folder:
                    folder.interval = WATCH_POLL_SECONDS if changed else min(self._cap(), folder.interval * 2)
                    folder.due = time.monotonic() + folder.interval
                    self._push(folder, path)

    @staticmethod
    def _report(callback, event):
        """The listing is already saved, so an error for one file must not lose the ones after it."""
        try:
            callback(event)
        except Exception:
            logging.exception(f"Failed to handle a change to {event.src_path}")

    def _compare(self, path, folder, identity, names, changed):
        """Report what changed in a folder since its last listing, and scan its new subfolders."""
        with self._lock:
            owner = self._identities.setdefault(identity, path)
            if owner == path and identity != folder.identity:  # replaced, or its share was remounted
                if self._identities.get(folder.identity) == path:
                    del self._identities[folder.identity]
                folder.identity = identity
        if owner != path and path != self._root:
            self._drop(path)  # now the same folder as one scanned under another path
            return
        old, folder.names = folder.names, names
        if changed:
            # Drop the folders that went away first, so a renamed one can be added under its new name.
            for name, entry in old.items():
                if entry[1] and names.get(name) != entry:
                    self._drop(os.path.join(path, name))
            for name, (_, is_dir) in old.items():
                if not is_dir and name not in names:
                    self._report(folder.handler.on_deleted, FileDeletedEvent(os.path.join(path, name)))
            for name, entry in names.items():
                if not entry[1] and old.get(name) != entry:
                    self._report(folder.handler.on_created, FileCreatedEvent(os.path.join(path, name)))
        for child in [os.path.join(path, name) for name, (_, is_dir) in names.items() if is_dir]:
            if child not in self._folders:
                # New, or not added by an earlier check, e.g. because it couldn't be read. Its own
                # first check reports every file in it.
                try:
                    st = os.stat(child)
                except OSError:
                    continue
                self._add(child, folder.handler, ((st.st_dev, st.st_ino), {}))

    def run(self):
        while not self._stopping.is_set():
            began = time.monotonic()
            with self._lock:
                heaps = [h for h in (self._recent, self._quiet) if h]
                heap = next((h for h in heaps if h[0][0] <= began), min(heaps, key=lambda h: h[0], default=None))
                due, path = heap[0] if heap else (began + 1, None)
                ready = due <= began
                if ready:
                    heapq.heappop(heap)
                    ready = path in self._folders and self._folders[path].due == due
            if not ready:
                self._stopping.wait(min(1, max(0, due - time.monotonic())))
                continue
            try:
                self._check(path)
            except Exception:
                logging.exception(f"Failed to check {path} for new files")
            self._stopping.wait(max(0, began + 1 / _SCAN_BUDGET - time.monotonic()))

    def stop(self):
        self._stopping.set()


class _FolderScanners:
    """One _FolderScanner thread per root, as watchdog runs one emitter thread per root, so a root
    on a slow share can't hold up the others. Same interface as the watchdog observer it replaces."""

    def __init__(self):
        self._lock = threading.Lock()
        self._scanners = []
        self._started = self._stopped = False

    def schedule(self, handler, path, recursive=True):
        scanner = _FolderScanner()
        scanner.schedule(handler, path)  # lists the whole root: not under the lock
        with self._lock:
            self._scanners.append(scanner)
            if self._started and not self._stopped:
                scanner.start()

    def start(self):
        with self._lock:
            self._started = True
            for scanner in self._scanners:
                scanner.start()

    def stop(self):
        with self._lock:
            self._stopped = True
            scanners = list(self._scanners)
        for scanner in scanners:
            scanner.stop()

    def join(self, timeout=None):
        for scanner in list(self._scanners):
            if scanner.ident is not None:
                scanner.join(timeout)

    def is_alive(self):
        return any(scanner.is_alive() for scanner in list(self._scanners))

    @property
    def ident(self):
        return 0 if self._started else None


def _schedule_watch(path, use_events):
    """Schedule one root while holding _watcher_start_lock."""
    global _observer, _event_observer
    with _watcher_lock:
        if _watcher_stopped:
            return False
        observer = _event_observer if use_events else _observer
        created = observer is None
        if created:
            if use_events:
                observer = _event_observer = EventObserver()
            else:
                observer = _observer = _FolderScanners()

    # Reads and closes do not affect file settling.
    event_filter = [FileCreatedEvent, FileModifiedEvent, FileMovedEvent, FileDeletedEvent] if use_events else None
    scheduled = False
    # When schedule() fails on a running observer, watchdog keeps the handler but starts no
    # emitter for it, so nothing calls it. The root is then polled and never scheduled here again.
    try:
        handler = NewFileHandler()
        if use_events:
            watch = observer.schedule(handler, path, recursive=True, event_filter=event_filter)
        else:
            watch = observer.schedule(handler, path, recursive=True)
        if created:
            observer.start()
        scheduled = True
    finally:
        with _watcher_lock:
            stopped = _watcher_stopped
            if not stopped:
                if scheduled:
                    _watched_roots.add(path)
                    if use_events:
                        _event_watches[path] = watch
                elif created:
                    if _event_observer is observer:
                        _event_observer = None
                    if _observer is observer:
                        _observer = None
        if stopped or (created and not scheduled):
            _stop_observer_nonblocking(observer)
    return not stopped


class _InotifyLimitHandler(logging.Handler):
    """When a folder added to an events root later can't get an inotify watch, watchdog logs
    "Unable to watch <folder>: inotify watch limit reached" and carries on, so files written there
    would be missed. Move that root to polling."""

    def emit(self, record):
        args = record.args
        if not (isinstance(record.msg, str) and record.msg.startswith("Unable to watch")
                and isinstance(args, tuple) and len(args) == 2
                and getattr(args[1], "errno", None) in (errno.ENOSPC, errno.EMFILE)):
            return
        folder = os.fsdecode(args[0])
        with _watcher_lock:
            root = next((r for r in _event_watches if _within_watch_root(folder, r)), None)
            if root is None:
                return
            first = root not in _unwatched_folders
            _unwatched_folders.setdefault(root, set()).add(folder)
        if first:
            threading.Thread(target=_poll_instead, args=(root,), daemon=True, name="watcher-repoll").start()


logging.getLogger("watchdog.observers.inotify").addHandler(_InotifyLimitHandler())


def _poll_instead(root):
    """Poll an events root that outgrew the inotify watch limit, retrying until that works."""
    logging.warning(f"{root} now has more folders than fs.inotify.max_user_watches allows, polling it. "
                    f"Raise fs.inotify.max_user_watches to watch it with events after a restart.")
    delay = WATCH_POLL_SECONDS
    while True:
        try:
            _move_to_polling(root)
            return
        except (OSError, RuntimeError) as e:
            logging.warning(f"Cannot poll {root}: {e}. Folders in it without an inotify watch are not watched. "
                            f"Trying again in {delay:g}s.")
        if _settle_stop.wait(delay):  # set by stop_watching()
            return
        delay = min(delay * 2, _REPOLL_MAX_SECONDS)


def _move_to_polling(root):
    """Start polling an events root, then drop its events watch. Raises if polling can't start."""
    with _watcher_start_lock:
        with _watcher_lock:
            watch, observer = _event_watches.get(root), _event_observer
        if watch is None or observer is None:
            return  # the watcher was stopped
        if not _schedule_watch(root, False):  # events keep covering the rest during the first listing
            return
        try:
            observer.unschedule(watch)  # joins the emitter, so no more folders fail after this
        except Exception:
            logging.debug(f"Events watch for {root} was already gone", exc_info=True)
        with _watcher_lock:
            _event_watches.pop(root, None)
            folders = _unwatched_folders.pop(root, set())
        # Files written to those folders before the scanner listed them were never reported. One
        # reported twice (nested folders, or seen by the scanner too) is merged by the settle worker.
        handler = NewFileHandler()
        for top in folders:
            for folder, _, files in os.walk(top):
                for name in files:
                    handler.on_created(FileCreatedEvent(os.path.join(folder, name)))
        logging.info(f"Watching for new files in {root} (polling, inotify watch limit reached)")


def _watch_folders(paths):
    """Start the needed process-wide observers and add new folder roots."""
    global _settle_worker, _admit_jobs, _admit_threads, _inotify_folders
    # watchdog takes each emitter's first directory snapshot inside schedule()/start(), which can
    # take minutes on a large network share. _watcher_start_lock serialises that slow work, and
    # _watcher_lock is only held for the bookkeeping so stop_watching() never waits on a snapshot.
    with _watcher_start_lock:
        mode = None
        for path in paths:
            if not os.path.isdir(path):
                continue
            path = os.path.abspath(path)
            with _watcher_lock:
                if _watcher_stopped:
                    return
                if any(_within_watch_root(path, root) for root in _watched_roots):
                    continue
                if _settle_worker is None:
                    _settle_stop.clear()
                    # PROBE_WORKERS of 0 or 1 still gets one admit thread.
                    _admit_jobs = queue.Queue()
                    _admit_threads = [
                        threading.Thread(target=_admit_files, args=(_admit_jobs,), daemon=True,
                                         name=f"watcher-admit-{i}")
                        for i in range(max(1, _probe_workers()))
                    ]
                    for t in _admit_threads:
                        t.start()
                    _settle_worker = threading.Thread(
                        target=_settle_files, args=(_settle_stop,), daemon=True, name="watcher-settle"
                    )
                    _settle_worker.start()
            if mode is None:
                mode = _watch_mode()
                mounts = _read_watch_mounts() if mode == "auto" else {}
            use_events, reason, folders = _watch_backend(path, mode, mounts)
            if use_events:
                try:
                    if not _schedule_watch(path, True):
                        return
                    _inotify_folders += folders  # charged only once the watch exists
                except (OSError, RuntimeError) as e:
                    limit = {errno.ENOSPC: "fs.inotify.max_user_watches",
                             errno.EMFILE: "fs.inotify.max_user_instances"}.get(getattr(e, "errno", None))
                    hint = f"Raise {limit} or set" if limit else "Set"
                    logging.warning(f"Cannot watch {path} with filesystem events: {e}. "
                                    f"Falling back to polling. {hint} WATCH_MODE=poll to use polling directly.")
                    use_events, reason = False, "events unavailable"
            if not use_events:
                # A root that vanished must not leave the roots after it unwatched.
                try:
                    if not _schedule_watch(path, False):
                        return
                except (OSError, RuntimeError) as e:
                    logging.warning(f"Cannot watch {path}: {e}")
                    continue
            backend = "events" if use_events else "polling"
            logging.info(f"Watching for new files in {path} ({backend}, {reason})")


def stop_watching():
    """Stop the process-wide observers and prevent them from restarting."""
    global _observer, _event_observer, _watcher_stopped, _settle_worker, _admit_jobs, _admit_threads
    global _inotify_folders
    with _watcher_lock:
        _watcher_stopped = True
        observers = (_observer, _event_observer)
        worker = _settle_worker
        jobs, admit_threads = _admit_jobs, _admit_threads
        _observer = _event_observer = None
        _settle_worker = None
        _admit_jobs = None
        _admit_threads = []
        _watched_roots.clear()
        _event_watches.clear()
        _unwatched_folders.clear()
        _inotify_folders = 0
        _settle_stop.set()
    try:
        if jobs is not None:
            # Drop files not yet checked, then tell each admit thread to exit. One still
            # probing a file finishes in the background; it is a daemon, so exit won't wait.
            try:
                while True:
                    jobs.get_nowait()
            except queue.Empty:
                pass
            for _ in admit_threads:
                jobs.put(None)
        for observer in observers:
            if observer is not None:
                _stop_observer_nonblocking(observer)
        if worker is not None:
            worker.join(timeout=1)
            if worker.is_alive():
                logging.debug("File watcher settle worker is still stopping; it exits with the process")
    except Exception:
        logging.exception("Failed to stop file watcher settle worker")
    finally:
        with _settling_lock:
            _admitting.clear()
            _settling.clear()


def _probe_workers() -> int:
    """PROBE_WORKERS: threads that pre-warm the probe cache during a scan; <=1 disables prefetch."""
    if hasattr(os, "process_cpu_count"):
        usable = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        usable = len(os.sched_getaffinity(0))
    else:
        usable = os.cpu_count()
    default = min(4, usable or 1)
    value = os.getenv('PROBE_WORKERS')
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        logging.warning(f"Invalid PROBE_WORKERS={value!r}, using {default}")
        return default

# How many files the prefetching walk may run ahead of the decision loop, per worker, before it
# reads the next directory. Keeps the probed-but-unused entries far below probe_cache.MEMO_SIZE so
# they are not evicted before use. A directory is submitted whole, so a folder with more media
# files than MEMO_SIZE can still evict some; those are probed again when the scan reaches them.
_PROBE_LOOKAHEAD_PER_WORKER = 8

def _walk_unskipped(path, onerror):
    """os.walk(path), skipping directories that contain SKIP_MARKER along with their subtree."""
    for root, dirs, files in os.walk(path, onerror=onerror):
        if SKIP_MARKER in files:
            logging.info(f"Skipping (skip marker present): {root}")
            dirs.clear()
            continue
        yield root, files

class _ProbePrefetchPool:
    """A few daemon threads that run speculative probes for one scan.

    Not a ThreadPoolExecutor: Python joins those workers at interpreter exit, so one probe stuck
    on an unresponsive share could hold up shutdown. shutdown() drops probes not yet started and
    waits at most _SHUTDOWN_WAIT_SECONDS for running ones; a stuck probe is left to the process.
    """
    _SHUTDOWN_WAIT_SECONDS = 1.0

    def __init__(self, workers):
        self._jobs = queue.Queue()
        self._threads = [threading.Thread(target=self._run, name=f"probe-prefetch-{i}", daemon=True)
                         for i in range(workers)]
        for thread in self._threads:
            thread.start()

    def _run(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            fn, args, kwargs = job
            try:
                fn(*args, **kwargs)
            except Exception:
                # The decision loop probes the file again and reports the failure there.
                pass

    def submit(self, fn, *args, **kwargs):
        self._jobs.put((fn, args, kwargs))

    def shutdown(self):
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                break
        for _ in self._threads:
            self._jobs.put(None)
        deadline = time.monotonic() + self._SHUTDOWN_WAIT_SECONDS
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        if any(thread.is_alive() for thread in self._threads):
            logging.debug("A prefetch probe is still running; it exits with the process")

def _walk_with_prefetch(path, onerror, workers):
    """Yields (root, files) like _walk_unskipped and, with workers > 1, probes files ahead.

    Directories are read ahead until probes for workers * _PROBE_LOOKAHEAD_PER_WORKER media
    files have been submitted to _ProbePrefetchPool, so the cache is warm when the decision loop
    gets there. Each directory is submitted whole, because nothing resumes prefetching inside it
    once it is yielded. A failed probe is simply not cached and the decision loop re-probes it.
    """
    walker = _walk_unskipped(path, onerror)
    if workers <= 1:
        yield from walker
        return

    window = workers * _PROBE_LOOKAHEAD_PER_WORKER
    pending = deque()  # (root, files, probes submitted) for directories walked but not yet yielded
    ahead = 0          # probes submitted for the directories in `pending`
    pool = _ProbePrefetchPool(workers)
    try:
        while True:
            # The len(pending) bound stops directories without media from being walked unboundedly.
            while ahead < window and len(pending) < window:
                item = next(walker, None)
                if item is None:
                    break
                root, files = item
                submitted = 0
                for file in files:
                    if has_video_extension(file) or has_audio_extension(file):
                        pool.submit(probe_cache.get_facts, path_mapping(os.path.join(root, file)), ffmpeg.probe,
                                    speculative=True)
                        submitted += 1
                pending.append((root, files, submitted))
                ahead += submitted
            if not pending:
                return
            root, files, submitted = pending.popleft()
            ahead -= submitted
            yield root, files
    finally:
        pool.shutdown()

def transcribe_existing(transcribe_folders, forceLanguage: LanguageCode = LanguageCode.NONE):
    # The directory listing cache is only valid for the duration of one scan.
    with _dir_cache_scan():
        return _transcribe_existing(transcribe_folders, forceLanguage)

def _transcribe_existing(transcribe_folders, forceLanguage: LanguageCode = LanguageCode.NONE):
    transcribe_folders = transcribe_folders.split("|")
    logging.info("Starting to search folders to see if we need to create subtitles.")
    logging.debug("The folders are:")
    summary = {"folders": [], "files_found": 0, "queued": 0, "errors": 0}

    def _walk_error(err):
        # os.walk swallows errors by default, which made unreadable or missing folders
        # look like empty ones. Surface them: the common cause is the container user
        # (PUID/PGID) lacking permission even though `docker exec ... ls` (root) works.
        summary["errors"] += 1
        logging.warning(f"Cannot read {err.filename}: {err.strerror}. Check that PUID/PGID can read this folder.")

    workers = _probe_workers()
    for path in transcribe_folders:
        logging.debug(path)
        found_before, queued_before = summary["files_found"], summary["queued"]
        if not os.path.exists(path):
            summary["errors"] += 1
            logging.warning(f"{path} does not exist inside the container. Check your volume mapping and the path you passed.")
            summary["folders"].append({"path": path, "files_found": 0, "queued": 0, "exists": False})
            continue
        if os.path.isfile(path):
            # a single file: os.walk would report it as an unreadable folder ("Not a directory", #403)
            summary["files_found"] += 1
            if has_audio(path):
                if gen_subtitles_queue(path_mapping(path), transcribe_or_translate, forceLanguage):
                    summary["queued"] += 1
        else:
            with closing(_walk_with_prefetch(path, _walk_error, workers)) as walk:
                for root, files in walk:
                    for file in files:
                        summary["files_found"] += 1
                        file_path = os.path.join(root, file)
                        if gen_subtitles_queue(path_mapping(file_path), transcribe_or_translate, forceLanguage):
                            summary["queued"] += 1
        found = summary["files_found"] - found_before
        queued = summary["queued"] - queued_before
        summary["folders"].append({"path": path, "files_found": found, "queued": queued, "exists": True})
        logging.info(f"Finished scanning {path}: {found} files found, {queued} queued for subtitles "
                     f"(the rest had no audio, aren't media files, were already queued, or matched a skip rule).")
    # Set up the observer to watch for new files
    if monitor:
        _watch_folders(transcribe_folders)
        logging.info("Finished searching and queueing files for transcription. Now watching for new files.")

    # /batch returns this summary: say why when nothing was queued (#353).
    if not summary["queued"]:
        if summary["errors"]:
            summary["message"] = (f"Nothing was queued: {summary['errors']} path(s) were missing or unreadable. "
                                  "The log names them.")
        elif summary["files_found"]:
            summary["message"] = ("Nothing was queued: the files found had no audio, aren't media files, "
                                  "were already queued, or matched a skip rule.")
        else:
            summary["message"] = "No files found."
    return summary


if __name__ == "__main__":
    import uvicorn
    logging.info(f"Subgen v{subgen_version}")
    threads = whispercpp_threads() if transcribe_backend == 'whispercpp' else whisper_threads
    logging.info(f"Threads: {threads}, Concurrent transcriptions: {concurrent_transcriptions}")
    if vad_filter and transcribe_backend == 'whispercpp' and not _WHISPERCPP_VAD_SUPPORTED:
        logging.warning("VAD_FILTER is ignored with whisper.cpp: its VAD breaks subtitle timing (all cues end up "
                        "near the start). It still applies to faster-whisper.")
    if transcribe_backend == 'whispercpp' and hallucination_filter and not speech_check:
        logging.info("SPEECH_CHECK=False: lines with no speech detected under them are kept (loop and credit filters still on)")
    for removed in ('CUSTOM_REGROUP', 'WORD_LEVEL_HIGHLIGHT'):
        if os.getenv(removed):
            logging.warning(f"{removed} is set but no longer has any effect: it was a stable-ts option, and stable-ts has been removed.")
    if transcribe_backend == 'whispercpp':
        cli = shutil.which(whisper_cli_path) or whisper_cli_path
        reason = "auto: whisper-cli found" if os.getenv('TRANSCRIBE_BACKEND', 'auto').strip().lower() in ('', 'auto') else "TRANSCRIBE_BACKEND"
        logging.info(f"Backend: whisper.cpp ({reason}, {cli}), GPU: {whisper_cpp_device or 'auto'}, Model: {whisper_cpp_model or whisper_model}")
        if cohere_model:
            try:
                name = os.path.basename(cohere_model) if cohere_model.lower().endswith('.gguf') else _cohere_model_file(cohere_model)[1]
                logging.info(f"COHERE_MODEL: {name} transcribes {', '.join(sorted(_COHERE_LANGUAGES))}; "
                             "Whisper does the other languages, language detection and translation")
            except ValueError as e:
                logging.warning(f"COHERE_MODEL is ignored: {e}")
        if whisper_cpp_server and _whisper_server_binary():
            keep = "kept loaded" if not clear_vram_on_complete else f"unloaded after {model_cleanup_delay}s idle (CLEAR_VRAM_ON_COMPLETE)"
            if cohere_model and not clear_vram_on_complete:
                keep = f"Cohere kept loaded, Whisper unloaded after {model_cleanup_delay}s idle"
            logging.info(f"WHISPER_CPP_SERVER: model loaded once in whisper-server ({_whisper_server_binary()}), {keep}")
    else:
        logging.info(f"Backend: faster-whisper, Transcribe device: {transcribe_device}, Model: {whisper_model}")
    os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
    uvicorn.run("__main__:app", host="0.0.0.0", port=int(webhookport), reload=reload_script_on_change, use_colors=True)
