"""
Tests for issue #353: /batch scans must report what they found instead of going
silent when a folder is missing or unreadable.
"""
import logging
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

import subgen
from subgen import transcribe_existing


@pytest.fixture(autouse=True)
def _no_monitor(monkeypatch):
    monkeypatch.setattr(subgen, "monitor", False)
    monkeypatch.setattr(subgen, "use_path_mapping", False)


def test_missing_folder_warns_and_reports(tmp_path, caplog):
    missing = str(tmp_path / "nope")
    with caplog.at_level(logging.INFO):
        summary = transcribe_existing(missing)
    assert summary["errors"] == 1
    assert summary["folders"][0]["exists"] is False
    assert "does not exist inside the container" in caplog.text


def test_summary_counts_found_and_queued(tmp_path, caplog):
    (tmp_path / "a.mkv").touch()
    (tmp_path / "b.mkv").touch()
    (tmp_path / "notes.txt").touch()

    def fake_queue(path, *args, **kwargs):
        return path.endswith("a.mkv")

    with patch.object(subgen, "gen_subtitles_queue", side_effect=fake_queue), caplog.at_level(logging.INFO):
        summary = transcribe_existing(str(tmp_path))
    assert summary["files_found"] == 3
    assert summary["queued"] == 1
    assert summary["errors"] == 0
    assert "3 files found, 1 queued" in caplog.text


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="root can read any folder")
def test_unreadable_subfolder_warns(tmp_path, caplog):
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "a.mkv").touch()
    locked.chmod(0)
    try:
        with patch.object(subgen, "gen_subtitles_queue", return_value=False), caplog.at_level(logging.INFO):
            summary = transcribe_existing(str(tmp_path))
    finally:
        locked.chmod(0o755)
    assert summary["errors"] == 1
    assert "Check that PUID/PGID can read this folder" in caplog.text


def test_unreadable_folder_warns_via_onerror(tmp_path, caplog):
    """Simulate a permission error from os.walk regardless of the test user."""
    def walk_with_error(path, onerror=None, **kwargs):
        err = PermissionError(13, "Permission denied", str(path))
        if onerror:
            onerror(err)
        return iter(())

    with patch.object(subgen.os, "walk", side_effect=walk_with_error), caplog.at_level(logging.INFO):
        summary = transcribe_existing(str(tmp_path))
    assert summary["errors"] == 1
    assert "Permission denied" in caplog.text


def test_single_file_is_queued_without_an_error(tmp_path, caplog):
    """#403: a single-file path used to go through os.walk first, which reported it as an
    unreadable folder (errors: 1 and a PUID/PGID warning) before the file was queued anyway."""
    f = tmp_path / "a.mkv"
    f.touch()
    with patch.object(subgen, "has_audio", return_value=True), \
            patch.object(subgen, "gen_subtitles_queue", return_value=True) as queue, caplog.at_level(logging.INFO):
        summary = transcribe_existing(str(f))
    assert summary["errors"] == 0
    assert summary["files_found"] == 1 and summary["queued"] == 1
    assert queue.call_count == 1
    assert "PUID/PGID" not in caplog.text


def test_nothing_queued_says_why(tmp_path):
    """#353: a /batch that found files but queued nothing must say so, not look silent."""
    (tmp_path / "a.mkv").touch()
    with patch.object(subgen, "gen_subtitles_queue", return_value=False):
        summary = transcribe_existing(str(tmp_path))
    assert summary["files_found"] == 1 and summary["queued"] == 0
    assert summary["message"].startswith("Nothing was queued")


def test_empty_folder_says_no_files_found(tmp_path):
    assert transcribe_existing(str(tmp_path))["message"] == "No files found."


def test_queued_files_need_no_message(tmp_path):
    (tmp_path / "a.mkv").touch()
    with patch.object(subgen, "gen_subtitles_queue", return_value=True):
        summary = transcribe_existing(str(tmp_path))
    assert summary["queued"] == 1 and "message" not in summary


def test_missing_path_says_it_could_not_be_read(tmp_path):
    summary = transcribe_existing(str(tmp_path / "missing"))
    assert summary["errors"] == 1
    assert summary["message"].startswith("Nothing was queued: 1 path(s) were missing or unreadable")
