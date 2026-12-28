"""
Tests for should_skip_file().

should_skip_file() reads many module-level globals (skip_unknown_language,
skip_if_target_subtitle_exists, etc.) and calls several functions
that touch the file system (subtitle_exists_in_language, get_subtitle_languages, ...).
Both are patched here with monkeypatch / unittest.mock.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import patch, MagicMock
import subgen
from subgen import should_skip_file
from language_code import LanguageCode


# ---------------------------------------------------------------------------
# Helper: set all the globals should_skip_file uses to safe, non-skipping defaults.
# Individual tests override whichever ones they need.
# ---------------------------------------------------------------------------
def _patch_defaults(monkeypatch):
    monkeypatch.setattr(subgen, "transcribe_or_translate", "transcribe")
    monkeypatch.setattr(subgen, "lrc_for_audio_files", True)
    monkeypatch.setattr(subgen, "skip_unknown_language", False)
    monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", False)
    monkeypatch.setattr(subgen, "skip_if_internal_sub_language", LanguageCode.NONE)
    monkeypatch.setattr(subgen, "skip_if_external_sub_exists", False)
    monkeypatch.setattr(subgen, "subtitle_language_name", "")
    monkeypatch.setattr(subgen, "skip_subtitle_languages", [])
    monkeypatch.setattr(subgen, "limit_to_preferred_audio_languages", False)
    monkeypatch.setattr(subgen, "preferred_audio_languages", [LanguageCode.ENGLISH])
    monkeypatch.setattr(subgen, "skip_audio_languages", [])
    monkeypatch.setattr(subgen, "only_match_subgen_subtitles", False)
    monkeypatch.setattr(subgen, "skip_if_no_audio_language_but_subtitles_exist", False)


class TestLrcSkip:
    def test_skip_when_lrc_exists(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        audio = tmp_path / "song.mp3"
        audio.touch()
        lrc = tmp_path / "song.lrc"
        lrc.touch()
        # isAudioFileExtension must return True for .mp3
        assert should_skip_file(str(audio), LanguageCode.ENGLISH) is True

    def test_no_skip_when_lrc_missing(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        # Mock all file-system checks to return False/[]
        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
        ):
            audio = tmp_path / "song.mp3"
            audio.touch()
            # No .lrc file created
            assert should_skip_file(str(audio), LanguageCode.ENGLISH) is False

    def test_no_skip_lrc_when_lrc_for_audio_disabled(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "lrc_for_audio_files", False)
        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
        ):
            audio = tmp_path / "song.mp3"
            audio.touch()
            lrc = tmp_path / "song.lrc"
            lrc.touch()
            assert should_skip_file(str(audio), LanguageCode.ENGLISH) is False


class TestUnknownLanguageSkip:
    def test_skip_unknown_language_when_enabled(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "skip_unknown_language", True)
        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.NONE) is True

    def test_no_skip_unknown_language_when_disabled(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "skip_unknown_language", False)
        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.NONE) is False


class TestSubtitleExistsSkip:
    def test_skip_when_subtitle_exists(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        with (
            patch.object(subgen, "subtitle_exists_in_language", return_value=True),
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.ENGLISH) is True

    def test_no_skip_when_subtitle_missing(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        with (
            patch.object(subgen, "subtitle_exists_in_language", return_value=False),
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.ENGLISH) is False


class TestInternalSubtitleLanguageSkip:
    def test_skip_internal_subtitle_match(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "skip_if_internal_sub_language", LanguageCode.ENGLISH)
        with (
            patch.object(subgen, "has_internal_subtitle_in_language", return_value=True),
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.FRENCH) is True

    def test_no_skip_internal_subtitle_no_match(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "skip_if_internal_sub_language", LanguageCode.ENGLISH)
        with (
            patch.object(subgen, "has_internal_subtitle_in_language", return_value=False),
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.FRENCH) is False


class TestAudioTrackSkip:
    def test_skip_audio_in_skip_list(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "skip_audio_languages", [LanguageCode.ENGLISH])
        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[LanguageCode.ENGLISH]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.FRENCH) is True

    def test_skip_when_no_preferred_track_and_limit_enabled(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "limit_to_preferred_audio_languages", True)
        monkeypatch.setattr(subgen, "preferred_audio_languages", [LanguageCode.ENGLISH])
        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[LanguageCode.FRENCH]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.ENGLISH) is True

    def test_no_skip_when_preferred_track_found(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "limit_to_preferred_audio_languages", True)
        monkeypatch.setattr(subgen, "preferred_audio_languages", [LanguageCode.ENGLISH])
        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[LanguageCode.ENGLISH]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.ENGLISH) is False


class TestSubtitleLanguageListSkip:
    def test_skip_when_subtitle_lang_in_skip_list(self, monkeypatch, tmp_path):
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "skip_subtitle_languages", [LanguageCode.ENGLISH])
        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[LanguageCode.ENGLISH]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.FRENCH) is True


class TestTranslateForceTarget:
    def test_translate_sets_target_to_english(self, monkeypatch, tmp_path):
        """When transcribe_or_translate='translate', target is forced to ENGLISH.
        A file that already has an English subtitle should be skipped."""
        _patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "transcribe_or_translate", "translate")
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        with (
            patch.object(subgen, "subtitle_exists_in_language") as mock_has,
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
        ):
            # Return True only if called with ENGLISH (the forced target)
            mock_has.side_effect = lambda f, lang: lang == LanguageCode.ENGLISH
            video = tmp_path / "file.mkv"
            video.touch()
            # Even though we pass FRENCH, translate mode forces ENGLISH target
            assert should_skip_file(str(video), LanguageCode.FRENCH) is True


# ---------------------------------------------------------------------------
# .subgen_skip marker — transcribe_existing() directory pruning
# ---------------------------------------------------------------------------
class TestSubgenSkipMarker:
    def _patch_scan_defaults(self, monkeypatch):
        monkeypatch.setattr(subgen, "monitor", False)
        monkeypatch.setattr(subgen, "skip_startup_scan", False)
        monkeypatch.setattr(subgen, "use_path_mapping", False)
        monkeypatch.setattr(subgen, "transcribe_or_translate", "transcribe")

    def test_marker_skips_directory_and_subdirs(self, monkeypatch, tmp_path):
        """A .subgen_skip file causes the directory and all subdirectories to be skipped."""
        self._patch_scan_defaults(monkeypatch)

        show_dir = tmp_path / "The Simpsons"
        season1 = show_dir / "Season 1"
        season1.mkdir(parents=True)
        (show_dir / subgen.SKIP_MARKER).touch()
        (season1 / "S01E01.mkv").touch()

        queued = []
        monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda p, t, fl: queued.append(p))

        subgen.transcribe_existing(str(tmp_path))

        assert not any("Simpsons" in p for p in queued), (
            "Files inside a directory with .subgen_skip must not be queued"
        )

    def test_marker_only_skips_marked_subtree(self, monkeypatch, tmp_path):
        """Only the marked subtree is skipped; sibling directories are still scanned."""
        self._patch_scan_defaults(monkeypatch)

        skipped_dir = tmp_path / "OldShow"
        active_dir = tmp_path / "NewShow"
        skipped_dir.mkdir()
        active_dir.mkdir()
        (skipped_dir / subgen.SKIP_MARKER).touch()
        (skipped_dir / "ep.mkv").touch()
        (active_dir / "ep.mkv").touch()

        queued = []
        monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda p, t, fl: queued.append(p))

        subgen.transcribe_existing(str(tmp_path))

        assert not any("OldShow" in p for p in queued), "Marked directory must be skipped"
        assert any("NewShow" in p for p in queued), "Unmarked sibling must still be scanned"

    def test_no_marker_scans_normally(self, monkeypatch, tmp_path):
        """Without a marker file, directories are scanned as normal."""
        self._patch_scan_defaults(monkeypatch)

        video = tmp_path / "movie.mkv"
        video.touch()

        queued = []
        monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda p, t, fl: queued.append(p))

        subgen.transcribe_existing(str(tmp_path))

        assert str(video) in queued


# ---------------------------------------------------------------------------
# SKIP_STARTUP_SCAN — lifespan call-site gate (must NOT affect /batch)
# ---------------------------------------------------------------------------
class TestSkipStartupScan:
    """
    SKIP_STARTUP_SCAN gates the lifespan call site, not transcribe_existing()
    itself, so /batch (which also calls transcribe_existing) is unaffected.
    """

    def _patch_scan_defaults(self, monkeypatch):
        monkeypatch.setattr(subgen, "monitor", False)
        monkeypatch.setattr(subgen, "use_path_mapping", False)
        monkeypatch.setattr(subgen, "transcribe_or_translate", "transcribe")

    def test_transcribe_existing_still_works_when_skip_enabled(self, monkeypatch, tmp_path):
        """transcribe_existing() must queue files regardless of skip_startup_scan.
        The flag is checked at the lifespan call site, not inside this function,
        so /batch calls are never silenced by it."""
        self._patch_scan_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "skip_startup_scan", True)

        video = tmp_path / "movie.mkv"
        video.touch()

        queued = []
        monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda p, t, fl: queued.append(p))

        subgen.transcribe_existing(str(tmp_path))

        assert str(video) in queued, (
            "transcribe_existing() must not be affected by skip_startup_scan — "
            "the flag belongs at the lifespan call site so /batch still works"
        )

    def _run_startup(self, monkeypatch):
        """Run lifespan, then the startup thread's target inline. Returns (scans, restores)."""
        scans, restores, targets = [], [], []
        monkeypatch.setattr(subgen, "transcribe_existing", lambda *a, **k: scans.append(a))
        monkeypatch.setattr(subgen, "restore_queue", lambda: restores.append(1))

        def fake_thread(*args, **kwargs):
            targets.append(kwargs.get("target"))
            m = MagicMock()
            m.start = MagicMock()
            return m

        with patch("subgen.threading.Thread", side_effect=fake_thread):
            import asyncio
            async def run():
                async with subgen.lifespan(subgen.app):
                    pass
            asyncio.run(run())
        for t in targets:
            t()
        return scans, restores

    def test_lifespan_skips_scan_when_skip_enabled(self, monkeypatch, tmp_path):
        """With SKIP_STARTUP_SCAN=True, startup must not scan the folders."""
        monkeypatch.setattr(subgen, "transcribe_folders", str(tmp_path))
        monkeypatch.setattr(subgen, "skip_startup_scan", True)
        scans, restores = self._run_startup(monkeypatch)
        assert scans == [], "lifespan must not scan when SKIP_STARTUP_SCAN=True"
        assert restores == [1], "saved queue jobs are restored even when the scan is skipped"

    def test_lifespan_scans_when_skip_disabled(self, monkeypatch, tmp_path):
        """With SKIP_STARTUP_SCAN=False, startup restores saved jobs, then scans."""
        monkeypatch.setattr(subgen, "transcribe_folders", str(tmp_path))
        monkeypatch.setattr(subgen, "skip_startup_scan", False)
        scans, restores = self._run_startup(monkeypatch)
        assert scans == [(str(tmp_path),)], "lifespan must scan when SKIP_STARTUP_SCAN=False"
        assert restores == [1]


class TestPlannedSubtitleRecheck:
    """A job that waited in the queue runs the existing-subtitle check again before running."""

    def test_true_when_exact_output_exists(self, monkeypatch, tmp_path):
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        video = tmp_path / "show.mkv"
        video.touch()
        open(subgen.name_subtitle(str(video), LanguageCode.ENGLISH), "w").close()
        assert subgen._planned_subtitle_exists(str(video), LanguageCode.ENGLISH, "transcribe") is True

    def test_false_when_output_missing(self, monkeypatch, tmp_path):
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        video = tmp_path / "show.mkv"
        video.touch()
        assert subgen._planned_subtitle_exists(str(video), LanguageCode.ENGLISH, "transcribe") is False

    def test_false_when_setting_disabled(self, monkeypatch, tmp_path):
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", False)
        video = tmp_path / "show.mkv"
        video.touch()
        open(subgen.name_subtitle(str(video), LanguageCode.ENGLISH), "w").close()
        assert subgen._planned_subtitle_exists(str(video), LanguageCode.ENGLISH, "transcribe") is False

    def test_lrc_counts_for_audio_files(self, monkeypatch, tmp_path):
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        monkeypatch.setattr(subgen, "lrc_for_audio_files", True)
        song = tmp_path / "song.mp3"
        song.touch()
        (tmp_path / "song.lrc").touch()
        assert subgen._planned_subtitle_exists(str(song), LanguageCode.NONE, "transcribe") is True

    def test_audio_file_without_lrc_still_checks_sidecars(self, monkeypatch, tmp_path):
        # As at admission: no LRC yet, so check 4 still runs and an SRT covers the job.
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        monkeypatch.setattr(subgen, "lrc_for_audio_files", True)
        song = tmp_path / "song.mp3"
        song.touch()
        (tmp_path / "song.en.srt").touch()
        assert subgen._planned_subtitle_exists(str(song), LanguageCode.ENGLISH, "transcribe") is True

    def test_any_sidecar_counts_when_language_unknown(self, monkeypatch, tmp_path):
        # As at admission: with no known audio language, any subtitle for the video covers it.
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        video = tmp_path / "show.mkv"
        video.touch()
        (tmp_path / "show.en.srt").touch()
        assert subgen._planned_subtitle_exists(str(video), LanguageCode.NONE, "transcribe") is True

    def test_sidecar_in_another_naming_counts(self, monkeypatch, tmp_path):
        # The writer may name the file differently (e.g. from the detected language's code).
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        monkeypatch.setattr(subgen, "subtitle_language_naming_type", "ISO_639_2_B")
        video = tmp_path / "show.mkv"
        video.touch()
        (tmp_path / "show.de.srt").touch()
        assert subgen._planned_subtitle_exists(str(video), LanguageCode.GERMAN, "transcribe") is True

    def test_translate_job_ignores_source_language_sidecar(self, monkeypatch, tmp_path):
        # Translate writes English, so a source-language SRT must not cover the queued job,
        # even when the server has since switched to transcribe (a restored job keeps its mode).
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        monkeypatch.setattr(subgen, "transcribe_or_translate", "transcribe")
        video = tmp_path / "show.mkv"
        video.touch()
        (tmp_path / "show.de.srt").touch()
        assert subgen._planned_subtitle_exists(str(video), LanguageCode.GERMAN, "translate") is False

    def test_translate_job_counts_english_sidecar(self, monkeypatch, tmp_path):
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        monkeypatch.setattr(subgen, "transcribe_or_translate", "transcribe")
        video = tmp_path / "show.mkv"
        video.touch()
        (tmp_path / "show.en.srt").touch()
        assert subgen._planned_subtitle_exists(str(video), LanguageCode.FRENCH, "translate") is True

    def test_transcribe_job_counts_its_language_under_translate_server(self, monkeypatch, tmp_path):
        # The reverse: a transcribe job restored on a server now set to translate still
        # looks for its own language, not English.
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        monkeypatch.setattr(subgen, "transcribe_or_translate", "translate")
        video = tmp_path / "show.mkv"
        video.touch()
        (tmp_path / "show.de.srt").touch()
        assert subgen._planned_subtitle_exists(str(video), LanguageCode.GERMAN, "transcribe") is True
