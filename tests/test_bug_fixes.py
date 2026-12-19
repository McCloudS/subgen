"""
Regression tests for specific bug fixes.

Bugs covered:
1. get_subtitle_languages() has no try/except around av.open() — propagates exception
2. refresh_jellyfin_metadata() makes a dead extra GET request before the real POST
3. transcribe_existing() uses `path` after loop — scoping bug when multiple folders
4. SUBTITLE_LANGUAGE_NAME set + unknown audio language skipped by generic subtitle check (#337)
5. SKIP_ONLY_SUBGEN_SUBTITLES=True still skipped based on embedded subtitle streams (#339)
6. TRANSCRIBE_OR_TRANSLATE=translate did not force English subtitle naming
"""
import sys
import os
import json
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import patch, MagicMock, call
import subgen
from subgen import (
    get_subtitle_languages,
    refresh_jellyfin_metadata,
    transcribe_existing,
    should_skip_file,
    define_subtitle_language_naming,
    name_subtitle,
)
from language_code import LanguageCode


# ---------------------------------------------------------------------------
# Bug 1: get_subtitle_languages() unhandled exception
# ---------------------------------------------------------------------------
class TestGetSubtitleLanguagesException:
    def test_returns_empty_list_on_probe_error(self, tmp_path, monkeypatch):
        """
        If the file cannot be probed (corrupt file, permissions, wrong format),
        get_subtitle_languages() must return [] instead of propagating.
        """
        corrupt = tmp_path / "corrupt.mkv"
        corrupt.write_bytes(b"not media")
        # Replace the whole module: patching an attribute of the conftest MagicMock leaves it deleted for later tests
        monkeypatch.setattr(subgen, "ffmpeg", types.SimpleNamespace(probe=MagicMock(side_effect=Exception("corrupt file"))))
        subgen.probe_cache.configure("")

        assert get_subtitle_languages(str(corrupt)) == []


# ---------------------------------------------------------------------------
# Bug 2: refresh_jellyfin_metadata() dead GET
# ---------------------------------------------------------------------------
class TestRefreshJellyfinMetadataDeadGet:
    def test_dead_get_is_not_called(self, requests_mock):
        """
        The intermediate GET to /Users/{admin}/Items/{id}/Refresh is dead code —
        its response is immediately overwritten by the POST.
        It should be removed; calling it wastes bandwidth on every metadata refresh.
        """
        server = "http://jellyfin.local:8096"
        token = "test-token"
        item_id = "abc123"
        admin_id = "admin-user-id"

        # Mock the users list call
        requests_mock.get(
            f"{server}/Users",
            json=[{"Id": admin_id, "Policy": {"IsAdministrator": True}}],
        )

        # This is the dead GET that should be removed
        dead_get_url = f"{server}/Users/{admin_id}/Items/{item_id}/Refresh"

        # The real POST that should stay
        requests_mock.post(
            f"{server}/Items/{item_id}/Refresh?MetadataRefreshMode=FullRefresh",
            status_code=204,
        )

        refresh_jellyfin_metadata(item_id, server, token)

        # The dead GET URL must NOT have been called
        dead_get_called = any(
            req.url == dead_get_url and req.method == "GET"
            for req in requests_mock.request_history
        )
        assert not dead_get_called, (
            "The intermediate GET /Users/{admin}/Items/{id}/Refresh is dead code and must be removed"
        )

    def test_post_is_still_called(self, requests_mock):
        """Verify the actual POST refresh call is still made after removing the dead GET."""
        server = "http://jellyfin.local:8096"
        token = "test-token"
        item_id = "abc123"
        admin_id = "admin-user-id"

        requests_mock.get(
            f"{server}/Users",
            json=[{"Id": admin_id, "Policy": {"IsAdministrator": True}}],
        )
        requests_mock.post(
            f"{server}/Items/{item_id}/Refresh?MetadataRefreshMode=FullRefresh",
            status_code=204,
        )

        refresh_jellyfin_metadata(item_id, server, token)

        post_calls = [
            req for req in requests_mock.request_history
            if req.method == "POST"
        ]
        assert len(post_calls) == 1


# ---------------------------------------------------------------------------
# Bug 3: transcribe_existing() path scoping
# ---------------------------------------------------------------------------
class TestTranscribeExistingScoping:
    def test_single_file_path_is_processed(self, monkeypatch, tmp_path):
        """
        When transcribe_folders contains a single file path (not a directory),
        it should be processed. The fix is to check os.path.isfile(path) INSIDE
        the outer loop, not after it ends (where `path` holds only the last value).
        """
        video = tmp_path / "movie.mkv"
        video.touch()

        queued = []
        monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda p, t, fl: queued.append(p))
        monkeypatch.setattr(subgen, "has_audio", lambda p: True)
        monkeypatch.setattr(subgen, "monitor", False)
        monkeypatch.setattr(subgen, "path_mapping_from", "")
        monkeypatch.setattr(subgen, "path_mapping_to", "")
        monkeypatch.setattr(subgen, "use_path_mapping", False)
        monkeypatch.setattr(subgen, "transcribe_or_translate", "transcribe")

        # Pass the file path directly (not a directory)
        transcribe_existing(str(video))

        assert str(video) in queued, (
            "A direct file path passed to transcribe_existing() should be queued. "
            "The scoping bug causes it to be missed when it's not the last item."
        )

    def test_first_path_file_processed_when_second_path_is_directory(self, monkeypatch, tmp_path):
        """
        Scoping bug: `path` after the outer `for path in transcribe_folders` loop holds
        only the LAST value. When the first entry is a direct file path and the second is
        a directory, the `os.path.isfile(path)` check runs on the directory (last value)
        and the first file is never processed.

        The fix: move `os.path.isfile(path)` check INSIDE the outer loop.
        """
        file_path = tmp_path / "movie.mkv"
        file_path.touch()
        folder = tmp_path / "subdir"
        folder.mkdir()

        queued = []
        monkeypatch.setattr(subgen, "gen_subtitles_queue", lambda p, t, fl: queued.append(p))
        monkeypatch.setattr(subgen, "has_audio", lambda p: True)
        monkeypatch.setattr(subgen, "monitor", False)
        monkeypatch.setattr(subgen, "use_path_mapping", False)
        monkeypatch.setattr(subgen, "transcribe_or_translate", "transcribe")

        # First entry is a FILE, second is a DIRECTORY (empty, so os.walk produces nothing)
        transcribe_existing(f"{file_path}|{folder}")

        assert str(file_path) in queued, (
            "Direct file path passed as first entry must be queued even when followed by a directory. "
            "The scoping bug causes it to be checked against the last path (the directory) instead."
        )


# ---------------------------------------------------------------------------
# Bug 4: SUBTITLE_LANGUAGE_NAME set + unknown audio language incorrectly skips (#337)
# ---------------------------------------------------------------------------
class TestSubtitleLanguageNameWithUnknownAudio:
    """
    When audio language is unknown (LanguageCode.NONE) and SUBTITLE_LANGUAGE_NAME
    is set, subtitle_exists_in_language(NONE) was returning True for ANY existing
    subtitle, skipping before the named-output check could run.
    """

    def _patch_defaults(self, monkeypatch):
        monkeypatch.setattr(subgen, "transcribe_or_translate", "transcribe")
        monkeypatch.setattr(subgen, "lrc_for_audio_files", False)
        monkeypatch.setattr(subgen, "skip_unknown_language", False)
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        monkeypatch.setattr(subgen, "skip_if_internal_sub_language", LanguageCode.NONE)
        monkeypatch.setattr(subgen, "skip_if_external_sub_exists", False)
        monkeypatch.setattr(subgen, "skip_subtitle_languages", [])
        monkeypatch.setattr(subgen, "limit_to_preferred_audio_languages", False)
        monkeypatch.setattr(subgen, "preferred_audio_languages", [LanguageCode.ENGLISH])
        monkeypatch.setattr(subgen, "skip_audio_languages", [])
        monkeypatch.setattr(subgen, "only_match_subgen_subtitles", False)
        monkeypatch.setattr(subgen, "skip_if_no_audio_language_but_subtitles_exist", False)

    def test_no_skip_when_named_output_missing_and_audio_unknown(self, monkeypatch, tmp_path):
        """
        SUBTITLE_LANGUAGE_NAME=aa + unknown audio language + existing non-aa subtitle
        must NOT skip. The named output (*.aa.srt) doesn't exist yet.
        """
        self._patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "subtitle_language_name", "aa")

        video = tmp_path / "file.mkv"
        video.touch()
        (tmp_path / "file.en.cc.srt").touch()

        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
            patch.object(subgen, "has_internal_subtitle_in_language", return_value=False),
        ):
            assert should_skip_file(str(video), LanguageCode.NONE) is False, (
                "Must not skip when SUBTITLE_LANGUAGE_NAME is set but the named output doesn't exist"
            )

    def test_skip_when_named_output_exists_and_audio_unknown(self, monkeypatch, tmp_path):
        """
        SUBTITLE_LANGUAGE_NAME=aa + unknown audio language + existing aa subtitle
        MUST skip — the named output already exists.
        """
        self._patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "subtitle_language_name", "aa")

        video = tmp_path / "file.mkv"
        video.touch()
        (tmp_path / "file.aa.srt").touch()

        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
            patch.object(subgen, "has_internal_subtitle_in_language", return_value=False),
        ):
            assert should_skip_file(str(video), LanguageCode.NONE) is True, (
                "Must skip when SUBTITLE_LANGUAGE_NAME is set and the named output already exists"
            )

    def test_no_subtitle_language_name_unknown_audio_skips_on_any_subtitle(self, monkeypatch, tmp_path):
        """
        Without SUBTITLE_LANGUAGE_NAME, the original behaviour is preserved:
        unknown audio language + any existing subtitle → skip.
        """
        self._patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "subtitle_language_name", "")

        video = tmp_path / "file.mkv"
        video.touch()
        (tmp_path / "file.en.srt").touch()

        with (
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[]),
            patch.object(subgen, "has_internal_subtitle_in_language", return_value=False),
        ):
            assert should_skip_file(str(video), LanguageCode.NONE) is True, (
                "Without SUBTITLE_LANGUAGE_NAME, unknown audio + any existing subtitle should still skip"
            )


# ---------------------------------------------------------------------------
# Bug 5: SKIP_ONLY_SUBGEN_SUBTITLES=True still skipped on embedded streams (#339)
# ---------------------------------------------------------------------------
class TestSkipOnlySubgenIgnoresEmbedded:
    """
    subtitle_exists_in_language() called has_internal_subtitle_in_language()
    unconditionally. Embedded tracks can never be subgen-created files, so
    with SKIP_ONLY_SUBGEN_SUBTITLES=True they should not count as coverage.
    """

    def _patch_defaults(self, monkeypatch):
        monkeypatch.setattr(subgen, "transcribe_or_translate", "transcribe")
        monkeypatch.setattr(subgen, "lrc_for_audio_files", False)
        monkeypatch.setattr(subgen, "skip_unknown_language", False)
        monkeypatch.setattr(subgen, "skip_if_target_subtitle_exists", True)
        monkeypatch.setattr(subgen, "skip_if_internal_sub_language", LanguageCode.NONE)
        monkeypatch.setattr(subgen, "skip_if_external_sub_exists", False)
        monkeypatch.setattr(subgen, "subtitle_language_name", "")
        monkeypatch.setattr(subgen, "skip_subtitle_languages", [])
        monkeypatch.setattr(subgen, "limit_to_preferred_audio_languages", False)
        monkeypatch.setattr(subgen, "preferred_audio_languages", [LanguageCode.ENGLISH])
        monkeypatch.setattr(subgen, "skip_audio_languages", [])
        monkeypatch.setattr(subgen, "skip_if_no_audio_language_but_subtitles_exist", False)

    def test_embedded_subtitle_does_not_skip_when_only_subgen_enabled(self, monkeypatch, tmp_path):
        """
        With SKIP_ONLY_SUBGEN_SUBTITLES=True, an embedded English subtitle stream must
        NOT cause the file to be skipped — embedded tracks are never subgen-created.
        """
        self._patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "only_match_subgen_subtitles", True)

        with (
            patch.object(subgen, "has_internal_subtitle_in_language", return_value=True),
            patch.object(subgen, "has_external_subtitle_in_language", return_value=False),
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[LanguageCode.ENGLISH]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.ENGLISH) is False, (
                "SKIP_ONLY_SUBGEN_SUBTITLES=True must not skip based on embedded subtitle streams"
            )

    def test_embedded_subtitle_still_skips_when_only_subgen_disabled(self, monkeypatch, tmp_path):
        """
        With SKIP_ONLY_SUBGEN_SUBTITLES=False (default), an embedded subtitle in the
        target language still triggers a skip — existing behaviour unchanged.
        """
        self._patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "only_match_subgen_subtitles", False)

        with (
            patch.object(subgen, "has_internal_subtitle_in_language", return_value=True),
            patch.object(subgen, "has_external_subtitle_in_language", return_value=False),
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[LanguageCode.ENGLISH]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.ENGLISH) is True

    def test_subgen_external_file_still_skips_when_only_subgen_enabled(self, monkeypatch, tmp_path):
        """
        With SKIP_ONLY_SUBGEN_SUBTITLES=True, a subgen-created external file MUST
        still trigger a skip — only embedded streams are exempted.
        """
        self._patch_defaults(monkeypatch)
        monkeypatch.setattr(subgen, "only_match_subgen_subtitles", True)

        with (
            patch.object(subgen, "has_internal_subtitle_in_language", return_value=False),
            patch.object(subgen, "has_external_subtitle_in_language", return_value=True),
            patch.object(subgen, "get_subtitle_languages", return_value=[]),
            patch.object(subgen, "get_audio_languages", return_value=[LanguageCode.ENGLISH]),
        ):
            video = tmp_path / "file.mkv"
            video.touch()
            assert should_skip_file(str(video), LanguageCode.ENGLISH) is True, (
                "SKIP_ONLY_SUBGEN_SUBTITLES=True must still skip when a subgen external file exists"
            )


# ---------------------------------------------------------------------------
# Bug 6: TRANSCRIBE_OR_TRANSLATE=translate did not force English subtitle naming
# ---------------------------------------------------------------------------
class TestTranslateForcesEnglishNaming:
    """
    define_subtitle_language_naming() built switch_dict *before* reassigning
    `language = LanguageCode.ENGLISH` for translation. The dict values are bound
    methods, resolved against the original language at construction time, so the
    override never reached them.

    Consequence: should_skip_file() forces English and looks for `movie.eng.srt`,
    while the write path passes the detected language and produces `movie.nor.srt`.
    The skip check could never match the produced file, so every file was
    re-translated on every scan.
    """

    @staticmethod
    def _patch(monkeypatch, mode, naming_type):
        monkeypatch.setattr(subgen, "subtitle_language_name", "")
        monkeypatch.setattr(subgen, "transcribe_or_translate", mode)
        monkeypatch.setattr(subgen, "subtitle_language_naming_type", naming_type)

    @pytest.mark.parametrize("naming_type,expected", [
        ("ISO_639_1", "en"),
        ("ISO_639_2_T", "eng"),
        ("ISO_639_2_B", "eng"),
        ("NAME", "English"),
        ("NATIVE", "English"),
    ])
    def test_translate_forces_english_for_every_naming_type(self, monkeypatch, naming_type, expected):
        self._patch(monkeypatch, "translate", naming_type)
        assert define_subtitle_language_naming(LanguageCode.NORWEGIAN, naming_type) == expected, (
            f"translate must name the output in English for {naming_type}"
        )

    @pytest.mark.parametrize("naming_type,expected", [
        ("ISO_639_1", "no"),
        ("ISO_639_2_T", "nor"),
        ("ISO_639_2_B", "nor"),
        ("NAME", "Norwegian"),
        ("NATIVE", "Norsk"),
    ])
    def test_transcribe_keeps_detected_language(self, monkeypatch, naming_type, expected):
        """Guard against over-correcting: transcription must not be renamed to English."""
        self._patch(monkeypatch, "transcribe", naming_type)
        assert define_subtitle_language_naming(LanguageCode.NORWEGIAN, naming_type) == expected

    def test_unknown_naming_type_falls_back_to_english_name_when_translating(self, monkeypatch):
        self._patch(monkeypatch, "translate", "BOGUS")
        assert define_subtitle_language_naming(LanguageCode.NORWEGIAN, "BOGUS") == "English"

    def test_subtitle_language_name_still_wins_over_translate_override(self, monkeypatch):
        self._patch(monkeypatch, "translate", "ISO_639_2_B")
        monkeypatch.setattr(subgen, "subtitle_language_name", "custom")
        assert define_subtitle_language_naming(LanguageCode.NORWEGIAN, "ISO_639_2_B") == "custom"

    def test_name_subtitle_matches_skip_check_expectation(self, monkeypatch):
        """
        The exact invariant should_skip_file() depends on: when translating, the
        filename computed from the detected language must equal the one computed
        from the English target it forces at subgen.py:1943.
        """
        self._patch(monkeypatch, "translate", "ISO_639_2_B")
        monkeypatch.setattr(subgen, "show_in_subname_subgen", False)
        monkeypatch.setattr(subgen, "show_in_subname_model", False)

        detected = name_subtitle("/media/movie.mkv", LanguageCode.NORWEGIAN)
        forced = name_subtitle("/media/movie.mkv", LanguageCode.ENGLISH)
        assert detected == forced == "/media/movie.eng.srt"


class TestAudioStartOffsetGuards:
    def test_get_audio_start_time_handles_malformed_ffprobe_output(self, tmp_path, monkeypatch):
        video = tmp_path / "video.mkv"
        video.write_bytes(b"fake")
        for payload in (
            {"streams": [{"start_time": None}]},
            {"streams": [{"start_time": "N/A"}]},
            {"streams": [{"start_time": "nan"}]},
            {"streams": [{"start_time": "inf"}]},
            {"streams": ["not-a-dict"]},
            {"streams": None},
        ):
            proc = types.SimpleNamespace(returncode=0, stdout=json.dumps(payload))
            monkeypatch.setattr(subgen.subprocess, "run", lambda *a, **k: proc)
            assert subgen.get_audio_start_time(str(video)) == 0.0

    def test_apply_timestamp_offset_guards_nonfinite_bool_and_missing_fields(self):
        segs = [{"start": 1.0, "end": 2.5, "text": "ok"}, {"start": None, "end": 3.0, "text": "bad"}]
        res = subgen.TranscriptionResult(segments=[dict(s) for s in segs], language="en")
        for bad in (None, True, False, float("nan"), float("inf"), float("-inf"), -1.5, 0.0):
            subgen.apply_timestamp_offset(res, bad)
            assert res.segments == segs

        subgen.apply_timestamp_offset(res, 1.5)
        assert res.segments[0]["start"] == 2.5 and res.segments[0]["end"] == 4.0
        assert res.segments[1]["start"] is None and res.segments[1]["end"] == 4.5
