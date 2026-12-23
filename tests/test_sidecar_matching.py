"""The external-subtitle matcher must only count sidecars that belong to the video stem.

A bare startswith() lets "episode2.eng.srt" count as coverage for "episode.mkv", so the
video is silently skipped. The subtitle stem has to be the video stem, optionally followed
by a dot.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from language_code import LanguageCode
from subgen import has_external_subtitle_in_language


def _make(tmp_path, video_name, *sidecars):
    video = tmp_path / video_name
    video.touch()
    for name in sidecars:
        (tmp_path / name).touch()
    return str(video)


def test_common_prefix_title_does_not_count(tmp_path):
    video = _make(tmp_path, "episode.mkv", "episode2.eng.srt")
    assert has_external_subtitle_in_language(video, LanguageCode.ENGLISH) is False


def test_exact_stem_still_counts(tmp_path):
    video = _make(tmp_path, "episode.mkv", "episode.eng.srt")
    assert has_external_subtitle_in_language(video, LanguageCode.ENGLISH) is True


def test_dotted_stem_still_counts(tmp_path):
    video = _make(tmp_path, "Movie.2020.mkv", "Movie.2020.en.srt")
    assert has_external_subtitle_in_language(video, LanguageCode.ENGLISH) is True


def test_prefix_sharing_a_dotted_stem_does_not_count(tmp_path):
    video = _make(tmp_path, "Movie.2020.mkv", "Movie.20201.en.srt")
    assert has_external_subtitle_in_language(video, LanguageCode.ENGLISH) is False


def test_space_separated_language_does_not_count(tmp_path):
    # Deliberate: accepting a space would also let "episode 2.en.srt" count for "episode.mkv".
    video = _make(tmp_path, "Movie (2020).mkv", "Movie (2020) English.srt")
    assert has_external_subtitle_in_language(video, LanguageCode.ENGLISH) is False
