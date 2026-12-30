"""
Japanese and Chinese from Whisper: words come as single characters or short pieces, without spaces.

They used to be joined into one oversized word (whisper.cpp), whose cue disappeared after
MAX_SEGMENT_SECS while speech went on, or written with a space after every character (faster-whisper).
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import subgen

TEXT = "昨日は友達と一緒に新しい映画を見に行きました。とても面白かったので、また来週も行くつもりです。"


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.setattr(subgen, "max_line_length", 42)
    monkeypatch.setattr(subgen, "gap_split_secs", 0.4)
    monkeypatch.setattr(subgen, "max_segment_secs", 5.0)


def whispercpp(monkeypatch, tmp_path, *tokens, task="transcribe"):
    """Cues for whisper-cli output with these tokens, 200 ms each, in Japanese speech."""
    model = tmp_path / "ggml-small.bin"
    model.write_bytes(b"x")
    end = len(tokens) * 200
    payload = {"result": {"language": "ja"}, "transcription": [{
        "offsets": {"from": 0, "to": end}, "text": "".join(tokens),
        "tokens": [{"text": t, "p": 0.9, "offsets": {"from": i * 200, "to": i * 200 + 200}}
                   for i, t in enumerate(tokens)]}]}

    def run(cmd, **kwargs):
        with open(cmd[cmd.index("-of") + 1] + ".json", "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return MagicMock(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(subgen, "transcribe_backend", "whispercpp")
    monkeypatch.setattr(subgen, "_ensure_whispercpp_model", lambda: str(model))
    monkeypatch.setattr(subgen, "whisper_cpp_device", "")
    monkeypatch.setattr(subgen, "vad_filter", False)
    monkeypatch.setattr(subgen, "speech_check", False)
    monkeypatch.setattr(subgen.subprocess, "run", run)
    return subgen._transcribe_whispercpp(b"RIFF", task, "ja", "x.mkv").segments


def check_cues(segments, speech_end):
    assert "".join(s["text"] for s in segments).replace("\n", "") == TEXT
    assert all(len(line) <= 21 for s in segments for line in s["text"].split("\n"))
    # every moment of the speech has a cue on screen
    assert segments[0]["start"] == 0
    assert all(b["start"] - a["end"] < 0.01 for a, b in zip(segments, segments[1:]))
    assert abs(segments[-1]["end"] - speech_end) < 0.01


def test_whispercpp(monkeypatch, tmp_path):
    check_cues(whispercpp(monkeypatch, tmp_path, *TEXT), len(TEXT) * 0.2)


def faster_whisper(text):
    """Cues for faster-whisper words: one character each, 200 ms, with punctuation attached."""
    pieces = []
    for c in text:
        if c in "、。！":
            pieces[-1] += c
        else:
            pieces.append(c)
    words = [SimpleNamespace(word=p, start=i * 0.2, end=i * 0.2 + 0.2) for i, p in enumerate(pieces)]
    flat = subgen.extract_words([SimpleNamespace(words=words, text=text, start=0, end=words[-1].end)])
    return subgen.split_segments(flat, language="ja"), words[-1].end


def test_faster_whisper():
    check_cues(*faster_whisper(TEXT))


def test_latin_words_keep_their_spaces(monkeypatch, tmp_path):
    segments = whispercpp(monkeypatch, tmp_path, "私", "は", " New", " York", "で", "You", "Tube", "を", "見", "る", "。")
    assert [s["text"] for s in segments] == ["私はNew YorkでYouTubeを見\nる。"]


def test_accented_latin_words_keep_their_spaces(monkeypatch, tmp_path):
    segments = whispercpp(monkeypatch, tmp_path, "私", "は", " Caf", "é", " Lum", "i", "è", "re", " É", "toile", "で", "す", "。")
    assert [s["text"].replace("\n", "") for s in segments] == ["私はCafé Lumière Étoileです。"]


def test_spaces_between_japanese_characters_are_dropped(monkeypatch, tmp_path):
    segments = whispercpp(monkeypatch, tmp_path, " 私", " は", " カ", " フェ", " で", " す", " 。")
    assert [s["text"] for s in segments] == ["私はカフェです。"]


def test_english_translation_of_japanese_speech(monkeypatch, tmp_path):
    # whisper reports the spoken language, but the text is English
    segments = whispercpp(monkeypatch, tmp_path, " We", " went", " to", " the", " mov", "ies", ".", task="translate")
    assert [s["text"] for s in segments] == ["We went to the movies."]


def test_loops_and_credits_are_removed(monkeypatch, tmp_path):
    monkeypatch.setattr(subgen, "hallucination_filter", True)
    segments, _ = faster_whisper("そうです。" + "ご視聴ありがとうございました" * 4)
    assert "".join(s["text"] for s in segments) == "そうです。ご視聴ありがとうございました"
    # a short phrase said three times is speech
    segments, _ = faster_whisper("待って待って待って！")
    assert [s["text"] for s in segments] == ["待って待って待って！"]
    credit = [" Subtitles", " by", " the", " A", "mara", ".org", " community"]
    segments = whispercpp(monkeypatch, tmp_path, "はい", "。", *credit)
    assert [s["text"] for s in segments] == ["はい。"]
