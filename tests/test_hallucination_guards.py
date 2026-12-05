"""Hallucination guards on the whisper.cpp path: token confidence, expanded credit list,
loop (compression) check, speech (VAD) check, and the per-job quality summary.

Phrases come from P4 runs on a no-speech test file and 33 TV/movie titles (Nov 2026)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

import subgen


@pytest.fixture(autouse=True)
def filter_on(monkeypatch):
    monkeypatch.setattr(subgen, "hallucination_filter", True)


def tok(text, t0, t1, p):
    return {"text": text, "offsets": {"from": int(t0 * 1000), "to": int(t1 * 1000)}, "p": p}


def seg(text, t0, t1, tokens=None):
    return {"offsets": {"from": int(t0 * 1000), "to": int(t1 * 1000)}, "text": text, "tokens": tokens or []}


class TestTokenConfidence:
    def test_word_confidence_is_mean_of_its_tokens(self):
        tr = [seg(" Bingo time", 0, 2, [tok(" B", 0, 0.2, 0.9), tok("ingo", 0.2, 0.5, 0.5), tok(" time", 0.6, 1.0, 0.8)])]
        words = subgen._wcp_tokens_to_words(tr)
        assert [w["word"] for w in words] == ["Bingo", "time"]
        assert abs(words[0]["p"] - 0.7) < 1e-9  # numpy is mocked, so no pytest.approx
        assert abs(words[1]["p"] - 0.8) < 1e-9

    def test_no_p_in_tokens_means_no_p_in_words(self):
        tr = [seg(" Hi", 0, 1, [{"text": " Hi", "offsets": {"from": 0, "to": 500}}])]
        assert "p" not in subgen._wcp_tokens_to_words(tr)[0]

    def test_cue_carries_mean_word_confidence(self):
        words = [{"word": "Hello", "start": 0, "end": 0.5, "p": 0.9}, {"word": "there.", "start": 0.5, "end": 1, "p": 0.5}]
        assert abs(subgen._format_subtitle(words)["p"] - 0.7) < 1e-9

    def test_cue_without_confidence_unchanged(self):
        words = [{"word": "Hello", "start": 0, "end": 0.5}]
        assert subgen._format_subtitle(words) == {"start": 0, "end": 0.5, "text": "Hello"}


class TestCredits:
    @pytest.mark.parametrize("text", [
        "Transcription by ESO.", "Translated by Jane Doe", "For more information, visit www.fema.org.",
        "Visit fema.gov for more", "Go to www.example.com now",
    ])
    def test_new_credits_dropped(self, text):
        assert subgen._is_credit(text)

    @pytest.mark.parametrize("text", [
        "I'll visit my mother tomorrow.", "He was translated into French by accident?", "Thank you.",
    ])
    def test_ordinary_lines_kept(self, text):
        assert not subgen._is_credit(text)


class TestLoopCheck:
    def test_looping_segment_removed(self):
        loop = " I didn't know what I was going to do." * 4
        tr = [seg(loop, 30, 50), seg(" Real line here, and it is long enough to be checked.", 50, 54)]
        kept, removed = subgen._drop_loop_segments(tr)
        assert removed == 1 and kept[0]["text"].startswith(" Real line")

    def test_short_repeats_left_alone(self):
        tr = [seg(" No! No! No! No!", 0, 2)]
        assert subgen._drop_loop_segments(tr) == (tr, 0)

    def test_ordinary_long_sentence_kept(self):
        line = " The earthquakes indicate the magma is advancing down the east rift, heading out of the park."
        assert subgen._compression_ratio(line.strip()) < subgen._LOOP_COMPRESSION


class TestSpeechCheck:
    speech = [(10.0, 20.0), (40.0, 45.0)]

    def cue(self, start, end, text, p=None):
        c = {"start": start, "end": end, "text": text}
        if p is not None:
            c["p"] = p
        return c

    def test_low_confidence_cue_without_speech_dropped(self):
        kept, removed = subgen._drop_unsupported_cues([self.cue(25, 27, "For more information", 0.3)], self.speech)
        assert removed == 1 and kept == []

    def test_confident_cue_without_speech_kept(self):
        # Silero misses some speech (shouting over music, singing): confident text stays
        c = self.cue(25, 27, "Get down, now!", 0.9)
        assert subgen._drop_unsupported_cues([c], self.speech) == ([c], 0)

    def test_suspect_phrase_without_speech_dropped_even_if_confident(self):
        kept, removed = subgen._drop_unsupported_cues([self.cue(60, 61, "Thank you.", 0.95)], self.speech)
        assert removed == 1

    def test_suspect_phrase_over_speech_kept_when_confident(self):
        c = self.cue(12, 13, "Thank you.", 0.9)
        assert subgen._drop_unsupported_cues([c], self.speech) == ([c], 0)

    def test_suspect_phrase_over_speech_dropped_when_unsure(self):
        assert subgen._drop_unsupported_cues([self.cue(12, 13, "We'll be right back.", 0.3)], self.speech)[1] == 1

    def test_unsure_quiet_line_without_speech_kept(self):
        # whispering Silero misses: mid confidence at a normal pace stays
        c = self.cue(25, 27, "I think I heard something.", 0.5)
        assert subgen._drop_unsupported_cues([c], self.speech) == ([c], 0)

    def test_stretched_unsure_cue_without_speech_dropped(self):
        # two words spread over 9 s of music
        assert subgen._drop_unsupported_cues([self.cue(25, 34, "I'm sorry.", 0.55)], self.speech)[1] == 1

    def test_low_confidence_cue_over_speech_kept(self):
        c = self.cue(15, 17, "Mumbled real line", 0.2)
        assert subgen._drop_unsupported_cues([c], self.speech) == ([c], 0)

    def test_padding_counts_near_misses_as_speech(self):
        c = self.cue(20.2, 21, "Trailing word", 0.3)
        assert subgen._drop_unsupported_cues([c], self.speech) == ([c], 0)

    @pytest.mark.parametrize("text", ["Thank you so much.", "You", "(dramatic music)", "Upbeat music playing", "Crickets chirping", "Throwing, throwing.", "♪ ♪", "♪♪"])
    def test_suspect_patterns(self, text):
        assert subgen._is_suspect(text)

    def test_ordinary_line_not_suspect(self):
        assert not subgen._is_suspect("Thank you for the lift, Rory.")
        assert not subgen._is_suspect("")

    def test_vad_tool_missing_returns_none(self, monkeypatch):
        monkeypatch.setattr(subgen.shutil, "which", lambda name: None)
        assert subgen._vad_speech_segments("/tmp/x.wav") is None

    def test_vad_output_parsed_from_centiseconds(self, monkeypatch):
        class R:
            returncode = 0
            stdout = "Detected 2 speech segments:\nSpeech segment 0: start = 150.00, end = 420.50\nSpeech segment 1: start = 1000.00, end = 1200.00\n"
        monkeypatch.setattr(subgen.shutil, "which", lambda name: "/usr/bin/vad")
        monkeypatch.setattr(subgen, "_ensure_whispercpp_vad_model", lambda: "/m/silero.bin")
        monkeypatch.setattr(subgen.subprocess, "run", lambda *a, **k: R())
        assert subgen._vad_speech_segments("/tmp/x.wav") == [(1.5, 4.205), (10.0, 12.0)]

    def test_vad_failure_returns_none(self, monkeypatch):
        class R:
            returncode = 1
            stdout = ""
        monkeypatch.setattr(subgen.shutil, "which", lambda name: "/usr/bin/vad")
        monkeypatch.setattr(subgen, "_ensure_whispercpp_vad_model", lambda: "/m/silero.bin")
        monkeypatch.setattr(subgen.subprocess, "run", lambda *a, **k: R())
        assert subgen._vad_speech_segments("/tmp/x.wav") is None


class TestQualityReport:
    def test_normal_job_has_no_flags(self):
        segs = [{"start": i * 3, "end": i * 3 + 2, "text": "a few words here", "p": 0.8} for i in range(200)]
        q = subgen._quality_report(segs, 600, {"loops": 0, "silent": 2})
        assert q["flags"] == [] and q["removed"] == {"silent": 2} and q["words_per_min"] == 80.0

    def test_empty_long_job_flagged(self):
        assert "no subtitles" in subgen._quality_report([], 1800, {})["flags"]

    def test_low_confidence_flagged(self):
        segs = [{"start": 0, "end": 2, "text": "uh what", "p": 0.3}]
        assert any("low confidence" in f for f in subgen._quality_report(segs, 60, {})["flags"])

    def test_many_loops_flagged(self):
        assert any("looping" in f for f in subgen._quality_report([{"start": 0, "end": 1, "text": "x"}], 60, {"loops": 7})["flags"])
