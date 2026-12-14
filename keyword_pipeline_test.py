from __future__ import annotations

import json
import math
import struct
import tempfile
import wave
from pathlib import Path

from auto_vcj import build_project_from_clips
from keyword_scanner import (
    KeywordPresetSettings,
    WordItem,
    find_keyword_matches,
    parse_queries,
    smart_match_word,
)
from premium_state import ProjectState
from sentence_segmenter import (
    align_punctuation_to_words,
    build_sentence_clips,
    range_meta_key,
    snap_time_to_quietest_frame,
)


def _make_words(entries: list[tuple[str, float, float]]) -> list[WordItem]:
    out = []
    for text, s, e in entries:
        norm = "".join(ch for ch in text.lower() if ch.isalnum())
        out.append(WordItem(text, norm, s, e))
    return out


def _write_test_wav(path: Path, duration_sec: float, loud_intervals: list[tuple[float, float]]) -> None:
    sr = 16000
    total = int(sr * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(total):
            t = i / sr
            amp = 0.0
            for lo, hi in loud_intervals:
                if lo <= t <= hi:
                    amp = 0.5 * math.sin(2.0 * math.pi * 440.0 * t)
                    break
            frames.extend(struct.pack("<h", int(max(-1.0, min(1.0, amp)) * 32767)))
        wf.writeframes(bytes(frames))


def test_smart_matching() -> None:
    assert smart_match_word("valve", "valves")
    assert smart_match_word("right", "write")
    assert smart_match_word("important", "importent")
    assert not smart_match_word("cat", "dog")

    words = _make_words([
        ("Please", 1.0, 1.3),
        ("check", 1.35, 1.6),
        ("the", 1.65, 1.8),
        ("valves", 1.85, 2.2),
        ("right", 2.25, 2.5),
        ("now", 2.55, 2.8),
    ])
    exact_hits = find_keyword_matches(words, ["valve", "write"], smart=False)
    assert len(exact_hits) == 0
    smart_hits = find_keyword_matches(words, ["valve", "write"], smart=True)
    assert len(smart_hits) == 2
    assert [h.matched_text for h in smart_hits] == ["valves", "right"]


def test_sentence_boundaries_and_2s_fallback() -> None:
    # Sentence 1 (0.5..3.0): "Hello everyone welcome." (no hit)
    # Sentence 2 (3.2..6.5): "This is an important safety check." (hit: important)
    # Sentence 3 (6.6..8.2): "Next topic begins." (no hit)
    # Isolated hit at 15.0..15.5: "summary" (long pause before & after -> must get +/-2.0s buffer!)
    words = _make_words([
        ("hello", 0.5, 0.9),
        ("everyone", 1.0, 1.8),
        ("welcome", 1.9, 2.8),
        ("this", 3.1, 3.4),
        ("is", 3.45, 3.65),
        ("an", 3.7, 3.9),
        ("important", 4.0, 4.7),
        ("safety", 4.8, 5.4),
        ("check", 5.5, 6.2),
        ("next", 6.4, 6.8),
        ("topic", 6.85, 7.3),
        ("begins", 7.35, 8.0),
        ("summary", 15.0, 15.6),
    ])

    def fake_punct(text: str) -> str:
        if "important" in text.lower():
            return "Hello everyone welcome. This is an important safety check. Next topic begins."
        return "Summary."

    cfg = KeywordPresetSettings(
        keywords=["important", "summary"],
        smart_match=True,
        use_punctuation=True,
        fallback_buffer_sec=2.0,
        edge_padding_sec=0.15,
        pause_boundary_sec=0.70,
        merge_gap_sec=0.40,
        silence_snap_ms=0,
    )
    clips = build_sentence_clips(words, duration=25.0, settings=cfg, punctuate_fn=fake_punct)
    assert len(clips) == 2, clips

    # Clip 1: "This is an important safety check." -> ~2.95s to ~6.35s
    c1 = clips[0]
    assert c1.keywords == ("important",)
    assert not c1.used_left_fallback and not c1.used_right_fallback
    assert 2.8 <= c1.start <= 3.1, c1
    assert 6.2 <= c1.end <= 6.4, c1
    assert "This is an important safety check." == c1.sentence_text

    # Clip 2: isolated "summary" -> 15.0 - 2.0 = 13.0 to 15.6 + 2.0 = 17.6
    c2 = clips[1]
    assert c2.keywords == ("summary",)
    assert c2.used_left_fallback and c2.used_right_fallback
    assert abs(c2.start - 13.0) < 0.01, c2
    assert abs(c2.end - 17.6) < 0.01, c2


def test_deduplication_and_merge() -> None:
    words = _make_words([
        ("this", 1.0, 1.3),
        ("important", 1.4, 2.0),
        ("summary", 2.1, 2.7),
        ("matters", 2.8, 3.3),
    ])
    cfg = KeywordPresetSettings(
        keywords=["important", "summary"],
        smart_match=True,
        use_punctuation=False,
        fallback_buffer_sec=2.0,
        edge_padding_sec=0.15,
        silence_snap_ms=0,
    )
    clips = build_sentence_clips(words, duration=10.0, settings=cfg)
    assert len(clips) == 1
    assert set(clips[0].keywords) == {"important", "summary"}


def test_silence_trough_snapping() -> None:
    with tempfile.TemporaryDirectory() as td:
        wav_file = Path(td) / "test.wav"
        # Loud from 1.00..2.00, silent from 2.00..2.30, loud from 2.30..3.00
        _write_test_wav(wav_file, 4.0, [(1.0, 2.0), (2.3, 3.0)])
        snapped = snap_time_to_quietest_frame(
            wav_file, target_sec=2.02, min_sec=1.95, max_sec=2.25, snap_ms=150
        )
        assert 2.02 <= snapped <= 2.25, f"Expected snap in silent valley, got {snapped}"


def test_vcj_project_and_settings_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        cfg_file = td_path / "keyword_settings.json"
        cfg = KeywordPresetSettings(
            keywords=parse_queries("important, takeaway, summary, action item"),
            smart_match=True,
        )
        cfg.save(cfg_file)
        loaded_cfg = KeywordPresetSettings.load(cfg_file)
        assert loaded_cfg.keywords == ["important", "takeaway", "summary", "action item"]
        assert loaded_cfg.smart_match is True

        words = _make_words([("this", 2.0, 2.3), ("summary", 2.4, 2.9), ("works", 3.0, 3.5)])
        clips = build_sentence_clips(words, duration=20.0, settings=loaded_cfg)
        assert len(clips) == 1

        proj_file = td_path / "sample_keywords.vcj.json"
        proj = build_project_from_clips(td_path / "sample.mp4", clips, duration=20.0)
        proj.save(proj_file)

        reloaded = ProjectState.load(proj_file)
        assert reloaded.edl.remove_marked is False  # Keep mode!
        assert len(reloaded.edl.ranges) == 1
        key = range_meta_key(clips[0].start, clips[0].end)
        assert key in reloaded.range_meta
        assert reloaded.range_meta[key]["keywords"] == ["summary"]

        raw = json.loads(proj_file.read_text(encoding="utf-8"))
        assert raw["version"] == 2
        assert raw["edit_mode"] == "keep"


def main() -> None:
    test_smart_matching()
    test_sentence_boundaries_and_2s_fallback()
    test_deduplication_and_merge()
    test_silence_trough_snapping()
    test_vcj_project_and_settings_roundtrip()
    print("All keyword pipeline & .vcj.json integration tests passed!")


if __name__ == "__main__":
    main()
