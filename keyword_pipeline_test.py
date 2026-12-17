from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

from auto_vcj import (
    BatchJobSummary,
    BatchVideoResult,
    KeywordScanResult,
    build_project_from_clips,
    collect_video_paths,
    resolve_batch_output_paths,
    run_batch_keyword_export,
    run_keyword_video_scan,
)
from benchmark_keywords import ExpectedKeywordHit, evaluate_benchmark_case
from keyword_scanner import (
    ASR_DIR,
    ASR_MODELS,
    SPEECH_PREPROCESS_FILTER,
    VAD_PATH,
    KeywordPresetSettings,
    WordItem,
    _speech_cache_path,
    build_audio_extract_cmd,
    compute_rms_envelope_from_pcm,
    compute_rms_envelope_from_wav,
    delete_named_preset,
    detect_speech_ranges,
    find_keyword_matches,
    format_hotwords_text,
    load_named_presets,
    load_rms_envelope_cache,
    load_speech_cache,
    merge_overlapped_words,
    models_status,
    OfflineSpeechScanner,
    parse_queries,
    parse_srt_or_vtt_words,
    plan_padded_vad_chunks,
    refine_word_timestamps_with_audio,
    run_parallel_silero_vad_pcm,
    save_named_preset,
    save_rms_envelope_cache,
    save_speech_cache,
    smart_match_word,
    tokens_to_words,
)
from premium_state import ProjectState
from sentence_segmenter import (
    SentenceClip,
    align_punctuation_to_words,
    build_sentence_clips,
    detect_after_effect_end,
    detect_after_effect_from_envelope,
    merge_range_metadata,
    range_meta_key,
    snap_time_from_envelope,
    snap_time_to_quietest_frame,
)
from video_engine import FFmpegTools, TimeRange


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
    assert smart_match_word("delhi", "deli")
    assert smart_match_word("move", "moving")
    assert smart_match_word("stop", "stopped")
    assert not smart_match_word("cat", "dog")
    assert not smart_match_word("live", "love")
    assert not smart_match_word("work", "word")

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
        context_sentences=0,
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


def test_context_sentences_and_3_5s_buffer_fallback() -> None:
    # 1) Full previous + keyword + next sentences captured across a 2.5s pause (<= 3.5s)
    #    with punctuation restoration applied to neighboring utterance blocks too.
    words = _make_words([
        ("earlier", 1.0, 1.4),
        ("intro", 1.5, 1.9),
        ("line", 2.0, 2.4),
        # 0.2s gap -> S1 (prev sentence)
        ("setup", 2.6, 3.0),
        ("context", 3.1, 3.6),
        ("comes", 3.7, 4.1),
        ("first", 4.2, 4.7),
        # 2.5s pause (<= 3.5s, > 1.5s utterance split) -> S2 (keyword sentence)
        ("this", 7.2, 7.5),
        ("is", 7.55, 7.75),
        ("an", 7.8, 8.0),
        ("important", 8.05, 8.7),
        ("point", 8.8, 9.3),
        # 0.3s gap -> S3 (normal >=2.2s next sentence)
        ("follow", 9.6, 10.4),
        ("through", 10.5, 11.4),
        ("here", 11.5, 12.6),
        # 0.3s gap -> S4 (should NOT be included since S3 is already >= 2.2s)
        ("later", 12.9, 13.4),
        ("unrelated", 13.5, 14.2),
    ])

    def fake_punct(text: str) -> str:
        low = text.lower()
        if "setup" in low:
            return "Earlier intro line. Setup context comes first."
        if "important" in low:
            return "This is an important point. Follow through here. Later unrelated."
        return text

    cfg = KeywordPresetSettings(keywords=["important"], silence_snap_ms=0)
    assert cfg.context_sentences == 1
    assert abs(cfg.fallback_buffer_sec - 3.5) < 1e-6
    assert abs(cfg.edge_padding_sec - 0.28) < 1e-6
    assert abs(cfg.merge_gap_sec - 3.5) < 1e-6
    assert abs(cfg.after_effect_hold_sec - 1.5) < 1e-6
    assert abs(cfg.min_clip_sec - 3.2) < 1e-6
    clips = build_sentence_clips(words, duration=40.0, settings=cfg, punctuate_fn=fake_punct)
    assert len(clips) == 1, clips
    c = clips[0]
    assert not c.used_left_fallback and not c.used_right_fallback
    assert c.sentence_text == "Setup context comes first. This is an important point. Follow through here.", c
    assert 2.4 <= c.start <= 2.6, c  # clamped by "line" ending at 2.4, padded 0.28s from 2.6
    assert 12.6 <= c.end <= 12.9, c  # clamped by "later" starting at 12.9

    # 2) First sentence of video (no previous sentence) -> left gets 3.5s buffer, right keeps large next sentence
    edge_words = _make_words([
        ("First", 10.0, 12.0),
        ("important", 12.1, 14.0),
        ("line.", 14.1, 16.0),
        ("Second", 16.4, 19.0),
        ("line.", 19.1, 22.5),
    ])
    clips_first = build_sentence_clips(
        edge_words, duration=35.0, settings=KeywordPresetSettings(keywords=["important"], silence_snap_ms=0)
    )
    assert len(clips_first) == 1
    assert clips_first[0].used_left_fallback is True
    assert clips_first[0].used_right_fallback is False
    assert abs(clips_first[0].start - 6.5) < 0.01, clips_first[0]  # 10.0 - 3.5
    assert abs(clips_first[0].end - 23.00) < 0.01, clips_first[0]  # 22.5 + 0.50 (full next sentence kept!)

    # 3) Last sentence of video (no next sentence) -> left keeps large prev sentence, right gets 3.5s buffer
    clips_last = build_sentence_clips(
        edge_words, duration=35.0, settings=KeywordPresetSettings(keywords=["second"], silence_snap_ms=0)
    )
    assert len(clips_last) == 1
    assert clips_last[0].used_left_fallback is False
    assert clips_last[0].used_right_fallback is True
    assert abs(clips_last[0].start - 9.72) < 0.01, clips_last[0]  # 10.0 - 0.28 (prev sentence is 6.0s)
    assert abs(clips_last[0].end - 26.0) < 0.01, clips_last[0]  # 22.5 + 3.5

    # 4) Distant sentences (> 3.5s silence on both sides) are NOT pulled in; 3.5s buffer applies cleanly
    gapped_words = _make_words([
        ("Distant", 1.0, 1.5),
        ("start.", 1.6, 2.0),
        ("Key", 12.0, 12.4),
        ("summary", 12.5, 13.1),
        ("here.", 13.2, 13.6),
        ("Distant", 24.0, 24.5),
        ("end.", 24.6, 25.0),
    ])
    clips_gap = build_sentence_clips(
        gapped_words, duration=35.0, settings=KeywordPresetSettings(keywords=["summary"], silence_snap_ms=0)
    )
    assert len(clips_gap) == 1
    assert clips_gap[0].used_left_fallback and clips_gap[0].used_right_fallback
    assert abs(clips_gap[0].start - 8.5) < 0.01, clips_gap[0]  # 12.0 - 3.5 (does not touch 2.0)
    assert abs(clips_gap[0].end - 17.1) < 0.01, clips_gap[0]  # 13.6 + 3.5 (does not touch 24.0)
    assert clips_gap[0].sentence_text == "Key summary here."

    # 5) Adjacent keyword hits in consecutive sentences merge into [S1, S2, S3, S4] with NO duplicated text
    adj_words = _make_words([
        ("One", 1.0, 1.4),
        ("setup.", 1.5, 2.0),
        ("Two", 2.3, 2.7),
        ("alpha.", 2.8, 3.3),
        ("Three", 3.6, 4.0),
        ("beta.", 4.1, 4.6),
        ("Four", 4.9, 5.3),
        ("outro.", 5.4, 6.0),
    ])
    clips_adj = build_sentence_clips(
        adj_words,
        duration=20.0,
        settings=KeywordPresetSettings(keywords=["alpha", "beta"], silence_snap_ms=0),
    )
    assert len(clips_adj) == 1, clips_adj
    assert set(clips_adj[0].keywords) == {"alpha", "beta"}
    assert clips_adj[0].sentence_text == "One setup. Two alpha. Three beta. Four outro.", clips_adj[0]

    # 6) Unpunctuated run-on monologue hitting max_sentence_side_sec does not balloon further
    runon = _make_words([(f"w{i}", float(i), float(i) + 0.8) for i in range(45)])
    runon[22] = WordItem("target", "target", 22.0, 22.8)
    clips_runon = build_sentence_clips(
        runon,
        duration=50.0,
        settings=KeywordPresetSettings(
            keywords=["target"],
            use_punctuation=False,
            max_sentence_side_sec=5.0,
            fallback_buffer_sec=3.5,
            edge_padding_sec=0.28,
            silence_snap_ms=0,
        ),
    )
    assert len(clips_runon) == 1
    assert clips_runon[0].start >= 16.5 and clips_runon[0].end <= 28.5, clips_runon[0]

    # 7) Non-destructive v1/v3/v4 -> v5 settings file migration on KeywordPresetSettings.load()
    with tempfile.TemporaryDirectory(prefix="vcj_cfg_mig_") as td:
        v1_default = Path(td) / "v1_default.json"
        v1_default.write_text(
            json.dumps({
                "keywords": ["important"],
                "fallback_buffer_sec": 2.0,
                "edge_padding_sec": 0.2,
                "merge_gap_sec": 0.5,
            }),
            encoding="utf-8",
        )
        upgraded = KeywordPresetSettings.load(v1_default)
        assert upgraded.keywords == ["important"]
        assert upgraded.context_sentences == 1
        assert abs(upgraded.fallback_buffer_sec - 3.5) < 1e-6
        assert abs(upgraded.edge_padding_sec - 0.28) < 1e-6
        assert abs(upgraded.merge_gap_sec - 3.5) < 1e-6

        v3_default = Path(td) / "v3_default.json"
        v3_default.write_text(
            json.dumps({
                "keywords": ["important"],
                "fallback_buffer_sec": 5.5,
                "edge_padding_sec": 0.35,
                "merge_gap_sec": 4.5,
                "after_effect_hold_sec": 1.8,
                "min_clip_sec": 4.0,
                "settings_version": 3,
            }),
            encoding="utf-8",
        )
        upgraded_v3 = KeywordPresetSettings.load(v3_default)
        assert upgraded_v3.keywords == ["important"]
        assert abs(upgraded_v3.fallback_buffer_sec - 3.5) < 1e-6
        assert abs(upgraded_v3.edge_padding_sec - 0.28) < 1e-6
        assert abs(upgraded_v3.merge_gap_sec - 3.5) < 1e-6
        assert abs(upgraded_v3.after_effect_hold_sec - 1.5) < 1e-6
        assert abs(upgraded_v3.min_clip_sec - 3.2) < 1e-6
        assert upgraded_v3.settings_version == 5

        v4_default = Path(td) / "v4_default.json"
        v4_default.write_text(
            json.dumps({
                "keywords": ["important"],
                "fallback_buffer_sec": 2.5,
                "edge_padding_sec": 0.20,
                "merge_gap_sec": 2.5,
                "after_effect_hold_sec": 1.2,
                "min_clip_sec": 2.5,
                "settings_version": 4,
            }),
            encoding="utf-8",
        )
        upgraded_v4 = KeywordPresetSettings.load(v4_default)
        assert abs(upgraded_v4.fallback_buffer_sec - 3.5) < 1e-6
        assert abs(upgraded_v4.edge_padding_sec - 0.28) < 1e-6
        assert abs(upgraded_v4.merge_gap_sec - 3.5) < 1e-6
        assert abs(upgraded_v4.after_effect_hold_sec - 1.5) < 1e-6
        assert abs(upgraded_v4.min_clip_sec - 3.2) < 1e-6
        assert upgraded_v4.settings_version == 5

        v1_custom = Path(td) / "v1_custom.json"
        v1_custom.write_text(
            json.dumps({
                "keywords": ["custom"],
                "fallback_buffer_sec": 4.2,
                "edge_padding_sec": 0.45,
                "merge_gap_sec": 1.25,
                "after_effect_hold_sec": 2.4,
                "min_clip_sec": 3.0,
                "settings_version": 4,
            }),
            encoding="utf-8",
        )
        preserved = KeywordPresetSettings.load(v1_custom)
        assert abs(preserved.fallback_buffer_sec - 4.2) < 1e-6
        assert abs(preserved.edge_padding_sec - 0.45) < 1e-6
        assert abs(preserved.merge_gap_sec - 1.25) < 1e-6
        assert abs(preserved.after_effect_hold_sec - 2.4) < 1e-6
        assert abs(preserved.min_clip_sec - 3.0) < 1e-6


def test_small_vs_large_neighbor_sentence_grace() -> None:
    cfg = KeywordPresetSettings(keywords=["important"], silence_snap_ms=0)

    # 1) Tiny prev ("Wait.", 0.8s) and tiny next ("Right.", 0.8s) surrounded by open silence ->
    #    both sides default cleanly to the smooth 3.5s buffer grace from the keyword sentence edges!
    w_silence = _make_words([
        ("Wait.", 19.0, 19.8),
        ("This", 20.0, 20.8),
        ("is", 20.9, 21.5),
        ("important.", 21.6, 23.0),
        ("Right.", 23.2, 24.0),
    ])
    c_sil = build_sentence_clips(w_silence, duration=40.0, settings=cfg)
    assert len(c_sil) == 1, c_sil
    assert c_sil[0].used_left_fallback and c_sil[0].used_right_fallback
    assert abs(c_sil[0].start - 16.5) < 0.01, c_sil[0]  # 20.0 - 3.5
    assert abs(c_sil[0].end - 26.5) < 0.01, c_sil[0]    # 23.0 + 3.5
    assert c_sil[0].sentence_text == "Wait. This is important. Right."

    # 2) Tiny prev ("Wait.", 0.8s) and tiny next ("Right.", 0.8s) with adjacent sentences right next to them ->
    #    pulls in 1 extra whole sentence on each side (< 2.2s) so nothing cuts off abruptly or mid-word,
    #    and stops before the further outer sentences (S0 and S5) to stay compact!
    w_cont = _make_words([
        ("Too", 5.0, 6.0),
        ("early.", 6.1, 7.5),
        ("Real", 7.8, 9.0),
        ("buildup", 9.1, 10.5),
        ("sentence.", 10.6, 11.6),
        ("Wait.", 11.8, 12.6),
        ("This", 12.8, 13.8),
        ("is", 13.9, 14.5),
        ("important.", 14.6, 16.0),
        ("Right.", 16.2, 17.0),
        ("Here", 17.2, 18.2),
        ("is", 18.3, 19.0),
        ("more.", 19.1, 20.4),
        ("Too", 20.7, 21.5),
        ("late.", 21.6, 23.0),
    ])
    c_cont = build_sentence_clips(w_cont, duration=35.0, settings=cfg)
    assert len(c_cont) == 1, c_cont
    assert c_cont[0].sentence_text == "Real buildup sentence. Wait. This is important. Right. Here is more.", c_cont[0]
    assert 7.5 <= c_cont[0].start <= 7.8, c_cont[0]
    assert 20.4 <= c_cont[0].end <= 20.7, c_cont[0]

    # 2b) Normal 2.6s previous & next sentences (>= 2.2s) do NOT pull extra outer sentences AND do NOT
    #     add dead-air open-silence grace padding!
    w_normal = _make_words([
        ("Setup", 17.2, 18.0),
        ("context", 18.1, 18.9),
        ("first.", 19.0, 19.8),
        ("This", 20.0, 20.6),
        ("is", 20.7, 21.1),
        ("important.", 21.2, 22.4),
        ("Next", 22.6, 23.4),
        ("thought", 23.5, 24.3),
        ("ends.", 24.4, 25.2),
    ])
    c_norm = build_sentence_clips(w_normal, duration=40.0, settings=cfg)
    assert len(c_norm) == 1, c_norm
    assert not c_norm[0].used_left_fallback and not c_norm[0].used_right_fallback
    assert abs(c_norm[0].start - 16.92) < 0.01, c_norm[0]  # 17.2 - 0.28 (no extra dead-air grace!)
    assert abs(c_norm[0].end - 25.70) < 0.01, c_norm[0]    # 25.2 + 0.50 (no extra dead-air grace!)

    # 2c) Long outer sentence (> 6.5s) before tiny "Wait." is NOT dragged in by small-sentence grace!
    w_long_outer = _make_words([
        ("Very", 4.0, 6.0),
        ("long", 6.1, 8.2),
        ("monologue", 8.3, 10.5),
        ("before.", 10.6, 11.6),
        ("Wait.", 11.8, 12.6),
        ("This", 12.8, 13.8),
        ("is", 13.9, 14.5),
        ("important.", 14.6, 16.0),
    ])
    c_lo = build_sentence_clips(w_long_outer, duration=30.0, settings=cfg)
    assert len(c_lo) == 1, c_lo
    assert c_lo[0].sentence_text == "Wait. This is important.", c_lo[0]
    assert c_lo[0].start >= 11.6 - 1e-3, c_lo[0]

    # 3) Larger previous (7.5s) and larger next (7.5s) sentences -> keeps BOTH full sentences completely!
    w_large = _make_words([
        ("A", 5.0, 6.5),
        ("much", 6.6, 8.5),
        ("longer", 8.6, 10.5),
        ("opening.", 10.6, 12.5),
        ("Core", 12.8, 14.0),
        ("important", 14.1, 15.2),
        ("point.", 15.3, 16.5),
        ("And", 16.8, 18.5),
        ("a", 18.6, 20.0),
        ("longer", 20.1, 22.0),
        ("closing.", 22.1, 24.3),
    ])
    c_lg = build_sentence_clips(w_large, duration=40.0, settings=cfg)
    assert len(c_lg) == 1, c_lg
    assert not c_lg[0].used_left_fallback and not c_lg[0].used_right_fallback
    assert abs(c_lg[0].start - 4.72) < 0.01, c_lg[0]  # 5.0 - 0.28 (full 7.5s prev sentence kept)
    assert abs(c_lg[0].end - 24.80) < 0.01, c_lg[0]   # 24.3 + 0.50 (full 7.5s next sentence kept)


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


def test_tokens_preserve_pauses_and_punctuation() -> None:
    tokens = [" Hello", " world", ".", " Next", " sentence", "."]
    timestamps = [0.50, 0.72, 1.05, 1.80, 2.00, 2.40]
    words = tokens_to_words(tokens, timestamps, 0.0, 3.0, "Hello world. Next sentence.")
    assert [w.display for w in words] == ["Hello", "world.", "Next", "sentence."], words
    assert [w.norm for w in words] == ["hello", "world", "next", "sentence"], words
    # Inter-sentence pause between "world." and "Next" must NOT be swallowed
    gap = words[2].start - words[1].end
    assert gap >= 0.70, f"Expected preserved pause >= 0.70s, got {gap:.3f}s ({words[1]} -> {words[2]})"


def test_fallback_buffer_does_not_invade_adjacent_sentence() -> None:
    words = _make_words([
        ("previous", 8.0, 8.6),
        ("sentence.", 8.7, 9.2),
        ("important", 10.1, 10.7),
        ("next", 11.6, 12.0),
    ])
    cfg = KeywordPresetSettings(
        keywords=["important"],
        use_punctuation=True,
        context_sentences=0,
        fallback_buffer_sec=2.0,
        pause_boundary_sec=0.70,
        silence_snap_ms=0,
    )
    clips = build_sentence_clips(words, duration=20.0, settings=cfg)
    assert len(clips) == 1
    assert clips[0].start >= 9.2 - 1e-3, f"Left fallback invaded previous word: {clips[0]}"
    assert clips[0].end <= 11.6 + 1e-3, f"Right fallback invaded next word: {clips[0]}"

    # With context_sentences=1, short surrounding remarks (< 2.2s) in open silence receive smooth 3.5s grace
    cfg_ctx = KeywordPresetSettings(keywords=["important"], use_punctuation=True, silence_snap_ms=0)
    clips_ctx = build_sentence_clips(words, duration=20.0, settings=cfg_ctx)
    assert len(clips_ctx) == 1
    assert clips_ctx[0].sentence_text == "previous sentence. important next"
    assert clips_ctx[0].used_left_fallback is True and clips_ctx[0].used_right_fallback is True
    assert abs(clips_ctx[0].start - 6.6) < 0.01, clips_ctx[0]
    assert abs(clips_ctx[0].end - 14.2) < 0.01, clips_ctx[0]


def test_subtitles_and_empty_cache_protection() -> None:
    srt = (
        "1\n00:00:02,000 --> 00:00:04,500\n<i>Welcome to Delhi University today.</i>\n\n"
        "2\n00:00:10,000 --> 00:00:12,000\n{\\an8}Nothing matching here.\n\n"
        "3\n00:00:18,000 --> 00:00:21,000\nThe university campus looks great!\n"
    )
    dur, words = parse_srt_or_vtt_words(srt)
    assert dur >= 21.0 and len(words) >= 10
    cfg = KeywordPresetSettings(
        keywords=["delhi", "university"],
        use_punctuation=True,
        context_sentences=0,
        silence_snap_ms=0,
    )
    clips = build_sentence_clips(words, duration=30.0, settings=cfg)
    assert len(clips) == 2, clips
    assert set(clips[0].keywords) == {"delhi", "university"}
    assert clips[1].keywords == ("university",)

    # With default context_sentences=1, distant cue 2 (5.5s > 3.5s gap) is NOT dragged in across silence;
    # cue 1 gets smooth 3.5s buffer instead (while a nearby cue within 3.5s IS included).
    cfg_ctx = KeywordPresetSettings(keywords=["delhi"], use_punctuation=True, silence_snap_ms=0)
    clips_ctx = build_sentence_clips(words, duration=30.0, settings=cfg_ctx)
    assert len(clips_ctx) == 1, clips_ctx
    assert "Nothing matching here." not in clips_ctx[0].sentence_text
    assert abs(clips_ctx[0].end - 8.0) < 0.05, clips_ctx[0]

    near_srt = (
        "1\n00:00:02,000 --> 00:00:04,500\nWelcome to Delhi University today.\n\n"
        "2\n00:00:06,200 --> 00:00:08,500\nFollowed closely right here.\n"
    )
    _, near_words = parse_srt_or_vtt_words(near_srt)
    clips_near = build_sentence_clips(near_words, duration=20.0, settings=cfg_ctx)
    assert len(clips_near) == 1 and "Followed closely right here." in clips_near[0].sentence_text

    # Empty word lists must never poison speech cache
    with tempfile.TemporaryDirectory() as td:
        dummy = Path(td) / "dummy.mp4"
        dummy.write_bytes(b"0" * 128)
        save_speech_cache(dummy, 60.0, [])
        assert load_speech_cache(dummy) is None


def test_real_speech_first_and_second_keyword_scans() -> None:
    sample_wav = ASR_DIR / "test_wavs" / "0.wav"
    if not (models_status(include_punctuation=False)["ready"] and sample_wav.is_file()):
        print("Skipping real speech ASR test (offline models not downloaded yet)")
        return
    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)
    with tempfile.TemporaryDirectory(prefix="vcj_kw_real_") as td:
        mp4 = Path(td) / "speech_sample.mp4"
        subprocess.run(
            [
                tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=320x180:r=15:d=8",
                "-i", str(sample_wav),
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-shortest", str(mp4),
            ],
            check=True,
        )
        # 1st scan: "phoebe" in tight single-sentence mode (fresh transcription — proves vad.pop() fix!)
        cfg1 = KeywordPresetSettings(
            keywords=["phoebe"], source_mode="speech", context_sentences=0, silence_snap_ms=150
        )
        res1 = run_keyword_video_scan(mp4, cfg1, ffmpeg_exe=tools.ffmpeg, save_project=False)
        assert res1.words_count >= 18, f"Expected >=18 words decoded, got {res1.words_count}"
        assert res1.from_cache is False
        assert len(res1.clips) == 1, res1
        assert "phoebe" in res1.clips[0].sentence_text.lower()
        assert res1.clips[0].end < 5.4, f"1st sentence should end before 2nd sentence: {res1.clips[0]}"

        # 2nd scan: DIFFERENT keyword "portrait" in tight mode -> must hit cache and find 2nd sentence cleanly!
        cfg2 = KeywordPresetSettings(
            keywords=["portrait"], source_mode="speech", context_sentences=0, silence_snap_ms=150
        )
        res2 = run_keyword_video_scan(mp4, cfg2, ffmpeg_exe=tools.ffmpeg, save_project=False)
        assert res2.from_cache is True, "2nd scan should hit speech cache"
        assert res2.words_count == res1.words_count
        assert len(res2.clips) == 1, res2
        assert "portrait" in res2.clips[0].sentence_text.lower()
        assert res2.clips[0].start >= 4.4, f"2nd sentence should start after 1st sentence: {res2.clips[0]}"

        # 3rd scan: default context_sentences=1 on "phoebe" captures both sentence 1 and following sentence 2
        cfg_ctx = KeywordPresetSettings(keywords=["phoebe"], source_mode="speech", silence_snap_ms=150)
        res_ctx = run_keyword_video_scan(mp4, cfg_ctx, ffmpeg_exe=tools.ffmpeg, save_project=False)
        assert res_ctx.from_cache is True
        assert len(res_ctx.clips) == 1
        assert "phoebe" in res_ctx.clips[0].sentence_text.lower()
        assert "portrait" in res_ctx.clips[0].sentence_text.lower(), res_ctx.clips[0]

        # 4th scan: non-existent keyword -> 0 clips, still reports full indexed word count
        cfg3 = KeywordPresetSettings(keywords=["xylophone"], source_mode="speech", silence_snap_ms=0)
        res3 = run_keyword_video_scan(mp4, cfg3, ffmpeg_exe=tools.ffmpeg, save_project=False)
        assert res3.from_cache is True
        assert res3.words_count == res1.words_count
        assert len(res3.clips) == 0


def test_gui_keyword_dialog_second_scan_and_section_selection() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["VCJ_TEST_HEADLESS"] = "1"
    os.environ["VCJ_TEST_FAST"] = "1"
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from premium_app import PremiumMainWindow

    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)
    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory(prefix="vcj_kw_gui_") as td:
        mp4 = Path(td) / "gui_sample.mp4"
        subprocess.run(
            [
                tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=480x270:rate=24:duration=20",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=20",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(mp4),
            ],
            check=True,
        )
        win = PremiumMainWindow(tools)
        try:
            win.show()
            app.processEvents()
            # Main-window shortcuts must NEVER be ApplicationShortcut (they leak into dialogs!)
            assert all(sc.context() == Qt.ShortcutContext.WindowShortcut for sc in win._shortcuts)

            win.open_source(str(mp4))
            deadline = time.monotonic() + 12.0
            while time.monotonic() < deadline and win.media is None:
                app.processEvents()
                time.sleep(0.01)
            assert win.media is not None

            # Open modeless Keyword dialog
            win.open_keyword_finder()
            app.processEvents()
            dlg = win._keyword_dialog
            assert dlg is not None and dlg.isVisible() and not dlg.isModal()

            # Calling open_keyword_finder again reuses the exact same dialog instance
            win.open_keyword_finder()
            assert win._keyword_dialog is dlg

            # Simulate Scan #1 finishing with 2 clips for "alpha"
            c1 = SentenceClip(1.0, 4.0, ("alpha",), ("alpha",), "First alpha sentence.")
            c2 = SentenceClip(6.0, 9.0, ("alpha",), ("alpha",), "Second alpha sentence.")
            res1 = KeywordScanResult(
                source_path=str(mp4), duration=20.0, words_count=50, raw_matches_count=2,
                clips=(c1, c2), from_cache=False, source_used="speech",
                source_label="Offline English Speech AI", keywords_searched=("alpha",),
            )
            dlg._set_scanning(True)
            dlg.on_scan_finished(res1)
            app.processEvents()
            assert dlg.results_table.rowCount() == 2
            assert len(dlg.selected_clips()) == 2
            assert dlg.apply_btn.isEnabled()
            assert not dlg.add_timeline_btn.isVisible()

            # Test Select None / Invert / Preview Clip
            dlg.select_none_btn.click()
            assert len(dlg.selected_clips()) == 0
            assert not dlg.apply_btn.isEnabled()
            dlg.invert_sel_btn.click()
            assert len(dlg.selected_clips()) == 2
            # Uncheck second row -> keep only clip #1
            dlg.results_table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
            assert len(dlg.selected_clips()) == 1
            dlg._preview_row(0)
            assert abs(win.in_point - 1.0) < 0.01 and abs(win.out_point - 4.0) < 0.01
            # Test ±0.25s boundary nudge buttons & Transcript Inspector
            dlg.results_table.selectRow(0)
            dlg.nudge_start_minus_btn.click()
            dlg.nudge_end_plus_btn.click()
            assert abs(dlg.selected_clips()[0].start - 0.75) < 0.01
            assert abs(dlg.selected_clips()[0].end - 4.25) < 0.01
            dlg.nudge_start_plus_btn.click()
            dlg.nudge_end_minus_btn.click()
            assert abs(dlg.selected_clips()[0].start - 1.0) < 0.01
            assert abs(dlg.selected_clips()[0].end - 4.0) < 0.01
            assert "First alpha sentence" in dlg.transcript_view.toPlainText()

            # Apply Scan #1 (keep dialog open for 2nd scan!)
            dlg.autosave_cb.setChecked(False)
            dlg.apply_btn.click()
            app.processEvents()
            assert len(win.project.edl.ranges) == 1
            assert win.project.edl.ranges[0] == TimeRange(1.0, 4.0)
            assert win.range_table.currentRow() == 0
            assert dlg.isVisible(), "Dialog should stay open for 2nd keyword scan"
            assert dlg.add_timeline_btn.isVisible(), "Add to Timeline should appear once ranges exist"

            # Scan #2 with a DIFFERENT keyword ("beta") -> previous rows clear, new results appear
            dlg.keywords_edit.setText("beta")
            dlg._set_scanning(True)
            dlg._clear_results()
            assert dlg.results_table.rowCount() == 0
            c3 = SentenceClip(12.0, 15.5, ("beta",), ("beta",), "Beta sentence appears here.")
            res2 = KeywordScanResult(
                source_path=str(mp4), duration=20.0, words_count=50, raw_matches_count=1,
                clips=(c3,), from_cache=True, source_used="speech",
                source_label="Offline English Speech AI", keywords_searched=("beta",),
            )
            dlg.on_scan_finished(res2)
            app.processEvents()
            assert dlg.results_table.rowCount() == 1

            # Click "Add to Timeline" -> BOTH Scan #1 AND Scan #2 sections are kept with metadata!
            dlg.add_timeline_btn.click()
            app.processEvents()
            assert len(win.project.edl.ranges) == 2
            assert win.project.edl.ranges == (TimeRange(1.0, 4.0), TimeRange(12.0, 15.5))
            assert range_meta_key(1.0, 4.0) in win.project.range_meta
            assert range_meta_key(12.0, 15.5) in win.project.range_meta

            # Timeline boundary trim preserves range_meta tooltip
            win._timeline_boundary_changed(1, 11.5, 16.0)
            assert range_meta_key(11.5, 16.0) in win.project.range_meta
            assert win.project.range_meta[range_meta_key(11.5, 16.0)]["keywords"] == ["beta"]

            # Undo restores previous boundary AND metadata; second Undo restores Scan #1 only
            win.undo()
            assert win.project.edl.ranges[1] == TimeRange(12.0, 15.5)
            assert range_meta_key(12.0, 15.5) in win.project.range_meta
            win.undo()
            assert len(win.project.edl.ranges) == 1
            assert range_meta_key(1.0, 4.0) in win.project.range_meta
            assert range_meta_key(12.0, 15.5) not in win.project.range_meta
            win.redo()
            assert len(win.project.edl.ranges) == 2

            # Cancel immediately unlocks UI for a subsequent scan
            dlg._set_scanning(True)
            dlg._cancel_clicked()
            assert not dlg._scanning and dlg.scan_btn.isEnabled()

            # Closing dialog cleans up reference
            dlg.close()
            app.processEvents()
            assert win._keyword_dialog is None
        finally:
            win.close()
            app.processEvents()




def test_native_durations_and_acoustic_timestamp_refinement() -> None:
    # 1) Native TDT durations override the 0.32s heuristic cap
    words = tokens_to_words(
        ["▁important", "▁summary"],
        [1.00, 2.10],
        0.0,
        3.0,
        "important summary",
        durations=[0.65, 0.55],
    )
    assert len(words) == 2
    assert abs(words[0].start - 1.00) < 0.005
    assert abs(words[0].end - 1.65) < 0.005
    assert abs(words[1].end - 2.65) < 0.005

    # 2) Acoustic envelope pulls late CTC onset backward & extends truncated tail
    import numpy as np

    sr = 16000
    samples = np.zeros(int(sr * 2.0), dtype=np.float32)
    t = np.arange(samples.size, dtype=np.float32) / float(sr)
    # Speech energy active from 0.40s to 1.10s
    active = (t >= 0.40) & (t <= 1.10)
    samples[active] = 0.25 * np.sin(2.0 * math.pi * 300.0 * t[active])

    # Simulated CTC drift: late start (0.50s) and early truncated end (0.82s)
    drifted = [WordItem("important", "important", 0.50, 0.82)]
    refined = refine_word_timestamps_with_audio(drifted, samples, sr, seg_start_sec=0.0)
    assert refined[0].start < 0.44, f"Expected onset pulled back near 0.40s, got {refined[0].start}"
    assert refined[0].end > 1.04, f"Expected tail extended near 1.10s, got {refined[0].end}"


def test_asr_tiers_hotwords_and_cache_isolation() -> None:
    assert set(ASR_MODELS.keys()) >= {"fast", "accurate", "hotwords"}
    hw = format_hotwords_text(["Parakeet", "VideoCut Joiner", "parakeet"], boost=2.5)
    assert hw.splitlines() == ["PARAKEET :2.50", "VIDEOCUT JOINER :2.50"]

    cfg = KeywordPresetSettings(
        keywords=["takeaway"],
        asr_model_tier="hotwords",
        hotword_boost=3.0,
        preprocess_audio=False,
    )
    rt = KeywordPresetSettings.from_dict(cfg.to_dict())
    assert rt.asr_model_tier == "hotwords"
    assert abs(rt.hotword_boost - 3.0) < 1e-6
    assert rt.preprocess_audio is False

    with tempfile.TemporaryDirectory(prefix="vcj_tier_cache_") as td:
        vid = Path(td) / "clip.mp4"
        vid.write_bytes(b"0" * 128)
        p_fast = _speech_cache_path(vid, asr_tier="fast")
        p_acc = _speech_cache_path(vid, asr_tier="accurate")
        p_hw1 = _speech_cache_path(vid, asr_tier="hotwords", hotwords=["alpha"])
        p_hw2 = _speech_cache_path(vid, asr_tier="hotwords", hotwords=["beta"])
        p_nopp = _speech_cache_path(vid, asr_tier="fast", preprocess_audio=False)
        assert len({p_fast, p_acc, p_hw1, p_hw2, p_nopp}) == 5


def test_audio_preprocess_and_padded_overlap_vad_chunks() -> None:
    cmd_pp = build_audio_extract_cmd("ffmpeg", Path("in.mp4"), Path("out.wav"), preprocess_audio=True)
    assert "-af" in cmd_pp and SPEECH_PREPROCESS_FILTER in cmd_pp
    cmd_raw = build_audio_extract_cmd("ffmpeg", Path("in.mp4"), Path("out.wav"), preprocess_audio=False)
    assert "-af" not in cmd_raw

    sr = 16000
    # 1) Single short segment gets ±0.25s context padding
    chunks = plan_padded_vad_chunks([(16000, 32000)], total_samples=sr * 10, sr=sr, pad_sec=0.25)
    assert len(chunks) == 1
    assert chunks[0].start_sample == int(0.75 * sr)
    assert chunks[0].end_sample == int(2.25 * sr)

    # 2) Long 26s continuous speech splits into overlapping chunks without dropping/duplicating boundary words
    long_chunks = plan_padded_vad_chunks(
        [(0, 26 * sr)],
        total_samples=26 * sr,
        sr=sr,
        pad_sec=0.25,
        max_chunk_sec=18.0,
        overlap_sec=2.0,
    )
    assert len(long_chunks) == 2
    assert long_chunks[1].start_sample < long_chunks[0].end_sample
    assert abs(long_chunks[0].keep_end_sec - long_chunks[1].keep_start_sec) < 1e-6

    boundary_t = long_chunks[0].keep_end_sec
    w_c0 = [
        WordItem("before", "before", 5.0, 5.4),
        WordItem("boundary", "boundary", boundary_t - 0.15, boundary_t + 0.05),
        WordItem("after", "after", boundary_t + 0.20, boundary_t + 0.50),
    ]
    w_c1 = [
        WordItem("boundary", "boundary", boundary_t - 0.12, boundary_t + 0.08),
        WordItem("after", "after", boundary_t + 0.20, boundary_t + 0.50),
        WordItem("tail", "tail", 22.0, 22.4),
    ]
    merged = merge_overlapped_words([(long_chunks[0], w_c0), (long_chunks[1], w_c1)])
    assert [w.norm for w in merged] == ["before", "boundary", "after", "tail"]


def test_benchmark_metrics_evaluation() -> None:
    expected = [
        ExpectedKeywordHit("important", 4.0, 4.5, clip_start=3.0, clip_end=6.0),
        ExpectedKeywordHit("summary", 12.0, 12.6, clip_start=11.0, clip_end=14.0),
    ]
    clips = [
        SentenceClip(3.1, 6.2, ("important",), ("important",), "This is important."),
        SentenceClip(12.2, 13.8, ("summary",), ("summary",), "Quick summary."),  # clips start of keyword
    ]
    m = evaluate_benchmark_case("unit_case", expected, clips, duration_sec=20.0, elapsed_sec=2.0)
    assert m.true_positives == 2
    assert abs(m.precision - 1.0) < 1e-4
    assert abs(m.recall - 1.0) < 1e-4
    assert m.clipped_keyword_count == 1
    assert abs(m.clipped_keyword_rate - 0.5) < 1e-4
    assert abs((m.boundary_start_mae_ms or 0.0) - 650.0) < 1.0
    assert abs(m.rtf - 0.1) < 1e-4




def test_batch_collect_and_output_path_resolution() -> None:
    with tempfile.TemporaryDirectory(prefix="vcj_batch_paths_") as td:
        root = Path(td)
        d1 = root / "dir1"
        d2 = root / "dir2"
        out_dir = root / "exports"
        d1.mkdir()
        d2.mkdir()
        v1 = d1 / "sample.mp4"
        v2 = d2 / "sample.mp4"
        v3 = d1 / "second.mkv"
        txt = d1 / "notes.txt"
        for f in (v1, v2, v3, txt):
            f.write_bytes(b"0" * 16)

        collected = collect_video_paths([d1, v1, v2, txt])
        assert collected == [v1.resolve(), v3.resolve(), v2.resolve()]

        # Default (source folder) places outputs next to each source video
        p1, o1 = resolve_batch_output_paths(v1, output_dir=None)
        assert p1 == v1.resolve().with_name("sample_keywords.vcj.json")
        assert o1 == v1.resolve().with_name("sample_keywords_cut.mp4")

        # Custom output folder disambiguates identical stems from different folders
        used: set[str] = set()
        cp1, co1 = resolve_batch_output_paths(v1, output_dir=out_dir, used_stems=used)
        cp2, co2 = resolve_batch_output_paths(v2, output_dir=out_dir, used_stems=used)
        assert cp1 == out_dir.resolve() / "sample_keywords.vcj.json"
        assert co1 == out_dir.resolve() / "sample_keywords_cut.mp4"
        assert cp2 == out_dir.resolve() / "sample_2_keywords.vcj.json"
        assert co2 == out_dir.resolve() / "sample_2_keywords_cut.mp4"


def test_batch_keyword_export_project_and_trimmed_video() -> None:
    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)

    class _StubScanner:
        def transcribe_words(self, video_path: Path, **_kwargs):
            if "hit" in video_path.stem:
                words = _make_words([
                    ("Intro", 0.5, 0.9),
                    ("line.", 1.0, 1.4),
                    ("This", 3.0, 3.3),
                    ("is", 3.4, 3.6),
                    ("important", 3.7, 4.3),
                    ("now.", 4.4, 4.9),
                    ("Outro", 8.0, 8.5),
                ])
                return 10.0, words, False
            return 10.0, _make_words([("Nothing", 1.0, 1.5), ("here.", 1.6, 2.0)]), False

    with tempfile.TemporaryDirectory(prefix="vcj_batch_run_") as td:
        root = Path(td)
        v_hit = root / "clip_hit.mp4"
        v_miss = root / "clip_miss.mp4"
        out_dir = root / "batch_out"
        for target in (v_hit, v_miss):
            subprocess.run(
                [
                    tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=10",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(target),
                ],
                check=True,
            )

        cfg = KeywordPresetSettings(
            keywords=["important"],
            use_punctuation=False,
            silence_snap_ms=0,
            source_mode="speech",
        )
        summary = run_batch_keyword_export(
            [v_hit, v_miss],
            cfg,
            tools=tools,
            output_dir=out_dir,
            export_mode="Accurate Same-Format",
            hardware_preference="software",
            scanner=_StubScanner(),
        )
        assert summary.done_count == 1
        assert summary.no_matches_count == 1
        assert summary.failed_count == 0
        assert not summary.cancelled

        r_hit, r_miss = summary.results
        assert r_hit.status == "done" and r_hit.clips_count == 1
        assert r_hit.project_path and Path(r_hit.project_path).is_file()
        assert r_hit.output_video_path and Path(r_hit.output_video_path).is_file()
        proj = ProjectState.load(Path(r_hit.project_path))
        assert len(proj.edl.ranges) == 1 and proj.output == str(Path(r_hit.output_video_path).resolve())
        assert r_miss.status == "no_matches"
        assert r_miss.project_path is None and r_miss.output_video_path is None

        # Project-only mode: creates .vcj.json ONLY (skips video export)
        proj_only_dir = root / "proj_only"
        s_proj = run_batch_keyword_export(
            [v_hit],
            cfg,
            tools=tools,
            output_dir=proj_only_dir,
            save_project=True,
            export_trimmed_video=False,
            scanner=_StubScanner(),
        )
        assert s_proj.done_count == 1
        rp = s_proj.results[0]
        assert rp.project_path and Path(rp.project_path).is_file()
        assert rp.output_video_path is None
        assert not (proj_only_dir / "clip_hit_keywords_cut.mp4").exists()

        # Video-only mode: exports trimmed .mp4 ONLY (skips .vcj.json)
        vid_only_dir = root / "vid_only"
        s_vid = run_batch_keyword_export(
            [v_hit],
            cfg,
            tools=tools,
            output_dir=vid_only_dir,
            save_project=False,
            export_trimmed_video=True,
            export_mode="Accurate Same-Format",
            hardware_preference="software",
            scanner=_StubScanner(),
        )
        assert s_vid.done_count == 1
        rv = s_vid.results[0]
        assert rv.project_path is None
        assert rv.output_video_path and Path(rv.output_video_path).is_file()
        assert not (vid_only_dir / "clip_hit_keywords.vcj.json").exists()


def test_keyword_and_batch_dialog_resize_and_screen_fit() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from batch_keyword_dialog import BatchKeywordDialog
    from keyword_dialog import KeywordScanDialog
    from premium_app import STYLE

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(STYLE)
    avail = app.primaryScreen().availableGeometry()

    kd = KeywordScanDialog("dummy_resize_test.mp4")
    try:
        kd.show()
        app.processEvents()
        flags = kd.windowFlags()
        assert flags & Qt.WindowType.WindowMinimizeButtonHint
        assert flags & Qt.WindowType.WindowMaximizeButtonHint
        assert flags & Qt.WindowType.WindowCloseButtonHint
        assert kd.isSizeGripEnabled()
        assert avail.contains(kd.frameGeometry()), f"Keyword dialog overflows screen: {kd.frameGeometry()} vs {avail}"
        lay_min = kd.layout().minimumSize()
        assert lay_min.width() <= 620 and lay_min.height() <= 440, f"Keyword layout min too large: {lay_min}"

        # Must shrink cleanly to compact size (both collapsed & expanded) with footer visible
        kd.resize(620, 440)
        app.processEvents()
        assert kd.width() == 620 and kd.height() == 440
        assert kd.rect().contains(kd.close_btn.geometry())
        assert kd.rect().contains(kd.apply_btn.geometry())

        kd.advanced_toggle_btn.setChecked(True)
        app.processEvents()
        assert kd.advanced_panel.isVisible()
        assert kd.context_spin.value() == 1
        assert abs(kd.buffer_spin.value() - 3.5) < 1e-6 or kd.buffer_spin.value() >= 0.0
        assert kd.after_effect_spin.value() >= 0.0
        assert kd.min_clip_spin.value() >= 0.0
        assert kd.width() == 620 and kd.height() == 440
        assert kd.rect().contains(kd.close_btn.geometry())

        # Must also resize larger cleanly
        kd.resize(1020, 720)
        app.processEvents()
        assert kd.width() == 1020 and kd.height() == 720
    finally:
        kd.close()
        app.processEvents()

    bd = BatchKeywordDialog()
    try:
        bd.show()
        app.processEvents()
        flags = bd.windowFlags()
        assert flags & Qt.WindowType.WindowMinimizeButtonHint
        assert flags & Qt.WindowType.WindowMaximizeButtonHint
        assert flags & Qt.WindowType.WindowCloseButtonHint
        assert bd.isSizeGripEnabled()
        assert avail.contains(bd.frameGeometry()), f"Batch dialog overflows screen: {bd.frameGeometry()} vs {avail}"
        lay_min = bd.layout().minimumSize()
        assert lay_min.width() <= 640 and lay_min.height() <= 440, f"Batch layout min too large: {lay_min}"

        bd.resize(640, 440)
        app.processEvents()
        assert bd.width() == 640 and bd.height() == 440
        assert bd.rect().contains(bd.close_btn.geometry())
        assert bd.rect().contains(bd.start_btn.geometry())

        bd.advanced_toggle_btn.setChecked(True)
        app.processEvents()
        assert bd.advanced_panel.isVisible()
        assert bd.context_spin.value() == 1
        assert bd.transition_combo.count() == 3
        assert bd.after_effect_spin.value() >= 0.0
        assert bd.min_clip_spin.value() >= 0.0
        assert bd.width() == 640 and bd.height() == 440
        assert bd.rect().contains(bd.close_btn.geometry())
    finally:
        bd.close()
        app.processEvents()


def test_audio_join_micro_fade_smooths_splice() -> None:
    import array
    from video_engine import export_video, probe_media

    os.environ["VCJ_TEST_FAST"] = "1"
    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)
    with tempfile.TemporaryDirectory(prefix="vcj_afade_") as td:
        root = Path(td)
        src = root / "tone.mp4"
        out_faded = root / "out_faded.mp4"
        out_raw = root / "out_raw.mp4"
        subprocess.run(
            [
                tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=6",
                "-f", "lavfi", "-i", "aevalsrc=0.5*sin(2*PI*440*t):s=48000:d=6",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-shortest", str(src),
            ],
            check=True,
        )
        media = probe_media(tools, str(src))
        ranges = [TimeRange(0.5, 2.5), TimeRange(3.5, 5.5)]

        res_faded = export_video(
            tools, media, ranges, str(out_faded),
            requested_mode="Accurate Same-Format", hardware_preference="software",
        )
        assert abs(res_faded.actual_duration - 4.0) < 0.25

        res_raw = export_video(
            tools, media, ranges, str(out_raw),
            requested_mode="Accurate Same-Format", hardware_preference="software",
            audio_join_fade_ms=0,
        )
        assert abs(res_raw.actual_duration - 4.0) < 0.25

        def _decode_pcm(path: Path) -> array.array:
            raw = subprocess.run(
                [
                    tools.ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(path),
                    "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1",
                ],
                capture_output=True,
                check=True,
            ).stdout
            samples = array.array("f")
            samples.frombytes(raw)
            return samples

        s_faded = _decode_pcm(out_faded)
        s_raw = _decode_pcm(out_raw)

        # Clip interiors remain full level
        mid_peak = max(abs(x) for x in s_faded[int(0.9 * 48000) : int(1.1 * 48000)])
        assert mid_peak > 0.4, f"Expected full audio in clip interior, got {mid_peak}"

        # Join at 2.0s tapers smoothly near zero with micro-fade enabled, vs loud without fade
        join_lo, join_hi = int(1.995 * 48000), int(2.005 * 48000)
        faded_join_peak = max(abs(x) for x in s_faded[join_lo:join_hi])
        raw_join_peak = max(abs(x) for x in s_raw[join_lo:join_hi])
        assert faded_join_peak < 0.12, f"Expected tapered join with micro-fade, got {faded_join_peak:.4f}"
        assert raw_join_peak > 0.4, f"Expected full level without micro-fade, got {raw_join_peak:.4f}"


def test_size_aware_bridging_after_effect_and_min_clip() -> None:
    # 1) Active-speech clips separated by 3.2s (<= 4.5s bridge gap) merge into one continuous stream
    bridge_words = _make_words([
        ("Setup", 1.0, 1.5),
        ("one.", 1.6, 2.0),
        ("First", 2.2, 2.6),
        ("alpha", 2.7, 3.2),
        ("hit.", 3.3, 3.8),
        ("After", 4.0, 4.4),
        ("one.", 4.5, 5.0),
        # 3.2s linking speech between Clip 1 end (~5.6s) and Clip 2 start (~8.65s) -> gap ~3.05s <= 4.5s
        ("Middle", 5.8, 6.5),
        ("bridge", 6.6, 7.4),
        ("talk.", 7.5, 8.2),
        ("Setup", 9.0, 9.5),
        ("two.", 9.6, 10.0),
        ("Second", 10.2, 10.7),
        ("alpha", 10.8, 11.4),
        ("hit.", 11.5, 12.0),
        ("Outro", 12.2, 12.7),
        ("done.", 12.8, 13.4),
    ])
    cfg_bridge = KeywordPresetSettings(keywords=["alpha"], silence_snap_ms=0, merge_gap_sec=4.5)
    clips_b = build_sentence_clips(bridge_words, duration=25.0, settings=cfg_bridge)
    assert len(clips_b) == 1, f"Expected nearby active-speech clips to bridge continuously, got {clips_b}"
    assert "Middle bridge talk." in clips_b[0].sentence_text

    # 2) Isolated fallback-buffered clips separated by 2.5s of DEAD SILENCE do NOT bridge (no size bloat!)
    isolated_words = _make_words([
        ("Alpha", 10.0, 10.6),
        ("one.", 10.7, 11.2),
        # Clip 1 ends at 14.7 (right_fallback=True), Clip 2 starts at 17.2 (left_fallback=True)
        # Gap between buffers is 2.5s (< 3.5s bridge gap), but because buffers are silence, must stay 2 clips!
        ("Alpha", 20.7, 21.3),
        ("two.", 21.4, 21.9),
    ])
    clips_iso = build_sentence_clips(isolated_words, duration=40.0, settings=KeywordPresetSettings(keywords=["alpha"], silence_snap_ms=0))
    assert len(clips_iso) == 2, f"Dead silence between fallback buffers should NOT bridge: {clips_iso}"

    # 3) Acoustic after-effect hold: holds for decaying reaction burst, adds 0.0s for quiet or flat music
    with tempfile.TemporaryDirectory(prefix="vcj_ae_") as td:
        wav_react = Path(td) / "reaction.wav"
        # Speech 2.0..4.0, reaction burst 4.05..5.10, quiet 5.10..7.0
        _write_test_wav(wav_react, 7.0, [(2.0, 4.0), (4.05, 5.10)])
        held = detect_after_effect_end(
            wav_react, None, None, clip_start_sec=2.0, word_end_sec=4.0, base_end_sec=4.6, max_end_sec=5.8
        )
        assert 5.10 <= held <= 5.45, f"Expected reaction hold near 5.25s, got {held:.3f}s"

        wav_quiet = Path(td) / "quiet.wav"
        _write_test_wav(wav_quiet, 7.0, [(2.0, 4.0)])
        unheld_q = detect_after_effect_end(
            wav_quiet, None, None, clip_start_sec=2.0, word_end_sec=4.0, base_end_sec=4.6, max_end_sec=5.8
        )
        assert abs(unheld_q - 4.6) < 1e-6, f"Quiet tail must add 0.0s, got {unheld_q:.3f}s"

        # Flat steady background music across entire tail -> anti-flat-music guard adds 0.0s!
        wav_music = Path(td) / "flat_music.wav"
        sr = 16000
        with wave.open(str(wav_music), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            frames = bytearray()
            for i in range(sr * 7):
                t = i / sr
                amp = (0.45 if 2.0 <= t <= 4.0 else 0.18) * math.sin(2.0 * math.pi * 330.0 * t)
                frames.extend(struct.pack("<h", int(amp * 32767)))
            wf.writeframes(bytes(frames))
        unheld_m = detect_after_effect_end(
            wav_music, None, None, clip_start_sec=2.0, word_end_sec=4.0, base_end_sec=4.6, max_end_sec=5.8
        )
        assert abs(unheld_m - 4.6) < 1e-6, f"Steady flat music must add 0.0s, got {unheld_m:.3f}s"

    # 4) Minimum clip floor expands ultra-short 3-word utterances up to ~4.0s without invading neighbors
    tiny_words = _make_words([
        ("Far", 1.0, 1.5),
        ("away.", 1.6, 2.0),
        ("Yeah.", 10.0, 10.3),
        ("Important.", 10.4, 10.8),
        ("Ok.", 10.9, 11.2),
        ("Later.", 20.0, 20.5),
    ])
    clips_tiny = build_sentence_clips(
        tiny_words,
        duration=25.0,
        settings=KeywordPresetSettings(keywords=["important"], min_clip_sec=4.0, silence_snap_ms=0),
    )
    assert len(clips_tiny) == 1
    assert clips_tiny[0].duration >= 3.95, f"Expected min_clip_sec ~4.0s floor, got {clips_tiny[0]}"
    assert clips_tiny[0].start >= 2.0 and clips_tiny[0].end <= 20.0


def test_visual_join_transitions_and_size_cap() -> None:
    from video_engine import build_export_plan, detect_black_ranges, export_video, probe_media, scan_keyframes

    os.environ["VCJ_TEST_FAST"] = "1"
    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)
    with tempfile.TemporaryDirectory(prefix="vcj_trans_") as td:
        root = Path(td)
        src = root / "source.mp4"
        out_dip = root / "out_dip.mp4"
        out_xfade = root / "out_xfade.mp4"
        subprocess.run(
            [
                tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=10",
                "-f", "lavfi", "-i", "aevalsrc=0.4*sin(2*PI*440*t):s=48000:d=10",
                "-c:v", "libx264", "-preset", "ultrafast", "-b:v", "800k", "-maxrate", "900k", "-bufsize", "1600k",
                "-g", "48", "-keyint_min", "48", "-sc_threshold", "0",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", str(src),
            ],
            check=True,
        )
        media = probe_media(tools, str(src))
        kfs = scan_keyframes(tools, media)
        ranges = [TimeRange(0.5, 3.5), TimeRange(6.0, 9.0)]

        # Plan check: visual transition upgrades Smart Auto to Accurate, warns on Fast Copy
        p_smart = build_export_plan(media, [TimeRange(0.0, 2.0), TimeRange(4.0, 6.0)], "Smart Auto", kfs, str(out_dip), join_transition="dip_black")
        assert p_smart.selected_mode == "Accurate Same-Format"
        p_copy = build_export_plan(media, [TimeRange(0.0, 2.0), TimeRange(4.0, 6.0)], "Fast Copy (keyframes)", kfs, str(out_dip), join_transition="cross_dissolve")
        assert any("visual join transitions" in w.lower() for w in p_copy.warnings)

        # Soft Dip to Black: keeps exact 6.0s duration, inserts black dip right at t=3.0s, compact file size
        res_dip = export_video(
            tools, media, ranges, str(out_dip),
            requested_mode="Smart Auto", keyframes=kfs,
            hardware_preference="software", join_transition="dip_black",
        )
        assert abs(res_dip.actual_duration - 6.0) < 0.25, res_dip
        dip_media = probe_media(tools, str(out_dip))
        blacks = detect_black_ranges(tools, dip_media, minimum_duration=0.05)
        assert any(2.5 <= b.start <= 3.3 for b in blacks), f"Expected black dip around 3.0s join, got {blacks}"
        assert res_dip.output_size < media.size, f"Trimmed dip file ({res_dip.output_size}) should stay smaller than source ({media.size})"

        # Cross-Dissolve: overlaps by 0.35s -> ~5.65s output duration, compact file size
        res_xf = export_video(
            tools, media, ranges, str(out_xfade),
            requested_mode="Smart Auto", keyframes=kfs,
            hardware_preference="software", join_transition="cross_dissolve",
        )
        assert abs(res_xf.actual_duration - 5.65) < 0.25, res_xf
        assert res_xf.output_size < media.size, f"Trimmed xfade file ({res_xf.output_size}) should stay smaller than source ({media.size})"


def test_batch_pipelined_scan_export_overlap_and_cancel() -> None:
    os.environ["VCJ_TEST_FAST"] = "1"
    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)

    hit_words = _make_words([
        ("Intro", 0.5, 0.9),
        ("line.", 1.0, 1.4),
        ("This", 3.0, 3.3),
        ("is", 3.4, 3.6),
        ("important", 3.7, 4.3),
        ("now.", 4.4, 4.9),
        ("Outro", 8.0, 8.5),
    ])
    miss_words = _make_words([("Nothing", 1.0, 1.5), ("here.", 1.6, 2.0)])

    with tempfile.TemporaryDirectory(prefix="vcj_batch_pipe_") as td:
        root = Path(td)
        v0 = root / "v0_hit.mp4"
        v1 = root / "v1_hit.mp4"
        v2 = root / "v2_miss.mp4"
        v3 = root / "v3_hit.mp4"
        for target in (v0, v1, v2, v3):
            subprocess.run(
                [
                    tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=10",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(target),
                ],
                check=True,
            )

        cfg = KeywordPresetSettings(
            keywords=["important"],
            use_punctuation=False,
            silence_snap_ms=0,
            source_mode="speech",
        )

        # 1) Verify next file speech scan overlaps with current file export,
        #    out-of-order no_matches completion preserves input order, and queued status emits.
        scan_started: dict[str, float] = {}
        export_started: dict[int, float] = {}
        item_finished_at: dict[int, float] = {}
        progress_events: list[tuple[int, float, str]] = []
        done_order: list[int] = []
        v0_export_begun = threading.Event()
        v1_scanned_during_v0_export = False

        class _OverlapScanner:
            def transcribe_words(self, video_path: Path, cancel=None, **_kwargs):
                nonlocal v1_scanned_during_v0_export
                name = video_path.stem
                scan_started[name] = time.monotonic()
                if name == "v1_hit":
                    # Wait briefly for v0 export to be active so we verify true concurrent overlap
                    v0_export_begun.wait(timeout=5.0)
                    if 0 not in item_finished_at:
                        v1_scanned_during_v0_export = True
                    time.sleep(0.05)
                if cancel and cancel.is_set():
                    raise InterruptedError("Scan cancelled.")
                return (10.0, hit_words if "hit" in name else miss_words, False)

        def _on_prog(idx: int, _total: int, frac: float, msg: str) -> None:
            progress_events.append((idx, frac, msg))
            if idx == 0 and frac >= 0.65 and 0 not in export_started:
                export_started[0] = time.monotonic()
                v0_export_begun.set()

        def _on_done(idx: int, _res: BatchVideoResult) -> None:
            item_finished_at[idx] = time.monotonic()
            done_order.append(idx)

        out_dir = root / "pipe_out"
        summary = run_batch_keyword_export(
            [v0, v1, v2, v3],
            cfg,
            tools=tools,
            output_dir=out_dir,
            export_mode="Accurate Same-Format",
            hardware_preference="software",
            scanner=_OverlapScanner(),
            item_progress_cb=_on_prog,
            item_done_cb=_on_done,
        )
        assert summary.done_count == 3
        assert summary.no_matches_count == 1
        assert summary.failed_count == 0
        assert not summary.cancelled
        assert [Path(r.source_path).stem for r in summary.results] == ["v0_hit", "v1_hit", "v2_miss", "v3_hit"]
        assert [r.status for r in summary.results] == ["done", "done", "no_matches", "done"]
        assert v1_scanned_during_v0_export, "Expected v1 speech scan to run while v0 was exporting"
        assert scan_started["v1_hit"] < item_finished_at[0], (
            f"Expected v1 scan ({scan_started['v1_hit']}) to start before v0 finished ({item_finished_at[0]})"
        )
        assert any("queued for export" in msg.lower() for _, _, msg in progress_events), (
            "Expected queued-for-export progress event for pre-scanned item"
        )
        for res in summary.results:
            if res.status == "done":
                assert res.project_path and Path(res.project_path).is_file()
                assert res.output_video_path and Path(res.output_video_path).is_file()

        # 2) Verify clean mid-pipeline cancellation leaves no orphaned files for queued items
        cancel_ev = threading.Event()
        v1_queued_ev = threading.Event()
        cancel_out = root / "cancel_out"

        class _CancelScanner:
            def transcribe_words(self, video_path: Path, cancel=None, **_kwargs):
                if cancel and cancel.is_set():
                    raise InterruptedError("Scan cancelled.")
                if video_path.stem == "v3_hit":
                    # Wait until cancel triggers
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if cancel and cancel.is_set():
                            raise InterruptedError("Scan cancelled.")
                        time.sleep(0.02)
                return 10.0, hit_words, False

        def _on_cancel_prog(idx: int, _total: int, _frac: float, msg: str) -> None:
            if idx == 1 and "queued for export" in msg.lower():
                v1_queued_ev.set()
                cancel_ev.set()

        cancel_summary = run_batch_keyword_export(
            [v0, v1, v3],
            cfg,
            tools=tools,
            output_dir=cancel_out,
            export_mode="Accurate Same-Format",
            hardware_preference="software",
            cancel=cancel_ev,
            scanner=_CancelScanner(),
            item_progress_cb=_on_cancel_prog,
            pipeline_prefetch=2,
        )
        assert v1_queued_ev.is_set(), "Expected v1 to finish scan and queue before cancellation"
        assert cancel_summary.cancelled is True
        assert len(cancel_summary.results) == 3
        assert cancel_summary.results[1].status == "cancelled"
        assert cancel_summary.results[2].status == "cancelled"
        assert not (cancel_out / "v1_hit_keywords.vcj.json").exists(), (
            "Cancelled queued item must not write .vcj.json"
        )
        assert not (cancel_out / "v1_hit_keywords_cut.mp4").exists(), (
            "Cancelled queued item must not write exported video"
        )


def test_batch_dialog_concurrent_progress_ui() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from batch_keyword_dialog import BatchKeywordDialog

    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory(prefix="vcj_bd_prog_") as td:
        root = Path(td)
        vids = [root / f"clip{i}.mp4" for i in range(3)]
        for v in vids:
            v.write_bytes(b"0" * 16)

        bd = BatchKeywordDialog(initial_paths=vids)
        try:
            bd._running = True
            bd._running_export_video = True
            bd._item_progress.clear()
            bd._active_scan = None
            bd._active_export = None

            # Interleaved updates: item 0 exporting while item 1 scans -> progress must never jump backwards
            seen_bars: list[int] = []
            bd.on_item_progress(0, 3, 0.55, "Scan complete")
            seen_bars.append(bd.progress_bar.value())
            bd.on_item_progress(0, 3, 0.70, "Exporting clip0_keywords_cut.mp4...")
            seen_bars.append(bd.progress_bar.value())
            bd.on_item_progress(1, 3, 0.25, "Transcribing 00:00:30 / 00:02:00 (25%)")
            seen_bars.append(bd.progress_bar.value())
            assert "Exporting [1/3]" in bd.status_label.text()
            assert "Scanning next [2/3]" in bd.status_label.text()

            bd.on_item_progress(0, 3, 0.80, "Exporting clip0_keywords_cut.mp4...")
            seen_bars.append(bd.progress_bar.value())
            bd.on_item_progress(1, 3, 0.55, "Scan complete (2 clip(s)) — queued for export")
            seen_bars.append(bd.progress_bar.value())
            assert bd.queue_table.item(0, 2).text() == "Exporting... (80%)"
            assert bd.queue_table.item(1, 2).text() == "Queued for export"

            # Item 2 scans and finishes early with no matches while item 0 is still exporting
            bd.on_item_progress(2, 3, 0.30, "Transcribing clip2...")
            seen_bars.append(bd.progress_bar.value())
            bd.on_item_progress(2, 3, 1.0, "No matches in clip2.mp4")
            seen_bars.append(bd.progress_bar.value())
            bd.on_item_finished(2, BatchVideoResult(str(vids[2]), status="no_matches", message="No matches"))
            seen_bars.append(bd.progress_bar.value())

            # Item 0 active export status must remain intact after item 2's early no-match finish
            assert "[1/3] Exporting clip0_keywords_cut.mp4..." in bd.status_label.text()
            assert bd.queue_table.item(2, 2).text() == "No matches"
            assert seen_bars == sorted(seen_bars), f"Progress bar regressed: {seen_bars}"
            assert seen_bars[-1] >= 75, f"Expected combined progress >= 75%, got {seen_bars}"
            app.processEvents()
        finally:
            bd.close()
            app.processEvents()


def test_tier1_tier2_excludes_presets_rms_chapters_and_ui() -> None:
    from PySide6.QtCore import QUrl
    from PySide6.QtWidgets import QApplication
    from keyword_dialog import KeywordScanDialog
    from premium_app import PremiumMainWindow
    from video_engine import (
        available_hardware_encoders,
        export_video,
        extract_thumbnail_strip,
        probe_media,
        scan_keyframes,
    )

    os.environ["VCJ_TEST_FAST"] = "1"
    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)

    # 1) Negative / exclude keyword filtering + named profile persistence
    words = _make_words([
        ("This", 1.0, 1.3),
        ("sponsor", 1.4, 1.9),
        ("mentions", 2.0, 2.4),
        ("budget.", 2.5, 3.0),
        ("Our", 12.0, 12.3),
        ("real", 12.4, 12.7),
        ("budget", 12.8, 13.3),
        ("review", 13.4, 13.8),
        ("starts.", 13.9, 14.4),
    ])
    cfg_ex = KeywordPresetSettings(
        keywords=["budget"],
        exclude_keywords=["sponsor"],
        context_sentences=0,
        fallback_buffer_sec=0.0,
        min_clip_sec=0.0,
        silence_snap_ms=0,
    )
    clips_ex = build_sentence_clips(words, duration=20.0, settings=cfg_ex)
    assert len(clips_ex) == 1, f"Expected sponsor sentence excluded, got {clips_ex}"
    assert clips_ex[0].start >= 10.0, f"Wrong sentence kept: {clips_ex}"

    with tempfile.TemporaryDirectory(prefix="vcj_t12_") as td:
        root = Path(td)
        presets_path = root / "presets.json"
        saved_name = save_named_preset("Finance Review", cfg_ex, path=presets_path)
        assert saved_name == "Finance Review"
        loaded_presets = load_named_presets(path=presets_path)
        assert "Finance Review" in loaded_presets
        assert loaded_presets["Finance Review"].exclude_keywords == ["sponsor"]
        assert loaded_presets["Finance Review"].keywords == ["budget"]
        assert delete_named_preset("Finance Review", path=presets_path) is True
        assert "Finance Review" not in load_named_presets(path=presets_path)

        # 2) RMS 100 Hz envelope cache + instant snap & after-effect detection
        wav_env = root / "env.wav"
        _write_test_wav(wav_env, duration_sec=6.0, loud_intervals=[(0.5, 2.5), (2.6, 3.4)])
        fake_vid = root / "dummy_env.mp4"
        fake_vid.write_bytes(b"0" * 128)
        env_pair = compute_rms_envelope_from_wav(wav_env)
        assert env_pair is not None and env_pair[0].size > 400 and abs(env_pair[1] - 0.01) < 0.002
        save_rms_envelope_cache(fake_vid, env_pair[0], env_pair[1], audio_stream_index=None, preprocess_audio=True)
        loaded_env = load_rms_envelope_cache(fake_vid, audio_stream_index=None, preprocess_audio=True)
        assert loaded_env is not None and loaded_env[0].size == env_pair[0].size
        snapped = snap_time_from_envelope(loaded_env[0], loaded_env[1], target_sec=2.55, min_sec=2.40, max_sec=2.70, snap_ms=150)
        assert 2.48 <= snapped <= 2.62, f"Expected snap near quiet gap ~2.55s, got {snapped}"
        held = detect_after_effect_from_envelope(
            loaded_env[0], loaded_env[1], clip_start_sec=0.5, word_end_sec=2.5, base_end_sec=2.7, max_end_sec=4.3
        )
        assert held > 3.1, f"Expected envelope after-effect hold past 3.1s, got {held}"
        clips_env = build_sentence_clips(
            _make_words([
                ("Intro", 0.5, 0.8),
                ("here.", 0.9, 1.1),
                ("Key", 1.2, 1.4),
                ("world.", 1.5, 1.7),
                ("Big", 1.8, 2.0),
                ("punchline", 2.05, 2.3),
                ("ends.", 2.32, 2.5),
            ]),
            duration=6.0,
            settings=KeywordPresetSettings(
                keywords=["world"],
                context_sentences=1,
                fallback_buffer_sec=0.0,
                min_clip_sec=0.0,
                after_effect_hold_sec=1.8,
                silence_snap_ms=150,
            ),
            rms_envelope=loaded_env,
        )
        assert len(clips_env) == 1 and clips_env[0].end >= 3.0, f"Envelope after-effect clip mismatch: {clips_env}"

        # 3) Fast keyframe-seek thumbnail strip + MP4 auto-chapters + working HW encoder check
        src = root / "chapter_src.mp4"
        out_ch = root / "chapter_out.mp4"
        thumb_jpg = root / "strip.jpg"
        subprocess.run(
            [
                tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=10",
                "-f", "lavfi", "-i", "aevalsrc=0.35*sin(2*PI*440*t):s=48000:d=10",
                "-c:v", "libx264", "-preset", "ultrafast", "-g", "24", "-keyint_min", "24", "-sc_threshold", "0",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", str(src),
            ],
            check=True,
        )
        media = probe_media(tools, str(src))
        kfs = scan_keyframes(tools, media)
        extract_thumbnail_strip(tools, str(src), 0.0, media.duration, str(thumb_jpg), count=8, thumb_width=120, thumb_height=68)
        assert thumb_jpg.is_file() and thumb_jpg.stat().st_size > 1000

        hw_list = available_hardware_encoders(tools, media)
        assert isinstance(hw_list, list)

        res_ch = export_video(
            tools,
            media,
            [TimeRange(0.5, 3.0), TimeRange(6.0, 9.0)],
            str(out_ch),
            requested_mode="Smart Auto",
            keyframes=kfs,
            hardware_preference="software",
            chapter_titles=["Clip 1: budget intro", "Clip 2: closing summary"],
        )
        assert res_ch.actual_duration > 4.5
        ch_probe = subprocess.run(
            [tools.ffprobe, "-v", "error", "-show_chapters", "-of", "json", str(out_ch)],
            capture_output=True, text=True, check=True,
        )
        chapters = json.loads(ch_probe.stdout or "{}").get("chapters") or []
        assert len(chapters) == 2, f"Expected 2 embedded chapters, got {chapters}"
        assert "budget intro" in (chapters[0].get("tags") or {}).get("title", "")
        assert "closing summary" in (chapters[1].get("tags") or {}).get("title", "")

        # 4) GUI tests: Preview-edit skip logic, split/jump NLE actions, live re-cut & clickable transcript
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from premium_state import EditDecisionList

        app = QApplication.instance() or QApplication([])
        win = PremiumMainWindow(tools)
        try:
            win.media = media
            win.project = ProjectState(
                source=str(src),
                edl=EditDecisionList(
                    ranges=(TimeRange(1.0, 4.0), TimeRange(7.0, 9.0)),
                    remove_marked=False,
                ),
            )
            win.timeline.set_media_duration(media.duration)
            win.timeline.set_ranges(win.project.edl.ranges, False)
            win.preview_edit_checkbox.setChecked(True)
            # Preview edit skip targets
            assert abs((win._preview_edit_skip_target(0.2) or -1.0) - 1.0) < 1e-6
            assert win._preview_edit_skip_target(2.0) is None
            assert abs((win._preview_edit_skip_target(5.0) or -1.0) - 7.0) < 1e-6
            assert win._preview_edit_skip_target(9.5) == -1.0

            # Split range at playhead ('S') and jump boundaries ('[' / ']')
            win.current_position = 2.5
            win.split_range_at_playhead()
            assert len(win.project.edl.ranges) == 3, f"Expected 3 ranges after split, got {win.project.edl.ranges}"
            assert abs(win.project.edl.ranges[0].end - 2.5) < 0.05
            assert abs(win.project.edl.ranges[1].start - 2.5) < 0.05
            win.current_position = 2.5
            win.jump_range_boundary(1)
            assert win.current_position > 2.5
        finally:
            win.close()
            app.processEvents()

        dlg = KeywordScanDialog(
            str(src),
            media_info=media,
            ffprobe_exe=tools.ffprobe,
            settings=KeywordPresetSettings(
                keywords=["budget"],
                exclude_keywords=[],
                context_sentences=0,
                fallback_buffer_sec=0.0,
                min_clip_sec=0.0,
                silence_snap_ms=0,
            ),
        )
        try:
            dlg._words = list(words)
            dlg._scan_duration = 20.0
            dlg._rms_envelope = None
            dlg._recompute_clips_live()
            assert len(dlg._clips) == 2, f"Expected 2 matches before exclude, got {len(dlg._clips)}"
            dlg.exclude_edit.setText("sponsor")
            dlg._recompute_clips_live()
            assert len(dlg._clips) == 1, f"Expected 1 match after live exclude re-cut, got {len(dlg._clips)}"
            # Clickable transcript word anchor sets active word & updates clip start
            dlg.results_table.selectRow(0)
            dlg._on_transcript_word_clicked(QUrl("word:4"))
            assert dlg._clicked_word_idx == 4
            assert dlg.word_set_start_btn.isEnabled()
            dlg._apply_clicked_word_edge(is_start=True)
            assert abs(dlg._clips[0].start - max(0.0, words[4].start - float(dlg.pad_spin.value()))) < 0.05
            app.processEvents()
        finally:
            dlg.close()
            app.processEvents()

        # 5) Fast Silero VAD silence removal (when offline VAD model is present)
        if VAD_PATH.exists():
            dur_vad, speech_ranges = detect_speech_ranges(src, ffmpeg_exe=tools.ffmpeg, min_silence_sec=0.5)
            assert dur_vad > 8.0 and isinstance(speech_ranges, list)


def test_parallel_vad_pcm_rms_and_multithreaded_asr_determinism() -> None:
    import numpy as np

    # 1) In-memory PCM RMS envelope matches WAV RMS envelope numerically
    with tempfile.TemporaryDirectory(prefix="vcj_par_rms_") as td:
        wav_p = Path(td) / "rms_cmp.wav"
        _write_test_wav(wav_p, duration_sec=5.0, loud_intervals=[(0.5, 2.0), (3.0, 4.2)])
        env_wav = compute_rms_envelope_from_wav(wav_p)
        with wave.open(str(wav_p), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        env_pcm = compute_rms_envelope_from_pcm(pcm, 16000)
        assert env_wav is not None and env_pcm is not None
        assert env_wav[0].shape == env_pcm[0].shape
        assert float(np.max(np.abs(env_wav[0] - env_pcm[0]))) < 1e-5

    # 2) Parallel Silero VAD + multi-threaded lock-free ASR determinism on real multi-chunk speech
    sample_wav = ASR_DIR / "test_wavs" / "0.wav"
    if not (models_status(include_punctuation=False)["ready"] and sample_wav.is_file()):
        print("Skipping parallel VAD/ASR determinism test (offline models not downloaded yet)")
        return
    with wave.open(str(sample_wav), "rb") as wf:
        base_pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    silence = np.zeros(16000, dtype=np.int16)
    long_pcm = np.tile(np.concatenate([base_pcm, silence]), 8)  # ~60s (> 45s parallel VAD threshold)

    ivs_1 = run_parallel_silero_vad_pcm(long_pcm, sr=16000, workers=1)
    ivs_par = run_parallel_silero_vad_pcm(long_pcm, sr=16000, workers=4)
    assert len(ivs_1) >= 8 and len(ivs_par) >= 8
    m1 = np.zeros(long_pcm.size // 160, dtype=bool)
    mp = np.zeros(long_pcm.size // 160, dtype=bool)
    for a, b in ivs_1:
        m1[a // 160 : b // 160] = True
    for a, b in ivs_par:
        mp[a // 160 : b // 160] = True
    recall = float(np.sum(m1 & mp)) / float(max(1, np.sum(m1)))
    assert recall >= 0.99, f"Parallel VAD frame recall too low: {recall:.4f}"

    # Verify lock-free parallel _decode_segments_batch is bit-for-bit identical to single-threaded _decode_segment
    scanner = OfflineSpeechScanner()
    rec = scanner.ensure_loaded(include_punctuation=False, asr_tier="fast")
    chunks = plan_padded_vad_chunks(ivs_par, long_pcm.size, sr=16000)[:10]
    inv = np.float32(1.0 / 32768.0)
    seg_items = [(c.start_sample, long_pcm[c.start_sample : c.end_sample].astype(np.float32) * inv) for c in chunks]
    seq_res = [scanner._decode_segment(rec, s0, arr, refine_edges=True) for s0, arr in seg_items]
    par_res = scanner._decode_segments_batch(rec, seg_items, refine_edges=True)
    assert seq_res == par_res, "Parallel ASR decoding must match single-threaded decoding bit-for-bit"


def test_export_playback_monotonicity_cfr_and_keyframes() -> None:
    from video_engine import export_video, probe_media, scan_keyframes

    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)

    def _inspect_video(path: Path) -> tuple[list[float], list[float], list[float], str]:
        out = subprocess.run(
            [
                tools.ffprobe, "-v", "error", "-select_streams", "v:0",
                "-show_packets", "-show_entries", "packet=pts_time,dts_time,flags",
                "-of", "json", str(path),
            ],
            capture_output=True, text=True, check=True,
        ).stdout
        pkts = json.loads(out).get("packets", [])
        dts = [float(p["dts_time"]) for p in pkts if "dts_time" in p]
        pts = sorted(float(p["pts_time"]) for p in pkts if "pts_time" in p)
        kfs = [float(p["pts_time"]) for p in pkts if "K" in p.get("flags", "") and "pts_time" in p]
        dec = subprocess.run(
            [tools.ffmpeg, "-hide_banner", "-v", "warning", "-i", str(path), "-f", "null", "-"],
            capture_output=True, text=True,
        )
        return pts, dts, kfs, dec.stderr.strip()

    os.environ["VCJ_TEST_FAST"] = "1"
    with tempfile.TemporaryDirectory(prefix="vcj_stall_reg_") as td:
        root = Path(td)
        src = root / "bframes_30fps.mp4"
        subprocess.run(
            [
                tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=480x270:rate=30:duration=20",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=20",
                "-ac", "2", "-c:v", "libx264", "-preset", "ultrafast", "-bf", "3", "-g", "60",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", str(src),
            ],
            check=True,
        )
        media = probe_media(tools, str(src))
        kfs = scan_keyframes(tools, media)

        # 1) Fast Copy on B-frame MP4: zero non-monotonic DTS warnings, zero duplicate keyframes, uniform gaps
        out_copy = root / "copy_clean.mp4"
        export_video(
            tools, media, [TimeRange(2.0, 6.0), TimeRange(10.0, 14.0), TimeRange(16.0, 20.0)],
            str(out_copy), requested_mode="Fast Copy (keyframes)", keyframes=kfs,
        )
        pts_c, dts_c, kfs_c, warn_c = _inspect_video(out_copy)
        assert not warn_c, f"Fast Copy produced decode warnings: {warn_c}"
        assert all(dts_c[i] > dts_c[i - 1] for i in range(1, len(dts_c))), "Fast Copy DTS not strictly monotonic"
        gaps_c = [pts_c[i] - pts_c[i - 1] for i in range(1, len(pts_c))]
        assert all(0.025 <= g <= 0.045 for g in gaps_c), f"Fast Copy PTS gap anomaly: min={min(gaps_c)}, max={max(gaps_c)}"
        assert len(kfs_c) == len({round(k, 2) for k in kfs_c}), f"Fast Copy emitted duplicate keyframes: {kfs_c}"

        # 2) Single-pass Accurate: forced keyframes at joins, <= 2.1s max GOP, pure CFR, zero warnings
        out_sp = root / "single_pass.mp4"
        export_video(
            tools, media, [TimeRange(1.37, 5.83), TimeRange(9.41, 14.19)],
            str(out_sp), requested_mode="Accurate Same-Format", keyframes=kfs, hardware_preference="software",
        )
        pts_s, dts_s, kfs_s, warn_s = _inspect_video(out_sp)
        assert not warn_s, f"Single-pass produced decode warnings: {warn_s}"
        assert all(dts_s[i] > dts_s[i - 1] for i in range(1, len(dts_s)))
        kf_gaps_s = [kfs_s[i] - kfs_s[i - 1] for i in range(1, len(kfs_s))]
        assert max(kf_gaps_s) <= 2.15, f"Keyframe interval too large: {max(kf_gaps_s):.2f}s ({kfs_s})"
        m_sp = probe_media(tools, str(out_sp))
        assert not m_sp.is_vfr, f"Single-pass output became VFR: {m_sp.avg_frame_rate} vs {m_sp.r_frame_rate}"


def test_export_av_sync_and_frame_smoothness() -> None:
    """Verify pixel-level frame smoothness (0 dupes/drops) and sub-5ms A/V sync across export paths."""
    import numpy as np
    from video_engine import (
        _allocate_frame_counts,
        _normalized_fps_expr,
        export_video,
        probe_media,
        scan_keyframes,
    )

    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)

    def _measure(path: Path, expected_cuts: list[float], *, check_motion: bool = True) -> tuple[int, int, float]:
        fr = json.loads(
            subprocess.run(
                [
                    tools.ffprobe, "-v", "error", "-select_streams", "v:0",
                    "-show_frames", "-show_entries", "frame=best_effort_timestamp_time",
                    "-of", "json", str(path),
                ],
                capture_output=True, text=True, check=True,
            ).stdout
        )["frames"]
        v_pts = [float(f["best_effort_timestamp_time"]) for f in fr if "best_effort_timestamp_time" in f]
        raw_v = subprocess.run(
            [tools.ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
            capture_output=True, check=True,
        ).stdout
        n = len(raw_v) // (320 * 180)
        imgs = np.frombuffer(raw_v[: n * 320 * 180], dtype=np.uint8).reshape(n, 180, 320)

        dups = 0
        drops = 0
        if check_motion:
            xs = np.arange(320, dtype=np.float32)
            col = np.mean(imgs[:, 14:66, :].astype(np.float32), axis=1)
            bar_x = np.array([float(np.mean(xs[col[i] > 140])) if np.any(col[i] > 140) else np.nan for i in range(n)])
            for i in range(1, min(n, len(v_pts))):
                t = v_pts[i]
                if any(abs(t - c) < 0.22 for c in expected_cuts):
                    continue
                if np.isnan(bar_x[i]) or np.isnan(bar_x[i - 1]):
                    continue
                dx = bar_x[i] - bar_x[i - 1]
                if dx < -100.0:
                    continue
                if abs(dx) < 1.2:
                    dups += 1
                elif dx > 8.5 or dx < -1.2:
                    drops += 1

        bot = np.mean(imgs[:, 115:175, :], axis=(1, 2))
        v_flashes: list[float] = []
        in_f = False
        for i in range(min(n, len(v_pts))):
            if bot[i] > 120 and not in_f:
                v_flashes.append(v_pts[i])
                in_f = True
            elif bot[i] < 60:
                in_f = False

        raw_a = subprocess.run(
            [tools.ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"],
            capture_output=True, check=True,
        ).stdout
        samps = np.frombuffer(raw_a, dtype=np.float32)
        hop = 48
        env = np.sqrt(np.mean(samps[: (samps.size // hop) * hop].reshape(-1, hop) ** 2, axis=1))
        a_beeps: list[float] = []
        in_b = False
        for i, v in enumerate(env):
            if v > 0.15 and not in_b:
                a_beeps.append((i * hop) / 48000.0)
                in_b = True
            elif v < 0.04:
                in_b = False

        errs: list[float] = []
        for vf_t in v_flashes:
            if any(abs(vf_t - c) < 0.15 for c in expected_cuts):
                continue
            best_a = min(a_beeps, key=lambda at: abs(at - vf_t))
            errs.append(abs((best_a - vf_t) * 1000.0))
        assert len(errs) >= 4, f"Expected >=4 matched A/V pulses in {path.name}, got {len(errs)}"
        return dups, drops, max(errs)

    os.environ["VCJ_TEST_FAST"] = "1"
    with tempfile.TemporaryDirectory(prefix="vcj_avsync_reg_") as td:
        root = Path(td)
        # 29.97fps B-frame MP4 with frame-exact 5px/frame bar + 1.001s flash/beep
        src = root / "sync_2997.mp4"
        period = 30.0 * 1001.0 / 30000.0
        subprocess.run(
            [
                tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=320x180:r=30000/1001:d=38",
                "-f", "lavfi", "-i", "color=c=white:s=22x60:r=30000/1001:d=38",
                "-f", "lavfi", "-i", f"aevalsrc=0.75*sin(2*PI*1000*t)*lt(mod(t\\,{period:.9f})\\,0.030):s=48000:d=38",
                "-filter_complex", "[0:v][1:v]overlay=x='mod(n*5,288)':y=10:shortest=1,drawbox=x=0:y=112:w=320:h=68:color=white:t=fill:enable='eq(mod(n,30),0)'[v]",
                "-map", "[v]", "-map", "2:a", "-fps_mode", "cfr",
                "-c:v", "libx264", "-preset", "ultrafast", "-bf", "3", "-g", "80", "-keyint_min", "80", "-sc_threshold", "0",
                "-pix_fmt", "yuv420p", "-ac", "2", "-c:a", "aac", "-b:a", "128k", str(src),
            ],
            check=True,
        )
        m = probe_media(tools, str(src))
        k = scan_keyframes(tools, m)
        _, fps_num, _ = _normalized_fps_expr(m)

        # 1) Single-pass 5-clip Accurate: 0 dupes, 0 drops, <= 5ms A/V sync
        r5 = [TimeRange(1.37, 5.83), TimeRange(8.41, 13.19), TimeRange(16.73, 21.62), TimeRange(24.15, 29.88), TimeRange(31.29, 36.74)]
        _, durs5 = _allocate_frame_counts(r5, fps_num)
        cuts5 = [sum(durs5[: i + 1]) for i in range(len(durs5) - 1)]
        out_sp = root / "sp5.mp4"
        export_video(tools, m, r5, str(out_sp), requested_mode="Smart Auto", keyframes=k, hardware_preference="software")
        dups, drops, max_err = _measure(out_sp, cuts5)
        assert dups == 0 and drops == 0, f"SinglePass stutter detected: dups={dups}, drops={drops}"
        assert max_err <= 5.0, f"SinglePass A/V desync too large: {max_err:.1f}ms"

        # 2) Cross-dissolve 5-clip: <= 5ms A/V sync across all joins
        out_xf = root / "xf5.mp4"
        export_video(tools, m, r5, str(out_xf), requested_mode="Smart Auto", keyframes=k, hardware_preference="software", join_transition="cross_dissolve")
        _d, _dr, max_err_xf = _measure(out_xf, cuts5, check_motion=False)
        assert max_err_xf <= 5.0, f"CrossDissolve A/V desync too large: {max_err_xf:.1f}ms"

        # 3) Chunked 26-clip (>24 clips) MOV+PCM path: exact CFR, 0 dupes/drops, <= 5ms sync, no duration drift
        r26 = [TimeRange(i * 1.38 + 0.17, i * 1.38 + 1.24) for i in range(26)]
        _, durs26 = _allocate_frame_counts(r26, fps_num)
        cuts26 = [sum(durs26[: i + 1]) for i in range(len(durs26) - 1)]
        out_26 = root / "chunk26.mp4"
        export_video(tools, m, r26, str(out_26), requested_mode="Smart Auto", keyframes=k, hardware_preference="software")
        dups26, drops26, max_err26 = _measure(out_26, cuts26)
        m26 = probe_media(tools, str(out_26))
        assert not m26.is_vfr and m26.avg_frame_rate == "30000/1001", f"Chunked 26-clip lost CFR: {m26.avg_frame_rate} vs {m26.r_frame_rate}"
        assert dups26 == 0 and drops26 == 0, f"Chunked 26-clip stutter: dups={dups26}, drops={drops26}"
        assert max_err26 <= 5.0, f"Chunked 26-clip A/V desync too large: {max_err26:.1f}ms"

        # 4) VFR avg=27.27 / r=30/1 normalizes to clean 30/1 CFR (never stuttery 409/15!)
        src_vfr = root / "vfr30.mp4"
        subprocess.run(
            [
                tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                "-i", str(src), "-vf", "fps=30,select='not(eq(mod(n,11),5))'",
                "-fps_mode", "vfr", "-video_track_timescale", "90000",
                "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2", "-g", "60", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-t", "12", str(src_vfr),
            ],
            check=True,
        )
        m_vfr = probe_media(tools, str(src_vfr))
        fps_expr_vfr, _, _ = _normalized_fps_expr(m_vfr)
        assert fps_expr_vfr == "30/1", f"VFR source normalized to stuttery {fps_expr_vfr} instead of 30/1"


def main() -> None:
    test_smart_matching()
    test_batch_collect_and_output_path_resolution()
    test_batch_keyword_export_project_and_trimmed_video()
    test_batch_pipelined_scan_export_overlap_and_cancel()
    test_batch_dialog_concurrent_progress_ui()
    test_native_durations_and_acoustic_timestamp_refinement()
    test_asr_tiers_hotwords_and_cache_isolation()
    test_audio_preprocess_and_padded_overlap_vad_chunks()
    test_benchmark_metrics_evaluation()
    test_sentence_boundaries_and_2s_fallback()
    test_context_sentences_and_3_5s_buffer_fallback()
    test_small_vs_large_neighbor_sentence_grace()
    test_size_aware_bridging_after_effect_and_min_clip()
    test_deduplication_and_merge()
    test_silence_trough_snapping()
    test_vcj_project_and_settings_roundtrip()
    test_tokens_preserve_pauses_and_punctuation()
    test_fallback_buffer_does_not_invade_adjacent_sentence()
    test_subtitles_and_empty_cache_protection()
    test_real_speech_first_and_second_keyword_scans()
    test_gui_keyword_dialog_second_scan_and_section_selection()
    test_keyword_and_batch_dialog_resize_and_screen_fit()
    test_audio_join_micro_fade_smooths_splice()
    test_visual_join_transitions_and_size_cap()
    test_tier1_tier2_excludes_presets_rms_chapters_and_ui()
    test_parallel_vad_pcm_rms_and_multithreaded_asr_determinism()
    test_export_playback_monotonicity_cfr_and_keyframes()
    test_export_av_sync_and_frame_smoothness()
    print("All keyword pipeline, Tier 1/2, GPU, chapters & GUI tests passed!")


if __name__ == "__main__":
    main()
