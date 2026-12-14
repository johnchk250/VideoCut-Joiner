from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import tempfile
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
    KeywordPresetSettings,
    WordItem,
    _speech_cache_path,
    build_audio_extract_cmd,
    find_keyword_matches,
    format_hotwords_text,
    load_speech_cache,
    merge_overlapped_words,
    models_status,
    parse_queries,
    parse_srt_or_vtt_words,
    plan_padded_vad_chunks,
    refine_word_timestamps_with_audio,
    save_speech_cache,
    smart_match_word,
    tokens_to_words,
)
from premium_state import ProjectState
from sentence_segmenter import (
    SentenceClip,
    align_punctuation_to_words,
    build_sentence_clips,
    merge_range_metadata,
    range_meta_key,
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
        fallback_buffer_sec=2.0,
        pause_boundary_sec=0.70,
        silence_snap_ms=0,
    )
    clips = build_sentence_clips(words, duration=20.0, settings=cfg)
    assert len(clips) == 1
    assert clips[0].start >= 9.2 - 1e-3, f"Left fallback invaded previous word: {clips[0]}"
    assert clips[0].end <= 11.6 + 1e-3, f"Right fallback invaded next word: {clips[0]}"


def test_subtitles_and_empty_cache_protection() -> None:
    srt = (
        "1\n00:00:02,000 --> 00:00:04,500\n<i>Welcome to Delhi University today.</i>\n\n"
        "2\n00:00:10,000 --> 00:00:12,000\n{\\an8}Nothing matching here.\n\n"
        "3\n00:00:18,000 --> 00:00:21,000\nThe university campus looks great!\n"
    )
    dur, words = parse_srt_or_vtt_words(srt)
    assert dur >= 21.0 and len(words) >= 10
    cfg = KeywordPresetSettings(keywords=["delhi", "university"], use_punctuation=True, silence_snap_ms=0)
    clips = build_sentence_clips(words, duration=30.0, settings=cfg)
    assert len(clips) == 2, clips
    assert set(clips[0].keywords) == {"delhi", "university"}
    assert clips[1].keywords == ("university",)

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
        # 1st scan: "phoebe" (fresh transcription — proves vad.pop() fix!)
        cfg1 = KeywordPresetSettings(keywords=["phoebe"], source_mode="speech", silence_snap_ms=150)
        res1 = run_keyword_video_scan(mp4, cfg1, ffmpeg_exe=tools.ffmpeg, save_project=False)
        assert res1.words_count >= 18, f"Expected >=18 words decoded, got {res1.words_count}"
        assert res1.from_cache is False
        assert len(res1.clips) == 1, res1
        assert "phoebe" in res1.clips[0].sentence_text.lower()
        assert res1.clips[0].end < 5.4, f"1st sentence should end before 2nd sentence: {res1.clips[0]}"

        # 2nd scan: DIFFERENT keyword "portrait" -> must hit cache and find 2nd sentence cleanly!
        cfg2 = KeywordPresetSettings(keywords=["portrait"], source_mode="speech", silence_snap_ms=150)
        res2 = run_keyword_video_scan(mp4, cfg2, ffmpeg_exe=tools.ffmpeg, save_project=False)
        assert res2.from_cache is True, "2nd scan should hit speech cache"
        assert res2.words_count == res1.words_count
        assert len(res2.clips) == 1, res2
        assert "portrait" in res2.clips[0].sentence_text.lower()
        assert res2.clips[0].start >= 4.4, f"2nd sentence should start after 1st sentence: {res2.clips[0]}"

        # 3rd scan: non-existent keyword -> 0 clips, still reports full indexed word count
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


def main() -> None:
    test_smart_matching()
    test_batch_collect_and_output_path_resolution()
    test_batch_keyword_export_project_and_trimmed_video()
    test_native_durations_and_acoustic_timestamp_refinement()
    test_asr_tiers_hotwords_and_cache_isolation()
    test_audio_preprocess_and_padded_overlap_vad_chunks()
    test_benchmark_metrics_evaluation()
    test_sentence_boundaries_and_2s_fallback()
    test_deduplication_and_merge()
    test_silence_trough_snapping()
    test_vcj_project_and_settings_roundtrip()
    test_tokens_preserve_pauses_and_punctuation()
    test_fallback_buffer_does_not_invade_adjacent_sentence()
    test_subtitles_and_empty_cache_protection()
    test_real_speech_first_and_second_keyword_scans()
    test_gui_keyword_dialog_second_scan_and_section_selection()
    print("All keyword pipeline, real ASR 1st/2nd scan, subtitle & GUI section-selection tests passed!")


if __name__ == "__main__":
    main()
