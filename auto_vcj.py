#!/usr/bin/env python3
"""Batch & shared orchestration for Keyword Auto-Cut -> VideoCut Joiner (.vcj.json)."""
from __future__ import annotations

import argparse
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from keyword_scanner import (
    ASR_MODELS,
    KeywordPresetSettings,
    OfflineSpeechScanner,
    SubtitleSource,
    WordItem,
    extract_subtitle_words,
    find_keyword_matches,
    get_asr_model_spec,
    is_audio_non_english,
    list_subtitle_sources,
    parse_queries,
    preferred_english_audio_stream,
)
from premium_state import EditDecisionList, ExportSettings, ProjectState
from sentence_segmenter import (
    OfflinePunctuator,
    SentenceClip,
    build_sentence_clips,
    merge_range_metadata,
    range_meta_key,
)
from video_engine import FFmpegTools, TimeRange, format_time, probe_media


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".mts", ".wmv", ".flv"}

_SHARED_SCANNER = OfflineSpeechScanner()
_SHARED_PUNCTUATOR = OfflinePunctuator()


@dataclass(frozen=True)
class KeywordScanResult:
    source_path: str
    duration: float
    words_count: int
    raw_matches_count: int
    clips: tuple[SentenceClip, ...]
    from_cache: bool
    project_path: Optional[str] = None
    source_used: str = "speech"
    source_label: str = "Offline English Speech AI"
    keywords_searched: tuple[str, ...] = ()
    words: tuple[WordItem, ...] = ()


def default_keyword_project_path(video_path: str | Path) -> Path:
    vp = Path(video_path)
    return vp.with_name(f"{vp.stem}_keywords.vcj.json")


def default_keyword_output_path(video_path: str | Path) -> Path:
    vp = Path(video_path)
    return vp.with_name(f"{vp.stem}_keywords_cut{vp.suffix or '.mp4'}")


def build_project_from_clips(
    video_path: str | Path,
    clips: Sequence[SentenceClip],
    duration: float,
    output_path: Optional[str | Path] = None,
    export_mode: str = "Smart Auto",
) -> ProjectState:
    vp = str(Path(video_path).resolve())
    out = str(Path(output_path).resolve()) if output_path else str(default_keyword_output_path(video_path))
    ranges = [clip.time_range for clip in clips]
    edl = EditDecisionList(remove_marked=False).with_ranges(ranges, duration)
    meta = merge_range_metadata(edl.ranges, existing_meta=None, new_clips=clips)
    return ProjectState(
        source=vp,
        output=out,
        edl=edl,
        export=ExportSettings(mode=export_mode, hardware_preference="auto", deep_validation=False),
        position=edl.ranges[0].start if edl.ranges else 0.0,
        zoom_seconds=120.0,
        range_meta=meta,
    )


def _resolve_scan_source(
    video_path: Path,
    source_mode: str,
    media_info: object = None,
    ffprobe_exe: Optional[str] = None,
) -> tuple[str, Optional[SubtitleSource]]:
    mode = (source_mode or "auto").strip()
    subs = list_subtitle_sources(video_path, media_info=media_info, ffprobe_exe=ffprobe_exe)

    if mode.startswith(("sub:", "subfile:")):
        for s in subs:
            if s.spec == mode:
                return ("subtitles", s)
        if subs:
            return ("subtitles", subs[0])
        raise RuntimeError("The selected subtitle track is not available for this video.")

    if mode == "subtitles":
        if not subs:
            raise RuntimeError("No embedded text subtitles or sidecar .srt/.vtt files were found for this video.")
        return ("subtitles", subs[0])

    if mode == "auto":
        has_audio = getattr(media_info, "has_audio", True) if media_info is not None else True
        if not has_audio and subs:
            return ("subtitles", subs[0])
        if media_info is not None and is_audio_non_english(media_info):
            eng_sub = next((s for s in subs if s.is_english), None)
            if eng_sub is not None:
                return ("subtitles", eng_sub)

    return ("speech", None)


def run_keyword_video_scan(
    video_path: str | Path,
    settings: KeywordPresetSettings,
    ffmpeg_exe: Optional[str] = None,
    cancel: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    scanner: Optional[OfflineSpeechScanner] = None,
    punctuator: Optional[OfflinePunctuator] = None,
    *,
    save_project: Optional[bool] = None,
    force_rescan: bool = False,
    media_info: object = None,
    ffprobe_exe: Optional[str] = None,
) -> KeywordScanResult:
    """Run full offline keyword scan + natural sentence segmentation + optional silence snapping."""
    if cancel and cancel.is_set():
        raise InterruptedError("Keyword scan cancelled.")

    vp = Path(video_path).resolve()
    if not vp.is_file():
        raise FileNotFoundError(f"Video file not found: {vp}")
    if not settings.keywords:
        raise ValueError("Enter at least one keyword to search for.")

    sc = scanner or _SHARED_SCANNER
    pu = punctuator or _SHARED_PUNCTUATOR
    duration_hint = float(getattr(media_info, "duration", 0.0) or 0.0) if media_info is not None else 0.0
    audio_stream_idx = preferred_english_audio_stream(media_info) if media_info is not None else None

    resolved_kind, sub_source = _resolve_scan_source(
        vp,
        settings.source_mode,
        media_info=media_info,
        ffprobe_exe=ffprobe_exe,
    )

    with tempfile.TemporaryDirectory(prefix="vcj_kw_scan_") as td:
        wav_path = Path(td) / "audio_16k.wav"
        from_cache = False

        if resolved_kind == "subtitles" and sub_source is not None:
            if progress_cb:
                progress_cb(0.20, f"Reading {sub_source.label}...")
            duration, words = extract_subtitle_words(
                vp,
                sub_source,
                ffmpeg_exe=ffmpeg_exe,
                cancel=cancel,
                duration_hint=duration_hint,
            )
            source_used = "subtitles"
            source_label = sub_source.label
            if progress_cb:
                progress_cb(0.75, f"Indexed {len(words):,} words from {sub_source.label}")
        else:
            asr_spec = get_asr_model_spec(settings.asr_model_tier)
            duration, words, from_cache = sc.transcribe_words(
                vp,
                ffmpeg_exe=ffmpeg_exe,
                include_punctuation=settings.use_punctuation,
                cancel=cancel,
                progress_cb=progress_cb,
                wav_dest=wav_path,
                force_rescan=force_rescan,
                audio_stream_index=audio_stream_idx,
                asr_tier=asr_spec.tier,
                hotwords=settings.keywords if asr_spec.supports_hotwords else None,
                hotword_boost=settings.hotword_boost,
                preprocess_audio=settings.preprocess_audio,
            )
            source_used = "speech"
            source_label = f"Offline Speech AI ({asr_spec.tier})"

        if duration_hint > 0:
            duration = duration_hint

        if cancel and cancel.is_set():
            raise InterruptedError("Keyword scan cancelled.")

        if progress_cb:
            progress_cb(0.84, "Matching keywords...")
        matches = find_keyword_matches(words, settings.keywords, smart=settings.smart_match)

        punct_fn: Optional[Callable[[str], Optional[str]]] = None
        if matches and settings.use_punctuation:
            if progress_cb:
                progress_cb(0.88, "Preparing sentence boundary analysis...")
            # Only load punctuation model if needed; reports download progress if not cached yet.
            def _punct_progress(frac: float, msg: str) -> None:
                if progress_cb:
                    progress_cb(0.88 + 0.04 * max(0.0, min(1.0, frac)), msg)

            def _restore(text: str) -> Optional[str]:
                return pu.restore(text, cancel=cancel, progress_cb=_punct_progress)

            punct_fn = _restore

        if matches and progress_cb:
            if settings.silence_snap_ms > 0:
                progress_cb(0.93, "Resolving sentence boundaries & snapping quiet edges...")
            else:
                progress_cb(0.93, "Resolving natural sentence boundaries...")

        has_audio = getattr(media_info, "has_audio", True) if media_info is not None else True
        snap_wav = wav_path if wav_path.exists() else None
        snap_video = vp if (snap_wav is None and has_audio and settings.silence_snap_ms > 0) else None

        clips = build_sentence_clips(
            words=words,
            duration=duration,
            settings=settings,
            matches=matches,
            punctuate_fn=punct_fn,
            wav_path=snap_wav,
            video_path=snap_video,
            ffmpeg_exe=ffmpeg_exe,
            audio_stream_index=audio_stream_idx,
            cancel=cancel,
        )

        if cancel and cancel.is_set():
            raise InterruptedError("Keyword scan cancelled.")

        should_save = settings.auto_save_project if save_project is None else bool(save_project)
        saved_project: Optional[str] = None
        if clips and should_save:
            proj_path = default_keyword_project_path(vp)
            project = build_project_from_clips(vp, clips, duration)
            project.save(proj_path)
            saved_project = str(proj_path)

        if progress_cb:
            progress_cb(1.0, f"Found {len(clips)} sentence clip(s) from {len(matches)} match(es)")

        return KeywordScanResult(
            source_path=str(vp),
            duration=duration,
            words_count=len(words),
            raw_matches_count=len(matches),
            clips=tuple(clips),
            from_cache=from_cache,
            project_path=saved_project,
            source_used=source_used,
            source_label=source_label,
            keywords_searched=tuple(settings.keywords),
            words=tuple(words),
        )


def _iter_videos(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    return []


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch-scan English videos for fixed keywords and generate VideoCut Joiner (.vcj.json) projects."
    )
    parser.add_argument("target", help="Path to a video file or a folder containing videos")
    parser.add_argument(
        "-k",
        "--keywords",
        default="",
        help="Comma-separated keywords (defaults to your saved VideoCut Joiner keyword preset)",
    )
    parser.add_argument(
        "--exact",
        action="store_true",
        help="Use strict exact word matching instead of Smart Match",
    )
    parser.add_argument(
        "--no-punct",
        action="store_true",
        help="Disable offline punctuation restoration (use pause boundaries only)",
    )
    parser.add_argument(
        "--buffer",
        type=float,
        default=None,
        help="Fallback buffer in seconds when no words precede/follow a keyword (default: 2.0)",
    )
    parser.add_argument(
        "--no-snap",
        action="store_true",
        help="Disable silence-trough audio edge snapping",
    )
    parser.add_argument(
        "--model",
        choices=sorted(ASR_MODELS.keys()),
        default=None,
        help="Offline ASR quality tier: fast (Parakeet 110M), accurate (Parakeet TDT 0.6B), or hotwords (Zipformer boosted)",
    )
    parser.add_argument(
        "--hotword-boost",
        type=float,
        default=None,
        help="Hotword boosting score (0.5-6.0) when using --model hotwords (default: 2.0)",
    )
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Disable FFmpeg speech normalization/high-pass audio preprocessing before VAD",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Also export the trimmed keep-mode video immediately using FFmpeg Smart Auto",
    )
    args = parser.parse_args(argv)

    settings = KeywordPresetSettings.load()
    if args.keywords.strip():
        settings.keywords = parse_queries(args.keywords)
    if not settings.keywords:
        print("Error: No keywords provided and no saved preset found. Pass --keywords \"word1, word2\".", file=sys.stderr)
        return 2
    if args.exact:
        settings.smart_match = False
    if args.no_punct:
        settings.use_punctuation = False
    if args.buffer is not None:
        settings.fallback_buffer_sec = max(0.0, float(args.buffer))
    if args.no_snap:
        settings.silence_snap_ms = 0
    if args.model:
        settings.asr_model_tier = args.model
    if args.hotword_boost is not None:
        settings.hotword_boost = max(0.5, min(6.0, float(args.hotword_boost)))
    if args.no_preprocess:
        settings.preprocess_audio = False
    settings.auto_save_project = True

    videos = _iter_videos(Path(args.target))
    if not videos:
        print(f"No video files found at: {args.target}", file=sys.stderr)
        return 1

    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)
    print(f"Keywords ({'Smart Match' if settings.smart_match else 'Exact'}): {', '.join(settings.keywords)}")
    print(f"Scanning {len(videos)} video(s)...\n")

    for index, vp in enumerate(videos, 1):
        print(f"[{index}/{len(videos)}] {vp.name}")

        def _prog(frac: float, msg: str) -> None:
            sys.stdout.write(f"\r  {int(frac * 100):3d}% | {msg:<70}")
            sys.stdout.flush()

        try:
            media = probe_media(tools, str(vp))
            res = run_keyword_video_scan(
                vp,
                settings,
                ffmpeg_exe=tools.ffmpeg,
                ffprobe_exe=tools.ffprobe,
                progress_cb=_prog,
                media_info=media,
            )
            sys.stdout.write("\n")
            if not res.clips:
                print(f"  -> No matching keywords found ({res.words_count} words via {res.source_label}).\n")
                continue
            print(f"  -> {len(res.clips)} clip(s) via {res.source_label}, saved to: {res.project_path}")
            for i, clip in enumerate(res.clips, 1):
                kw_str = ", ".join(clip.keywords)
                print(f"     {i:2d}. {format_time(clip.start)} -> {format_time(clip.end)}  [{kw_str}]  {clip.sentence_text}")
            if args.export:
                from video_engine import export_video, scan_keyframes

                keyframes = scan_keyframes(tools, media)
                out_path = default_keyword_output_path(vp)
                export_video(
                    tools,
                    media,
                    [c.time_range for c in res.clips],
                    str(out_path),
                    requested_mode="Smart Auto",
                    keyframes=keyframes,
                )
                print(f"  -> Exported video: {out_path}")
            print()
        except Exception as exc:
            sys.stdout.write("\n")
            print(f"  -> ERROR: {exc}\n", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
