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
    KeywordPresetSettings,
    OfflineSpeechScanner,
    WordItem,
    extract_mono_wav,
    find_keyword_matches,
    parse_queries,
)
from premium_state import EditDecisionList, ExportSettings, ProjectState
from sentence_segmenter import (
    OfflinePunctuator,
    SentenceClip,
    build_sentence_clips,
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
    meta = {range_meta_key(clip.start, clip.end): clip.metadata_entry() for clip in clips}
    return ProjectState(
        source=vp,
        output=out,
        edl=edl,
        export=ExportSettings(mode=export_mode, hardware_preference="auto", deep_validation=False),
        position=clips[0].start if clips else 0.0,
        zoom_seconds=120.0,
        range_meta=meta,
    )


def run_keyword_video_scan(
    video_path: str | Path,
    settings: KeywordPresetSettings,
    ffmpeg_exe: Optional[str] = None,
    cancel: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    scanner: Optional[OfflineSpeechScanner] = None,
    punctuator: Optional[OfflinePunctuator] = None,
) -> KeywordScanResult:
    """Run full offline keyword scan + natural sentence segmentation + optional silence snapping."""
    vp = Path(video_path).resolve()
    if not vp.is_file():
        raise FileNotFoundError(f"Video file not found: {vp}")
    if not settings.keywords:
        raise ValueError("Enter at least one keyword to search for.")

    sc = scanner or _SHARED_SCANNER
    pu = punctuator or _SHARED_PUNCTUATOR

    with tempfile.TemporaryDirectory(prefix="vcj_kw_scan_") as td:
        wav_path = Path(td) / "audio_16k.wav"
        duration, words, from_cache = sc.transcribe_words(
            vp,
            ffmpeg_exe=ffmpeg_exe,
            include_punctuation=settings.use_punctuation,
            cancel=cancel,
            progress_cb=progress_cb,
            wav_dest=wav_path,
        )
        if cancel and cancel.is_set():
            raise InterruptedError("Keyword scan cancelled.")

        if progress_cb:
            progress_cb(0.84, "Matching keywords...")
        matches = find_keyword_matches(words, settings.keywords, smart=settings.smart_match)

        # If word timestamps came from cache and silence snapping is enabled, extract WAV only when hits exist.
        snap_wav: Optional[Path] = None
        if matches and settings.silence_snap_ms > 0:
            if wav_path.exists():
                snap_wav = wav_path
            else:
                if progress_cb:
                    progress_cb(0.87, "Extracting audio for clean silence-trough snapping...")
                try:
                    extract_mono_wav(vp, wav_path, ffmpeg_exe=ffmpeg_exe, cancel=cancel)
                    snap_wav = wav_path
                except InterruptedError:
                    raise
                except Exception:
                    snap_wav = None

        if matches and settings.use_punctuation and progress_cb:
            progress_cb(0.92, "Restoring punctuation & resolving sentence boundaries...")

        punct_fn = (
            (lambda text: pu.restore(text, cancel=cancel, progress_cb=None))
            if settings.use_punctuation
            else None
        )
        clips = build_sentence_clips(
            words=words,
            duration=duration,
            settings=settings,
            matches=matches,
            punctuate_fn=punct_fn,
            wav_path=snap_wav,
        )

        saved_project: Optional[str] = None
        if clips and settings.auto_save_project:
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
            res = run_keyword_video_scan(vp, settings, ffmpeg_exe=tools.ffmpeg, progress_cb=_prog)
            sys.stdout.write("\n")
            if not res.clips:
                print("  -> No matching keywords found.\n")
                continue
            print(f"  -> {len(res.clips)} clip(s) saved to: {res.project_path}")
            for i, clip in enumerate(res.clips, 1):
                kw_str = ", ".join(clip.keywords)
                print(f"     {i:2d}. {format_time(clip.start)} -> {format_time(clip.end)}  [{kw_str}]  {clip.sentence_text}")
            if args.export:
                from video_engine import export_video, scan_keyframes

                media = probe_media(tools, str(vp))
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
