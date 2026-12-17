from __future__ import annotations

import bisect
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import functools
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable, Sequence


class VideoEngineError(RuntimeError):
    pass


ProgressCallback = Callable[[float, str], None]
LogCallback = Callable[[str], None]

DEFAULT_AUDIO_JOIN_FADE_MS = 80
JOIN_TRANSITIONS = ("clean", "dip_black", "cross_dissolve")
DEFAULT_JOIN_TRANSITION = "clean"
DEFAULT_DIP_FADE_SEC = 0.28
DEFAULT_XFADE_SEC = 0.35


def normalize_join_transition(value: str | None) -> str:
    key = str(value or DEFAULT_JOIN_TRANSITION).strip().lower().replace("-", "_").replace(" ", "_")
    if key in {"dip_black", "dip", "dip_to_black", "soft_dip_to_black", "fade_black"}:
        return "dip_black"
    if key in {"cross_dissolve", "dissolve", "xfade", "crossfade"}:
        return "cross_dissolve"
    return "clean"


def cross_dissolve_overlaps(ranges: Sequence["TimeRange"], fade_sec: float = DEFAULT_XFADE_SEC) -> list[float]:
    if len(ranges) < 2 or fade_sec <= 0.0:
        return []
    overlaps: list[float] = []
    for idx in range(len(ranges) - 1):
        d = min(float(fade_sec), ranges[idx].duration * 0.30, ranges[idx + 1].duration * 0.30)
        overlaps.append(round(d, 4) if d >= 0.05 else 0.0)
    return overlaps


def planned_output_duration(ranges: Sequence["TimeRange"], join_transition: str = DEFAULT_JOIN_TRANSITION) -> float:
    base = sum(item.duration for item in ranges)
    if normalize_join_transition(join_transition) == "cross_dissolve" and len(ranges) > 1:
        return max(0.0, base - sum(cross_dissolve_overlaps(ranges)))
    return base


def _subprocess_options() -> dict:
    """Run FFmpeg/FFprobe without flashing console windows on Windows."""
    if os.name != "nt":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": startupinfo,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }


@dataclass(frozen=True, order=True)
class TimeRange:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def clamped(self, duration: float) -> "TimeRange":
        start = min(max(0.0, float(self.start)), duration)
        end = min(max(0.0, float(self.end)), duration)
        if end < start:
            start, end = end, start
        return TimeRange(start, end)


@dataclass(frozen=True)
class StreamInfo:
    index: int
    codec_type: str
    codec_name: str
    start_time: float = 0.0
    codec_long_name: str = ""
    language: str = ""
    title: str = ""
    disposition_default: bool = False
    bit_rate: int = 0
    sample_rate: int = 0
    channels: int = 0
    channel_layout: str = ""


@dataclass
class MediaInfo:
    path: str
    duration: float
    format_name: str
    format_long_name: str
    start_time: float
    size: int
    video_index: int
    video_codec: str
    video_codec_long: str
    profile: str
    level: int | None
    width: int
    height: int
    coded_width: int
    coded_height: int
    pix_fmt: str
    bit_rate: int
    avg_frame_rate: str
    r_frame_rate: str
    fps: float
    time_base: str
    field_order: str
    sample_aspect_ratio: str
    display_aspect_ratio: str
    color_range: str
    color_space: str
    color_transfer: str
    color_primaries: str
    has_audio: bool
    audio_index: int | None
    audio_codec: str
    audio_codec_long: str
    audio_bit_rate: int
    sample_rate: int
    channels: int
    channel_layout: str
    streams: tuple[StreamInfo, ...] = ()
    is_vfr: bool = False
    rotation: float = 0.0
    has_b_frames: int = 0

    @property
    def extension(self) -> str:
        return Path(self.path).suffix.lower()

    @property
    def frame_duration(self) -> float:
        return 1.0 / self.fps if self.fps > 0 else 1.0 / 30.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExportResult:
    output_path: str
    requested_mode: str
    used_mode: str
    expected_duration: float
    actual_duration: float
    keyframes: int
    output_size: int
    format_name: str
    format_long_name: str
    video_codec: str
    audio_codec: str
    fallback_reason: str = ""
    validation_mode: str = "full"
    encoder_name: str = ""


@dataclass
class ExportPlan:
    requested_mode: str
    selected_mode: str
    exact_ranges: list[TimeRange]
    working_ranges: list[TimeRange]
    keyframes: list[float]
    description: str
    warnings: list[str]


@dataclass
class FFmpegTools:
    ffmpeg: str
    ffprobe: str

    @staticmethod
    def resolve(base_dir: str | Path | None = None) -> "FFmpegTools":
        root = Path(base_dir or Path(__file__).resolve().parent)

        def find(name: str) -> str | None:
            variants = [name, f"{name}.exe"]
            for folder in (root, root / "ffmpeg" / "bin", root / "bin"):
                for variant in variants:
                    candidate = folder / variant
                    if candidate.is_file():
                        return str(candidate)
            return shutil.which(name) or shutil.which(f"{name}.exe")

        ffmpeg = find("ffmpeg")
        ffprobe = find("ffprobe")
        if not ffmpeg or not ffprobe:
            raise VideoEngineError(
                "FFmpeg and FFprobe were not found. Put ffmpeg.exe and ffprobe.exe "
                "beside the app, in ffmpeg\\bin, or add them to PATH."
            )
        return FFmpegTools(ffmpeg=ffmpeg, ffprobe=ffprobe)


# ----------------------------- time/range helpers -----------------------------

def parse_fraction(value: str | int | float | None, default: float = 0.0) -> float:
    if value in (None, "", "N/A", "0/0"):
        return default
    try:
        text = str(value).replace(":", "/")
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default


def _stream_rotation(video: dict) -> float:
    for side_data in video.get("side_data_list") or []:
        value = side_data.get("rotation")
        if value not in (None, "", "N/A"):
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    tags = video.get("tags") or {}
    try:
        return float(tags.get("rotate", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _normalized_rotation(rotation: float) -> float:
    return (float(rotation) + 180.0) % 360.0 - 180.0


def _display_aspect_ratio(media: MediaInfo) -> float:
    ratio = parse_fraction(media.display_aspect_ratio, 0.0)
    if ratio <= 0:
        sample_aspect = parse_fraction(media.sample_aspect_ratio, 1.0)
        ratio = media.width * sample_aspect / max(media.height, 1)
    rotation = abs(_normalized_rotation(media.rotation))
    if ratio > 0 and (abs(rotation - 90.0) <= 1.0):
        ratio = 1.0 / ratio
    return ratio


def format_time(seconds: float, with_ms: bool = True) -> str:
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    whole = int(seconds % 60)
    milliseconds = int(round((seconds - math.floor(seconds)) * 1000))
    if milliseconds == 1000:
        whole += 1
        milliseconds = 0
    if with_ms:
        return f"{hours:02d}:{minutes:02d}:{whole:02d}.{milliseconds:03d}"
    return f"{hours:02d}:{minutes:02d}:{whole:02d}"


def parse_timecode(text: str) -> float:
    value = text.strip().replace(",", ".")
    if not value:
        raise ValueError("Empty timecode")
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return float(value)
    parts = value.split(":")
    if len(parts) > 3:
        raise ValueError(f"Invalid timecode: {text}")
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"Invalid timecode: {text}") from exc
    while len(numbers) < 3:
        numbers.insert(0, 0.0)
    hours, minutes, seconds = numbers
    if minutes < 0 or seconds < 0 or minutes >= 60 or seconds >= 60:
        raise ValueError(f"Invalid timecode: {text}")
    return hours * 3600 + minutes * 60 + seconds


def normalize_ranges(ranges: Iterable[TimeRange], duration: float, gap_tolerance: float = 0.001) -> list[TimeRange]:
    cleaned = []
    for item in ranges:
        current = item.clamped(duration)
        if current.duration > 1e-6:
            cleaned.append(current)
    cleaned.sort(key=lambda r: (r.start, r.end))
    merged: list[TimeRange] = []
    for current in cleaned:
        if not merged or current.start > merged[-1].end + gap_tolerance:
            merged.append(current)
        else:
            previous = merged[-1]
            merged[-1] = TimeRange(previous.start, max(previous.end, current.end))
    return merged


def complement_ranges(remove_ranges: Iterable[TimeRange], duration: float) -> list[TimeRange]:
    removed = normalize_ranges(remove_ranges, duration)
    keep: list[TimeRange] = []
    cursor = 0.0
    for item in removed:
        if item.start > cursor:
            keep.append(TimeRange(cursor, item.start))
        cursor = max(cursor, item.end)
    if cursor < duration:
        keep.append(TimeRange(cursor, duration))
    return [item for item in keep if item.duration > 1e-6]


def total_duration(ranges: Sequence[TimeRange]) -> float:
    return sum(item.duration for item in ranges)


# ----------------------------- probing/keyframes ------------------------------

def _run_capture(
    command: list[str],
    *,
    cancel_event: threading.Event | None = None,
    label: str = "Media operation",
) -> tuple[str, str]:
    """Run a quiet helper process with cooperative cancellation."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_subprocess_options(),
    )
    while True:
        if cancel_event and cancel_event.is_set():
            process.terminate()
            try:
                process.communicate(timeout=1.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
            raise VideoEngineError("Operation cancelled.")
        try:
            stdout, stderr = process.communicate(timeout=0.15)
            break
        except subprocess.TimeoutExpired:
            continue
    if process.returncode != 0:
        raise VideoEngineError(stderr.strip() or f"{label} failed")
    return stdout, stderr


def _run_json(command: list[str], cancel_event: threading.Event | None = None) -> dict:
    stdout, _stderr = _run_capture(command, cancel_event=cancel_event, label="Media probe")
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise VideoEngineError("FFprobe returned invalid JSON") from exc


def probe_media(
    tools: FFmpegTools,
    path: str,
    cancel_event: threading.Event | None = None,
) -> MediaInfo:
    source = str(Path(path).resolve())
    payload = _run_json([
        tools.ffprobe,
        "-v", "error",
        "-show_streams",
        "-show_format",
        "-of", "json",
        source,
    ], cancel_event)
    streams = payload.get("streams", [])
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if not video:
        raise VideoEngineError("The selected file has no video stream.")
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    fmt = payload.get("format", {})
    duration = parse_fraction(fmt.get("duration"), parse_fraction(video.get("duration"), 0.0))
    if duration <= 0:
        raise VideoEngineError("Could not determine the video duration.")
    fps = parse_fraction(video.get("avg_frame_rate"), parse_fraction(video.get("r_frame_rate"), 30.0))
    if fps <= 0 or fps > 240:
        fps = 30.0
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    if width <= 0 or height <= 0:
        raise VideoEngineError("Could not determine the video dimensions.")
    stream_infos: list[StreamInfo] = []
    for stream in streams:
        tags = stream.get("tags") or {}
        disposition = stream.get("disposition") or {}
        stream_infos.append(StreamInfo(
            index=int(stream.get("index") or 0),
            codec_type=str(stream.get("codec_type") or "unknown"),
            codec_name=str(stream.get("codec_name") or "unknown"),
            start_time=parse_fraction(stream.get("start_time"), 0.0),
            codec_long_name=str(stream.get("codec_long_name") or ""),
            language=str(tags.get("language") or ""),
            title=str(tags.get("title") or ""),
            disposition_default=bool(disposition.get("default")),
            bit_rate=int(stream.get("bit_rate") or 0),
            sample_rate=int(stream.get("sample_rate") or 0),
            channels=int(stream.get("channels") or 0),
            channel_layout=str(stream.get("channel_layout") or ""),
        ))
    avg_rate = str(video.get("avg_frame_rate") or "0/0")
    real_rate = str(video.get("r_frame_rate") or "0/0")
    avg_value = parse_fraction(avg_rate, fps)
    real_value = parse_fraction(real_rate, fps)
    is_vfr = avg_value > 0 and real_value > 0 and abs(avg_value - real_value) / max(avg_value, real_value) > 0.002
    return MediaInfo(
        path=source,
        duration=duration,
        format_name=str(fmt.get("format_name") or ""),
        format_long_name=str(fmt.get("format_long_name") or ""),
        start_time=parse_fraction(fmt.get("start_time"), 0.0),
        size=int(fmt.get("size") or 0),
        video_index=int(video.get("index") or 0),
        video_codec=str(video.get("codec_name") or "unknown"),
        video_codec_long=str(video.get("codec_long_name") or ""),
        profile=str(video.get("profile") or ""),
        level=int(video["level"]) if video.get("level") not in (None, "") else None,
        width=width,
        height=height,
        coded_width=int(video.get("coded_width") or width),
        coded_height=int(video.get("coded_height") or height),
        pix_fmt=str(video.get("pix_fmt") or ""),
        bit_rate=int(video.get("bit_rate") or 0),
        avg_frame_rate=avg_rate,
        r_frame_rate=real_rate,
        fps=fps,
        time_base=str(video.get("time_base") or ""),
        field_order=str(video.get("field_order") or "unknown"),
        sample_aspect_ratio=str(video.get("sample_aspect_ratio") or "1:1"),
        display_aspect_ratio=str(video.get("display_aspect_ratio") or ""),
        color_range=str(video.get("color_range") or ""),
        color_space=str(video.get("color_space") or ""),
        color_transfer=str(video.get("color_transfer") or ""),
        color_primaries=str(video.get("color_primaries") or ""),
        has_audio=audio is not None,
        audio_index=int(audio.get("index")) if audio else None,
        audio_codec=str(audio.get("codec_name") or "") if audio else "",
        audio_codec_long=str(audio.get("codec_long_name") or "") if audio else "",
        audio_bit_rate=int(audio.get("bit_rate") or 0) if audio else 0,
        sample_rate=int(audio.get("sample_rate") or 0) if audio else 0,
        channels=int(audio.get("channels") or 0) if audio else 0,
        channel_layout=str(audio.get("channel_layout") or "") if audio else "",
        streams=tuple(stream_infos),
        is_vfr=is_vfr,
        rotation=_stream_rotation(video),
        has_b_frames=int(video.get("has_b_frames") or 0),
    )


def scan_keyframes(
    tools: FFmpegTools,
    media: MediaInfo,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> list[float]:
    command = [
        tools.ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_packets",
        "-show_entries", "packet=pts_time,dts_time,flags",
        "-of", "compact=p=0:nk=0",
        media.path,
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        **_subprocess_options(),
    )
    result: list[float] = []
    stderr_tail: deque[str] = deque()
    stderr_tail_size = 0
    stderr_tail_limit = 65536

    def drain_stderr() -> None:
        nonlocal stderr_tail_size
        assert process.stderr is not None
        while True:
            chunk = process.stderr.read(8192)
            if not chunk:
                break
            stderr_tail.append(chunk)
            stderr_tail_size += len(chunk)
            while stderr_tail_size > stderr_tail_limit and stderr_tail:
                stderr_tail_size -= len(stderr_tail.popleft())

    stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
    stderr_thread.start()

    def stop_process() -> None:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    assert process.stdout is not None
    try:
        if progress:
            progress(-1.0, "Scanning keyframes…")
        for raw in process.stdout:
            if cancel_event and cancel_event.is_set():
                raise VideoEngineError("Operation cancelled.")
            fields = {}
            for field in raw.rstrip("\r\n").split("|"):
                if "=" in field:
                    name, value = field.split("=", 1)
                    fields[name] = value
            if "K" not in fields.get("flags", ""):
                continue
            value = parse_fraction(fields.get("pts_time"), -1.0)
            if value < 0:
                value = parse_fraction(fields.get("dts_time"), -1.0)
            if value >= 0:
                result.append(value)
    finally:
        stop_process()
        if process.stdout:
            process.stdout.close()
        stderr_thread.join(timeout=2.0)
        if process.stderr:
            process.stderr.close()

    stderr = "".join(stderr_tail)
    return_code = process.returncode
    if return_code != 0:
        raise VideoEngineError(stderr.strip() or "Keyframe scan failed")
    if not result or result[0] > media.frame_duration:
        result.insert(0, 0.0)
    result = sorted(set(round(value, 6) for value in result if value <= media.duration + media.frame_duration))
    if progress:
        progress(1.0, f"Found {len(result)} keyframes")
    return result


def scan_frame_timestamps(
    tools: FFmpegTools,
    media: MediaInfo,
    center: float,
    window: float = 4.0,
    cancel_event: threading.Event | None = None,
) -> list[float]:
    """Return exact decoded frame timestamps near a playhead for VFR-aware stepping."""
    window = max(0.5, float(window))
    start = max(0.0, float(center) - window / 2)
    end = min(media.duration, float(center) + window / 2)
    if end <= start:
        end = min(media.duration, start + window)
    command = [
        tools.ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-read_intervals", f"{start:.6f}%{end:.6f}",
        "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time",
        "-of", "csv=p=0",
        media.path,
    ]
    stdout, _stderr = _run_capture(command, cancel_event=cancel_event, label="Frame timestamp scan")
    values = [
        parse_fraction(line.strip().split(",", 1)[0], -1.0)
        for line in stdout.splitlines()
        if line.strip()
    ]
    return sorted(set(round(value, 6) for value in values if value >= 0))


def step_frame_timestamp(
    tools: FFmpegTools,
    media: MediaInfo,
    position: float,
    direction: int,
    cancel_event: threading.Event | None = None,
) -> float:
    """Find the adjacent real frame timestamp, falling back to nominal FPS."""
    frames = scan_frame_timestamps(tools, media, position, window=4.0, cancel_event=cancel_event)
    tolerance = max(0.0005, media.frame_duration * 0.1)
    if direction < 0:
        candidates = [value for value in frames if value < position - tolerance]
        if candidates:
            return candidates[-1]
    else:
        candidates = [value for value in frames if value > position + tolerance]
        if candidates:
            return candidates[0]
    return min(media.duration, max(0.0, position + (media.frame_duration if direction >= 0 else -media.frame_duration)))


def nearest_keyframe(keyframes: Sequence[float], value: float) -> float:
    if not keyframes:
        return value
    index = bisect.bisect_left(keyframes, value)
    candidates = []
    if index < len(keyframes):
        candidates.append(keyframes[index])
    if index > 0:
        candidates.append(keyframes[index - 1])
    return min(candidates, key=lambda current: abs(current - value))


def next_keyframe(keyframes: Sequence[float], value: float, inclusive: bool = True) -> float | None:
    index = bisect.bisect_left(keyframes, value) if inclusive else bisect.bisect_right(keyframes, value)
    return keyframes[index] if index < len(keyframes) else None


def previous_keyframe(keyframes: Sequence[float], value: float, inclusive: bool = True) -> float | None:
    index = bisect.bisect_right(keyframes, value) - 1 if inclusive else bisect.bisect_left(keyframes, value) - 1
    return keyframes[index] if index >= 0 else None


def is_keyframe_aligned(
    ranges: Sequence[TimeRange], keyframes: Sequence[float], frame_duration: float, duration: float
) -> bool:
    tolerance = max(frame_duration * 0.65, 0.012)
    for item in ranges:
        if abs(nearest_keyframe(keyframes, item.start) - item.start) > tolerance:
            return False
        # The absolute file end is a valid end boundary even without a keyframe.
        if abs(item.end - duration) > tolerance and abs(nearest_keyframe(keyframes, item.end) - item.end) > tolerance:
            return False
    return True


def snap_ranges_to_keyframes(ranges: Sequence[TimeRange], keyframes: Sequence[float], duration: float) -> list[TimeRange]:
    snapped = []
    for item in ranges:
        start = nearest_keyframe(keyframes, item.start)
        end = duration if abs(item.end - duration) <= 0.02 else nearest_keyframe(keyframes, item.end)
        if end <= start:
            after = next_keyframe(keyframes, start, inclusive=False)
            end = after if after is not None else duration
        if end > start:
            snapped.append(TimeRange(start, end))
    return normalize_ranges(snapped, duration)


# ------------------------------- ffmpeg runner --------------------------------

def _quote_concat_path(path: str) -> str:
    return str(Path(path).resolve()).replace("'", "'\\''")


def _run_ffmpeg(
    tools: FFmpegTools,
    args: list[str],
    expected_duration: float,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    label: str,
    stage_start: float = 0.0,
    stage_span: float = 1.0,
) -> None:
    command = [tools.ffmpeg, "-hide_banner", "-nostats", "-progress", "pipe:1"] + args
    if log:
        log("$ " + " ".join(command))
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        **_subprocess_options(),
    )
    output_lines: list[str] = []
    assert process.stdout is not None
    for raw in process.stdout:
        line = raw.strip()
        if cancel_event and cancel_event.is_set():
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
            raise VideoEngineError("Operation cancelled.")
        if not line:
            continue
        if line.startswith("out_time_us="):
            try:
                current = int(line.split("=", 1)[1]) / 1_000_000.0
                ratio = min(max(current / max(expected_duration, 0.001), 0.0), 1.0)
                if progress:
                    progress(stage_start + stage_span * ratio, label)
            except ValueError:
                pass
        elif line.startswith("out_time_ms="):
            try:
                current = int(line.split("=", 1)[1]) / 1_000_000.0
                ratio = min(max(current / max(expected_duration, 0.001), 0.0), 1.0)
                if progress:
                    progress(stage_start + stage_span * ratio, label)
            except ValueError:
                pass
        elif line.startswith("progress="):
            continue
        else:
            output_lines.append(line)
            if log and ("error" in line.lower() or "warning" in line.lower()):
                log(line)
    return_code = process.wait()
    if return_code != 0:
        tail = "\n".join(output_lines[-30:])
        raise VideoEngineError(tail or f"FFmpeg failed while {label}")
    if progress:
        progress(stage_start + stage_span, label)


@functools.lru_cache(maxsize=8)
def _cached_encoder_inventory(ffmpeg_path: str) -> frozenset[str]:
    completed = subprocess.run(
        [ffmpeg_path, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_subprocess_options(),
    )
    encoders: set[str] = set()
    for line in completed.stdout.splitlines():
        match = re.match(r"\s*\S{6}\s+([\w-]+)\s", line)
        if match:
            encoders.add(match.group(1))
    return frozenset(encoders)


def _encoder_inventory(tools: FFmpegTools) -> frozenset[str]:
    """Resolve FFmpeg capabilities once per executable for the app session."""
    return _cached_encoder_inventory(str(Path(tools.ffmpeg).resolve()))


def _source_video_bitrate_bps(media: MediaInfo) -> int:
    """Return the source video bitrate in bps (or estimate from container size) to prevent output bloat."""
    if media.bit_rate and media.bit_rate > 0:
        return int(media.bit_rate)
    if media.size > 0 and media.duration > 0:
        total_bps = int((media.size * 8.0) / media.duration)
        audio_bps = int(media.audio_bit_rate or (128_000 if media.has_audio else 0))
        est = total_bps - audio_bps
        if est > 150_000:
            return est
    return 0


def _vbv_cap_args(media: MediaInfo) -> list[str]:
    """Keep re-encoded video bitrate proportional to source so trimmed files stay compact."""
    src_bps = _source_video_bitrate_bps(media)
    if src_bps <= 0:
        return []
    maxrate = max(500_000, int(src_bps * 1.15))
    bufsize = maxrate * 2
    return ["-maxrate", str(maxrate), "-bufsize", str(bufsize)]


@functools.lru_cache(maxsize=8)
def _cached_working_hw_encoders(ffmpeg_path: str) -> frozenset[str]:
    """Probe which compiled GPU encoders actually initialize on this machine's hardware."""
    inventory = _cached_encoder_inventory(ffmpeg_path)
    candidates = [
        name
        for name in (
            "h264_nvenc", "h264_qsv", "h264_amf",
            "hevc_nvenc", "hevc_qsv", "hevc_amf",
            "av1_nvenc", "av1_qsv", "av1_amf",
        )
        if name in inventory
    ]
    if not candidates:
        return frozenset()

    def _test_one(enc: str) -> str | None:
        try:
            proc = subprocess.run(
                [
                    ffmpeg_path, "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=black:s=256x144:r=24:d=0.1",
                    "-c:v", enc, "-f", "null", "-",
                ],
                capture_output=True,
                timeout=6,
                **_subprocess_options(),
            )
            return enc if proc.returncode == 0 else None
        except Exception:
            return None

    working: set[str] = set()
    with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as pool:
        for res in pool.map(_test_one, candidates):
            if res:
                working.add(res)
    return frozenset(working)


def _working_hw_encoders(tools: FFmpegTools) -> frozenset[str]:
    return _cached_working_hw_encoders(str(Path(tools.ffmpeg).resolve()))


def _hwaccel_decode_args(encoder_name: str, media: MediaInfo) -> list[str]:
    """Return safe hardware-accelerated decode input args on Windows when beneficial."""
    if os.name != "nt" or os.environ.get("VCJ_TEST_FAST") == "1":
        return []
    # Intel QSV is faster with direct multi-core software decode feeding a single QSV encode
    # session than bouncing frames through d3d11va -> RAM -> QSV surfaces.
    if not encoder_name.endswith(("_nvenc", "_amf")):
        return []
    if media.video_codec.lower() not in {"h264", "hevc", "h265", "vp9", "av1", "mpeg2video"}:
        return []
    if media.field_order not in {"progressive", "unknown", ""}:
        return []
    return ["-hwaccel", "d3d11va"]


def _is_hw_encoder(encoder_name: str) -> bool:
    return encoder_name.endswith(("_nvenc", "_qsv", "_amf"))


_STANDARD_CFR_RATES: tuple[tuple[int, int, int], ...] = (
    (24000, 1001, 24000),
    (24, 1, 24000),
    (25, 1, 25000),
    (30000, 1001, 30000),
    (30, 1, 30000),
    (48000, 1001, 48000),
    (48, 1, 48000),
    (50, 1, 50000),
    (60000, 1001, 60000),
    (60, 1, 60000),
    (120, 1, 120000),
)


def _match_standard_rate(fps_val: float, tol: float = 0.005) -> tuple[str, float, int] | None:
    best: tuple[float, tuple[str, float, int]] | None = None
    for num, den, ts in _STANDARD_CFR_RATES:
        target = num / den
        diff = abs(fps_val - target)
        if diff < tol and (best is None or diff < best[0]):
            best = (diff, (f"{num}/{den}", target, ts))
    return best[1] if best is not None else None


def _normalized_fps_expr(media: MediaInfo) -> tuple[str, float, int]:
    """Return (fps_expr, fps_float, exact_mp4_timescale) for smooth CFR output.

    On VFR or slight-frame-drop sources (phone, OBS, screen recordings), avg_frame_rate
    often reports a fractional average like 27.3 or 29.84 while r_frame_rate holds the
    true 30/1 or 60/1 capture cadence. Preferring the real display cadence avoids
    dropping frames during smooth motion and eliminates 60Hz pulldown judder.
    """
    avg_raw = media.avg_frame_rate if (media.avg_frame_rate and media.avg_frame_rate not in {"0/0", "N/A"}) else ""
    r_raw = media.r_frame_rate if (media.r_frame_rate and media.r_frame_rate not in {"0/0", "N/A"}) else ""
    avg_val = parse_fraction(avg_raw, 0.0)
    r_val = parse_fraction(r_raw, 0.0)

    # 1) When r_frame_rate is a sane real capture/display rate (<= 120 fps, not a bogus
    #    container timebase like 600/1 or 90000/1):
    r_sane = 10.0 <= r_val <= 120.0
    r_std = _match_standard_rate(r_val, tol=0.01) if r_sane else None
    avg_std = _match_standard_rate(avg_val, tol=0.005) if (0.0 < avg_val <= 240.0) else None

    if media.is_vfr:
        # True VFR: prefer standard r_frame_rate (e.g. 30/1, 30000/1001, 60/1) over dropped avg
        if r_std is not None:
            return r_std
        if r_sane and (avg_val <= 0.0 or r_val <= max(avg_val * 2.5, 60.0)):
            nearest_int = int(round(r_val))
            if nearest_int >= 1 and abs(r_val - nearest_int) < 0.01:
                ts = nearest_int * max(1, (30000 // nearest_int))
                return f"{nearest_int}/1", float(nearest_int), ts
        # Bogus container r_frame_rate (e.g. 1000/1): snap avg_val cleanly to standard rate
        if avg_std is not None:
            return avg_std
        if 0.0 < avg_val <= 120.0:
            for num, den, ts in ((24000, 1001, 24000), (24, 1, 24000), (25, 1, 25000),
                                 (30000, 1001, 30000), (30, 1, 30000), (50, 1, 50000),
                                 (60000, 1001, 60000), (60, 1, 60000)):
                target = num / den
                if target * 0.92 <= avg_val <= target * 1.005:
                    # Preserve NTSC rates when avg_val is very close to NTSC
                    if num in (24, 30, 60):
                        ntsc = (num * 1000) / 1001.0
                        if abs(avg_val - ntsc) < 0.015:
                            return f"{num * 1000}/1001", ntsc, num * 1000
                    return f"{num}/{den}", target, ts
    else:
        # CFR (or subtle <0.2% drop): prefer exact standard match; if avg is slightly below
        # a standard r_frame_rate (e.g. avg=29.95, r=30/1), honor r_frame_rate so smooth
        # 30fps motion never drops frames.
        if avg_std is not None:
            return avg_std
        if r_std is not None and (avg_val <= 0.0 or abs(r_std[1] - avg_val) / max(r_std[1], 1.0) <= 0.01):
            return r_std

    raw = avg_raw if (0.0 < avg_val <= 240.0) else r_raw
    fps_val = avg_val if (0.0 < avg_val <= 240.0) else r_val
    if fps_val <= 0.0 or fps_val > 240.0:
        fps_val = media.fps if (0.0 < media.fps <= 240.0) else 30.0
        raw = f"{fps_val:.6f}"
    std = _match_standard_rate(fps_val, tol=0.005)
    if std is not None:
        return std
    nearest_int = int(round(fps_val))
    if nearest_int >= 1 and abs(fps_val - nearest_int) < 0.005:
        ts = nearest_int * max(1, (30000 // nearest_int))
        return f"{nearest_int}/1", float(nearest_int), ts
    try:
        frac = Fraction(raw.replace(":", "/")).limit_denominator(1001)
        num = max(1, frac.numerator)
        ts = num if num >= 10000 else num * max(1, (30000 // num))
        return f"{frac.numerator}/{frac.denominator}", float(frac), ts
    except Exception:
        return f"{fps_val:.6f}", fps_val, 90000


def _allocate_frame_counts(ranges: Sequence[TimeRange], fps_num: float) -> tuple[list[int], list[float]]:
    """Allocate integer frame counts via cumulative Bresenham rounding.

    Rounding each clip independently can accumulate N * 0.5 frames of duration error
    over long multi-clip exports. Tracking cumulative duration keeps total output
    length and every chapter boundary within +-0.5 frame regardless of clip count.
    """
    frame_counts: list[int] = []
    cum_target = 0.0
    cum_frames = 0
    for item in ranges:
        cum_target += item.duration
        target_end = max(cum_frames + 1, int(round(cum_target * fps_num)))
        frame_counts.append(target_end - cum_frames)
        cum_frames = target_end
    clip_durs = [nf / fps_num for nf in frame_counts]
    return frame_counts, clip_durs


def _video_phase_offset(media: MediaInfo, fps_num: float) -> float:
    """Return sub-frame video start phase relative to container origin (0.0 for normal MP4s).

    Containers like MPEG-TS often start audio 10-30ms before video (v_st > fmt.start_time).
    Anchoring the CFR grid to this tiny phase prevents +-12ms quantization offset and
    avoids half-frame rounding jitter on 1ms timebase containers.
    """
    v_start = next(
        (s.start_time for s in media.streams if s.index == media.video_index),
        media.start_time,
    )
    lead = v_start - media.start_time
    frame_dur = 1.0 / max(fps_num, 1.0)
    if 0.002 < lead < 0.25:
        return lead % frame_dur
    return 0.0


def _qsv_rate_args(media: MediaInfo, icq_quality: int) -> list[str]:
    """Return clean Intel QSV rate-control args (VBR+ExtBRC/MBBRC when bitrate known, ICQ otherwise).

    Passing -maxrate/-bufsize alongside -global_quality without -b:v makes Intel oneVPL QSV
    silently fall back to uncapped CQP, causing bitrate spikes and playback stalls.
    Enabling -extbrc 1 -mbbrc 1 in VBR mode yields smoother frame-to-frame rate control.
    """
    src_bps = _source_video_bitrate_bps(media)
    if src_bps > 0:
        target = max(500_000, int(src_bps))
        maxrate = max(650_000, int(src_bps * 1.25))
        bufsize = maxrate * 2
        return [
            "-b:v", str(target), "-maxrate", str(maxrate), "-bufsize", str(bufsize),
            "-extbrc", "1", "-mbbrc", "1",
        ]
    return ["-global_quality", str(int(icq_quality))]


def _video_encoder(
    media: MediaInfo,
    tools: FFmpegTools,
    hardware_preference: str = "software",
    *,
    max_b_frames: int | None = None,
) -> tuple[str, list[str]]:
    encoders = _encoder_inventory(tools)
    fast_test = os.environ.get("VCJ_TEST_FAST") == "1"
    preset = "ultrafast" if fast_test else "fast"
    codec = media.video_codec.lower()
    pix_fmt = media.pix_fmt if media.pix_fmt in {"yuv420p", "yuvj420p", "yuv422p", "yuv444p", "yuv420p10le"} else "yuv420p"
    use_hardware = hardware_preference.lower() in {"auto", "hardware", "gpu"} and not fast_test
    working_hw = _working_hw_encoders(tools) if use_hardware else frozenset()
    vbv_args = _vbv_cap_args(media)
    # 2-second closed GOP guarantees fast scrubbing/seeking and prevents 8-11s QSV seek stalls
    gop_frames = max(24, min(120, int(round((media.fps or 30.0) * 2.0))))
    bf_val = 2 if max_b_frames is None else max(0, int(max_b_frames))

    if use_hardware and codec == "h264":
        if "h264_nvenc" in working_hw:
            return "h264_nvenc", [
                "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "20", "-b:v", "0",
                "-g", str(gop_frames), "-bf", str(bf_val), "-forced-idr", "1", "-pix_fmt", "yuv420p",
            ] + vbv_args
        if "h264_qsv" in working_hw:
            return "h264_qsv", [
                "-c:v", "h264_qsv", "-preset", "faster",
                *_qsv_rate_args(media, 21),
                "-g", str(gop_frames), "-bf", str(bf_val), "-flags", "+cgop",
                "-idr_interval", "0", "-forced_idr", "1", "-repeat_pps", "1",
                "-pix_fmt", "nv12",
            ]
        if "h264_amf" in working_hw:
            return "h264_amf", [
                "-c:v", "h264_amf", "-usage", "transcoding", "-quality", "balanced",
                "-qp_i", "20", "-qp_p", "22", "-g", str(gop_frames), "-pix_fmt", "nv12",
            ] + vbv_args
    if use_hardware and codec in {"hevc", "h265"}:
        if "hevc_nvenc" in working_hw:
            return "hevc_nvenc", [
                "-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "21", "-b:v", "0",
                "-g", str(gop_frames), "-bf", str(bf_val), "-forced-idr", "1",
                "-pix_fmt", "p010le" if "10" in pix_fmt else "yuv420p",
            ] + vbv_args
        if "hevc_qsv" in working_hw:
            return "hevc_qsv", [
                "-c:v", "hevc_qsv", "-preset", "faster",
                *_qsv_rate_args(media, 22),
                "-g", str(gop_frames), "-bf", str(bf_val), "-flags", "+cgop",
                "-idr_interval", "0", "-forced_idr", "1",
                "-pix_fmt", "p010le" if "10" in pix_fmt else "nv12",
            ]
        if "hevc_amf" in working_hw:
            return "hevc_amf", [
                "-c:v", "hevc_amf", "-usage", "transcoding", "-quality", "balanced",
                "-qp_i", "21", "-qp_p", "23", "-g", str(gop_frames),
            ] + vbv_args
    if use_hardware and codec == "av1":
        if "av1_nvenc" in working_hw:
            return "av1_nvenc", [
                "-c:v", "av1_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "24", "-b:v", "0",
                "-g", str(gop_frames), "-pix_fmt", "yuv420p",
            ] + vbv_args
        if "av1_qsv" in working_hw:
            return "av1_qsv", [
                "-c:v", "av1_qsv", "-preset", "faster",
                *_qsv_rate_args(media, 24),
                "-g", str(gop_frames), "-forced_idr", "1", "-pix_fmt", "nv12",
            ]
        if "av1_amf" in working_hw:
            return "av1_amf", [
                "-c:v", "av1_amf", "-quality", "balanced", "-g", str(gop_frames), "-pix_fmt", "nv12",
            ] + vbv_args
    if codec == "h264" and "libx264" in encoders:
        profile = media.profile.lower()
        # Baseline profile forbids B-frames; honor it cleanly when present.
        eff_bf = 0 if profile == "baseline" else bf_val
        args = [
            "-c:v", "libx264", "-preset", preset, "-crf", "19",
            "-g", str(gop_frames), "-bf", str(eff_bf), "-pix_fmt", pix_fmt,
        ] + vbv_args
        if profile in {"baseline", "main", "high"}:
            args += ["-profile:v", profile]
        # Disable B-pyramid so DTS reorder delay stays a uniform 1 frame (matches QSV and
        # prevents MOV/MP4 edit-list timestamp jitter when concatenating multi-chunk exports).
        args += ["-x264-params", "open-gop=0:repeat-headers=1:b-pyramid=none"]
        return "libx264", args
    if codec in {"hevc", "h265"} and "libx265" in encoders:
        x265_params = f"open-gop=0:repeat-headers=1:keyint={gop_frames}:bframes={bf_val}:b-pyramid=0"
        args = ["-c:v", "libx265", "-preset", preset, "-crf", "21", "-g", str(gop_frames), "-pix_fmt", pix_fmt] + vbv_args + [
            "-x265-params", x265_params,
        ]
        return "libx265", args
    if codec == "mpeg2video" and "mpeg2video" in encoders:
        return "mpeg2video", ["-c:v", "mpeg2video", "-q:v", "2", "-pix_fmt", "yuv420p"]
    if codec in {"mpeg4", "msmpeg4v3"} and "mpeg4" in encoders:
        return "mpeg4", ["-c:v", "mpeg4", "-q:v", "2"]
    if codec == "vp9" and "libvpx-vp9" in encoders:
        return "libvpx-vp9", ["-c:v", "libvpx-vp9", "-crf", "20", "-b:v", "0", "-row-mt", "1"]
    if codec == "vp8" and "libvpx" in encoders:
        return "libvpx", ["-c:v", "libvpx", "-crf", "10", "-b:v", "0"]
    if codec == "av1":
        if "libsvtav1" in encoders:
            return "libsvtav1", ["-c:v", "libsvtav1", "-crf", "22", "-preset", "6"]
        if "libaom-av1" in encoders:
            return "libaom-av1", ["-c:v", "libaom-av1", "-crf", "22", "-b:v", "0", "-cpu-used", "6"]
    raise VideoEngineError(
        f"No installed FFmpeg encoder can recreate the source video codec ({media.video_codec}). "
        "Use Fast Copy at keyframes or install a full FFmpeg build."
    )


def _audio_encoder_args_for_stream(
    codec_name: str,
    bit_rate: int,
    sample_rate: int,
    channels: int,
    tools: FFmpegTools,
    for_ts: bool = False,
) -> list[str]:
    encoders = _encoder_inventory(tools)
    codec = codec_name.lower()
    bitrate = bit_rate or 192_000
    bitrate = max(96_000, min(bitrate, 640_000))
    common = ["-ar", str(sample_rate or 48000)]
    if channels:
        common += ["-ac", str(channels)]
    if codec == "aac" and "aac" in encoders:
        return ["-c:a", "aac", "-b:a", str(bitrate)] + common
    if codec in {"ac3", "eac3"} and codec in encoders:
        return ["-c:a", codec, "-b:a", str(max(bitrate, 192_000))] + common
    if codec in {"mp2", "mp3"}:
        encoder = "libmp3lame" if codec == "mp3" and "libmp3lame" in encoders else codec
        if encoder in encoders:
            return ["-c:a", encoder, "-b:a", str(bitrate)] + common
    if not for_ts and codec == "opus" and "libopus" in encoders:
        return ["-c:a", "libopus", "-b:a", str(bitrate)] + common
    if not for_ts and codec == "vorbis" and "libvorbis" in encoders:
        return ["-c:a", "libvorbis", "-q:a", "6"] + common
    # AAC is the most interoperable repair track for MP4/MKV/TS.
    if "aac" in encoders:
        return ["-c:a", "aac", "-b:a", "192k"] + common
    raise VideoEngineError(f"No suitable audio encoder is available for {codec_name or 'the source audio'}.")


def _audio_encoder_args(media: MediaInfo, tools: FFmpegTools, for_ts: bool = False) -> list[str]:
    if not media.has_audio:
        return []
    return _audio_encoder_args_for_stream(
        media.audio_codec,
        media.audio_bit_rate,
        media.sample_rate,
        media.channels,
        tools,
        for_ts,
    )


def _map_args(media: MediaInfo, preserve_all: bool = False) -> list[str]:
    if preserve_all:
        return ["-map", "0"]
    args = ["-map", "0:v:0"]
    if media.has_audio:
        args += ["-map", "0:a:0"]
    return args


def _output_mux_args(output_path: str, media: MediaInfo) -> list[str]:
    extension = Path(output_path).suffix.lower()
    args: list[str] = []
    if extension in {".mp4", ".m4v", ".mov"}:
        args += ["-movflags", "+faststart"]
        if media.video_codec in {"hevc", "h265"}:
            args += ["-tag:v", "hvc1"]
    return args


# ------------------------------ export planning -------------------------------

def _write_chapters_ffmetadata(
    chapters: Sequence[tuple[float, float, str]],
    destination: Path,
) -> bool:
    """Write FFMETADATA1 chapter entries for MP4/MKV/MOV outputs."""
    valid = [(max(0.0, float(s)), max(0.0, float(e)), str(t).strip()) for s, e, t in chapters if e > s + 0.05]
    if len(valid) < 2:
        return False
    lines = [";FFMETADATA1\n"]
    for idx, (s, e, title) in enumerate(valid, 1):
        start_ms = int(round(s * 1000.0))
        end_ms = max(start_ms + 1, int(round(e * 1000.0)))
        safe_title = (title or f"Clip {idx}").replace("\\", "\\\\").replace("=", "\\=").replace(";", "\\;").replace("#", "\\#").replace("\n", " ")[:120]
        lines.append("[CHAPTER]\n")
        lines.append("TIMEBASE=1/1000\n")
        lines.append(f"START={start_ms}\n")
        lines.append(f"END={end_ms}\n")
        lines.append(f"title={safe_title}\n")
    destination.write_text("".join(lines), encoding="utf-8")
    return True


def _container_supports_chapters(output_path: str) -> bool:
    return Path(output_path).suffix.lower() in {".mp4", ".m4v", ".mov", ".mkv", ".webm"}


def _build_output_chapters(
    ranges: Sequence[TimeRange],
    chapter_titles: Sequence[str] | None,
    join_transition: str = DEFAULT_JOIN_TRANSITION,
) -> list[tuple[float, float, str]]:
    if len(ranges) < 2:
        return []
    overlaps = cross_dissolve_overlaps(ranges) if normalize_join_transition(join_transition) == "cross_dissolve" else []
    out: list[tuple[float, float, str]] = []
    cursor = 0.0
    for idx, item in enumerate(ranges):
        ov = overlaps[idx] if idx < len(overlaps) else 0.0
        dur = max(0.05, item.duration - (ov if idx < len(ranges) - 1 else 0.0))
        title = ""
        if chapter_titles and idx < len(chapter_titles):
            title = str(chapter_titles[idx] or "").strip()
        if not title:
            title = f"Clip {idx + 1} ({format_time(item.start, with_ms=False)})"
        out.append((cursor, cursor + dur, title))
        cursor += dur
    return out


def edge_smart_eligible(
    media: MediaInfo,
    output_path: str,
    ranges: Sequence[TimeRange] | None = None,
    keyframes: Sequence[float] | None = None,
) -> tuple[bool, str]:
    extension = Path(output_path).suffix.lower()
    if abs(_normalized_rotation(media.rotation)) > 0.5:
        return False, "Rotated video uses the accurate same-codec path so every frame keeps the same orientation."
    if media.video_codec not in {"h264", "mpeg2video"}:
        return False, "GOP-edge smart rendering is currently limited to H.264 and MPEG-2."
    if media.field_order not in {"progressive", "unknown", ""}:
        return False, "Interlaced material uses the accurate same-codec path for safety."
    if media.video_codec == "h264" and media.pix_fmt not in {"yuv420p", "yuvj420p"}:
        return False, f"H.264 {media.pix_fmt} is outside the strict smart-render profile."
    if extension not in {".mp4", ".m4v", ".mov", ".mkv", ".ts", ".m2ts", ".mts", ".mpg", ".mpeg", ".vob"}:
        return False, "The selected container is not enabled for GOP-edge smart rendering."
    if media.has_audio:
        # MPEG-TS GOP-edge splicing on audio+video streams can introduce non-monotonic DTS
        # warnings, 2-frame timestamp stutter gaps, and A/V phase drift at splice boundaries.
        # Use our hardware-accelerated, sample-locked Accurate Single-Pass path instead.
        return False, (
            "Using the hardware-accelerated sample-locked accurate path to prevent "
            "splice stutter and keep audio/video tightly synchronized."
        )
    return True, ""


def _rendered_stream_warnings(media: MediaInfo) -> list[str]:
    if not media.streams:
        return []
    extra_video = max(0, sum(1 for stream in media.streams if stream.codec_type == "video") - 1)
    auxiliary = sum(1 for stream in media.streams if stream.codec_type not in {"video", "audio"})
    warnings: list[str] = []
    if extra_video or auxiliary:
        warnings.append(
            "Rendered modes keep the primary video and all audio tracks; "
            f"{extra_video + auxiliary} secondary video/subtitle/data stream(s) are omitted."
        )
    return warnings


def _copy_audio_realign_required(media: MediaInfo, ranges: Sequence[TimeRange]) -> bool:
    """B-frame stream-copy seeks can move video PTS at nonzero cut starts."""
    tolerance = max(media.frame_duration * 0.1, 0.001)
    return media.has_audio and media.has_b_frames > 0 and any(item.start > tolerance for item in ranges)


def _copy_audio_realign_warning(media: MediaInfo, ranges: Sequence[TimeRange]) -> str:
    if not _copy_audio_realign_required(media, ranges):
        return ""
    return (
        "Video remains stream-copied. Audio is re-encoded and shifted by one frame at nonzero cuts "
        "to match the copied B-frame timestamps."
    )


def build_export_plan(
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    requested_mode: str,
    keyframes: Sequence[float],
    output_path: str,
    join_transition: str = DEFAULT_JOIN_TRANSITION,
) -> ExportPlan:
    exact = normalize_ranges(ranges, media.duration)
    if not exact:
        raise VideoEngineError("No video remains after applying the edit ranges.")
    transition = normalize_join_transition(join_transition)
    needs_visual_transition = transition != "clean" and len(exact) > 1
    warnings: list[str] = []
    aligned = is_keyframe_aligned(exact, keyframes, media.frame_duration, media.duration)
    if requested_mode == "Fast Copy (keyframes)":
        working = snap_ranges_to_keyframes(exact, keyframes, media.duration)
        shifts = []
        for before, after in zip(exact, working):
            shifts.append(max(abs(before.start - after.start), abs(before.end - after.end)))
        if any(shift > media.frame_duration for shift in shifts):
            warnings.append("Copy mode moved one or more cuts to the nearest keyframe.")
        if needs_visual_transition:
            warnings.append("Fast Copy cannot render visual join transitions; switch to Smart Auto or Accurate to apply them.")
        sync_warning = _copy_audio_realign_warning(media, working)
        if sync_warning:
            warnings.append(sync_warning)
        return ExportPlan(requested_mode, "Fast Copy", exact, working, list(keyframes),
                          "Video stream copy at keyframe boundaries; audio is realigned when B-frame cuts require it.", warnings)
    if requested_mode == "Accurate Same-Format":
        warnings.extend(_rendered_stream_warnings(media))
        desc = "Every retained source range is encoded once with the source codec, then joined."
        if transition == "dip_black" and len(exact) > 1:
            desc = "Every retained source range is encoded once with soft dip-to-black joins."
        elif transition == "cross_dissolve" and len(exact) > 1:
            desc = "Retained source ranges are smoothly blended with cross-dissolve joins."
        return ExportPlan(requested_mode, "Accurate Same-Format", exact, exact, list(keyframes), desc, warnings)
    # Smart Auto
    if needs_visual_transition:
        warnings.extend(_rendered_stream_warnings(media))
        label = "soft dip-to-black" if transition == "dip_black" else "cross-dissolve"
        return ExportPlan(requested_mode, "Accurate Same-Format", exact, exact, list(keyframes),
                          f"Visual {label} transitions require rendering the retained ranges once with source-matched bitrate.", warnings)
    if aligned:
        sync_warning = _copy_audio_realign_warning(media, exact)
        if sync_warning:
            warnings.append(sync_warning)
        return ExportPlan(requested_mode, "Fast Copy", exact, exact, list(keyframes),
                          "All cuts are keyframe-aligned, so the video can be stream-copied.", warnings)
    eligible, reason = edge_smart_eligible(media, output_path, ranges=exact, keyframes=keyframes)
    if eligible:
        warnings.extend(_rendered_stream_warnings(media))
        return ExportPlan(requested_mode, "GOP-Edge Smart Render", exact, exact, list(keyframes),
                          "Only cut-edge GOPs are re-encoded; complete interior GOPs are copied.", warnings)
    warnings.append(reason)
    warnings.extend(_rendered_stream_warnings(media))
    return ExportPlan(requested_mode, "Accurate Same-Format", exact, exact, list(keyframes),
                      "Smart-edge rendering is unsafe for this stream, so the exact ranges are encoded once.", warnings)


# ------------------------------- export paths ---------------------------------

def _write_concat_file(
    paths: Sequence[str],
    destination: Path,
    durations: Sequence[float] | None = None,
) -> None:
    if durations is not None and len(durations) != len(paths):
        raise ValueError("A concat duration is required for every file.")
    lines: list[str] = []
    for index, path in enumerate(paths):
        lines.append(f"file '{_quote_concat_path(path)}'\n")
        if durations is not None:
            lines.append(f"duration {durations[index]:.9f}\n")
    destination.write_text("".join(lines), encoding="utf-8")


def _probe_editlist_preroll(
    tools: FFmpegTools,
    media: MediaInfo,
    cancel_event: threading.Event | None = None,
) -> float:
    """Return discarded edit-list video pre-roll seconds (>0 for -ss/-c copy MP4s, else 0.0).

    MP4 files cut with stream-copy carry an elst edit list that marks pre-roll GOP packets
    with negative PTS and the discard ('D') flag. Input-side -ss before -i seeks in raw
    un-edited stream time, so adding this pre-roll ensures stream-copy seeks land on the
    intended keyframe instead of snapping back one GOP.
    """
    if media.extension not in {".mp4", ".m4v", ".mov"}:
        return 0.0
    try:
        stdout, _stderr = _run_capture(
            [
                tools.ffprobe, "-v", "error", "-select_streams", "v:0",
                "-read_intervals", "%+#1", "-show_packets",
                "-show_entries", "packet=pts_time,flags",
                "-of", "compact=p=0:nk=0", media.path,
            ],
            cancel_event=cancel_event,
            label="Edit-list probe",
        )
    except VideoEngineError:
        return 0.0
    for line in stdout.splitlines():
        fields = {}
        for tok in line.strip().split("|"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                fields[k] = v
        if "D" in fields.get("flags", ""):
            pts = parse_fraction(fields.get("pts_time"), 0.0)
            if pts < -0.05:
                return abs(pts)
        break
    return 0.0


def _copy_bframe_video_segments(
    tools: FFmpegTools,
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    temp_dir: Path,
    destination: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    stage_start: float = 0.0,
    stage_span: float = 0.72,
) -> list[float]:
    """Stream-copy each keyframe-aligned B-frame segment cleanly without overlapping next-GOP packets.

    Using ffconcat inpoint/outpoint on B-frame streams checks outpoint against packet DTS, which pulls
    the next GOP's keyframe (DTS < outpoint) and collides timestamps at every join (non-monotonic DTS
    and playback freezes). Extracting each segment with an exact frame count (or pre-keyframe cutoff)
    and joining without forced duration overrides produces strictly monotonic, glitch-free playback.
    """
    ext = media.extension if media.extension in {".mp4", ".m4v", ".mov", ".mkv"} else ".mp4"
    elst_preroll = _probe_editlist_preroll(tools, media, cancel_event)
    seek_eps = min(0.002, media.frame_duration * 0.1)
    tolerance = max(media.frame_duration * 0.1, 0.001)
    seg_paths: list[str] = []
    actual_durs: list[float] = []
    work_total = total_duration(ranges) or 1.0
    consumed = 0.0
    copy_span = stage_span * 0.80
    for idx, item in enumerate(ranges):
        seg = temp_dir / f"copy-seg-{idx:04d}{ext}"
        at_eof = item.end >= media.duration - max(media.frame_duration * 1.5, 0.04)
        # Nudge nonzero seeks by +seek_eps (+elst_preroll if present) so 6-decimal keyframe
        # rounding never falls a fraction of a microsecond before the target keyframe.
        seek_pos = (item.start + elst_preroll + seek_eps) if item.start > tolerance else 0.0
        seg_args: list[str] = ["-y", "-ss", f"{seek_pos:.9f}", "-i", media.path]
        if not at_eof and not media.is_vfr and media.fps > 0:
            n_frames = max(1, int(round(item.duration * media.fps)))
            seg_args += ["-frames:v", str(n_frames)]
            actual_durs.append(n_frames / media.fps)
        else:
            t_cut = item.duration if at_eof else max(media.frame_duration, item.duration - (media.has_b_frames + 0.5) * media.frame_duration)
            seg_args += ["-t", f"{t_cut:.9f}"]
            actual_durs.append(item.duration)
        seg_args += ["-map", "0:v:0", "-an", "-sn", "-dn", "-c:v", "copy", "-avoid_negative_ts", "make_zero", str(seg)]
        s0 = stage_start + copy_span * consumed / work_total
        sp = copy_span * item.duration / work_total
        _run_ffmpeg(
            tools, seg_args, item.duration, progress, log, cancel_event,
            f"Copying video range {idx + 1}/{len(ranges)}", s0, sp,
        )
        seg_paths.append(str(seg))
        consumed += item.duration

    cat_file = temp_dir / "copy-segs.ffconcat"
    _write_concat_file(seg_paths, cat_file)
    join_args = [
        "-y", "-f", "concat", "-safe", "0", "-i", str(cat_file),
        "-map", "0:v:0", "-c:v", "copy", "-an",
    ] + _output_mux_args(destination, media) + [destination]
    _run_ffmpeg(
        tools, join_args, total_duration(ranges), progress, log, cancel_event,
        "Joining copied video ranges", stage_start + copy_span, stage_span - copy_span,
    )
    return actual_durs


def export_fast_copy(
    tools: FFmpegTools,
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    output_path: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    audio_join_fade_ms: int = DEFAULT_AUDIO_JOIN_FADE_MS,
    chapters: Sequence[tuple[float, float, str]] | None = None,
) -> None:
    with tempfile.TemporaryDirectory(prefix="video-cut-copy-") as temp_name:
        temp_dir = Path(temp_name)
        concat_file = temp_dir / "ranges.ffconcat"
        chapters_file = temp_dir / "chapters.ffmeta"
        has_chapters = bool(chapters and _container_supports_chapters(output_path) and _write_chapters_ffmetadata(chapters, chapters_file))
        expected = total_duration(ranges)
        if _copy_audio_realign_required(media, ranges):
            if log:
                log("Copy mode is re-encoding audio to match B-frame video timestamps; video remains stream-copied.")
            extension = Path(output_path).suffix or ".mkv"
            copied_streams = temp_dir / f"copied-streams{extension}"
            actual_durs = _copy_bframe_video_segments(
                tools, media, ranges, temp_dir, str(copied_streams),
                progress, log, cancel_event, 0.0, 0.72,
            )
            aligned_ranges = [
                TimeRange(item.start, min(media.duration, item.start + dur))
                for item, dur in zip(ranges, actual_durs)
            ]

            audio_streams = [stream for stream in media.streams if stream.codec_type == "audio"]
            if not audio_streams:
                audio_streams = [None]
            audio_paths: list[str] = []
            audio_span = 0.18 / len(audio_streams)
            for ordinal, stream in enumerate(audio_streams):
                audio_path = temp_dir / f"joined-audio-{ordinal:02d}.mka"
                _render_joined_audio(
                    tools, media, aligned_ranges, str(audio_path), progress, log, cancel_event,
                    0.72 + audio_span * ordinal, audio_span,
                    stream_ordinal=ordinal,
                    stream_info=stream,
                    segment_start_offsets=[0.0] * len(aligned_ranges),
                    join_fade_sec=max(0, int(audio_join_fade_ms)) / 1000.0,
                )
                audio_paths.append(str(audio_path))
            _mux_video_and_audio(
                tools, media, str(copied_streams), audio_paths, output_path, sum(actual_durs),
                progress, log, cancel_event, 0.90, 0.10,
                copy_non_audio_streams=False,
                chapters_file=str(chapters_file) if has_chapters else None,
            )
            return

        if media.has_b_frames > 0 and not media.has_audio and (len(ranges) > 1 or ranges[0].end < media.duration - media.frame_duration):
            _copy_bframe_video_segments(
                tools, media, ranges, temp_dir, output_path,
                progress, log, cancel_event, 0.0, 1.0,
            )
            return

        lines = ["ffconcat version 1.0\n"]
        half_frame = media.frame_duration * 0.5
        for item in ranges:
            lines.append(f"file '{_quote_concat_path(media.path)}'\n")
            lines.append(f"inpoint {item.start:.9f}\n")
            at_eof = item.end >= media.duration - max(media.frame_duration * 1.5, 0.04)
            out_pt = item.end if at_eof else max(item.start + media.frame_duration, item.end - half_frame)
            lines.append(f"outpoint {out_pt:.9f}\n")
            # The concat demuxer otherwise infers a segment's duration from
            # packet boundaries. Audio and video packet durations differ, so
            # that estimate can move later audio segments out of sync.
            lines.append(f"duration {item.duration:.9f}\n")
        concat_file.write_text("".join(lines), encoding="utf-8")

        args = [
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
        ]
        if has_chapters:
            args += ["-f", "ffmetadata", "-i", str(chapters_file), "-map_chapters", "1"]
        args += [
            "-map", "0",
            "-c", "copy",
            "-fflags", "+genpts",
            "-avoid_negative_ts", "make_zero",
        ] + _output_mux_args(output_path, media) + [output_path]
        _run_ffmpeg(tools, args, expected, progress, log, cancel_event, "Copying selected ranges")


def _encode_piece(
    tools: FFmpegTools,
    media: MediaInfo,
    item: TimeRange,
    destination: str,
    container: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    label: str,
    stage_start: float,
    stage_span: float,
    include_audio: bool = True,
    hardware_preference: str = "software",
    video_fade_in: float = 0.0,
    video_fade_out: float = 0.0,
    use_hwaccel_decode: bool = True,
    exact_frames: int | None = None,
    fps_expr: str | None = None,
    video_timescale: int | None = None,
    max_b_frames: int | None = None,
) -> None:
    enc_name, video_args = _video_encoder(media, tools, hardware_preference, max_b_frames=max_b_frames)
    audio_args = _audio_encoder_args(media, tools, for_ts=(container == "mpegts")) if include_audio else []
    hw_in = _hwaccel_decode_args(enc_name, media) if use_hwaccel_decode else []
    args = [
        "-y", *hw_in, "-ss", f"{item.start:.9f}", "-i", media.path,
    ]
    if exact_frames is not None and exact_frames > 0:
        args += ["-frames:v", str(int(exact_frames))]
    else:
        args += ["-t", f"{item.duration:.9f}"]
    args += (["-map", "0:v:0", "-map", "0:a:0"] if include_audio and media.has_audio else ["-map", "0:v:0"]) + ["-sn", "-dn"]
    vf_parts: list[str] = []
    if fps_expr:
        vf_parts.append(f"fps={fps_expr}")
    if video_fade_in >= 0.03:
        vf_parts.append(f"fade=t=in:st=0:d={video_fade_in:.4f}")
    if video_fade_out >= 0.03:
        fade_out_st = max(0.0, item.duration - video_fade_out)
        vf_parts.append(f"fade=t=out:st={fade_out_st:.4f}:d={video_fade_out:.4f}")
    if vf_parts:
        args += ["-vf", ",".join(vf_parts)]
    if fps_expr:
        args += ["-fps_mode", "cfr", "-r", fps_expr]
    # Reset each independently encoded piece to a clean local timeline.
    args += video_args
    color_options = (
        ("-color_range", media.color_range),
        ("-colorspace", media.color_space),
        ("-color_trc", media.color_transfer),
        ("-color_primaries", media.color_primaries),
    )
    for flag, value in color_options:
        if value and value not in {"unknown", "reserved"}:
            args += [flag, value]
    display_aspect = _display_aspect_ratio(media)
    if display_aspect > 0:
        args += ["-aspect", f"{display_aspect:.9f}"]
    if include_audio and media.has_audio:
        args += ["-af", "aresample=async=1:first_pts=0"] + audio_args
    if container == "mpegts":
        args += ["-mpegts_flags", "+resend_headers", "-muxdelay", "0", "-muxpreload", "0", "-f", "mpegts"]
    elif container == "mp4":
        if video_timescale and video_timescale > 0:
            args += ["-video_track_timescale", str(int(video_timescale))]
        args += ["-f", "mp4"]
    args += [destination]
    _run_ffmpeg(tools, args, item.duration, progress, log, cancel_event, label, stage_start, stage_span)


def _render_joined_audio(
    tools: FFmpegTools,
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    destination: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    stage_start: float,
    stage_span: float,
    stream_ordinal: int = 0,
    stream_info: StreamInfo | None = None,
    segment_start_offsets: Sequence[float] | None = None,
    join_fade_sec: float = DEFAULT_AUDIO_JOIN_FADE_MS / 1000.0,
) -> None:
    if not media.has_audio:
        return
    if segment_start_offsets is not None and len(segment_start_offsets) != len(ranges):
        raise ValueError("An audio timestamp adjustment is required for each retained range.")
    split_labels = "".join(f"[s{index}]" for index in range(len(ranges)))
    filters: list[str] = [f"[0:a:{stream_ordinal}]asplit={len(ranges)}{split_labels}"]
    labels: list[str] = []
    video_start_time = next(
        (stream.start_time for stream in media.streams if stream.index == media.video_index),
        media.start_time,
    )
    audio_start_offset = max(0.0, (stream_info.start_time if stream_info else media.start_time) - video_start_time)
    sample_rate = (stream_info.sample_rate if stream_info else media.sample_rate) or 48_000
    first_segment_starts_at_video_origin = ranges[0].start <= max(media.frame_duration * 0.1, 0.001)
    fade_sec = max(0.0, float(join_fade_sec))
    for index, item in enumerate(ranges):
        # Anchor the audio trim to the same source cut time as video. Resetting
        # to the first audio sample discards any audio/video timestamp offset.
        # Pad and cap each segment so the next cut starts at the planned join.
        start_adjustment = segment_start_offsets[index] if segment_start_offsets is not None else 0.0
        timeline_start = media.start_time + item.start - start_adjustment
        timeline_end = media.start_time + item.end - start_adjustment
        if segment_start_offsets is None:
            segment_filters = (
                f"atrim=start={timeline_start:.9f}:end={timeline_end:.9f},"
                f"asetpts=PTS-{timeline_start:.9f}/TB,aresample=async=1:first_pts=0"
            )
        else:
            # Copy mode must retain the exact number of samples in each range.
            # async resampling here can insert/drop samples at every join and
            # produce clicks. Rebase each trimmed section and represent the
            # source's initial audio lead/lag explicitly instead.
            segment_filters = (
                f"atrim=start={timeline_start:.9f}:end={timeline_end:.9f},"
                "asetpts=PTS-STARTPTS"
            )
            if index == 0 and first_segment_starts_at_video_origin and audio_start_offset > 0.0:
                delay_samples = round(audio_start_offset * sample_rate)
                segment_filters += f",adelay={delay_samples}S:all=1"
        tail_filters = f"apad=whole_dur={item.duration:.9f},atrim=duration={item.duration:.9f}"
        if fade_sec >= 0.005:
            eff_fade = min(fade_sec, item.duration * 0.25)
            if eff_fade >= 0.005:
                want_fade_in = (index > 0) or (item.start > 0.01)
                want_fade_out = (index < len(ranges) - 1) or (item.end < media.duration - 0.01)
                if want_fade_in or want_fade_out:
                    tail_filters += ",asetpts=PTS-STARTPTS"
                if want_fade_in:
                    tail_filters += f",afade=t=in:st=0:d={eff_fade:.6f}:curve=hsin"
                if want_fade_out:
                    fade_out_start = max(0.0, item.duration - eff_fade)
                    tail_filters += f",afade=t=out:st={fade_out_start:.6f}:d={eff_fade:.6f}:curve=hsin"
        filters.append(f"[s{index}]{segment_filters},{tail_filters}[a{index}]")
        labels.append(f"[a{index}]")
    concat_filter = "".join(labels) + f"concat=n={len(ranges)}:v=0:a=1"
    if segment_start_offsets is None:
        filters.append(concat_filter + ",aresample=async=1:first_pts=0[aout]")
    else:
        filters.append(concat_filter + "[aout]")
    args: list[str] = [
        "-y", "-copyts", "-i", media.path, "-filter_complex", ";".join(filters), "-map", "[aout]"
    ]
    if stream_info is None:
        args += _audio_encoder_args(media, tools, for_ts=False)
    else:
        args += _audio_encoder_args_for_stream(
            stream_info.codec_name,
            stream_info.bit_rate,
            stream_info.sample_rate,
            stream_info.channels,
            tools,
            for_ts=False,
        )
        if stream_info.language:
            args += ["-metadata:s:a:0", f"language={stream_info.language}"]
        if stream_info.title:
            args += ["-metadata:s:a:0", f"title={stream_info.title}"]
    args += [destination]
    _run_ffmpeg(
        tools, args, total_duration(ranges), progress, log, cancel_event,
        "Joining and encoding audio once", stage_start, stage_span,
    )


def _mux_video_and_audio(
    tools: FFmpegTools,
    media: MediaInfo,
    video_path: str,
    audio_paths: Sequence[str],
    output_path: str,
    expected_duration: float,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    stage_start: float,
    stage_span: float,
    copy_non_audio_streams: bool = False,
    chapters_file: str | None = None,
) -> None:
    # Intermediate containers may introduce their own start-time offset
    # (especially MPEG-TS). Normalize each input at the remux so those muxer
    # offsets do not become audible delays; audio's source offset is already
    # carried by the joined audio timestamps.
    args = ["-y", "-i", video_path]
    for audio_path in audio_paths:
        args += ["-i", audio_path]
    metadata_index = 1 + len(audio_paths)
    args += ["-i", media.path]
    chapters_index: int | None = None
    if chapters_file and Path(chapters_file).is_file():
        chapters_index = metadata_index + 1
        args += ["-f", "ffmetadata", "-i", chapters_file]
    if copy_non_audio_streams:
        args += ["-map", "0", "-map", "-0:a"]
    else:
        args += ["-map", "0:v:0"]
    for index in range(len(audio_paths)):
        args += ["-map", f"{index + 1}:a:0"]
    args += ["-map_metadata", str(metadata_index)]
    if chapters_index is not None:
        args += ["-map_chapters", str(chapters_index)]
    # Do not apply make_zero here: the independently assembled video can have
    # negative decode timestamps while its presentation timeline starts at 0.
    # Shifting every stream to make DTS nonnegative changes the video PTS
    # relative to the already aligned audio stream.
    args += ["-c", "copy"]
    if str(video_path).lower().endswith(".ts"):
        args += ["-fflags", "+genpts"]
    args += ["-avoid_negative_ts", "disabled", "-t", f"{expected_duration:.9f}"]
    args += _output_mux_args(output_path, media) + [output_path]
    _run_ffmpeg(
        tools, args, expected_duration, progress, log, cancel_event,
        "Writing final container", stage_start, stage_span,
    )


def _map_audio_stream_args(a_args: Sequence[str], ordinal: int) -> list[str]:
    """Attach explicit stream specifier :a:{ordinal} to per-stream audio encoder flags."""
    mapped: list[str] = []
    i_arg = 0
    while i_arg < len(a_args):
        tok = a_args[i_arg]
        if tok in {"-c:a", "-b:a", "-q:a"} and i_arg + 1 < len(a_args):
            mapped += [f"{tok}:{ordinal}", a_args[i_arg + 1]]
            i_arg += 2
        elif tok in {"-ar", "-ac"} and i_arg + 1 < len(a_args):
            mapped += [f"{tok}:a:{ordinal}", a_args[i_arg + 1]]
            i_arg += 2
        else:
            mapped.append(tok)
            i_arg += 1
    return mapped


def _build_preroll_clip_window(
    media: MediaInfo,
    item: TimeRange,
    c_dur: float,
    fps_num: float,
) -> tuple[float, int, float, float]:
    """Compute (seek_t, rel_frames, rel_start, read_dur) for frame-locked pre-roll seeking.

    Seeking ~1s before the cut point (2s for MPEG-TS/MPG) lets B-frame decoders, AAC
    priming samples, and MP4 edit lists settle into steady state while keeping video and
    audio on the exact same post-seek clock. Snapping seek_t and cut_start to integer
    multiples of 1/fps_num keeps CFR frames centered in the fps filter grid with zero
    phase jitter and sub-millisecond A/V sync.
    """
    pre_roll = 2.0 if media.extension in {".ts", ".m2ts", ".mts", ".mpg", ".mpeg", ".vob"} else 1.0
    cut_frame = max(0, int(round(item.start * fps_num))) if item.start > 0.001 else 0
    cut_start = cut_frame / fps_num
    if cut_start + c_dur > media.duration + (0.5 / fps_num):
        max_start_frame = max(0, int(math.floor(max(0.0, media.duration - c_dur) * fps_num)))
        cut_frame = min(cut_frame, max_start_frame)
        cut_start = cut_frame / fps_num
    seek_frame = max(0, int(math.floor((cut_start - pre_roll) * fps_num)))
    seek_t = seek_frame / fps_num
    rel_frames = cut_frame - seek_frame
    rel_start = rel_frames / fps_num
    read_dur = rel_start + c_dur + 1.5
    return seek_t, rel_frames, rel_start, read_dur


def _single_pass_accurate_eligible(media: MediaInfo, ranges: Sequence[TimeRange]) -> bool:
    """Return True when accurate export can stream all ranges in ONE FFmpeg/GPU encode pass."""
    return 1 <= len(ranges) <= 24


def _export_accurate_single_pass(
    tools: FFmpegTools,
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    output_path: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    hardware_preference: str = "software",
    audio_join_fade_ms: int = DEFAULT_AUDIO_JOIN_FADE_MS,
    use_dip: bool = False,
    chapters_file: str | None = None,
    *,
    frame_counts_override: Sequence[int] | None = None,
    is_chunk: bool = False,
    global_start_idx: int = 0,
    total_clip_count: int | None = None,
    stage_start: float = 0.0,
    stage_span: float = 1.0,
    label_override: str | None = None,
) -> None:
    """Encode and join ranges in one CFR FFmpeg pass with shared-timeline A/V pre-roll sync."""
    count = len(ranges)
    total_clips = int(total_clip_count) if total_clip_count is not None else count
    enc_name, video_args = _video_encoder(media, tools, hardware_preference)
    fps_expr, fps_num, timescale = _normalized_fps_expr(media)
    v_phase = _video_phase_offset(media, fps_num)
    audio_streams = [stream for stream in media.streams if stream.codec_type == "audio"] if media.has_audio else []
    if media.has_audio and not audio_streams:
        audio_streams = [None]

    eff_audio_fade_sec = max(0, int(audio_join_fade_ms)) / 1000.0
    if use_dip:
        eff_audio_fade_sec = max(eff_audio_fade_sec, DEFAULT_DIP_FADE_SEC)

    if frame_counts_override is not None:
        frame_counts = [max(1, int(nf)) for nf in frame_counts_override]
        clip_durs = [nf / fps_num for nf in frame_counts]
    else:
        frame_counts, clip_durs = _allocate_frame_counts(ranges, fps_num)
    expected = sum(clip_durs)

    args: list[str] = ["-y"]
    clip_windows: list[tuple[float, int, float, float]] = []
    for item, c_dur in zip(ranges, clip_durs):
        win = _build_preroll_clip_window(media, item, c_dur, fps_num)
        clip_windows.append(win)
        seek_t, _rel_frames, _rel_start, read_dur = win
        args += ["-ss", f"{seek_t:.9f}", "-t", f"{read_dur:.9f}", "-i", media.path]
    chapters_idx: int | None = None
    if not is_chunk and chapters_file and Path(chapters_file).is_file():
        chapters_idx = count
        args += ["-f", "ffmetadata", "-i", chapters_file]

    filters: list[str] = []
    v_labels: list[str] = []
    for idx, ((n_frames, c_dur), (_seek_t, rel_frames, _rel_start, _read_dur)) in enumerate(
        zip(zip(frame_counts, clip_durs), clip_windows)
    ):
        g_idx = global_start_idx + idx
        # Keep video on the post-seek shared clock (NO setpts=PTS-STARTPTS before fps!) so
        # video and audio slice the exact same instant with zero per-clip A/V drift.
        v_chain = [
            f"fps={fps_expr}:start_time={v_phase:.9f}:round=near",
            "settb=AVTB",
            f"trim=start_frame={rel_frames}:end_frame={rel_frames + n_frames}",
            "setpts=PTS-STARTPTS",
        ]
        if use_dip and total_clips > 1:
            eff_dip = min(DEFAULT_DIP_FADE_SEC, c_dur * 0.25)
            if eff_dip >= 0.03:
                if g_idx > 0:
                    v_chain.append(f"fade=t=in:st=0:d={eff_dip:.4f}")
                if g_idx < total_clips - 1:
                    fade_out_st = max(0.0, c_dur - eff_dip)
                    v_chain.append(f"fade=t=out:st={fade_out_st:.4f}:d={eff_dip:.4f}")
        filters.append(f"[{idx}:v:0]{','.join(v_chain)}[v{idx}]")
        v_labels.append(f"[v{idx}]")

    if count == 1:
        video_out_label = "[v0]"
    else:
        filters.append(f"{''.join(v_labels)}concat=n={count}:v=1:a=0[vout]")
        video_out_label = "[vout]"

    audio_out_labels: list[str] = []
    for ordinal, _stream in enumerate(audio_streams):
        a_labels: list[str] = []
        for idx, (c_dur, (_seek_t, _rel_frames, rel_start, _read_dur)) in enumerate(zip(clip_durs, clip_windows)):
            g_idx = global_start_idx + idx
            a_start = rel_start + v_phase
            a_end = a_start + c_dur
            a_chain = [
                "aresample=async=1:first_pts=0",
                f"atrim=start={a_start:.9f}:end={a_end:.9f}",
                "asetpts=PTS-STARTPTS",
                f"apad=whole_dur={c_dur:.9f}",
                f"atrim=duration={c_dur:.9f}",
                "asetpts=PTS-STARTPTS",
            ]
            if eff_audio_fade_sec > 0.001 and total_clips > 1:
                seg_fade = min(eff_audio_fade_sec, c_dur * 0.25)
                if seg_fade >= 0.005:
                    if g_idx > 0:
                        a_chain.append(f"afade=t=in:st=0:d={seg_fade:.6f}:curve=hsin")
                    if g_idx < total_clips - 1:
                        fade_out_start = max(0.0, c_dur - seg_fade)
                        a_chain.append(f"afade=t=out:st={fade_out_start:.6f}:d={seg_fade:.6f}:curve=hsin")
            filters.append(f"[{idx}:a:{ordinal}]{','.join(a_chain)}[a{ordinal}_{idx}]")
            a_labels.append(f"[a{ordinal}_{idx}]")
        if count == 1:
            audio_out_labels.append(f"[a{ordinal}_0]")
        else:
            filters.append(f"{''.join(a_labels)}concat=n={count}:v=0:a=1[aout{ordinal}]")
            audio_out_labels.append(f"[aout{ordinal}]")

    args += ["-filter_complex", ";".join(filters), "-map", video_out_label]
    for a_lbl in audio_out_labels:
        args += ["-map", a_lbl]
    if not is_chunk:
        args += ["-map_metadata", "0"]
    if chapters_idx is not None:
        args += ["-map_chapters", str(chapters_idx)]
    args += ["-sn", "-dn", "-fps_mode", "cfr", "-r", fps_expr]
    args += video_args
    # Force an IDR keyframe right at every clip join for instant chapter jumps and zero seek stalls
    if count > 1:
        join_times: list[str] = []
        cursor = 0.0
        for c_dur in clip_durs[:-1]:
            cursor += c_dur
            join_times.append(f"{cursor:.6f}")
        args += ["-force_key_frames", ",".join(join_times)]
    color_options = (
        ("-color_range", media.color_range),
        ("-colorspace", media.color_space),
        ("-color_trc", media.color_transfer),
        ("-color_primaries", media.color_primaries),
    )
    for flag, value in color_options:
        if value and value not in {"unknown", "reserved"}:
            args += [flag, value]
    display_aspect = _display_aspect_ratio(media)
    if display_aspect > 0:
        args += ["-aspect", f"{display_aspect:.9f}"]

    for ordinal, stream in enumerate(audio_streams):
        if is_chunk:
            # Lossless PCM intermediate prevents AAC priming/padding drift and double-encoding across chunks.
            sr = (stream.sample_rate if stream and stream.sample_rate else media.sample_rate) or 48_000
            ch = (stream.channels if stream and stream.channels else media.channels) or 2
            args += [f"-c:a:{ordinal}", "pcm_s16le", f"-ar:a:{ordinal}", str(sr), f"-ac:a:{ordinal}", str(ch)]
        else:
            if stream is None:
                a_args = _audio_encoder_args(media, tools, for_ts=False)
            else:
                a_args = _audio_encoder_args_for_stream(
                    stream.codec_name,
                    stream.bit_rate,
                    stream.sample_rate,
                    stream.channels,
                    tools,
                    for_ts=False,
                )
            args += _map_audio_stream_args(a_args, ordinal)
            if stream is not None:
                if stream.language:
                    args += [f"-metadata:s:a:{ordinal}", f"language={stream.language}"]
                if stream.title:
                    args += [f"-metadata:s:a:{ordinal}", f"title={stream.title}"]

    if Path(output_path).suffix.lower() in {".mp4", ".m4v", ".mov"}:
        args += ["-video_track_timescale", str(timescale)]
    if not is_chunk:
        args += _output_mux_args(output_path, media)
    args += [output_path]
    label = label_override or (f"Encoding video ({enc_name})" if _is_hw_encoder(enc_name) else "Encoding video")
    _run_ffmpeg(tools, args, expected, progress, log, cancel_event, label, stage_start, stage_span)


def export_accurate_same_format(
    tools: FFmpegTools,
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    output_path: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    hardware_preference: str = "software",
    audio_join_fade_ms: int = DEFAULT_AUDIO_JOIN_FADE_MS,
    join_transition: str = DEFAULT_JOIN_TRANSITION,
    chapters: Sequence[tuple[float, float, str]] | None = None,
) -> None:
    transition = normalize_join_transition(join_transition)
    if transition == "cross_dissolve" and len(ranges) > 1:
        export_cross_dissolve(
            tools,
            media,
            ranges,
            output_path,
            progress,
            log,
            cancel_event,
            hardware_preference=hardware_preference,
            chapters=chapters,
        )
        return
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    use_dip = transition == "dip_black" and len(ranges) > 1
    enc_name, _ = _video_encoder(media, tools, hardware_preference)
    with tempfile.TemporaryDirectory(prefix="video-cut-accurate-") as temp_name:
        temp = Path(temp_name)
        chapters_file = temp / "chapters.ffmeta"
        has_chapters = bool(chapters and _container_supports_chapters(output_path) and _write_chapters_ffmetadata(chapters, chapters_file))
        if _single_pass_accurate_eligible(media, ranges):
            _export_accurate_single_pass(
                tools,
                media,
                ranges,
                str(output),
                progress,
                log,
                cancel_event,
                hardware_preference=hardware_preference,
                audio_join_fade_ms=audio_join_fade_ms,
                use_dip=use_dip,
                chapters_file=str(chapters_file) if has_chapters else None,
            )
            return

        # >24 clips: encode balanced chunks of <=20 clips using the exact same shared-timeline
        # pre-roll pass into MOV/MKV with lossless PCM audio and exact video timescale, then
        # stream-copy video and encode audio once across the concatenated chunks.
        count = len(ranges)
        fps_expr, fps_num, timescale = _normalized_fps_expr(media)
        frame_counts, clip_durs = _allocate_frame_counts(ranges, fps_num)
        expected_aligned = sum(clip_durs)
        use_mov_chunks = media.video_codec.lower() in {"h264", "hevc", "h265", "mpeg4"}
        chunk_ext = ".mov" if use_mov_chunks else ".mkv"
        num_chunks = max(2, math.ceil(count / 20))
        chunk_size = math.ceil(count / num_chunks)
        chunk_ranges: list[tuple[int, int]] = [
            (start_i, min(count, start_i + chunk_size))
            for start_i in range(0, count, chunk_size)
        ]

        chunk_paths: list[str] = []
        encode_span = 0.86
        total_dur = expected_aligned or 1.0
        consumed = 0.0
        for c_idx, (s_i, e_i) in enumerate(chunk_ranges):
            c_path = temp / f"chunk-{c_idx:03d}{chunk_ext}"
            c_dur = sum(clip_durs[s_i:e_i])
            c_stage_start = encode_span * consumed / total_dur
            c_stage_span = encode_span * c_dur / total_dur
            c_label = (
                f"Encoding video group {c_idx + 1}/{len(chunk_ranges)}"
                + (f" ({enc_name})" if _is_hw_encoder(enc_name) else "")
            )
            _export_accurate_single_pass(
                tools,
                media,
                ranges[s_i:e_i],
                str(c_path),
                progress,
                log,
                cancel_event,
                hardware_preference=hardware_preference,
                audio_join_fade_ms=audio_join_fade_ms,
                use_dip=use_dip,
                chapters_file=None,
                frame_counts_override=frame_counts[s_i:e_i],
                is_chunk=True,
                global_start_idx=s_i,
                total_clip_count=count,
                stage_start=c_stage_start,
                stage_span=c_stage_span,
                label_override=c_label,
            )
            chunk_paths.append(str(c_path))
            consumed += c_dur

        concat_file = temp / "chunks.ffconcat"
        _write_concat_file(chunk_paths, concat_file, durations=None)
        audio_streams = [stream for stream in media.streams if stream.codec_type == "audio"] if media.has_audio else []
        if media.has_audio and not audio_streams:
            audio_streams = [None]

        join_args: list[str] = [
            "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-i", media.path,
        ]
        chapters_idx: int | None = None
        if has_chapters:
            chapters_idx = 2
            join_args += ["-f", "ffmetadata", "-i", str(chapters_file)]
        join_args += ["-map", "0:v:0"]
        for ordinal in range(len(audio_streams)):
            join_args += ["-map", f"0:a:{ordinal}"]
        join_args += ["-map_metadata", "1"]
        if chapters_idx is not None:
            join_args += ["-map_chapters", str(chapters_idx)]
        join_args += ["-sn", "-dn", "-c:v", "copy"]
        if not use_mov_chunks:
            join_args += ["-fflags", "+genpts", "-avoid_negative_ts", "make_zero"]
        for ordinal, stream in enumerate(audio_streams):
            if stream is None:
                a_args = _audio_encoder_args(media, tools, for_ts=False)
            else:
                a_args = _audio_encoder_args_for_stream(
                    stream.codec_name,
                    stream.bit_rate,
                    stream.sample_rate,
                    stream.channels,
                    tools,
                    for_ts=False,
                )
            join_args += _map_audio_stream_args(a_args, ordinal)
            if stream is not None:
                if stream.language:
                    join_args += [f"-metadata:s:a:{ordinal}", f"language={stream.language}"]
                if stream.title:
                    join_args += [f"-metadata:s:a:{ordinal}", f"title={stream.title}"]
        if Path(output_path).suffix.lower() in {".mp4", ".m4v", ".mov"}:
            join_args += ["-video_track_timescale", str(timescale)]
        join_args += _output_mux_args(output_path, media)
        join_args += [str(output)]
        _run_ffmpeg(
            tools, join_args, expected_aligned, progress, log, cancel_event,
            "Finalizing video and audio", encode_span, 1.0 - encode_span,
        )


def _render_cross_dissolve_pass(
    tools: FFmpegTools,
    media: MediaInfo,
    input_specs: Sequence[tuple[str, float | None, int]],
    overlap_frames: Sequence[int],
    destination: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    label: str,
    stage_start: float,
    stage_span: float,
    hardware_preference: str = "software",
    is_final_output: bool = True,
    chapters_file: str | None = None,
) -> tuple[float, int]:
    """Render one cross-dissolve pass across input_specs=(path, start_or_None, exact_frame_count).

    Every clip duration and every dissolve overlap is locked to an exact integer frame count,
    and source inputs use synchronized pre-roll + shared-timeline trimming so xfade and
    acrossfade stay locked within ~1ms across arbitrary clip counts.
    """
    count = len(input_specs)
    assert count >= 1 and len(overlap_frames) == max(0, count - 1)
    enc_name, video_args = _video_encoder(media, tools, hardware_preference)
    target_pix_fmt = media.pix_fmt if media.pix_fmt in {"yuv420p", "yuvj420p", "yuv422p", "yuv444p", "yuv420p10le"} else "yuv420p"
    fps_val, fps_num, timescale = _normalized_fps_expr(media)
    v_phase = _video_phase_offset(media, fps_num)

    audio_streams = [stream for stream in media.streams if stream.codec_type == "audio"] if media.has_audio else []
    if media.has_audio and not audio_streams:
        audio_streams = [None]

    args: list[str] = ["-y"]
    clip_windows: list[tuple[int, float, float]] = []  # (rel_frames, rel_start, phase)
    for src_path, start_sec, n_frames in input_specs:
        c_dur = n_frames / fps_num
        if start_sec is not None:
            seek_t, rel_frames, rel_start, read_dur = _build_preroll_clip_window(
                media, TimeRange(start_sec, start_sec + c_dur), c_dur, fps_num
            )
            args += ["-ss", f"{seek_t:.9f}", "-t", f"{read_dur:.9f}", "-i", src_path]
            clip_windows.append((rel_frames, rel_start, v_phase))
        else:
            args += ["-i", src_path]
            clip_windows.append((0, 0.0, 0.0))
    chapters_idx: int | None = None
    if is_final_output and chapters_file and Path(chapters_file).is_file():
        chapters_idx = len(input_specs)
        args += ["-f", "ffmetadata", "-i", chapters_file]

    filters: list[str] = []
    for idx, ((_src_path, _start_sec, n_frames), (rel_frames, _rel_start, phase)) in enumerate(
        zip(input_specs, clip_windows)
    ):
        filters.append(
            f"[{idx}:v:0]fps={fps_val}:start_time={phase:.9f}:round=near,format={target_pix_fmt},settb=AVTB,"
            f"trim=start_frame={rel_frames}:end_frame={rel_frames + n_frames},setpts=PTS-STARTPTS[v{idx}]"
        )
    if count == 1:
        video_out_label = "[v0]"
        running_frames = input_specs[0][2]
    else:
        prev_v = "[v0]"
        running_frames = input_specs[0][2]
        for idx in range(1, count):
            ov_f = max(0, min(int(overlap_frames[idx - 1]), running_frames - 1, input_specs[idx][2] - 1))
            out_v = "[vout]" if idx == count - 1 else f"[vx{idx}]"
            if ov_f >= 2:
                ov_sec = ov_f / fps_num
                offset_sec = max(0.0, (running_frames - ov_f) / fps_num)
                filters.append(f"{prev_v}[v{idx}]xfade=transition=fade:duration={ov_sec:.9f}:offset={offset_sec:.9f}{out_v}")
                running_frames = running_frames + input_specs[idx][2] - ov_f
            else:
                filters.append(f"{prev_v}[v{idx}]concat=n=2:v=1:a=0{out_v}")
                running_frames = running_frames + input_specs[idx][2]
            prev_v = out_v
        video_out_label = "[vout]"
    expected_dur = running_frames / fps_num

    audio_out_labels: list[str] = []
    for ordinal, _stream in enumerate(audio_streams):
        for idx, ((_src_path, _start_sec, n_frames), (_rel_frames, rel_start, phase)) in enumerate(
            zip(input_specs, clip_windows)
        ):
            c_dur = n_frames / fps_num
            a_start = rel_start + phase
            a_end = a_start + c_dur
            filters.append(
                f"[{idx}:a:{ordinal}]aresample=async=1:first_pts=0,"
                f"atrim=start={a_start:.9f}:end={a_end:.9f},asetpts=PTS-STARTPTS,"
                f"apad=whole_dur={c_dur:.9f},atrim=duration={c_dur:.9f},asetpts=PTS-STARTPTS[a{ordinal}_{idx}]"
            )
        if count == 1:
            audio_out_labels.append(f"[a{ordinal}_0]")
        else:
            prev_a = f"[a{ordinal}_0]"
            run_a_frames = input_specs[0][2]
            for idx in range(1, count):
                ov_f = max(0, min(int(overlap_frames[idx - 1]), run_a_frames - 1, input_specs[idx][2] - 1))
                out_a = f"[aout{ordinal}]" if idx == count - 1 else f"[ax{ordinal}_{idx}]"
                if ov_f >= 2:
                    ov_sec = ov_f / fps_num
                    filters.append(f"{prev_a}[a{ordinal}_{idx}]acrossfade=d={ov_sec:.9f}:c1=tri:c2=tri{out_a}")
                    run_a_frames = run_a_frames + input_specs[idx][2] - ov_f
                else:
                    filters.append(f"{prev_a}[a{ordinal}_{idx}]concat=n=2:v=0:a=1{out_a}")
                    run_a_frames = run_a_frames + input_specs[idx][2]
                prev_a = out_a
            audio_out_labels.append(f"[aout{ordinal}]")

    args += ["-filter_complex", ";".join(filters), "-map", video_out_label]
    for a_lbl in audio_out_labels:
        args += ["-map", a_lbl]
    if is_final_output:
        args += ["-map_metadata", "0"]
    if chapters_idx is not None:
        args += ["-map_chapters", str(chapters_idx)]
    args += ["-sn", "-dn", "-fps_mode", "cfr", "-r", fps_val]
    args += video_args
    color_options = (
        ("-color_range", media.color_range),
        ("-colorspace", media.color_space),
        ("-color_trc", media.color_transfer),
        ("-color_primaries", media.color_primaries),
    )
    for flag, value in color_options:
        if value and value not in {"unknown", "reserved"}:
            args += [flag, value]
    display_aspect = _display_aspect_ratio(media)
    if display_aspect > 0:
        args += ["-aspect", f"{display_aspect:.9f}"]

    for ordinal, stream in enumerate(audio_streams):
        if not is_final_output:
            sr = (stream.sample_rate if stream and stream.sample_rate else media.sample_rate) or 48_000
            ch = (stream.channels if stream and stream.channels else media.channels) or 2
            args += [f"-c:a:{ordinal}", "pcm_s16le", f"-ar:a:{ordinal}", str(sr), f"-ac:a:{ordinal}", str(ch)]
        else:
            if stream is None:
                a_args = _audio_encoder_args(media, tools, for_ts=False)
            else:
                a_args = _audio_encoder_args_for_stream(
                    stream.codec_name,
                    stream.bit_rate,
                    stream.sample_rate,
                    stream.channels,
                    tools,
                    for_ts=False,
                )
            args += _map_audio_stream_args(a_args, ordinal)
            if stream is not None:
                if stream.language:
                    args += [f"-metadata:s:a:{ordinal}", f"language={stream.language}"]
                if stream.title:
                    args += [f"-metadata:s:a:{ordinal}", f"title={stream.title}"]

    if Path(destination).suffix.lower() in {".mp4", ".m4v", ".mov"}:
        args += ["-video_track_timescale", str(timescale)]
    if is_final_output:
        args += _output_mux_args(destination, media)
    args += [destination]
    _run_ffmpeg(tools, args, expected_dur, progress, log, cancel_event, label, stage_start, stage_span)
    return expected_dur, running_frames


def export_cross_dissolve(
    tools: FFmpegTools,
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    output_path: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    hardware_preference: str = "software",
    fade_sec: float = DEFAULT_XFADE_SEC,
    chapters: Sequence[tuple[float, float, str]] | None = None,
) -> None:
    """Render retained ranges joined with smooth video xfade + audio acrossfade transitions."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    _fps_val, fps_num, _timescale = _normalized_fps_expr(media)
    frame_counts, _clip_durs = _allocate_frame_counts(ranges, fps_num)
    raw_overlaps = cross_dissolve_overlaps(ranges, fade_sec=fade_sec)
    overlap_frames = [
        max(0, min(int(round(ov * fps_num)), frame_counts[i] - 2, frame_counts[i + 1] - 2))
        if ov >= 0.05 else 0
        for i, ov in enumerate(raw_overlaps)
    ]
    with tempfile.TemporaryDirectory(prefix="video-cut-xfade-") as temp_name:
        temp = Path(temp_name)
        chapters_file = temp / "chapters.ffmeta"
        has_chapters = bool(chapters and _container_supports_chapters(output_path) and _write_chapters_ffmetadata(chapters, chapters_file))
        chap_arg = str(chapters_file) if has_chapters else None
        if len(ranges) <= 16:
            specs = [(media.path, item.start, nf) for item, nf in zip(ranges, frame_counts)]
            _render_cross_dissolve_pass(
                tools,
                media,
                specs,
                overlap_frames,
                str(output),
                progress,
                log,
                cancel_event,
                "Rendering cross-dissolve video",
                0.0,
                1.0,
                hardware_preference=hardware_preference,
                is_final_output=True,
                chapters_file=chap_arg,
            )
            return

        # Scale cleanly to large clip counts by rendering MOV/MKV+PCM chunks of <=12 clips,
        # then dissolving chunks with exact integer frame counts.
        chunk_size = 12
        chunk_ext = ".mov" if media.video_codec.lower() in {"h264", "hevc", "h265", "mpeg4"} else ".mkv"
        chunk_specs: list[tuple[str, float | None, int]] = []
        chunk_ov_frames: list[int] = []
        chunks = [
            (ranges[i : i + chunk_size], frame_counts[i : i + chunk_size])
            for i in range(0, len(ranges), chunk_size)
        ]
        chunk_span = 0.72 / len(chunks)
        offset_idx = 0
        for c_idx, (chunk_r, chunk_nf) in enumerate(chunks):
            c_len = len(chunk_r)
            c_ov = overlap_frames[offset_idx : offset_idx + c_len - 1]
            c_path = temp / f"xfade-chunk-{c_idx:03d}{chunk_ext}"
            _c_dur, c_frames = _render_cross_dissolve_pass(
                tools,
                media,
                [(media.path, item.start, nf) for item, nf in zip(chunk_r, chunk_nf)],
                c_ov,
                str(c_path),
                progress,
                log,
                cancel_event,
                f"Rendering cross-dissolve group {c_idx + 1}/{len(chunks)}",
                c_idx * chunk_span,
                chunk_span,
                hardware_preference=hardware_preference,
                is_final_output=False,
            )
            chunk_specs.append((str(c_path), None, c_frames))
            if offset_idx + c_len - 1 < len(overlap_frames):
                chunk_ov_frames.append(overlap_frames[offset_idx + c_len - 1])
            offset_idx += c_len
        _render_cross_dissolve_pass(
            tools,
            media,
            chunk_specs,
            chunk_ov_frames,
            str(output),
            progress,
            log,
            cancel_event,
            "Joining cross-dissolve groups",
            0.72,
            0.28,
            hardware_preference=hardware_preference,
            is_final_output=True,
            chapters_file=chap_arg,
        )


def _smart_pieces_for_range(media: MediaInfo, item: TimeRange, keyframes: Sequence[float]) -> list[tuple[str, TimeRange]]:
    tolerance = max(media.frame_duration * 0.65, 0.012)
    start_aligned = abs(nearest_keyframe(keyframes, item.start) - item.start) <= tolerance
    end_aligned = abs(nearest_keyframe(keyframes, item.end) - item.end) <= tolerance or abs(item.end - media.duration) <= tolerance
    copy_start = item.start if start_aligned else next_keyframe(keyframes, item.start + tolerance, inclusive=True)
    copy_end = item.end if end_aligned else previous_keyframe(keyframes, item.end - tolerance, inclusive=True)
    # Very short encoded edge fragments can be structurally weak in MPEG-TS,
    # especially for MPEG-2. Move the splice one GOP deeper rather than emit
    # a two- or three-frame transport-stream fragment.
    minimum_edge = max(0.25, media.frame_duration * 6)
    if not start_aligned and copy_start is not None and copy_start - item.start < minimum_edge:
        copy_start = next_keyframe(keyframes, copy_start, inclusive=False)
    if not end_aligned and copy_end is not None and item.end - copy_end < minimum_edge:
        copy_end = previous_keyframe(keyframes, copy_end, inclusive=False)
    pieces: list[tuple[str, TimeRange]] = []
    if copy_start is None or copy_end is None or copy_end - copy_start < max(0.35, media.frame_duration * 3):
        return [("encode", item)]
    if copy_start - item.start > tolerance:
        pieces.append(("encode", TimeRange(item.start, copy_start)))
    if copy_end - copy_start > tolerance:
        pieces.append(("copy", TimeRange(copy_start, copy_end)))
    if item.end - copy_end > tolerance:
        pieces.append(("encode", TimeRange(copy_end, item.end)))
    return pieces or [("copy", item)]


def _copy_piece_to_ts(
    tools: FFmpegTools,
    media: MediaInfo,
    item: TimeRange,
    destination: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    label: str,
    stage_start: float,
    stage_span: float,
) -> None:
    args = [
        "-y", "-ss", f"{item.start:.9f}", "-i", media.path, "-t", f"{item.duration:.9f}",
        "-map", "0:v:0", "-an", "-sn", "-dn", "-c:v", "copy",
        "-mpegts_flags", "+resend_headers", "-muxdelay", "0", "-muxpreload", "0",
        "-f", "mpegts", destination,
    ]
    _run_ffmpeg(tools, args, item.duration, progress, log, cancel_event, label, stage_start, stage_span)


def export_gop_edge_smart(
    tools: FFmpegTools,
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    keyframes: Sequence[float],
    output_path: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    audio_join_fade_ms: int = DEFAULT_AUDIO_JOIN_FADE_MS,
    hardware_preference: str = "software",
    chapters: Sequence[tuple[float, float, str]] | None = None,
) -> None:
    plan: list[tuple[str, TimeRange]] = []
    for item in ranges:
        plan.extend(_smart_pieces_for_range(media, item, keyframes))
    expected = total_duration(ranges)
    with tempfile.TemporaryDirectory(prefix="video-cut-smart-") as temp_name:
        temp = Path(temp_name)
        chapters_file = temp / "chapters.ffmeta"
        has_chapters = bool(chapters and _container_supports_chapters(output_path) and _write_chapters_ffmetadata(chapters, chapters_file))
        pieces: list[str] = []
        work_total = sum(item.duration for _, item in plan) or 1.0
        consumed = 0.0
        render_span = 0.76
        for index, (action, item) in enumerate(plan):
            piece = temp / f"smart-{index:04d}.ts"
            stage_start = render_span * consumed / work_total
            stage_span = render_span * item.duration / work_total
            label = f"{'Re-encoding edge' if action == 'encode' else 'Copying GOPs'} {index + 1}/{len(plan)}"
            if action == "encode":
                # Keep edge re-encodes bitstream-compatible with stream-copied interior GOPs
                # (exact B-frame count, profile, closed GOP, repeated SPS/PPS) so hardware decoders
                # never stall at splice boundaries.
                _encode_piece(
                    tools, media, item, str(piece), "mpegts", progress, log, cancel_event,
                    label, stage_start, stage_span, include_audio=False,
                    hardware_preference="software",
                    max_b_frames=media.has_b_frames,
                )
            else:
                _copy_piece_to_ts(
                    tools, media, item, str(piece), progress, log, cancel_event,
                    label, stage_start, stage_span,
                )
            pieces.append(str(piece))
            consumed += item.duration
        concat_file = temp / "smart.ffconcat"
        _write_concat_file(pieces, concat_file, [item.duration for _action, item in plan])
        combined = temp / "combined-video.ts"
        _run_ffmpeg(
            tools,
            [
                "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
                "-map", "0:v:0", "-c:v", "copy", "-an",
                "-fflags", "+genpts", "-avoid_negative_ts", "make_zero",
                "-f", "mpegts", str(combined),
            ],
            expected, progress, log, cancel_event,
            "Joining smart-render video pieces", render_span, 0.08,
        )
        audio_paths: list[str] = []
        if media.has_audio:
            audio_streams = [stream for stream in media.streams if stream.codec_type == "audio"]
            if not audio_streams:
                audio_streams = [None]
            audio_span = 0.10 / len(audio_streams)
            for ordinal, stream in enumerate(audio_streams):
                audio = temp / f"joined-audio-{ordinal:02d}.mka"
                _render_joined_audio(
                    tools, media, ranges, str(audio), progress, log, cancel_event,
                    0.84 + audio_span * ordinal, audio_span,
                    stream_ordinal=ordinal,
                    stream_info=stream,
                    join_fade_sec=max(0, int(audio_join_fade_ms)) / 1000.0,
                )
                audio_paths.append(str(audio))
        _mux_video_and_audio(
            tools, media, str(combined), audio_paths, output_path, expected,
            progress, log, cancel_event, 0.94, 0.06,
            chapters_file=str(chapters_file) if has_chapters else None,
        )


# ------------------------------- validation/api -------------------------------

def validate_output(
    tools: FFmpegTools,
    media: MediaInfo,
    output_path: str,
    expected_duration: float,
    boundaries: Sequence[float] = (),
    log: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
    full_decode: bool = True,
) -> MediaInfo:
    output = Path(output_path)
    if not output.is_file() or output.stat().st_size < 1024:
        raise VideoEngineError("The output file was not created correctly.")
    if full_decode:
        try:
            _run_capture(
                [tools.ffmpeg, "-v", "error", "-i", str(output), "-map", "0:v:0", "-f", "null", "-"],
                cancel_event=cancel_event,
                label="Output decode validation",
            )
        except VideoEngineError as exc:
            raise VideoEngineError("Output decode validation failed:\n" + str(exc)[-2000:]) from exc
    result = probe_media(tools, str(output), cancel_event=cancel_event)
    tolerance = max(0.35, media.frame_duration * 5, expected_duration * 0.008)
    if abs(result.duration - expected_duration) > tolerance:
        raise VideoEngineError(
            f"Output duration differs from the edit plan by {abs(result.duration - expected_duration):.3f}s "
            f"(expected {expected_duration:.3f}s, got {result.duration:.3f}s)."
        )
    expected_aspect = _display_aspect_ratio(media)
    actual_aspect = _display_aspect_ratio(result)
    if expected_aspect > 0 and actual_aspect > 0:
        aspect_error = abs(actual_aspect - expected_aspect) / expected_aspect
        if aspect_error > 0.02:
            raise VideoEngineError(
                "Output display aspect ratio changed from "
                f"{expected_aspect:.3f}:1 to {actual_aspect:.3f}:1."
            )
    if result.video_codec != media.video_codec:
        raise VideoEngineError(
            f"Output codec changed from {media.video_codec} to {result.video_codec}; same-format validation failed."
        )
    if not full_decode:
        sample_points = sorted(set(round(value, 6) for value in [*boundaries, 0.0, max(0.0, result.duration - 0.35)]))
        if len(sample_points) > 10:
            # Always keep first, last, and up to 8 evenly spaced interior joins
            step = max(1, (len(sample_points) - 2) // 8)
            sample_points = [sample_points[0]] + sample_points[1:-1:step][:8] + [sample_points[-1]]

        def _check_boundary(boundary: float) -> None:
            start = max(0.0, boundary - 0.16)
            try:
                _run_capture(
                    [tools.ffmpeg, "-v", "error", "-ss", f"{start:.6f}", "-i", str(output), "-t", "0.35", "-map", "0:v:0", "-f", "null", "-"],
                    cancel_event=cancel_event,
                    label="Boundary decode validation",
                )
            except VideoEngineError as exc:
                raise VideoEngineError(f"Boundary decode validation failed near {format_time(boundary)}.") from exc

        if len(sample_points) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(sample_points))) as pool:
                for fut in [pool.submit(_check_boundary, pt) for pt in sample_points]:
                    fut.result()
        elif sample_points:
            _check_boundary(sample_points[0])
    if log:
        mode = "full decode" if full_decode else "structural + boundary"
        log(f"Validation passed ({mode}): {result.video_codec}, {result.width}x{result.height}, {result.duration:.3f}s")
    return result


def export_video(
    tools: FFmpegTools,
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    output_path: str,
    requested_mode: str = "Smart Auto",
    keyframes: Sequence[float] | None = None,
    progress: ProgressCallback | None = None,
    log: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
    hardware_preference: str = "software",
    deep_validation: bool = False,
    audio_join_fade_ms: int = DEFAULT_AUDIO_JOIN_FADE_MS,
    join_transition: str = DEFAULT_JOIN_TRANSITION,
    chapter_titles: Sequence[str] | None = None,
) -> ExportResult:
    destination = str(Path(output_path).resolve())
    if Path(destination) == Path(media.path):
        raise VideoEngineError("Choose a different output filename; the source file cannot be overwritten.")
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    exact = normalize_ranges(ranges, media.duration)
    if not exact:
        raise VideoEngineError("No retained ranges are available for export.")
    transition = normalize_join_transition(join_transition)
    frames = list(keyframes or scan_keyframes(tools, media, progress, cancel_event))
    plan = build_export_plan(media, exact, requested_mode, frames, destination, join_transition=transition)
    if log:
        log(plan.description)
        for warning in plan.warnings:
            log("Warning: " + warning)
    effective_transition = transition if plan.selected_mode == "Accurate Same-Format" else "clean"
    expected = planned_output_duration(plan.working_ranges, effective_transition)
    chapters = _build_output_chapters(plan.working_ranges, chapter_titles, effective_transition)
    overlaps = cross_dissolve_overlaps(plan.working_ranges) if effective_transition == "cross_dissolve" else []
    boundaries: list[float] = []
    cursor = 0.0
    for idx, item in enumerate(plan.working_ranges[:-1]):
        cursor += item.duration - (overlaps[idx] if idx < len(overlaps) else 0.0)
        boundaries.append(cursor)

    fallback_reason = ""
    used_mode = plan.selected_mode
    validation_mode = "full"
    encoder_name = ""
    if plan.selected_mode == "Fast Copy":
        encoder_name = (
            "video stream copy; audio realigned"
            if _copy_audio_realign_required(media, plan.working_ranges)
            else "stream copy"
        )
    try:
        if plan.selected_mode == "Fast Copy":
            export_fast_copy(
                tools, media, plan.working_ranges, destination, progress, log, cancel_event,
                audio_join_fade_ms=audio_join_fade_ms,
                chapters=chapters,
            )
            validation_mode = "full" if deep_validation else "quick"
        elif plan.selected_mode == "GOP-Edge Smart Render":
            export_gop_edge_smart(
                tools, media, plan.working_ranges, frames, destination, progress, log, cancel_event,
                audio_join_fade_ms=audio_join_fade_ms,
                hardware_preference=hardware_preference,
                chapters=chapters,
            )
            encoder_name = "hybrid smart render"
        else:
            encoder_name, _ = _video_encoder(media, tools, hardware_preference)
            validation_mode = "full" if deep_validation else "quick"
            try:
                export_accurate_same_format(
                    tools, media, plan.working_ranges, destination, progress, log, cancel_event,
                    hardware_preference=hardware_preference,
                    audio_join_fade_ms=audio_join_fade_ms,
                    join_transition=transition,
                    chapters=chapters,
                )
            except VideoEngineError:
                if hardware_preference.lower() in {"auto", "hardware", "gpu"} and _is_hw_encoder(encoder_name):
                    if log:
                        log(f"Hardware encoder {encoder_name} failed; retrying with software encoding.")
                    Path(destination).unlink(missing_ok=True)
                    encoder_name, _ = _video_encoder(media, tools, "software")
                    export_accurate_same_format(
                        tools, media, plan.working_ranges, destination, progress, log, cancel_event,
                        hardware_preference="software",
                        audio_join_fade_ms=audio_join_fade_ms,
                        join_transition=transition,
                        chapters=chapters,
                    )
                else:
                    raise
        result_info = validate_output(
            tools, media, destination, expected, boundaries, log,
            cancel_event=cancel_event,
            full_decode=validation_mode == "full",
        )
    except VideoEngineError as exc:
        if requested_mode == "Smart Auto" and plan.selected_mode in {"Fast Copy", "GOP-Edge Smart Render"}:
            fallback_reason = str(exc)
            if log:
                log(f"Smart path validation failed; using accurate same-format fallback: {fallback_reason}")
            Path(destination).unlink(missing_ok=True)
            used_mode = "Accurate Same-Format (fallback)"
            encoder_name, _ = _video_encoder(media, tools, hardware_preference)
            fallback_chapters = _build_output_chapters(exact, chapter_titles, transition)
            try:
                export_accurate_same_format(
                    tools, media, exact, destination, progress, log, cancel_event,
                    hardware_preference=hardware_preference,
                    audio_join_fade_ms=audio_join_fade_ms,
                    join_transition=transition,
                    chapters=fallback_chapters,
                )
            except VideoEngineError:
                if hardware_preference.lower() in {"auto", "hardware", "gpu"} and _is_hw_encoder(encoder_name):
                    encoder_name, _ = _video_encoder(media, tools, "software")
                    export_accurate_same_format(
                        tools, media, exact, destination, progress, log, cancel_event,
                        hardware_preference="software",
                        audio_join_fade_ms=audio_join_fade_ms,
                        join_transition=transition,
                        chapters=fallback_chapters,
                    )
                else:
                    raise
            expected = planned_output_duration(exact, transition)
            overlaps = cross_dissolve_overlaps(exact) if transition == "cross_dissolve" else []
            boundaries = []
            cursor = 0.0
            for idx, item in enumerate(exact[:-1]):
                cursor += item.duration - (overlaps[idx] if idx < len(overlaps) else 0.0)
                boundaries.append(cursor)
            validation_mode = "full"
            result_info = validate_output(
                tools, media, destination, expected, boundaries, log,
                cancel_event=cancel_event,
                full_decode=True,
            )
        else:
            Path(destination).unlink(missing_ok=True)
            raise
    if progress:
        progress(1.0, "Export complete")
    return ExportResult(
        output_path=destination,
        requested_mode=requested_mode,
        used_mode=used_mode,
        expected_duration=expected,
        actual_duration=result_info.duration,
        keyframes=len(frames),
        output_size=result_info.size,
        format_name=result_info.format_name,
        format_long_name=result_info.format_long_name,
        video_codec=result_info.video_codec,
        audio_codec=result_info.audio_codec if result_info.has_audio else "",
        fallback_reason=fallback_reason,
        validation_mode=validation_mode,
        encoder_name=encoder_name,
    )


def extract_preview_frame(
    tools: FFmpegTools,
    media_path: str,
    position: float,
    destination: str,
    width: int = 720,
    height: int = 405,
) -> None:
    command = [
        tools.ffmpeg,
        "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{max(0.0, position):.6f}",
        "-i", media_path,
        "-frames:v", "1",
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1",
        destination,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", **_subprocess_options())
    if completed.returncode != 0:
        raise VideoEngineError(completed.stderr.strip() or "Preview extraction failed")


def extract_thumbnail_strip(
    tools: FFmpegTools,
    media_path: str,
    start: float,
    end: float,
    destination: str,
    count: int = 12,
    thumb_width: int = 160,
    thumb_height: int = 90,
    cancel_event: threading.Event | None = None,
) -> None:
    """Render evenly-spaced thumbnails quickly via keyframe seeks (falls back to linear decode)."""
    count = max(3, min(24, int(count)))
    start = max(0.0, float(start))
    end = max(start + 0.1, float(end))
    span = end - start
    # Fast path: single multi-input keyframe-seek command (10-30x faster on long videos)
    timestamps = [start + (span * (idx + 0.5) / float(count)) for idx in range(count)]
    fast_cmd: list[str] = [tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    scale_expr = f"scale={thumb_width}:{thumb_height}:force_original_aspect_ratio=increase,crop={thumb_width}:{thumb_height},setsar=1"
    filters: list[str] = []
    labels: list[str] = []
    for idx, ts in enumerate(timestamps):
        fast_cmd += ["-noaccurate_seek", "-ss", f"{ts:.3f}", "-i", media_path]
        filters.append(f"[{idx}:v:0]{scale_expr}[t{idx}]")
        labels.append(f"[t{idx}]")
    filters.append(f"{''.join(labels)}hstack=inputs={count}[out]")
    fast_cmd += ["-filter_complex", ";".join(filters), "-map", "[out]", "-frames:v", "1", "-q:v", "4", destination]
    try:
        _run_capture(fast_cmd, cancel_event=cancel_event, label="Timeline thumbnail extraction")
        if Path(destination).is_file() and Path(destination).stat().st_size > 200:
            return
    except VideoEngineError:
        if cancel_event and cancel_event.is_set():
            raise

    # Fallback for streams where direct seeking is unsupported
    interval = max(span / count, 0.04)
    vf = (
        f"fps=1/{interval:.9f},"
        f"scale={thumb_width}:{thumb_height}:force_original_aspect_ratio=increase,"
        f"crop={thumb_width}:{thumb_height},setsar=1,tile={count}x1"
    )
    command = [
        tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.6f}", "-i", media_path,
        "-t", f"{span:.6f}", "-vf", vf,
        "-frames:v", "1", destination,
    ]
    _run_capture(command, cancel_event=cancel_event, label="Timeline thumbnail extraction")


def extract_waveform_image(
    tools: FFmpegTools,
    media_path: str,
    destination: str,
    width: int = 1800,
    height: int = 180,
    cancel_event: threading.Event | None = None,
) -> bool:
    """Render the primary audio stream into a transparent waveform image."""
    command = [
        tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", media_path, "-vn", "-filter_complex",
        f"aformat=channel_layouts=mono,showwavespic=s={max(400, width)}x{max(80, height)}:colors=white",
        "-frames:v", "1", destination,
    ]
    try:
        _run_capture(command, cancel_event=cancel_event, label="Waveform extraction")
        return Path(destination).is_file() and Path(destination).stat().st_size > 0
    except VideoEngineError:
        Path(destination).unlink(missing_ok=True)
        return False


def detect_scene_changes(
    tools: FFmpegTools,
    media: MediaInfo,
    threshold: float = 0.42,
    cancel_event: threading.Event | None = None,
) -> list[float]:
    """Return likely scene-cut timestamps for navigation suggestions."""
    threshold = min(0.95, max(0.05, float(threshold)))
    command = [
        tools.ffmpeg, "-hide_banner", "-loglevel", "info",
        "-i", media.path, "-an", "-vf",
        f"select='gt(scene,{threshold:.3f})',showinfo", "-f", "null", "-",
    ]
    _stdout, stderr = _run_capture(command, cancel_event=cancel_event, label="Scene analysis")
    values = [float(match.group(1)) for match in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", stderr)]
    return sorted(set(round(value, 3) for value in values if 0 < value < media.duration))


def detect_black_ranges(
    tools: FFmpegTools,
    media: MediaInfo,
    minimum_duration: float = 0.35,
    picture_threshold: float = 0.10,
    cancel_event: threading.Event | None = None,
) -> list[TimeRange]:
    """Find sustained black sections that are useful as cut/navigation hints."""
    command = [
        tools.ffmpeg, "-hide_banner", "-loglevel", "info",
        "-i", media.path, "-an", "-vf",
        f"blackdetect=d={max(0.05, minimum_duration):.3f}:pic_th={min(0.99, max(0.01, picture_threshold)):.3f}",
        "-f", "null", "-",
    ]
    _stdout, stderr = _run_capture(command, cancel_event=cancel_event, label="Black-frame analysis")
    ranges: list[TimeRange] = []
    for match in re.finditer(r"black_start:([0-9.]+)\s+black_end:([0-9.]+)", stderr):
        start, end = float(match.group(1)), float(match.group(2))
        if end > start:
            ranges.append(TimeRange(start, end))
    return normalize_ranges(ranges, media.duration, gap_tolerance=0.02)


def available_hardware_encoders(tools: FFmpegTools, media: MediaInfo) -> list[str]:
    working = _working_hw_encoders(tools)
    codec = media.video_codec.lower()
    candidates = {
        "h264": ("h264_nvenc", "h264_qsv", "h264_amf"),
        "hevc": ("hevc_nvenc", "hevc_qsv", "hevc_amf"),
        "h265": ("hevc_nvenc", "hevc_qsv", "hevc_amf"),
        "av1": ("av1_nvenc", "av1_qsv", "av1_amf"),
    }.get(codec, ())
    return [name for name in candidates if name in working]
