from __future__ import annotations

import bisect
from collections import deque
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


def _video_encoder(
    media: MediaInfo,
    tools: FFmpegTools,
    hardware_preference: str = "software",
) -> tuple[str, list[str]]:
    encoders = _encoder_inventory(tools)
    fast_test = os.environ.get("VCJ_TEST_FAST") == "1"
    preset = "ultrafast" if fast_test else "medium"
    codec = media.video_codec.lower()
    pix_fmt = media.pix_fmt if media.pix_fmt in {"yuv420p", "yuvj420p", "yuv422p", "yuv444p", "yuv420p10le"} else "yuv420p"
    use_hardware = hardware_preference.lower() in {"auto", "hardware", "gpu"} and not fast_test
    if use_hardware and codec == "h264":
        if "h264_nvenc" in encoders:
            return "h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18", "-pix_fmt", "yuv420p"]
        if "h264_qsv" in encoders:
            return "h264_qsv", ["-c:v", "h264_qsv", "-global_quality", "18", "-pix_fmt", "nv12"]
        if "h264_amf" in encoders:
            return "h264_amf", ["-c:v", "h264_amf", "-quality", "quality", "-qp_i", "18", "-qp_p", "20", "-pix_fmt", "nv12"]
    if use_hardware and codec in {"hevc", "h265"}:
        if "hevc_nvenc" in encoders:
            return "hevc_nvenc", ["-c:v", "hevc_nvenc", "-preset", "p5", "-cq", "19", "-pix_fmt", "p010le" if "10" in pix_fmt else "yuv420p"]
        if "hevc_qsv" in encoders:
            return "hevc_qsv", ["-c:v", "hevc_qsv", "-global_quality", "19", "-pix_fmt", "p010le" if "10" in pix_fmt else "nv12"]
        if "hevc_amf" in encoders:
            return "hevc_amf", ["-c:v", "hevc_amf", "-quality", "quality", "-qp_i", "19", "-qp_p", "21"]
    if codec == "h264" and "libx264" in encoders:
        args = ["-c:v", "libx264", "-preset", preset, "-crf", "17", "-pix_fmt", pix_fmt]
        profile = media.profile.lower()
        if profile in {"baseline", "main", "high"}:
            args += ["-profile:v", profile]
        args += ["-x264-params", "open-gop=0:repeat-headers=1"]
        return "libx264", args
    if codec in {"hevc", "h265"} and "libx265" in encoders:
        args = ["-c:v", "libx265", "-preset", preset, "-crf", "18", "-pix_fmt", pix_fmt,
                "-x265-params", "open-gop=0:repeat-headers=1"]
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

def edge_smart_eligible(media: MediaInfo, output_path: str) -> tuple[bool, str]:
    extension = Path(output_path).suffix.lower()
    if abs(_normalized_rotation(media.rotation)) > 0.5:
        return False, "Rotated video uses the accurate same-codec path so every frame keeps the same orientation."
    if media.has_audio:
        return False, (
            "GOP-edge splices can shift video timestamps relative to separately joined audio; "
            "the accurate same-codec path keeps both timelines aligned."
        )
    if media.video_codec not in {"h264", "mpeg2video"}:
        return False, "GOP-edge smart rendering is currently limited to H.264 and MPEG-2."
    if media.field_order not in {"progressive", "unknown", ""}:
        return False, "Interlaced material uses the accurate same-codec path for safety."
    if media.video_codec == "h264" and media.pix_fmt not in {"yuv420p", "yuvj420p"}:
        return False, f"H.264 {media.pix_fmt} is outside the strict smart-render profile."
    if extension not in {".mp4", ".m4v", ".mov", ".mkv", ".ts", ".m2ts", ".mts", ".mpg", ".mpeg", ".vob"}:
        return False, "The selected container is not enabled for GOP-edge smart rendering."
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
) -> ExportPlan:
    exact = normalize_ranges(ranges, media.duration)
    if not exact:
        raise VideoEngineError("No video remains after applying the edit ranges.")
    warnings: list[str] = []
    aligned = is_keyframe_aligned(exact, keyframes, media.frame_duration, media.duration)
    if requested_mode == "Fast Copy (keyframes)":
        working = snap_ranges_to_keyframes(exact, keyframes, media.duration)
        shifts = []
        for before, after in zip(exact, working):
            shifts.append(max(abs(before.start - after.start), abs(before.end - after.end)))
        if any(shift > media.frame_duration for shift in shifts):
            warnings.append("Copy mode moved one or more cuts to the nearest keyframe.")
        sync_warning = _copy_audio_realign_warning(media, working)
        if sync_warning:
            warnings.append(sync_warning)
        return ExportPlan(requested_mode, "Fast Copy", exact, working, list(keyframes),
                          "Video stream copy at keyframe boundaries; audio is realigned when B-frame cuts require it.", warnings)
    if requested_mode == "Accurate Same-Format":
        warnings.extend(_rendered_stream_warnings(media))
        return ExportPlan(requested_mode, "Accurate Same-Format", exact, exact, list(keyframes),
                          "Every retained source range is encoded once with the source codec, then joined.", warnings)
    # Smart Auto
    if aligned:
        sync_warning = _copy_audio_realign_warning(media, exact)
        if sync_warning:
            warnings.append(sync_warning)
        return ExportPlan(requested_mode, "Fast Copy", exact, exact, list(keyframes),
                          "All cuts are keyframe-aligned, so the video can be stream-copied.", warnings)
    eligible, reason = edge_smart_eligible(media, output_path)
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


def export_fast_copy(
    tools: FFmpegTools,
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    output_path: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
) -> None:
    with tempfile.TemporaryDirectory(prefix="video-cut-copy-") as temp_name:
        concat_file = Path(temp_name) / "ranges.ffconcat"
        lines = ["ffconcat version 1.0\n"]
        for item in ranges:
            lines.append(f"file '{_quote_concat_path(media.path)}'\n")
            lines.append(f"inpoint {item.start:.9f}\n")
            lines.append(f"outpoint {item.end:.9f}\n")
            # The concat demuxer otherwise infers a segment's duration from
            # packet boundaries. Audio and video packet durations differ, so
            # that estimate can move later audio segments out of sync.
            lines.append(f"duration {item.duration:.9f}\n")
        concat_file.write_text("".join(lines), encoding="utf-8")
        expected = total_duration(ranges)
        if _copy_audio_realign_required(media, ranges):
            if log:
                log("Copy mode is re-encoding audio to match B-frame video timestamps; video remains stream-copied.")
            extension = Path(output_path).suffix or ".mkv"
            copied_streams = Path(temp_name) / f"copied-streams{extension}"
            copy_args = [
                "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
                "-map", "0", "-map", "-0:a", "-c", "copy",
                "-fflags", "+genpts", "-avoid_negative_ts", "make_zero",
            ] + _output_mux_args(str(copied_streams), media) + [str(copied_streams)]
            _run_ffmpeg(
                tools, copy_args, expected, progress, log, cancel_event,
                "Copying selected video and auxiliary streams", 0.0, 0.72,
            )

            audio_streams = [stream for stream in media.streams if stream.codec_type == "audio"]
            if not audio_streams:
                audio_streams = [None]
            tolerance = max(media.frame_duration * 0.1, 0.001)
            segment_offsets = [
                media.frame_duration if item.start > tolerance else 0.0
                for item in ranges
            ]
            audio_paths: list[str] = []
            audio_span = 0.18 / len(audio_streams)
            for ordinal, stream in enumerate(audio_streams):
                audio_path = Path(temp_name) / f"joined-audio-{ordinal:02d}.mka"
                _render_joined_audio(
                    tools, media, ranges, str(audio_path), progress, log, cancel_event,
                    0.72 + audio_span * ordinal, audio_span,
                    stream_ordinal=ordinal,
                    stream_info=stream,
                    segment_start_offsets=segment_offsets,
                )
                audio_paths.append(str(audio_path))
            _mux_video_and_audio(
                tools, media, str(copied_streams), audio_paths, output_path, expected,
                progress, log, cancel_event, 0.90, 0.10,
                copy_non_audio_streams=True,
            )
            return

        args = [
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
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
) -> None:
    _, video_args = _video_encoder(media, tools, hardware_preference)
    audio_args = _audio_encoder_args(media, tools, for_ts=(container == "mpegts")) if include_audio else []
    args = [
        "-y", "-ss", f"{item.start:.9f}", "-i", media.path, "-t", f"{item.duration:.9f}",
    ] + (["-map", "0:v:0", "-map", "0:a:0"] if include_audio and media.has_audio else ["-map", "0:v:0"]) + ["-sn", "-dn"]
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
        filters.append(
            f"[s{index}]{segment_filters},"
            f"apad=whole_dur={item.duration:.9f},atrim=duration={item.duration:.9f}[a{index}]"
        )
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
    if copy_non_audio_streams:
        args += ["-map", "0", "-map", "-0:a"]
    else:
        args += ["-map", "0:v:0"]
    for index in range(len(audio_paths)):
        args += ["-map", f"{index + 1}:a:0"]
    args += ["-map_metadata", str(metadata_index)]
    # Do not apply make_zero here: the independently assembled video can have
    # negative decode timestamps while its presentation timeline starts at 0.
    # Shifting every stream to make DTS nonnegative changes the video PTS
    # relative to the already aligned audio stream.
    args += ["-c", "copy", "-fflags", "+genpts", "-avoid_negative_ts", "disabled",
             "-t", f"{expected_duration:.9f}"]
    args += _output_mux_args(output_path, media) + [output_path]
    _run_ffmpeg(
        tools, args, expected_duration, progress, log, cancel_event,
        "Writing final container", stage_start, stage_span,
    )


def export_accurate_same_format(
    tools: FFmpegTools,
    media: MediaInfo,
    ranges: Sequence[TimeRange],
    output_path: str,
    progress: ProgressCallback | None,
    log: LogCallback | None,
    cancel_event: threading.Event | None,
    hardware_preference: str = "software",
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = total_duration(ranges)
    with tempfile.TemporaryDirectory(prefix="video-cut-accurate-") as temp_name:
        temp = Path(temp_name)
        pieces: list[str] = []
        count = len(ranges)
        encode_span = 0.76
        for index, item in enumerate(ranges):
            piece = temp / f"piece-{index:04d}.mkv"
            _encode_piece(
                tools, media, item, str(piece), "matroska", progress, log, cancel_event,
                f"Encoding video range {index + 1}/{count}",
                encode_span * index / count,
                encode_span / count,
                include_audio=False,
                hardware_preference=hardware_preference,
            )
            pieces.append(str(piece))
        concat_file = temp / "pieces.ffconcat"
        _write_concat_file(pieces, concat_file, [item.duration for item in ranges])
        combined_video = temp / "combined-video.mkv"
        _run_ffmpeg(
            tools,
            [
                "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
                "-map", "0:v:0", "-c:v", "copy", "-an",
                "-fflags", "+genpts", "-avoid_negative_ts", "make_zero", str(combined_video),
            ],
            expected, progress, log, cancel_event,
            "Joining encoded video ranges", encode_span, 0.08,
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
                )
                audio_paths.append(str(audio))
        _mux_video_and_audio(
            tools, media, str(combined_video), audio_paths, output_path, expected,
            progress, log, cancel_event, 0.94, 0.06,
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
) -> None:
    plan: list[tuple[str, TimeRange]] = []
    for item in ranges:
        plan.extend(_smart_pieces_for_range(media, item, keyframes))
    expected = total_duration(ranges)
    with tempfile.TemporaryDirectory(prefix="video-cut-smart-") as temp_name:
        temp = Path(temp_name)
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
                _encode_piece(
                    tools, media, item, str(piece), "mpegts", progress, log, cancel_event,
                    label, stage_start, stage_span, include_audio=False,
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
                )
                audio_paths.append(str(audio))
        _mux_video_and_audio(
            tools, media, str(combined), audio_paths, output_path, expected,
            progress, log, cancel_event, 0.94, 0.06,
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
    sample_points = list(boundaries)
    if not full_decode:
        sample_points.extend([0.0, max(0.0, result.duration - 0.35)])
    for boundary in sorted(set(round(value, 6) for value in sample_points)):
        start = max(0.0, boundary - 0.16)
        try:
            _run_capture(
                [tools.ffmpeg, "-v", "error", "-ss", f"{start:.6f}", "-i", str(output), "-t", "0.35", "-map", "0:v:0", "-f", "null", "-"],
                cancel_event=cancel_event,
                label="Boundary decode validation",
            )
        except VideoEngineError as exc:
            raise VideoEngineError(f"Boundary decode validation failed near {format_time(boundary)}.")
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
) -> ExportResult:
    destination = str(Path(output_path).resolve())
    if Path(destination) == Path(media.path):
        raise VideoEngineError("Choose a different output filename; the source file cannot be overwritten.")
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    exact = normalize_ranges(ranges, media.duration)
    if not exact:
        raise VideoEngineError("No retained ranges are available for export.")
    frames = list(keyframes or scan_keyframes(tools, media, progress, cancel_event))
    plan = build_export_plan(media, exact, requested_mode, frames, destination)
    if log:
        log(plan.description)
        for warning in plan.warnings:
            log("Warning: " + warning)
    expected = total_duration(plan.working_ranges)
    boundaries: list[float] = []
    cursor = 0.0
    for item in plan.working_ranges[:-1]:
        cursor += item.duration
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
            export_fast_copy(tools, media, plan.working_ranges, destination, progress, log, cancel_event)
            validation_mode = "full" if deep_validation else "quick"
        elif plan.selected_mode == "GOP-Edge Smart Render":
            export_gop_edge_smart(tools, media, plan.working_ranges, frames, destination, progress, log, cancel_event)
            encoder_name = "hybrid smart render"
        else:
            encoder_name, _ = _video_encoder(media, tools, hardware_preference)
            try:
                export_accurate_same_format(
                    tools, media, plan.working_ranges, destination, progress, log, cancel_event,
                    hardware_preference=hardware_preference,
                )
            except VideoEngineError:
                if hardware_preference.lower() in {"auto", "hardware", "gpu"} and encoder_name not in {"libx264", "libx265", "mpeg2video", "mpeg4", "libvpx-vp9", "libvpx", "libsvtav1", "libaom-av1"}:
                    if log:
                        log(f"Hardware encoder {encoder_name} failed; retrying with software encoding.")
                    Path(destination).unlink(missing_ok=True)
                    encoder_name, _ = _video_encoder(media, tools, "software")
                    export_accurate_same_format(
                        tools, media, plan.working_ranges, destination, progress, log, cancel_event,
                        hardware_preference="software",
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
            try:
                export_accurate_same_format(
                    tools, media, exact, destination, progress, log, cancel_event,
                    hardware_preference=hardware_preference,
                )
            except VideoEngineError:
                if hardware_preference.lower() in {"auto", "hardware", "gpu"}:
                    encoder_name, _ = _video_encoder(media, tools, "software")
                    export_accurate_same_format(
                        tools, media, exact, destination, progress, log, cancel_event,
                        hardware_preference="software",
                    )
                else:
                    raise
            expected = total_duration(exact)
            boundaries = []
            cursor = 0.0
            for item in exact[:-1]:
                cursor += item.duration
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
    """Render evenly-spaced thumbnails as one timeline strip image."""
    count = max(3, min(24, int(count)))
    start = max(0.0, float(start))
    end = max(start + 0.1, float(end))
    interval = max((end - start) / count, 0.04)
    vf = (
        f"fps=1/{interval:.9f},"
        f"scale={thumb_width}:{thumb_height}:force_original_aspect_ratio=increase,"
        f"crop={thumb_width}:{thumb_height},setsar=1,tile={count}x1"
    )
    command = [
        tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.6f}", "-i", media_path,
        "-t", f"{end - start:.6f}", "-vf", vf,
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
        "-i", media_path, "-filter_complex",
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
    encoders = _encoder_inventory(tools)
    codec = media.video_codec.lower()
    candidates = {
        "h264": ("h264_nvenc", "h264_qsv", "h264_amf"),
        "hevc": ("hevc_nvenc", "hevc_qsv", "hevc_amf"),
        "h265": ("hevc_nvenc", "hevc_qsv", "hevc_amf"),
    }.get(codec, ())
    return [name for name in candidates if name in encoders]
