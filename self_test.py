from __future__ import annotations

import array
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

from video_engine import (
    FFmpegTools,
    TimeRange,
    complement_ranges,
    detect_black_ranges,
    detect_scene_changes,
    export_video,
    normalize_ranges,
    probe_media,
    scan_keyframes,
    step_frame_timestamp,
)


def run(command: list[str]) -> None:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr)


def assert_duration(actual: float, ranges: list[TimeRange], tolerance: float = 0.35) -> None:
    planned = sum(item.duration for item in ranges)
    assert abs(actual - planned) < tolerance, f"duration {actual:.3f}s != planned {planned:.3f}s"


def sync_markers(
    tools: FFmpegTools,
    path: Path,
    duration: float,
    audio_stream_ordinal: int = 0,
) -> tuple[list[float], list[float]]:
    completed = subprocess.run(
        [
            tools.ffmpeg, "-hide_banner", "-loglevel", "info", "-i", str(path),
            "-map", "0:v:0", "-map", f"0:a:{audio_stream_ordinal}",
            "-vf", "blackdetect=d=0.04:pix_th=0.1",
            "-af", "silencedetect=noise=-40dB:d=0.06", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr)
    # blackdetect/silencedetect close an open black/silent interval at EOF;
    # omit those terminal events because they are not pulse onsets.
    video = [float(value) for value in re.findall(r"black_end:([0-9.]+)", completed.stderr)]
    audio = [float(value) for value in re.findall(r"silence_end: ([0-9.]+)", completed.stderr)]
    return (
        [value for value in video if value < duration - 0.15],
        [value for value in audio if value < duration - 0.15],
    )


def main() -> None:
    os.environ["VCJ_TEST_FAST"] = "1"
    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)
    cancel = threading.Event()
    with tempfile.TemporaryDirectory(prefix="vcj-test-") as temp_name:
        temp = Path(temp_name)

        # H.264/AAC: exact GOP-edge smart render, accurate same-codec export,
        # and keyframe-aligned direct stream copy.
        source = temp / "source.mp4"
        smart_output = temp / "smart.mp4"
        accurate_output = temp / "accurate.mp4"
        copy_output = temp / "copy.mp4"
        run([
            tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=12",
            "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=12",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            "-g", "60", "-keyint_min", "60", "-sc_threshold", "0",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", str(source),
        ])
        media = probe_media(tools, str(source))
        assert media.video_codec == "h264" and media.has_audio
        keyframes = scan_keyframes(tools, media)
        assert len(keyframes) >= 5

        merged = normalize_ranges([TimeRange(1, 2), TimeRange(1.5, 3), TimeRange(5, 6)], media.duration)
        assert merged == [TimeRange(1, 3), TimeRange(5, 6)]
        complement = complement_ranges([TimeRange(2, 4), TimeRange(7, 9)], 12)
        assert complement == [TimeRange(0, 2), TimeRange(4, 7), TimeRange(9, 12)]

        exact = [TimeRange(0.7, 3.2), TimeRange(4.9, 8.1), TimeRange(9.5, 11.2)]
        smart = export_video(tools, media, exact, str(smart_output), "Smart Auto", keyframes, cancel_event=cancel)
        assert smart_output.exists() and smart.used_mode == "Accurate Same-Format"
        assert_duration(smart.actual_duration, exact)

        accurate = export_video(
            tools, media, exact, str(accurate_output), "Accurate Same-Format", keyframes, cancel_event=cancel
        )
        assert accurate_output.exists() and accurate.used_mode == "Accurate Same-Format"
        assert_duration(accurate.actual_duration, exact)

        aligned = [TimeRange(0, 2), TimeRange(4, 6), TimeRange(8, 10)]
        copied = export_video(tools, media, aligned, str(copy_output), "Smart Auto", keyframes, cancel_event=cancel)
        assert copy_output.exists() and copied.used_mode == "Fast Copy"
        assert_duration(copied.actual_duration, aligned)

        # B-frame H.264 stream copy with multiple disjoint cuts and a known
        # distinct source audio delays. Verify both tracks retain their own
        # offsets after muxing, and that joins through source silence stay clean.
        copy_sync_source = temp / "copy-bframes-offset.mp4"
        copy_sync_output = temp / "copy-bframes-offset-edited.mp4"
        video_pulses = (
            r"color=c=black:s=320x180:r=30:d=32,"
            r"drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:"
            r"enable=lt(mod(t-0.5\,5)\,0.18)"
        )
        audio_pulses_1 = (
            r"aevalsrc=0.5*sin(2*PI*1000*t)*lt(mod(t-0.5\,5)\,0.18):"
            r"s=48000:d=32"
        )
        audio_pulses_2 = (
            r"aevalsrc=0.5*sin(2*PI*1500*t)*lt(mod(t-0.5\,5)\,0.18):"
            r"s=48000:d=32"
        )
        run([
            tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", video_pulses,
            "-itsoffset", "0.08", "-f", "lavfi", "-i", audio_pulses_1,
            "-itsoffset", "0.15", "-f", "lavfi", "-i", audio_pulses_2,
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "22",
            "-g", "60", "-keyint_min", "60", "-sc_threshold", "0", "-bf", "3",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
            str(copy_sync_source),
        ])
        copy_sync_media = probe_media(tools, str(copy_sync_source))
        copy_sync_keys = scan_keyframes(tools, copy_sync_media)
        copy_sync_ranges = [
            TimeRange(0, 4), TimeRange(6, 12), TimeRange(14, 20),
            TimeRange(22, 28), TimeRange(30, 32),
        ]
        copy_sync_result = export_video(
            tools, copy_sync_media, copy_sync_ranges, str(copy_sync_output),
            "Fast Copy (keyframes)", copy_sync_keys, cancel_event=cancel,
        )
        assert copy_sync_media.has_b_frames > 0
        assert copy_sync_result.used_mode == "Fast Copy"
        copy_sync_result_info = probe_media(tools, str(copy_sync_output))
        assert len([stream for stream in copy_sync_result_info.streams if stream.codec_type == "audio"]) == 2
        join_times = []
        join_cursor = 0.0
        for item in copy_sync_ranges[:-1]:
            join_cursor += item.duration
            join_times.append(join_cursor)
        sync_markers_checked = 0
        for audio_ordinal in range(2):
            source_video_events, source_audio_events = sync_markers(
                tools, copy_sync_source, copy_sync_media.duration, audio_ordinal,
            )
            output_video_events, output_audio_events = sync_markers(
                tools, copy_sync_output, copy_sync_result.actual_duration, audio_ordinal,
            )
            expected_delays: list[float] = []
            for item in copy_sync_ranges:
                for video_event in source_video_events:
                    if not item.start <= video_event < item.end:
                        continue
                    audio_event = min(source_audio_events, key=lambda value: abs(value - video_event))
                    assert abs(audio_event - video_event) < 0.2
                    expected_delays.append(audio_event - video_event)
            assert len(output_video_events) == len(expected_delays), output_video_events
            assert len(output_audio_events) == len(expected_delays), output_audio_events
            for video_event, audio_event, expected_delay in zip(
                output_video_events, output_audio_events, expected_delays,
            ):
                assert abs((audio_event - video_event) - expected_delay) < 0.025, (
                    f"Copy audio track {audio_ordinal} drifted: source offset {expected_delay:.3f}s, "
                    f"output offset {audio_event - video_event:.3f}s"
                )
                sync_markers_checked += 1
            copy_sync_pcm = subprocess.run(
                [
                    tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(copy_sync_output),
                    "-map", f"0:a:{audio_ordinal}", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1",
                ],
                capture_output=True,
                check=True,
            ).stdout
            copy_sync_samples = array.array("f")
            copy_sync_samples.frombytes(copy_sync_pcm)
            for join_time in join_times:
                start = max(0, int((join_time - 0.01) * 48_000))
                end = min(len(copy_sync_samples), int((join_time + 0.01) * 48_000))
                peak = max((abs(value) for value in copy_sync_samples[start:end]), default=0.0)
                assert peak < 0.01, (
                    f"Unexpected audio transient on track {audio_ordinal} near Copy join "
                    f"{join_time:.3f}s: {peak:.4f}"
                )

        # Repeat with a nonzero first retained range. This verifies that the
        # source stream offset is not incorrectly applied after a seek.
        nonzero_head_output = temp / "copy-bframes-nonzero-head.mp4"
        nonzero_head_ranges = [
            TimeRange(2, 4), TimeRange(6, 12), TimeRange(14, 20),
            TimeRange(22, 28), TimeRange(30, 32),
        ]
        nonzero_head_result = export_video(
            tools, copy_sync_media, nonzero_head_ranges, str(nonzero_head_output),
            "Fast Copy (keyframes)", copy_sync_keys, cancel_event=cancel,
        )
        assert nonzero_head_result.used_mode == "Fast Copy"
        nonzero_head_sync_checked = 0
        for audio_ordinal in range(2):
            source_video_events, source_audio_events = sync_markers(
                tools, copy_sync_source, copy_sync_media.duration, audio_ordinal,
            )
            output_video_events, output_audio_events = sync_markers(
                tools, nonzero_head_output, nonzero_head_result.actual_duration, audio_ordinal,
            )
            expected_delays = []
            for item in nonzero_head_ranges:
                for video_event in source_video_events:
                    if item.start <= video_event < item.end:
                        audio_event = min(source_audio_events, key=lambda value: abs(value - video_event))
                        expected_delays.append(audio_event - video_event)
            assert len(output_video_events) == len(expected_delays), output_video_events
            assert len(output_audio_events) == len(expected_delays), output_audio_events
            for video_event, audio_event, expected_delay in zip(
                output_video_events, output_audio_events, expected_delays,
            ):
                assert abs((audio_event - video_event) - expected_delay) < 0.025, (
                    f"Copy audio track {audio_ordinal} drifted after nonzero initial cut: "
                    f"source offset {expected_delay:.3f}s, output offset {audio_event - video_event:.3f}s"
                )
                nonzero_head_sync_checked += 1
        # Progressive MPEG-2/MP2: exercise the second enabled GOP-edge codec.
        mpeg_source = temp / "source.mpg"
        mpeg_output = temp / "mpeg-smart.mpg"
        run([
            tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=352x288:rate=25:duration=9",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=9",
            "-c:v", "mpeg2video", "-q:v", "2", "-g", "25", "-bf", "2",
            "-pix_fmt", "yuv420p", "-c:a", "mp2", "-b:a", "192k", "-shortest", str(mpeg_source),
        ])
        mpeg = probe_media(tools, str(mpeg_source))
        mpeg_keys = scan_keyframes(tools, mpeg)
        mpeg_ranges = [TimeRange(0.4, 2.2), TimeRange(3.0, 5.1), TimeRange(6.4, 7.6)]
        mpeg_result = export_video(
            tools, mpeg, mpeg_ranges, str(mpeg_output), "Smart Auto", mpeg_keys, cancel_event=cancel
        )
        assert mpeg.video_codec == "mpeg2video" and mpeg.has_audio
        assert mpeg_result.used_mode == "Accurate Same-Format"
        assert_duration(mpeg_result.actual_duration, mpeg_ranges, 0.45)

        # Silent H.264: smart rendering must not invent an audio stream.
        silent_source = temp / "silent.mp4"
        silent_output = temp / "silent-smart.mp4"
        run([
            tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=480x270:rate=24:duration=7",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            "-g", "48", "-keyint_min", "48", "-sc_threshold", "0", "-pix_fmt", "yuv420p", str(silent_source),
        ])
        silent = probe_media(tools, str(silent_source))
        silent_keys = scan_keyframes(tools, silent)
        silent_ranges = [TimeRange(0.5, 2.4), TimeRange(3.8, 5.3)]
        silent_result = export_video(
            tools, silent, silent_ranges, str(silent_output), "Smart Auto", silent_keys, cancel_event=cancel
        )
        silent_checked = probe_media(tools, str(silent_output))
        assert silent_result.used_mode == "GOP-Edge Smart Render" and not silent_checked.has_audio
        assert_duration(silent_result.actual_duration, silent_ranges, 0.4)

        # Multiple audio tracks: rendered exports should keep and retime every
        # audio stream, not silently collapse the program to a single track.
        multi_source = temp / "multi-audio.mkv"
        multi_output = temp / "multi-audio-edited.mkv"
        run([
            tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=480x270:rate=30:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=6",
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            "-g", "60", "-keyint_min", "60", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-shortest", str(multi_source),
        ])
        multi = probe_media(tools, str(multi_source))
        multi_keys = scan_keyframes(tools, multi)
        multi_ranges = [TimeRange(0.4, 2.2), TimeRange(3.1, 5.4)]
        multi_result = export_video(
            tools, multi, multi_ranges, str(multi_output), "Accurate Same-Format", multi_keys,
            cancel_event=cancel,
        )
        multi_checked = probe_media(tools, str(multi_output))
        assert len([stream for stream in multi_checked.streams if stream.codec_type == "audio"]) == 2
        assert_duration(multi_result.actual_duration, multi_ranges, 0.4)

        # Timestamp stepping uses actual decoded frame timestamps and remains
        # valid for CFR inputs while serving VFR media in the premium editor.
        next_frame = step_frame_timestamp(tools, media, 1.0, 1)
        previous_frame = step_frame_timestamp(tools, media, 1.0, -1)
        assert next_frame > 1.0 and previous_frame < 1.0

        # Premium analysis helpers: find black sections and obvious visual
        # transitions used as timeline navigation suggestions.
        analysis_source = temp / "analysis-source.mp4"
        run([
            tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=black:size=320x180:rate=25:duration=1",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=1",
            "-f", "lavfi", "-i", "color=black:size=320x180:rate=25:duration=1",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=1",
            "-filter_complex", "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
            "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(analysis_source),
        ])
        analysis_media = probe_media(tools, str(analysis_source))
        black_ranges = detect_black_ranges(tools, analysis_media, minimum_duration=0.25)
        scenes = detect_scene_changes(tools, analysis_media, threshold=0.18)
        assert len(black_ranges) >= 2, black_ranges
        assert len(scenes) >= 2, scenes

        print("VideoCut Joiner self-test passed")
        print(f"H.264 Smart with audio: {smart.used_mode}; {smart.actual_duration:.3f}s")
        print(f"H.264 accurate mode: {accurate.used_mode}; {accurate.actual_duration:.3f}s")
        print(f"H.264 aligned mode: {copied.used_mode}; {copied.actual_duration:.3f}s")
        print(
            f"B-frame Copy sync: {sync_markers_checked} track pulses preserved "
            f"across {len(join_times)} joins; {nonzero_head_sync_checked} after a nonzero head cut"
        )
        print(f"MPEG-2 smart mode: {mpeg_result.used_mode}; {mpeg_result.actual_duration:.3f}s")
        print(f"Silent H.264 mode: {silent_result.used_mode}; {silent_result.actual_duration:.3f}s")
        print("Multi-audio accurate export: 2 audio tracks preserved")
        print(f"Timestamp frame stepping: {previous_frame:.3f}s < 1.000s < {next_frame:.3f}s")
        print(f"Scene/black analysis: {len(scenes)} scene cuts, {len(black_ranges)} black ranges")


if __name__ == "__main__":
    main()
