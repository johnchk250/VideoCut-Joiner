from __future__ import annotations

import difflib
import re
import shutil
import subprocess
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from keyword_scanner import (
    KeywordMatch,
    KeywordPresetSettings,
    PUNCT_MODEL,
    PUNCT_VOCAB,
    WordItem,
    _subprocess_kwargs,
    ensure_models_downloaded,
    find_keyword_matches,
)
from video_engine import TimeRange


SENTENCE_END_RE = re.compile(r"[.!?]+[\"'\)\]]*$")


@dataclass(frozen=True)
class SentenceClip:
    start: float
    end: float
    keywords: Tuple[str, ...]
    matched_texts: Tuple[str, ...]
    sentence_text: str
    used_left_fallback: bool = False
    used_right_fallback: bool = False

    @property
    def time_range(self) -> TimeRange:
        return TimeRange(round(self.start, 3), round(self.end, 3))

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def metadata_entry(self) -> dict:
        return {
            "keywords": list(self.keywords),
            "matched": list(self.matched_texts),
            "sentence": self.sentence_text,
            "left_fallback": self.used_left_fallback,
            "right_fallback": self.used_right_fallback,
        }


def range_meta_key(start: float, end: float) -> str:
    return f"{start:.3f}-{end:.3f}"


def _parse_range_meta_key(key: str) -> Optional[Tuple[float, float]]:
    parts = str(key).split("-")
    if len(parts) != 2:
        return None
    try:
        s, e = float(parts[0]), float(parts[1])
        return (s, e) if e >= s else None
    except ValueError:
        return None


def merge_range_metadata(
    normalized_ranges: Sequence[TimeRange],
    existing_meta: Optional[Dict[str, dict]] = None,
    new_clips: Sequence[SentenceClip] = (),
) -> Dict[str, dict]:
    """Attach & merge keyword/sentence metadata onto final normalized TimeRanges."""
    parsed_existing: List[Tuple[float, float, dict]] = []
    if isinstance(existing_meta, dict):
        for raw_key, entry in existing_meta.items():
            if not isinstance(entry, dict):
                continue
            bounds = _parse_range_meta_key(raw_key)
            if bounds is not None:
                parsed_existing.append((bounds[0], bounds[1], entry))

    merged_meta: Dict[str, dict] = {}
    for item in normalized_ranges:
        keywords: List[str] = []
        matched: List[str] = []
        sentences: List[str] = []
        left_fb = False
        right_fb = False

        def absorb(entry: dict) -> None:
            nonlocal left_fb, right_fb
            for kw in entry.get("keywords") or ():
                kw_s = str(kw).strip()
                if kw_s and kw_s not in keywords:
                    keywords.append(kw_s)
            for mt in entry.get("matched") or ():
                mt_s = str(mt).strip()
                if mt_s and mt_s not in matched:
                    matched.append(mt_s)
            sent = str(entry.get("sentence") or "").strip()
            if sent and sent not in sentences and all(sent not in s for s in sentences):
                sentences.append(sent)
            left_fb = left_fb or bool(entry.get("left_fallback"))
            right_fb = right_fb or bool(entry.get("right_fallback"))

        # Check existing metadata entries that overlap this normalized range
        for s0, e0, entry in parsed_existing:
            if e0 >= item.start - 0.02 and s0 <= item.end + 0.02:
                absorb(entry)

        # Check new clips that overlap this normalized range
        for clip in new_clips:
            if clip.end >= item.start - 0.02 and clip.start <= item.end + 0.02:
                absorb(clip.metadata_entry())

        if keywords or sentences:
            merged_meta[range_meta_key(item.start, item.end)] = {
                "keywords": keywords,
                "matched": matched,
                "sentence": " ".join(sentences).strip(),
                "left_fallback": left_fb,
                "right_fallback": right_fb,
            }
    return merged_meta


class OfflinePunctuator:
    """Lazy-loaded thread-safe offline English punctuation restorer using sherpa-onnx."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._punct = None

    def ensure_loaded(
        self,
        cancel: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> bool:
        if cancel and cancel.is_set():
            raise InterruptedError("Scan cancelled.")
        with self._lock:
            if self._punct is not None:
                return True
            try:
                ensure_models_downloaded(
                    include_punctuation=True,
                    cancel=cancel,
                    progress_cb=progress_cb,
                )
                import os
                import sherpa_onnx

                punct_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
                model_cfg = sherpa_onnx.OnlinePunctuationModelConfig(
                    cnn_bilstm=str(PUNCT_MODEL),
                    bpe_vocab=str(PUNCT_VOCAB),
                    num_threads=punct_threads,
                    debug=False,
                    provider="cpu",
                )
                try:
                    cfg = sherpa_onnx.OnlinePunctuationConfig(model_config=model_cfg)
                except TypeError:
                    cfg = sherpa_onnx.OnlinePunctuationConfig(model=model_cfg)
                self._punct = sherpa_onnx.OnlinePunctuation(cfg)
                return True
            except InterruptedError:
                raise
            except Exception:
                return False

    def restore(
        self,
        text: str,
        cancel: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Optional[str]:
        if cancel and cancel.is_set():
            raise InterruptedError("Scan cancelled.")
        if not text.strip():
            return None
        if not self.ensure_loaded(cancel=cancel, progress_cb=progress_cb):
            return None
        with self._lock:
            if self._punct is None:
                return None
            try:
                if hasattr(self._punct, "add_punctuation_with_case"):
                    return str(self._punct.add_punctuation_with_case(text))
                return str(self._punct.add_punctuation(text))
            except Exception:
                return None


def align_punctuation_to_words(words: Sequence[WordItem], punctuated_text: str) -> List[str]:
    """Map punctuated tokens back 1-to-1 onto WordItem indices.

    Returns a list of display strings (same length as `words`) with restored trailing
    sentence punctuation (., ?, !) and casing where aligned.
    """
    if not words:
        return []
    out = [w.display for w in words]
    if not punctuated_text or not punctuated_text.strip():
        return out

    ptoks = [t for t in punctuated_text.strip().split() if t]
    if not ptoks:
        return out

    orig_norms = [w.norm for w in words]
    punct_norms = [re.sub(r"[^a-z0-9]", "", t.lower()) for t in ptoks]

    if len(ptoks) == len(words) and orig_norms == punct_norms:
        return ptoks

    matcher = difflib.SequenceMatcher(None, orig_norms, punct_norms, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                out[i1 + offset] = ptoks[j1 + offset]
        elif tag == "replace" and (i2 - i1) > 0 and (j2 - j1) > 0:
            # Preserve sentence-ending punctuation on the last aligned token of the replaced span.
            span_len = min(i2 - i1, j2 - j1)
            for offset in range(span_len):
                out[i1 + offset] = ptoks[j1 + offset]
            if SENTENCE_END_RE.search(ptoks[j2 - 1]) and not SENTENCE_END_RE.search(out[i2 - 1]):
                m = SENTENCE_END_RE.search(ptoks[j2 - 1])
                if m:
                    out[i2 - 1] = out[i2 - 1] + m.group(0)
    return out


def _is_sentence_end(token: str) -> bool:
    return bool(SENTENCE_END_RE.search(token.strip()))


def _speech_block_bounds(
    words: Sequence[WordItem],
    anchor_start: int,
    anchor_end: int,
    block_pause_sec: float = 1.5,
    max_window_sec: float = 30.0,
) -> Tuple[int, int]:
    """Return [lo, hi) word indices for the speech block around a keyword hit."""
    n = len(words)
    lo = anchor_start
    anchor_t0 = words[anchor_start].start
    while lo > 0:
        gap = words[lo].start - words[lo - 1].end
        if gap >= block_pause_sec or (anchor_t0 - words[lo - 1].start) > max_window_sec:
            break
        lo -= 1

    hi = anchor_end
    anchor_t1 = words[anchor_end - 1].end
    while hi < n:
        gap = words[hi].start - words[hi - 1].end
        if gap >= block_pause_sec or (words[hi].end - anchor_t1) > max_window_sec:
            break
        hi += 1
    return lo, hi


def _split_utterance_subblocks(
    words: Sequence[WordItem],
    lo: int,
    hi: int,
    utterance_pause_sec: float = 1.5,
) -> List[Tuple[int, int]]:
    """Split a wider [lo, hi) context span into contiguous utterance runs at long pauses."""
    if lo >= hi:
        return []
    out: List[Tuple[int, int]] = []
    cur_lo = lo
    for k in range(lo + 1, hi):
        if (words[k].start - words[k - 1].end) >= utterance_pause_sec:
            out.append((cur_lo, k))
            cur_lo = k
    out.append((cur_lo, hi))
    return out


def _find_quietest_in_samples(
    samples: np.ndarray,
    sr: int,
    start_sec: float,
    target_sec: float,
    min_sec: float,
    max_sec: float,
    frame_ms: int = 20,
) -> float:
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    if samples.size < frame_len:
        return target_sec
    step = max(1, frame_len // 2)
    best_rms = float("inf")
    best_pos = target_sec
    for offset in range(0, samples.size - frame_len + 1, step):
        window = samples[offset : offset + frame_len]
        rms = float(np.sqrt(np.mean(window * window)))
        center_sec = start_sec + (offset + frame_len * 0.5) / float(sr)
        if center_sec < min_sec or center_sec > max_sec:
            continue
        score = rms + 1e-4 * abs(center_sec - target_sec)
        if score < best_rms:
            best_rms = score
            best_pos = center_sec
    return max(min_sec, min(max_sec, best_pos))


def snap_time_to_quietest_frame(
    wav_path: Optional[Path],
    target_sec: float,
    min_sec: float,
    max_sec: float,
    snap_ms: int = 150,
    frame_ms: int = 20,
) -> float:
    """Nudge a cut timestamp within ±snap_ms to the lowest-RMS audio frame."""
    if not wav_path or not wav_path.exists() or snap_ms <= 0:
        return target_sec
    lo = max(min_sec, target_sec - snap_ms / 1000.0)
    hi = min(max_sec, target_sec + snap_ms / 1000.0)
    if hi - lo < (frame_ms / 1000.0):
        return target_sec

    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate() or 16000
            total_frames = wf.getnframes()
            start_idx = max(0, min(total_frames, int(lo * sr)))
            end_idx = max(start_idx, min(total_frames, int(hi * sr)))
            count = end_idx - start_idx
            frame_len = max(1, int(sr * frame_ms / 1000.0))
            if count < frame_len:
                return target_sec
            wf.setpos(start_idx)
            raw = wf.readframes(count)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return _find_quietest_in_samples(
            samples,
            sr=sr,
            start_sec=start_idx / float(sr),
            target_sec=target_sec,
            min_sec=min_sec,
            max_sec=max_sec,
            frame_ms=frame_ms,
        )
    except Exception:
        return target_sec


def snap_time_from_media(
    video_path: Optional[Path],
    ffmpeg_exe: Optional[str],
    target_sec: float,
    min_sec: float,
    max_sec: float,
    snap_ms: int = 150,
    frame_ms: int = 20,
    audio_stream_index: Optional[int] = None,
    cancel: Optional[threading.Event] = None,
) -> float:
    """Fast targeted silence snapping via short FFmpeg PCM slice (avoids full-video WAV decode)."""
    if cancel and cancel.is_set():
        raise InterruptedError("Scan cancelled.")
    if not video_path or not video_path.exists() or snap_ms <= 0:
        return target_sec
    lo = max(min_sec, target_sec - snap_ms / 1000.0)
    hi = min(max_sec, target_sec + snap_ms / 1000.0)
    span = hi - lo
    if span < (frame_ms / 1000.0):
        return target_sec

    exe = ffmpeg_exe or shutil.which("ffmpeg")
    if not exe:
        return target_sec

    cmd = [
        exe,
        "-nostdin",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, lo):.3f}",
        "-t",
        f"{span + 0.04:.3f}",
        "-i",
        str(video_path),
    ]
    if audio_stream_index is not None:
        cmd.extend(["-map", f"0:{audio_stream_index}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=5,
            **_subprocess_kwargs(),
        )
        if proc.returncode != 0 or len(proc.stdout) < 64:
            return target_sec
        usable_bytes = (len(proc.stdout) // 2) * 2
        samples = np.frombuffer(proc.stdout[:usable_bytes], dtype=np.int16).astype(np.float32) / 32768.0
        return _find_quietest_in_samples(
            samples,
            sr=16000,
            start_sec=max(0.0, lo),
            target_sec=target_sec,
            min_sec=min_sec,
            max_sec=max_sec,
            frame_ms=frame_ms,
        )
    except Exception:
        return target_sec


def _detect_after_effect_in_samples(
    samples: np.ndarray,
    sr: int,
    slice_start_sec: float,
    word_end_sec: float,
    base_end_sec: float,
    max_end_sec: float,
    frame_ms: int = 20,
    hop_ms: int = 10,
) -> float:
    """Detect decaying post-speech reaction/after-effect audio (laughter, applause, sting).

    Returns an extended end timestamp (clamped to max_end_sec) only when post-speech
    audio is actively elevated right after word_end_sec and then settles back down;
    returns base_end_sec (+0.0s) for quiet pauses or flat steady background music.
    """
    if sr <= 0 or max_end_sec <= base_end_sec + 0.08:
        return base_end_sec
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))
    if samples.size < frame_len * 3:
        return base_end_sec
    num_frames = 1 + (samples.size - frame_len) // hop_len
    if num_frames < 5:
        return base_end_sec

    rms = np.empty(num_frames, dtype=np.float32)
    centers = np.empty(num_frames, dtype=np.float64)
    for i in range(num_frames):
        off = i * hop_len
        win = samples[off : off + frame_len]
        rms[i] = float(np.sqrt(np.mean(win * win)))
        centers[i] = slice_start_sec + (off + frame_len * 0.5) / float(sr)

    ref_mask = centers <= word_end_sec
    tail_mask = (centers > word_end_sec) & (centers <= max_end_sec)
    if not np.any(ref_mask) or int(np.sum(tail_mask)) < 4:
        return base_end_sec

    ref_rms = rms[ref_mask]
    tail_rms = rms[tail_mask]
    tail_centers = centers[tail_mask]

    speech_peak = float(np.percentile(ref_rms, 90))
    tail_floor = float(np.percentile(tail_rms, 15))
    tail_p90 = float(np.percentile(tail_rms, 90))
    dynamic = max(0.0, speech_peak - tail_floor)
    if speech_peak < 0.008 or dynamic < 0.005:
        return base_end_sec

    # Steady flat background music/ambience stays constant across the tail rather than
    # decaying like a reaction; skip extension so normal clips do not bloat.
    if tail_p90 > 0.0 and tail_floor > 0.72 * tail_p90 and tail_floor > 0.25 * speech_peak:
        return base_end_sec

    active_thresh = tail_floor + max(0.008, 0.16 * dynamic)

    # Reaction must begin right after the final spoken word (within 0.35s)
    onset_mask = tail_centers <= (word_end_sec + 0.35)
    if not np.any(onset_mask) or not np.any(tail_rms[onset_mask] >= active_thresh):
        return base_end_sec

    # Walk forward through active energy, tolerating brief <=180ms dips (e.g. chuckles)
    max_dip_frames = max(1, int(round(180.0 / float(hop_ms))))
    last_active_idx = -1
    quiet_run = 0
    for idx, val in enumerate(tail_rms):
        if val >= active_thresh:
            last_active_idx = idx
            quiet_run = 0
        elif last_active_idx >= 0:
            quiet_run += 1
            if quiet_run > max_dip_frames:
                break

    if last_active_idx < 0:
        return base_end_sec

    settled_t = float(tail_centers[last_active_idx]) + 0.15
    if settled_t <= base_end_sec + 0.05:
        return base_end_sec
    return min(max_end_sec, settled_t)


def detect_after_effect_end(
    wav_path: Optional[Path],
    video_path: Optional[Path],
    ffmpeg_exe: Optional[str],
    clip_start_sec: float,
    word_end_sec: float,
    base_end_sec: float,
    max_end_sec: float,
    *,
    audio_stream_index: Optional[int] = None,
    cancel: Optional[threading.Event] = None,
) -> float:
    """Inspect a short audio slice around word_end_sec and hold the cut if a reaction is active."""
    if cancel and cancel.is_set():
        raise InterruptedError("Scan cancelled.")
    if max_end_sec <= base_end_sec + 0.08:
        return base_end_sec
    slice_start = max(0.0, max(clip_start_sec, word_end_sec - 1.2))
    slice_end = max_end_sec
    if slice_end - slice_start < 0.20:
        return base_end_sec

    if wav_path and wav_path.exists():
        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate() or 16000
                total_frames = wf.getnframes()
                s_idx = max(0, min(total_frames, int(slice_start * sr)))
                e_idx = max(s_idx, min(total_frames, int(slice_end * sr)))
                if e_idx - s_idx < int(sr * 0.15):
                    return base_end_sec
                wf.setpos(s_idx)
                raw = wf.readframes(e_idx - s_idx)
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return _detect_after_effect_in_samples(
                samples,
                sr=sr,
                slice_start_sec=s_idx / float(sr),
                word_end_sec=word_end_sec,
                base_end_sec=base_end_sec,
                max_end_sec=max_end_sec,
            )
        except Exception:
            return base_end_sec

    if video_path and video_path.exists():
        exe = ffmpeg_exe or shutil.which("ffmpeg")
        if not exe:
            return base_end_sec
        cmd = [
            exe,
            "-nostdin",
            "-loglevel",
            "error",
            "-ss",
            f"{slice_start:.3f}",
            "-t",
            f"{(slice_end - slice_start) + 0.05:.3f}",
            "-i",
            str(video_path),
        ]
        if audio_stream_index is not None:
            cmd.extend(["-map", f"0:{audio_stream_index}"])
        cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=5, **_subprocess_kwargs())
            if proc.returncode != 0 or len(proc.stdout) < 64:
                return base_end_sec
            usable = (len(proc.stdout) // 2) * 2
            samples = np.frombuffer(proc.stdout[:usable], dtype=np.int16).astype(np.float32) / 32768.0
            return _detect_after_effect_in_samples(
                samples,
                sr=16000,
                slice_start_sec=slice_start,
                word_end_sec=word_end_sec,
                base_end_sec=base_end_sec,
                max_end_sec=max_end_sec,
            )
        except Exception:
            return base_end_sec

    return base_end_sec


def snap_time_from_envelope(
    rms_env: np.ndarray,
    hop_sec: float,
    target_sec: float,
    min_sec: float,
    max_sec: float,
    snap_ms: int = 150,
) -> float:
    """Instant O(1) silence-trough snap using a cached 100 Hz RMS envelope (zero FFmpeg spawns)."""
    if rms_env is None or rms_env.size == 0 or hop_sec <= 0.0 or snap_ms <= 0:
        return target_sec
    lo = max(min_sec, target_sec - snap_ms / 1000.0)
    hi = min(max_sec, target_sec + snap_ms / 1000.0)
    if hi - lo < hop_sec:
        return target_sec
    i0 = max(0, min(rms_env.size - 1, int(round(lo / hop_sec))))
    i1 = max(i0, min(rms_env.size - 1, int(round(hi / hop_sec))))
    seg = rms_env[i0 : i1 + 1]
    if seg.size == 0:
        return target_sec
    centers = (np.arange(i0, i1 + 1, dtype=np.float64) + 0.5) * hop_sec
    scores = seg.astype(np.float64) + 1e-4 * np.abs(centers - target_sec)
    best_i = int(np.argmin(scores))
    return max(min_sec, min(max_sec, float(centers[best_i])))


def detect_after_effect_from_envelope(
    rms_env: np.ndarray,
    hop_sec: float,
    clip_start_sec: float,
    word_end_sec: float,
    base_end_sec: float,
    max_end_sec: float,
) -> float:
    """Instant post-speech reaction/after-effect detection using cached 100 Hz RMS envelope."""
    if rms_env is None or rms_env.size < 5 or hop_sec <= 0.0 or max_end_sec <= base_end_sec + 0.08:
        return base_end_sec
    ref_lo = max(0.0, max(clip_start_sec, word_end_sec - 1.2))
    r0 = max(0, min(rms_env.size - 1, int(round(ref_lo / hop_sec))))
    r1 = max(r0, min(rms_env.size, int(round(word_end_sec / hop_sec)) + 1))
    t0 = min(rms_env.size, max(r1, int(round(word_end_sec / hop_sec)) + 1))
    t1 = min(rms_env.size, max(t0, int(round(max_end_sec / hop_sec)) + 1))
    if r1 <= r0 or (t1 - t0) < 4:
        return base_end_sec

    ref_rms = rms_env[r0:r1]
    tail_rms = rms_env[t0:t1]
    tail_centers = (np.arange(t0, t1, dtype=np.float64) + 0.5) * hop_sec

    speech_peak = float(np.percentile(ref_rms, 90))
    tail_floor = float(np.percentile(tail_rms, 15))
    tail_p90 = float(np.percentile(tail_rms, 90))
    dynamic = max(0.0, speech_peak - tail_floor)
    if speech_peak < 0.008 or dynamic < 0.005:
        return base_end_sec
    if tail_p90 > 0.0 and tail_floor > 0.72 * tail_p90 and tail_floor > 0.25 * speech_peak:
        return base_end_sec

    active_thresh = tail_floor + max(0.008, 0.16 * dynamic)
    onset_mask = tail_centers <= (word_end_sec + 0.35)
    if not np.any(onset_mask) or not np.any(tail_rms[onset_mask] >= active_thresh):
        return base_end_sec

    max_dip_frames = max(1, int(round(0.18 / hop_sec)))
    last_active_idx = -1
    quiet_run = 0
    for idx, val in enumerate(tail_rms):
        if val >= active_thresh:
            last_active_idx = idx
            quiet_run = 0
        elif last_active_idx >= 0:
            quiet_run += 1
            if quiet_run > max_dip_frames:
                break

    if last_active_idx < 0:
        return base_end_sec
    settled_t = float(tail_centers[last_active_idx]) + 0.15
    if settled_t <= base_end_sec + 0.05:
        return base_end_sec
    return min(max_end_sec, settled_t)


def build_sentence_clips(
    words: Sequence[WordItem],
    duration: float,
    settings: KeywordPresetSettings,
    matches: Optional[Sequence[KeywordMatch]] = None,
    punctuate_fn: Optional[Callable[[str], Optional[str]]] = None,
    wav_path: Optional[Path] = None,
    video_path: Optional[Path] = None,
    ffmpeg_exe: Optional[str] = None,
    audio_stream_index: Optional[int] = None,
    cancel: Optional[threading.Event] = None,
    rms_envelope: Optional[Tuple[np.ndarray, float]] = None,
) -> List[SentenceClip]:
    """Resolve natural sentence boundaries sequentially for every keyword hit.

    Rules:
    - Walks backward/forward from each hit to natural sentence boundaries using native/restored
      punctuation (., ?, !) when enabled and speech pauses (>= settings.pause_boundary_sec).
    - When settings.context_sentences > 0 (default 1), expands each clip to include up to that
      many full sentences before and after the keyword sentence whenever an adjacent sentence
      sits within the context gap (max(pause_boundary_sec, min(fallback_buffer_sec, 4.0))).
    - When no adjacent sentence is available on a side (start/end of video or gap exceeding
      the context gap), applies settings.fallback_buffer_sec (default 3.5s) on that side,
      clamped so it never invades unrelated spoken words.
    - When a captured neighbor is a short utterance (< 2.2s, e.g. "Wait." / "Right."), grants
      smooth grace (at most 1 extra whole sentence <= 6.5s if closely adjacent, or open-silence
      grace up to fallback_buffer_sec from the keyword sentence). Larger full neighbor sentences
      (>= 2.2s) keep their natural edge padding without adding dead-air padding.
    - When settings.context_sentences == 0 (tight single-sentence mode), applies
      settings.fallback_buffer_sec only when no word precedes/follows the keyword in its sentence.
    - Deduplicates multiple keyword hits inside the same sentence and merges clips
      that overlap or sit within settings.merge_gap_sec without duplicating transcript text.
    - Optionally snaps clip edges to the quietest 20ms audio trough (±silence_snap_ms).
    """
    if cancel and cancel.is_set():
        raise InterruptedError("Scan cancelled.")
    if not words or duration <= 0:
        return []

    if matches is None:
        matches = find_keyword_matches(words, settings.keywords, smart=settings.smart_match)
    if not matches:
        return []

    n = len(words)
    use_punct = bool(settings.use_punctuation)
    context_sentences = max(0, int(getattr(settings, "context_sentences", 1)))
    after_effect_hold_sec = max(0.0, float(getattr(settings, "after_effect_hold_sec", 1.5)))
    min_clip_sec = max(0.0, float(getattr(settings, "min_clip_sec", 3.2)))
    small_neighbor_sec = min(2.2, settings.fallback_buffer_sec) if settings.fallback_buffer_sec > 0 else 0.0
    neighbor_max_side_sec = min(settings.max_sentence_side_sec, 10.5)
    trail_padding_sec = (
        min(settings.edge_padding_sec + 0.22, 0.60)
        if (context_sentences > 0 and settings.edge_padding_sec > 0.0)
        else settings.edge_padding_sec
    )
    neighbor_max_gap = (
        max(settings.pause_boundary_sec, min(settings.fallback_buffer_sec, 4.0))
        if settings.fallback_buffer_sec > 0
        else max(settings.pause_boundary_sec * 3.0, 2.5)
    )
    punct_display: List[str] = [w.display for w in words]

    # Run punctuation restoration across speech blocks covering both keyword and neighbor sentences.
    if use_punct and punctuate_fn is not None:
        span_pause = max(1.5, neighbor_max_gap + 0.05) if context_sentences > 0 else 1.5
        span_window = 30.0 + (context_sentences * settings.max_sentence_side_sec)
        spans: List[Tuple[int, int]] = []
        for m in matches:
            lo, hi = _speech_block_bounds(
                words,
                m.start_idx,
                m.end_idx,
                block_pause_sec=span_pause,
                max_window_sec=span_window,
            )
            if spans and lo <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
            else:
                spans.append((lo, hi))
        for span_lo, span_hi in spans:
            for lo, hi in _split_utterance_subblocks(words, span_lo, span_hi, utterance_pause_sec=1.5):
                if cancel and cancel.is_set():
                    raise InterruptedError("Scan cancelled.")
                internal_ends = sum(1 for k in range(lo, max(lo, hi - 1)) if _is_sentence_end(words[k].display))
                block_len = hi - lo
                # Skip redundant restoration when ASR/subtitles already provided sentence boundaries.
                if internal_ends > 0 and (block_len <= 18 or internal_ends >= max(1, block_len // 18)):
                    continue
                raw_text = " ".join(
                    (w.display.strip(".,!?;:\"'()[]{}") or w.display) for w in words[lo:hi]
                )
                restored = punctuate_fn(raw_text)
                if restored:
                    aligned = align_punctuation_to_words(words[lo:hi], restored)
                    for idx, tok in enumerate(aligned):
                        punct_display[lo + idx] = tok

    def _walk_sentence_start(
        start_idx: int,
        anchor_t: float,
        max_side_sec: Optional[float] = None,
    ) -> Tuple[int, bool]:
        side_cap = settings.max_sentence_side_sec if max_side_sec is None else max_side_sec
        cur = start_idx
        hit_cap = False
        while cur > 0:
            prev_idx = cur - 1
            gap = words[cur].start - words[prev_idx].end
            if gap >= settings.pause_boundary_sec:
                break
            if use_punct and _is_sentence_end(punct_display[prev_idx]):
                break
            if (anchor_t - words[prev_idx].start) > side_cap:
                hit_cap = True
                break
            cur = prev_idx
        return cur, hit_cap

    def _walk_sentence_end(
        start_end_idx: int,
        anchor_t: float,
        max_side_sec: Optional[float] = None,
    ) -> Tuple[int, bool]:
        side_cap = settings.max_sentence_side_sec if max_side_sec is None else max_side_sec
        se = start_end_idx
        hit_cap = False
        while se + 1 < n:
            if use_punct and _is_sentence_end(punct_display[se]):
                break
            next_idx = se + 1
            gap = words[next_idx].start - words[se].end
            if gap >= settings.pause_boundary_sec:
                break
            if (words[next_idx].end - anchor_t) > side_cap:
                hit_cap = True
                break
            se = next_idx
        return se, hit_cap

    raw_clips: List[Tuple[int, int, SentenceClip]] = []
    exclude_queries = list(getattr(settings, "exclude_keywords", ()) or ())
    exclude_spans: List[Tuple[int, int]] = []
    if exclude_queries:
        for ex_m in find_keyword_matches(words, exclude_queries, smart=settings.smart_match):
            exclude_spans.append((ex_m.start_idx, ex_m.end_idx - 1))

    idx_m = 0
    total_m = len(matches)

    while idx_m < total_m:
        if cancel and cancel.is_set():
            raise InterruptedError("Scan cancelled.")
        hit = matches[idx_m]

        # ---- Core keyword sentence boundaries ----
        core_start, left_hit_cap = _walk_sentence_start(hit.start_idx, hit.start)
        core_end, right_hit_cap = _walk_sentence_end(hit.end_idx - 1, hit.end)

        # Absorb subsequent hits inside this core sentence; if a multi-word hit straddles core_end,
        # extend core_end so the matched phrase is never cut in half.
        clip_keywords: List[str] = [hit.query]
        clip_matched: List[str] = [hit.matched_text]
        last_hit_end_idx = hit.end_idx
        last_hit_end_t = hit.end
        next_m = idx_m + 1
        while next_m < total_m and matches[next_m].start_idx <= core_end:
            sub = matches[next_m]
            if sub.query not in clip_keywords:
                clip_keywords.append(sub.query)
            if sub.matched_text not in clip_matched:
                clip_matched.append(sub.matched_text)
            if sub.end_idx > last_hit_end_idx:
                last_hit_end_idx = sub.end_idx
                last_hit_end_t = sub.end
            if sub.end_idx - 1 > core_end:
                core_end, right_hit_cap = _walk_sentence_end(sub.end_idx - 1, sub.end)
            next_m += 1
        idx_m = next_m

        # Exclude filter: drop hits whose core sentence contains any excluded word/phrase
        if exclude_spans and any(ex_s >= core_start and ex_e <= core_end for ex_s, ex_e in exclude_spans):
            continue

        core_t0 = words[core_start].start
        core_t1 = words[core_end].end

        # ---- Left boundary: capture previous full sentence(s) + compact small-sentence grace ----
        sent_start = core_start
        left_context_added = 0
        left_extra_cap = False
        if context_sentences > 0 and not left_hit_cap:
            for _ in range(context_sentences):
                if sent_start <= 0:
                    break
                prev_sent_end = sent_start - 1
                gap_to_prev = words[sent_start].start - words[prev_sent_end].end
                if gap_to_prev > neighbor_max_gap + 1e-6:
                    break
                sent_start, prev_hit_cap = _walk_sentence_start(
                    prev_sent_end, words[prev_sent_end].end, max_side_sec=neighbor_max_side_sec
                )
                left_context_added += 1
                if prev_hit_cap:
                    left_extra_cap = True
                    break

            # Smooth small-sentence grace: if captured buildup is < small_neighbor_sec (2.2s)
            # and another sentence precedes closely, absorb at most 1 extra whole sentence (<= 6.5s)
            # so short remarks ("Wait.", "Hold on.") transition smoothly without mid-word cuts.
            extra_l_sents = 0
            while (
                left_context_added > 0
                and not left_extra_cap
                and small_neighbor_sec > 0.0
                and (core_t0 - words[sent_start].start) < small_neighbor_sec
                and extra_l_sents < 1
                and sent_start > 0
            ):
                prev_sent_end = sent_start - 1
                gap_to_prev = words[sent_start].start - words[prev_sent_end].end
                if (
                    gap_to_prev >= small_neighbor_sec
                    or (core_t0 - words[prev_sent_end].end) >= settings.fallback_buffer_sec
                ):
                    break
                cand_start, prev_hit_cap = _walk_sentence_start(
                    prev_sent_end, words[prev_sent_end].end, max_side_sec=neighbor_max_side_sec
                )
                if (words[prev_sent_end].end - words[cand_start].start) > 6.5:
                    break
                sent_start = cand_start
                left_context_added += 1
                extra_l_sents += 1
                if prev_hit_cap:
                    left_extra_cap = True
                    break

        prev_end_limit = words[sent_start - 1].end if sent_start > 0 else 0.0
        if context_sentences > 0:
            base_start = max(0.0, prev_end_limit, words[sent_start].start - settings.edge_padding_sec)
            if not left_hit_cap and settings.fallback_buffer_sec > 0:
                if left_context_added == 0:
                    clip_start = max(0.0, prev_end_limit, core_t0 - settings.fallback_buffer_sec)
                    left_fallback = True
                elif (core_t0 - words[sent_start].start) < small_neighbor_sec:
                    # Only pad open silence before tiny captured sentence(s) (< 1.5s) up to
                    # core_t0 - fallback_buffer_sec without invading prev_end_limit; normal
                    # sentences already provide enough context without adding dead-air grace.
                    grace_start = max(0.0, prev_end_limit, core_t0 - settings.fallback_buffer_sec)
                    if grace_start < base_start - 0.05:
                        clip_start = grace_start
                        left_fallback = True
                    else:
                        clip_start = base_start
                        left_fallback = False
                else:
                    clip_start = base_start
                    left_fallback = False
            else:
                clip_start = base_start
                left_fallback = False
        else:
            no_word_before = sent_start == hit.start_idx and (
                hit.start_idx == 0
                or (words[hit.start_idx].start - words[hit.start_idx - 1].end) >= settings.pause_boundary_sec
            )
            if no_word_before:
                clip_start = max(0.0, prev_end_limit, hit.start - settings.fallback_buffer_sec)
                left_fallback = True
            else:
                clip_start = max(0.0, prev_end_limit, words[sent_start].start - settings.edge_padding_sec)
                left_fallback = False

        # ---- Right boundary: capture next full sentence(s) + compact small-sentence grace ----
        sent_end = core_end
        right_context_added = 0
        right_extra_cap = False
        if context_sentences > 0 and not right_hit_cap:
            for _ in range(context_sentences):
                if sent_end + 1 >= n:
                    break
                next_sent_start = sent_end + 1
                gap_to_next = words[next_sent_start].start - words[sent_end].end
                if gap_to_next > neighbor_max_gap + 1e-6:
                    break
                sent_end, next_hit_cap = _walk_sentence_end(
                    next_sent_start, words[next_sent_start].start, max_side_sec=neighbor_max_side_sec
                )
                right_context_added += 1
                if next_hit_cap:
                    right_extra_cap = True
                    break

            # Smooth small-sentence grace: if captured follow-through is < small_neighbor_sec (2.2s)
            # and another sentence follows closely, absorb at most 1 extra whole sentence (<= 6.5s)
            # so short remarks ("Right.", "Got it.") transition smoothly without abrupt cutoffs.
            extra_r_sents = 0
            while (
                right_context_added > 0
                and not right_extra_cap
                and small_neighbor_sec > 0.0
                and (words[sent_end].end - core_t1) < small_neighbor_sec
                and extra_r_sents < 1
                and (sent_end + 1) < n
            ):
                next_sent_start = sent_end + 1
                gap_to_next = words[next_sent_start].start - words[sent_end].end
                if (
                    gap_to_next >= small_neighbor_sec
                    or (words[next_sent_start].start - core_t1) >= settings.fallback_buffer_sec
                ):
                    break
                cand_end, next_hit_cap = _walk_sentence_end(
                    next_sent_start, words[next_sent_start].start, max_side_sec=neighbor_max_side_sec
                )
                if (words[cand_end].end - words[next_sent_start].start) > 6.5:
                    break
                sent_end = cand_end
                right_context_added += 1
                extra_r_sents += 1
                if next_hit_cap:
                    right_extra_cap = True
                    break

        next_start_limit = words[sent_end + 1].start if (sent_end + 1) < n else duration
        if context_sentences > 0:
            base_end = min(duration, next_start_limit, words[sent_end].end + trail_padding_sec)
            if not right_hit_cap and settings.fallback_buffer_sec > 0:
                if right_context_added == 0:
                    clip_end = min(duration, next_start_limit, core_t1 + settings.fallback_buffer_sec)
                    right_fallback = True
                elif (words[sent_end].end - core_t1) < small_neighbor_sec:
                    # Only pad open silence after tiny captured sentence(s) (< 1.5s) up to
                    # core_t1 + fallback_buffer_sec without invading next_start_limit; normal
                    # sentences already provide enough context without adding dead-air grace.
                    grace_end = min(duration, next_start_limit, core_t1 + settings.fallback_buffer_sec)
                    if grace_end > base_end + 0.05:
                        clip_end = grace_end
                        right_fallback = True
                    else:
                        clip_end = base_end
                        right_fallback = False
                else:
                    clip_end = base_end
                    right_fallback = False
            else:
                clip_end = base_end
                right_fallback = False
        else:
            no_word_after = sent_end == (last_hit_end_idx - 1) and (
                sent_end + 1 >= n
                or (words[sent_end + 1].start - words[sent_end].end) >= settings.pause_boundary_sec
            )
            if no_word_after:
                clip_end = min(duration, next_start_limit, last_hit_end_t + settings.fallback_buffer_sec)
                right_fallback = True
            else:
                clip_end = min(duration, next_start_limit, words[sent_end].end + trail_padding_sec)
                right_fallback = False

        # Bounded acoustic after-effect / reaction hold (laughter, applause, sting)
        if (
            context_sentences > 0
            and not right_fallback
            and after_effect_hold_sec > 0.0
            and (rms_envelope is not None or wav_path or video_path)
        ):
            max_hold = min(
                duration,
                max(words[sent_end].end, next_start_limit - 0.04) if (sent_end + 1) < n else duration,
                words[sent_end].end + after_effect_hold_sec,
            )
            if max_hold > clip_end + 0.08:
                if rms_envelope is not None:
                    clip_end = detect_after_effect_from_envelope(
                        rms_envelope[0],
                        rms_envelope[1],
                        clip_start_sec=clip_start,
                        word_end_sec=words[sent_end].end,
                        base_end_sec=clip_end,
                        max_end_sec=max_hold,
                    )
                else:
                    clip_end = detect_after_effect_end(
                        wav_path,
                        video_path,
                        ffmpeg_exe,
                        clip_start_sec=clip_start,
                        word_end_sec=words[sent_end].end,
                        base_end_sec=clip_end,
                        max_end_sec=max_hold,
                        audio_stream_index=audio_stream_index,
                        cancel=cancel,
                    )

        # Modest minimum clip floor: prevents jarring 1-2s blip cuts without inflating normal clips
        if context_sentences > 0 and min_clip_sec > 0.0 and (clip_end - clip_start) < min_clip_sec:
            # First try grabbing up to 1 extra short adjacent sentence per side if nearby
            extra_left = 0
            extra_right = 0
            while (clip_end - clip_start) < min_clip_sec and (extra_left < 1 or extra_right < 1):
                cand_l = None
                if extra_left < 1 and sent_start > 0 and not left_hit_cap:
                    gap_l = words[sent_start].start - words[sent_start - 1].end
                    if gap_l <= neighbor_max_gap:
                        l_start, _ = _walk_sentence_start(
                            sent_start - 1, words[sent_start - 1].end, max_side_sec=neighbor_max_side_sec
                        )
                        if (words[sent_start - 1].end - words[l_start].start) <= 5.0:
                            cand_l = (gap_l, l_start)
                cand_r = None
                if extra_right < 1 and (sent_end + 1) < n and not right_hit_cap:
                    gap_r = words[sent_end + 1].start - words[sent_end].end
                    if gap_r <= neighbor_max_gap:
                        r_end, _ = _walk_sentence_end(
                            sent_end + 1, words[sent_end + 1].start, max_side_sec=neighbor_max_side_sec
                        )
                        if (words[r_end].end - words[sent_end + 1].start) <= 5.0:
                            cand_r = (gap_r, r_end)
                if cand_l is None and cand_r is None:
                    break
                take_left = cand_l is not None and (cand_r is None or cand_l[0] <= cand_r[0])
                if take_left and cand_l is not None:
                    sent_start = cand_l[1]
                    prev_end_limit = words[sent_start - 1].end if sent_start > 0 else 0.0
                    clip_start = min(clip_start, max(0.0, prev_end_limit, words[sent_start].start - settings.edge_padding_sec))
                    left_fallback = False
                    extra_left += 1
                elif cand_r is not None:
                    sent_end = cand_r[1]
                    next_start_limit = words[sent_end + 1].start if (sent_end + 1) < n else duration
                    clip_end = max(clip_end, min(duration, next_start_limit, words[sent_end].end + trail_padding_sec))
                    right_fallback = False
                    extra_right += 1

            # If still below min_clip_sec, gently pad within safe speech-free bounds (40% left, 60% right)
            deficit = min_clip_sec - (clip_end - clip_start)
            if deficit > 0.05:
                safe_lo = max(0.0, prev_end_limit)
                safe_hi = min(duration, next_start_limit)
                want_l = deficit * 0.40
                want_r = deficit * 0.60
                add_l = min(want_l, max(0.0, clip_start - safe_lo))
                add_r = min(want_r, max(0.0, safe_hi - clip_end))
                rem = deficit - (add_l + add_r)
                if rem > 0.01:
                    extra_r = min(rem, max(0.0, (safe_hi - clip_end) - add_r))
                    add_r += extra_r
                    rem -= extra_r
                if rem > 0.01:
                    extra_l = min(rem, max(0.0, (clip_start - safe_lo) - add_l))
                    add_l += extra_l
                clip_start -= add_l
                clip_end += add_r

        # Optional audio silence-trough snapping (never snap into spoken words)
        if settings.silence_snap_ms > 0 and (rms_envelope is not None or wav_path or video_path):
            left_floor = max(0.0, prev_end_limit)
            left_ceil = max(left_floor, words[sent_start].start)
            right_floor = min(duration, words[sent_end].end)
            right_ceil = min(duration, next_start_limit)
            if rms_envelope is not None:
                clip_start = snap_time_from_envelope(
                    rms_envelope[0],
                    rms_envelope[1],
                    clip_start,
                    min_sec=left_floor,
                    max_sec=left_ceil,
                    snap_ms=settings.silence_snap_ms,
                )
                clip_end = snap_time_from_envelope(
                    rms_envelope[0],
                    rms_envelope[1],
                    clip_end,
                    min_sec=right_floor,
                    max_sec=right_ceil,
                    snap_ms=settings.silence_snap_ms,
                )
            elif wav_path and wav_path.exists():
                clip_start = snap_time_to_quietest_frame(
                    wav_path,
                    clip_start,
                    min_sec=left_floor,
                    max_sec=left_ceil,
                    snap_ms=settings.silence_snap_ms,
                )
                clip_end = snap_time_to_quietest_frame(
                    wav_path,
                    clip_end,
                    min_sec=right_floor,
                    max_sec=right_ceil,
                    snap_ms=settings.silence_snap_ms,
                )
            elif video_path:
                clip_start = snap_time_from_media(
                    video_path,
                    ffmpeg_exe,
                    clip_start,
                    min_sec=left_floor,
                    max_sec=left_ceil,
                    snap_ms=settings.silence_snap_ms,
                    audio_stream_index=audio_stream_index,
                    cancel=cancel,
                )
                clip_end = snap_time_from_media(
                    video_path,
                    ffmpeg_exe,
                    clip_end,
                    min_sec=right_floor,
                    max_sec=right_ceil,
                    snap_ms=settings.silence_snap_ms,
                    audio_stream_index=audio_stream_index,
                    cancel=cancel,
                )

        clip_start = max(0.0, min(duration, clip_start))
        clip_end = max(clip_start, min(duration, clip_end))
        if clip_end - clip_start < 0.05:
            continue

        sentence_text = " ".join(punct_display[sent_start : sent_end + 1]).strip()
        raw_clips.append(
            (
                sent_start,
                sent_end,
                SentenceClip(
                    start=round(clip_start, 3),
                    end=round(clip_end, 3),
                    keywords=tuple(clip_keywords),
                    matched_texts=tuple(clip_matched),
                    sentence_text=sentence_text,
                    used_left_fallback=left_fallback,
                    used_right_fallback=right_fallback,
                ),
            )
        )

    # Smart continuous-stream bridging: bridge active-speech clips separated by <= merge_gap_sec
    # so nearby keyword clusters stay unbroken, while capping dead-air silence bridges at <= 1.0s
    # so isolated fallback-buffered clips never swallow empty silence unnecessarily.
    merged: List[Tuple[int, int, SentenceClip]] = []
    for word_lo, word_hi, clip in raw_clips:
        if not merged:
            merged.append((word_lo, word_hi, clip))
            continue
        prev_lo, prev_hi, prev = merged[-1]
        effective_merge_gap = (
            min(settings.merge_gap_sec, 1.0)
            if (prev.used_right_fallback or clip.used_left_fallback)
            else settings.merge_gap_sec
        )
        if clip.start <= prev.end + effective_merge_gap:
            kws = list(prev.keywords)
            for k in clip.keywords:
                if k not in kws:
                    kws.append(k)
            mats = list(prev.matched_texts)
            for mt in clip.matched_texts:
                if mt not in mats:
                    mats.append(mt)
            new_lo = min(prev_lo, word_lo)
            new_hi = max(prev_hi, word_hi)
            combined_text = " ".join(punct_display[new_lo : new_hi + 1]).strip()
            new_start = min(prev.start, clip.start)
            new_end = max(prev.end, clip.end)
            left_fb = clip.used_left_fallback if clip.start < prev.start else prev.used_left_fallback
            right_fb = clip.used_right_fallback if clip.end >= prev.end else prev.used_right_fallback
            merged[-1] = (
                new_lo,
                new_hi,
                SentenceClip(
                    start=new_start,
                    end=new_end,
                    keywords=tuple(kws),
                    matched_texts=tuple(mats),
                    sentence_text=combined_text,
                    used_left_fallback=left_fb,
                    used_right_fallback=right_fb,
                ),
            )
        else:
            merged.append((word_lo, word_hi, clip))

    return [item[2] for item in merged]
