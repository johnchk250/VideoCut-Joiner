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
                import sherpa_onnx

                model_cfg = sherpa_onnx.OnlinePunctuationModelConfig(
                    cnn_bilstm=str(PUNCT_MODEL),
                    bpe_vocab=str(PUNCT_VOCAB),
                    num_threads=1,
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
) -> List[SentenceClip]:
    """Resolve natural sentence boundaries sequentially for every keyword hit.

    Rules:
    - Walks backward/forward from each hit to natural sentence boundaries using native/restored
      punctuation (., ?, !) when enabled and speech pauses (>= settings.pause_boundary_sec).
    - If no word exists before the keyword in that sentence/speech block, applies
      settings.fallback_buffer_sec (default 2.0s) before hit.start, clamped so it never
      invades the preceding unrelated spoken word.
    - If no word exists after the keyword in that sentence/speech block, applies
      settings.fallback_buffer_sec (default 2.0s) after hit.end, clamped so it never
      invades the following unrelated spoken word.
    - Deduplicates multiple keyword hits inside the same sentence and merges clips
      that overlap or sit within settings.merge_gap_sec.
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
    punct_display: List[str] = [w.display for w in words]

    # Run punctuation restoration only on speech blocks that lack internal native punctuation.
    if use_punct and punctuate_fn is not None:
        blocks: List[Tuple[int, int]] = []
        for m in matches:
            lo, hi = _speech_block_bounds(words, m.start_idx, m.end_idx)
            if blocks and lo <= blocks[-1][1]:
                blocks[-1] = (blocks[-1][0], max(blocks[-1][1], hi))
            else:
                blocks.append((lo, hi))
        for lo, hi in blocks:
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

    def _expand_right(start_end_idx: int, anchor_end_t: float) -> int:
        se = start_end_idx
        while se + 1 < n:
            if use_punct and _is_sentence_end(punct_display[se]):
                break
            next_idx = se + 1
            gap = words[next_idx].start - words[se].end
            if gap >= settings.pause_boundary_sec:
                break
            if (words[next_idx].end - anchor_end_t) > settings.max_sentence_side_sec:
                break
            se = next_idx
        return se

    raw_clips: List[SentenceClip] = []
    idx_m = 0
    total_m = len(matches)

    while idx_m < total_m:
        if cancel and cancel.is_set():
            raise InterruptedError("Scan cancelled.")
        hit = matches[idx_m]

        # ---- Left boundary (natural sentence start) ----
        sent_start = hit.start_idx
        while sent_start > 0:
            prev_idx = sent_start - 1
            gap = words[sent_start].start - words[prev_idx].end
            if gap >= settings.pause_boundary_sec:
                break
            if use_punct and _is_sentence_end(punct_display[prev_idx]):
                break
            if (hit.start - words[prev_idx].start) > settings.max_sentence_side_sec:
                break
            sent_start = prev_idx

        prev_end_limit = words[sent_start - 1].end if sent_start > 0 else 0.0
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

        # ---- Right boundary (natural sentence end) ----
        sent_end = _expand_right(hit.end_idx - 1, hit.end)

        # Absorb subsequent hits inside this sentence; if a multi-word hit straddles sent_end,
        # extend sent_end so the matched phrase is never cut in half.
        clip_keywords: List[str] = [hit.query]
        clip_matched: List[str] = [hit.matched_text]
        last_hit_end_idx = hit.end_idx
        last_hit_end_t = hit.end
        next_m = idx_m + 1
        while next_m < total_m and matches[next_m].start_idx <= sent_end:
            sub = matches[next_m]
            if sub.query not in clip_keywords:
                clip_keywords.append(sub.query)
            if sub.matched_text not in clip_matched:
                clip_matched.append(sub.matched_text)
            if sub.end_idx > last_hit_end_idx:
                last_hit_end_idx = sub.end_idx
                last_hit_end_t = sub.end
            if sub.end_idx - 1 > sent_end:
                sent_end = _expand_right(sub.end_idx - 1, sub.end)
            next_m += 1
        idx_m = next_m

        next_start_limit = words[sent_end + 1].start if (sent_end + 1) < n else duration
        no_word_after = sent_end == (last_hit_end_idx - 1) and (
            sent_end + 1 >= n
            or (words[sent_end + 1].start - words[sent_end].end) >= settings.pause_boundary_sec
        )
        if no_word_after:
            clip_end = min(duration, next_start_limit, last_hit_end_t + settings.fallback_buffer_sec)
            right_fallback = True
        else:
            clip_end = min(duration, next_start_limit, words[sent_end].end + settings.edge_padding_sec)
            right_fallback = False

        # Optional audio silence-trough snapping (never snap into spoken words)
        if settings.silence_snap_ms > 0 and (wav_path or video_path):
            left_floor = max(0.0, prev_end_limit)
            left_ceil = max(left_floor, words[sent_start].start)
            right_floor = min(duration, words[sent_end].end)
            right_ceil = min(duration, next_start_limit)
            if wav_path and wav_path.exists():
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
            SentenceClip(
                start=round(clip_start, 3),
                end=round(clip_end, 3),
                keywords=tuple(clip_keywords),
                matched_texts=tuple(clip_matched),
                sentence_text=sentence_text,
                used_left_fallback=left_fallback,
                used_right_fallback=right_fallback,
            )
        )

    # Merge overlapping or nearly-adjacent clips (<= settings.merge_gap_sec)
    merged: List[SentenceClip] = []
    for clip in raw_clips:
        if not merged:
            merged.append(clip)
            continue
        prev = merged[-1]
        if clip.start <= prev.end + settings.merge_gap_sec:
            kws = list(prev.keywords)
            for k in clip.keywords:
                if k not in kws:
                    kws.append(k)
            mats = list(prev.matched_texts)
            for mt in clip.matched_texts:
                if mt not in mats:
                    mats.append(mt)
            combined_text = prev.sentence_text
            if clip.sentence_text and clip.sentence_text not in combined_text:
                combined_text = f"{combined_text} {clip.sentence_text}".strip()
            merged[-1] = SentenceClip(
                start=prev.start,
                end=max(prev.end, clip.end),
                keywords=tuple(kws),
                matched_texts=tuple(mats),
                sentence_text=combined_text,
                used_left_fallback=prev.used_left_fallback,
                used_right_fallback=clip.used_right_fallback,
            )
        else:
            merged.append(clip)

    return merged
