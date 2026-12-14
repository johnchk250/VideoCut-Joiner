from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.request
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


CONFIG_DIR = Path.home() / ".videocut_joiner_premium"
MODELS_DIR = CONFIG_DIR / "models"
SPEECH_CACHE_DIR = CONFIG_DIR / "cache" / "speech"
SETTINGS_FILE = CONFIG_DIR / "keyword_settings.json"

ASR_ID = "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8"
PUNCT_ID = "sherpa-onnx-online-punct-en-2024-08-06"

VAD_URLS = [
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
]
ASR_URLS = [
    f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{ASR_ID}.tar.bz2",
]
PUNCT_URLS = [
    f"https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/{PUNCT_ID}.tar.bz2",
]

VAD_PATH = MODELS_DIR / "silero_vad.onnx"
ASR_DIR = MODELS_DIR / ASR_ID
ASR_MODEL = ASR_DIR / "model.int8.onnx"
ASR_TOKENS = ASR_DIR / "tokens.txt"
PUNCT_DIR = MODELS_DIR / PUNCT_ID
PUNCT_MODEL = PUNCT_DIR / "model.int8.onnx"
PUNCT_VOCAB = PUNCT_DIR / "bpe.vocab"

_HOMO = (
    "to too two|no know|be bee|by buy bye|so sew sow|hi high|see sea|for four fore|one won|our hour|"
    "new knew|not knot|sun son|red read|right write rite|there their theyre|here hear|peace piece|"
    "wait weight|week weak|meet meat|pair pear pare|wear where ware|break brake|plain plane|steal steel|"
    "role roll|whole hole|soul sole|way weigh|eye i aye|ate eight|made maid|mail male|tail tale|sale sail|"
    "die dye|flu flew|blue blew|through threw|night knight|flower flour|bare bear|fair fare|hair hare|"
    "stair stare|dear deer|heal heel|real reel|weather whether|aloud allowed|wood would|sent cent scent|"
    "scene seen|board bored|principal principle|affect effect|accept except"
)
HOMOPHONES: Dict[str, set[str]] = {}
for _group in _HOMO.split("|"):
    _items = set(_group.split())
    for _word in _items:
        HOMOPHONES.setdefault(_word, set()).update(_items)


@dataclass(frozen=True)
class WordItem:
    display: str
    norm: str
    start: float
    end: float


@dataclass(frozen=True)
class KeywordMatch:
    query: str
    matched_text: str
    start_idx: int
    end_idx: int  # exclusive
    start: float
    end: float
    exact: bool


@dataclass
class KeywordPresetSettings:
    keywords: List[str] = field(default_factory=list)
    smart_match: bool = True
    use_punctuation: bool = True
    fallback_buffer_sec: float = 2.0
    edge_padding_sec: float = 0.20
    pause_boundary_sec: float = 0.70
    max_sentence_side_sec: float = 15.0
    merge_gap_sec: float = 0.50
    silence_snap_ms: int = 150
    auto_save_project: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict | None) -> "KeywordPresetSettings":
        payload = payload or {}
        raw_keywords = payload.get("keywords", [])
        if isinstance(raw_keywords, str):
            keywords = parse_queries(raw_keywords)
        elif isinstance(raw_keywords, list):
            keywords = parse_queries(", ".join(str(x) for x in raw_keywords))
        else:
            keywords = []
        return cls(
            keywords=keywords,
            smart_match=bool(payload.get("smart_match", True)),
            use_punctuation=bool(payload.get("use_punctuation", True)),
            fallback_buffer_sec=max(0.0, float(payload.get("fallback_buffer_sec", 2.0))),
            edge_padding_sec=max(0.0, float(payload.get("edge_padding_sec", 0.20))),
            pause_boundary_sec=max(0.15, float(payload.get("pause_boundary_sec", 0.70))),
            max_sentence_side_sec=max(2.0, float(payload.get("max_sentence_side_sec", 15.0))),
            merge_gap_sec=max(0.0, float(payload.get("merge_gap_sec", 0.50))),
            silence_snap_ms=max(0, int(payload.get("silence_snap_ms", 150))),
            auto_save_project=bool(payload.get("auto_save_project", True)),
        )

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "KeywordPresetSettings":
        try:
            if path.exists():
                return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
        return cls()

    def save(self, path: Path = SETTINGS_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(path)


def fmt_ts(sec: float) -> str:
    h, r = divmod(max(0, int(round(sec))), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def fmt_eta(sec: float) -> str:
    s = max(1, int(round(sec)))
    if s < 60:
        return f"~{s}s left"
    m, r = divmod(s, 60)
    return f"~{m}m left" if r == 0 else f"~{m}m {r}s left"


def norm_tokens(text: str) -> List[str]:
    return [
        c
        for part in re.split(r"[\s\-/—–]+", text.strip())
        if (c := re.sub(r"[^a-z0-9]", "", part.lower()))
    ]


def parse_queries(raw: str) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for part in re.split(r"[,;\n]+", raw or ""):
        cleaned = " ".join(part.strip().split())
        key = " ".join(norm_tokens(cleaned))
        if key and key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def phonetic(word: str) -> str:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    for a, b in (("kn", "n"), ("gn", "n"), ("pn", "n"), ("wr", "r"), ("ps", "s"), ("wh", "w")):
        if w.startswith(a):
            w = b + w[len(a) :]
            break
    for a, b in (
        ("tion", "shn"), ("sion", "shn"), ("ough", "o"), ("igh", "i"), ("ph", "f"), ("ck", "k"), ("qu", "kw"),
        ("tch", "ch"), ("dge", "j"), ("sch", "sk"), ("sh", "X"), ("ch", "X"), ("th", "0"), ("gh", ""),
        ("ce", "se"), ("ci", "si"), ("cy", "sy"), ("ge", "je"), ("gi", "ji"), ("gy", "jy"),
    ):
        w = w.replace(a, b)
    w = w.replace("c", "k").replace("q", "k").replace("z", "s").replace("x", "ks")
    if len(w) > 2 and w.endswith("e"):
        w = w[:-1]
    dedup = "".join(c for i, c in enumerate(w) if i == 0 or c != w[i - 1])
    if len(dedup) <= 1:
        return dedup
    lead = "A" if dedup[0] in "aeiouy" else dedup[0]
    return lead + re.sub(r"[aeiouy]", "", dedup[1:])


def smart_match_word(target: str, candidate: str) -> bool:
    if target == candidate:
        return True
    tb = target[:-1] if len(target) > 3 and target.endswith("s") else target
    cb = candidate[:-1] if len(candidate) > 3 and candidate.endswith("s") else candidate
    if candidate in HOMOPHONES.get(target, ()) or cb in HOMOPHONES.get(tb, ()):
        return True
    if len(target) >= 3 and len(candidate) >= 3:
        if any(candidate == target + s or target == candidate + s for s in ("s", "es", "ed", "d", "ing")):
            return True
        if (target.endswith("y") and candidate == target[:-1] + "ies") or (
            candidate.endswith("y") and target == candidate[:-1] + "ies"
        ):
            return True
    if len(target) >= 5 and len(candidate) >= 5:
        p1, p2 = phonetic(target), phonetic(candidate)
        ratio = difflib.SequenceMatcher(None, target, candidate).ratio()
        if (p1 and p1 == p2 and ratio >= 0.82) or (len(target) >= 7 and len(candidate) >= 7 and ratio >= 0.88):
            return True
    return False


def tokens_to_words(
    tokens: Optional[Sequence[str]],
    timestamps: Optional[Sequence[float]],
    s0: float,
    s1: float,
    text: str,
) -> List[WordItem]:
    dur = max(0.0, s1 - s0)
    if not tokens or not timestamps or len(tokens) != len(timestamps):
        raw = [w for w in re.split(r"\s+", text.strip()) if w]
        step = dur / len(raw) if (raw and dur > 0) else 0.0
        out: List[WordItem] = []
        for i, rw in enumerate(raw):
            for sp in (p for p in re.split(r"[\-/—–]+", rw) if p):
                disp = sp.strip(".,!?;:\"'()[]{}")
                if norm := re.sub(r"[^a-z0-9]", "", disp.lower()):
                    out.append(WordItem(disp, norm, s0 + i * step, s0 + (i + 1) * step))
        return out

    tf = [float(t) for t in timestamps]
    off = 0.0 if (max(tf) > dur + 1.0 and min(tf) >= s0 - 1.0) else s0
    grouped: List[Tuple[str, float, float]] = []
    ct, cs, ce = "", None, s0

    def flush() -> None:
        nonlocal ct, cs
        if ct and cs is not None:
            grouped.append((ct, cs, ce))
        ct, cs = "", None

    for i, (tok, rt) in enumerate(zip(tokens, tf)):
        at = max(s0, min(s1 if s1 > s0 else rt + off, rt + off))
        nt = max(at, min(s1, tf[i + 1] + off)) if i + 1 < len(tf) else max(at, s1)
        piece = tok.lstrip(" \u2581")
        if not piece or re.fullmatch(r"[\-/—–]+", piece):
            flush()
            continue
        if tok.startswith((" ", "\u2581")) or cs is None:
            flush()
            ct, cs, ce = piece, at, nt
        else:
            ct += piece
            ce = max(ce, nt)
    flush()

    words: List[WordItem] = []
    for surf, ws, we in grouped:
        for sp in (p for p in re.split(r"[\-/—–]+", surf) if p):
            disp = sp.strip(".,!?;:\"()[]{}")
            if norm := re.sub(r"[^a-z0-9]", "", disp.lower()):
                words.append(WordItem(disp, norm, ws, we))
    return words


def find_keyword_matches(
    all_words: Sequence[WordItem],
    queries: Sequence[str],
    smart: bool = True,
) -> List[KeywordMatch]:
    """Find every instance of all keywords across all_words, sorted chronologically."""
    total = len(all_words)
    parsed: List[Tuple[str, List[str]]] = []
    for raw_q in queries:
        qt = norm_tokens(raw_q)
        if qt:
            parsed.append((raw_q, qt))
    if not parsed or not total:
        return []

    matches: List[KeywordMatch] = []
    for raw_q, qt in parsed:
        ql = len(qt)
        i = 0
        while i <= total - ql:
            win = all_words[i : i + ql]
            exact = all(win[k].norm == qt[k] for k in range(ql))
            near = (not exact and smart) and all(smart_match_word(qt[k], win[k].norm) for k in range(ql))
            if exact or near:
                matches.append(
                    KeywordMatch(
                        query=raw_q,
                        matched_text=" ".join(w.display for w in win),
                        start_idx=i,
                        end_idx=i + ql,
                        start=win[0].start,
                        end=win[-1].end,
                        exact=exact,
                    )
                )
                i += ql
            else:
                i += 1

    matches.sort(key=lambda m: (m.start_idx, -m.end_idx, not m.exact))
    return matches


def models_status(include_punctuation: bool = True) -> dict[str, bool]:
    vad_ok = VAD_PATH.exists() and VAD_PATH.stat().st_size > 100_000
    asr_ok = ASR_MODEL.exists() and ASR_TOKENS.exists() and ASR_MODEL.stat().st_size > 10_000_000
    punct_ok = PUNCT_MODEL.exists() and PUNCT_VOCAB.exists() and PUNCT_MODEL.stat().st_size > 1_000_000
    return {
        "vad": vad_ok,
        "asr": asr_ok,
        "punctuation": punct_ok,
        "ready": vad_ok and asr_ok and (punct_ok or not include_punctuation),
    }


def _download_file(
    urls: Sequence[str],
    dest: Path,
    label: str,
    cancel: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    prog_start: float = 0.0,
    prog_span: float = 1.0,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Optional[Exception] = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 VideoCutJoiner/2.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                hdr = resp.headers.get("Content-Length")
                total = int(hdr) if hdr and hdr.isdigit() else 0
                done = 0
                last_emit = 0.0
                with open(tmp, "wb") as out:
                    while chunk := resp.read(256 * 1024):
                        if cancel and cancel.is_set():
                            raise InterruptedError("Download cancelled.")
                        out.write(chunk)
                        done += len(chunk)
                        now = time.monotonic()
                        if progress_cb and (now - last_emit >= 0.15 or (total and done >= total)):
                            last_emit = now
                            frac = min(1.0, done / total) if total else 0.5
                            mb = done / 1_048_576
                            if total:
                                msg = f"Downloading {label}: {mb:.1f} / {total / 1_048_576:.1f} MB"
                            else:
                                msg = f"Downloading {label}: {mb:.1f} MB..."
                            progress_cb(prog_start + prog_span * frac, msg)
            if tmp.stat().st_size < 1024:
                raise RuntimeError(f"Incomplete download for {label}.")
            tmp.replace(dest)
            return
        except InterruptedError:
            tmp.unlink(missing_ok=True)
            raise
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {label}: {last_err}")


def ensure_models_downloaded(
    include_punctuation: bool = True,
    cancel: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> None:
    """Download offline English VAD, ASR, and Punctuation ONNX models once from GitHub Releases."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    status = models_status(include_punctuation=include_punctuation)
    if status["ready"]:
        return

    if not status["vad"]:
        _download_file(
            VAD_URLS,
            VAD_PATH,
            "voice activity detector (~0.6 MB)",
            cancel=cancel,
            progress_cb=progress_cb,
            prog_start=0.0,
            prog_span=0.05,
        )

    if not status["asr"]:
        arc = MODELS_DIR / f"{ASR_ID}.tar.bz2"
        _download_file(
            ASR_URLS,
            arc,
            "English speech model (~110 MB)",
            cancel=cancel,
            progress_cb=progress_cb,
            prog_start=0.05,
            prog_span=0.80,
        )
        if progress_cb:
            progress_cb(0.86, "Extracting English speech model...")
        shutil.rmtree(ASR_DIR, ignore_errors=True)
        with tarfile.open(arc, "r:bz2") as tf:
            try:
                tf.extractall(path=MODELS_DIR, filter="data")
            except TypeError:
                tf.extractall(path=MODELS_DIR)
        arc.unlink(missing_ok=True)
        if not (ASR_MODEL.exists() and ASR_TOKENS.exists()):
            raise RuntimeError("English speech model files are missing after extraction.")

    if include_punctuation and not status["punctuation"]:
        arc = MODELS_DIR / f"{PUNCT_ID}.tar.bz2"
        _download_file(
            PUNCT_URLS,
            arc,
            "English punctuation model (~7 MB)",
            cancel=cancel,
            progress_cb=progress_cb,
            prog_start=0.88,
            prog_span=0.10,
        )
        if progress_cb:
            progress_cb(0.99, "Extracting punctuation model...")
        shutil.rmtree(PUNCT_DIR, ignore_errors=True)
        with tarfile.open(arc, "r:bz2") as tf:
            try:
                tf.extractall(path=MODELS_DIR, filter="data")
            except TypeError:
                tf.extractall(path=MODELS_DIR)
        arc.unlink(missing_ok=True)
        if not (PUNCT_MODEL.exists() and PUNCT_VOCAB.exists()):
            raise RuntimeError("Punctuation model files are missing after extraction.")

    if progress_cb:
        progress_cb(1.0, "Offline speech models ready")


def _speech_cache_path(video_path: Path) -> Path:
    st = video_path.stat()
    key = hashlib.md5(f"{video_path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{ASR_ID}|v4".encode()).hexdigest()
    return SPEECH_CACHE_DIR / f"speech_{key}.json"


def load_speech_cache(video_path: Path) -> Optional[Tuple[float, List[WordItem]]]:
    cp = _speech_cache_path(video_path)
    if not cp.exists():
        return None
    try:
        payload = json.loads(cp.read_text(encoding="utf-8"))
        dur = float(payload["d"])
        words = [WordItem(w[0], w[1], float(w[2]), float(w[3])) for w in payload["w"]]
        return dur, words
    except Exception:
        return None


def save_speech_cache(video_path: Path, duration: float, words: Sequence[WordItem]) -> None:
    try:
        SPEECH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cp = _speech_cache_path(video_path)
        tmp = cp.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "d": round(duration, 3),
                    "w": [[w.display, w.norm, round(w.start, 3), round(w.end, 3)] for w in words],
                }
            ),
            encoding="utf-8",
        )
        tmp.replace(cp)
    except Exception:
        pass


def extract_mono_wav(
    video_path: Path,
    wav_path: Path,
    ffmpeg_exe: Optional[str] = None,
    cancel: Optional[threading.Event] = None,
) -> float:
    exe = ffmpeg_exe or shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg  # type: ignore

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as exc:
            raise RuntimeError("FFmpeg was not found for audio extraction.") from exc

    cmd = [
        exe,
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    while proc.poll() is None:
        if cancel and cancel.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise InterruptedError("Audio extraction cancelled.")
        time.sleep(0.05)

    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            "Could not extract audio from this video.\n"
            + err.decode("utf-8", errors="ignore").strip()
        )
    if not wav_path.exists() or wav_path.stat().st_size < 100:
        raise RuntimeError("This video does not appear to have an audio track.")
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate() or 16000)


class OfflineSpeechScanner:
    """Thread-safe offline English VAD + Parakeet CTC word-timestamp scanner."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recognizer = None
        self._threads = max(2, min(6, os.cpu_count() or 4))

    def ensure_loaded(
        self,
        include_punctuation: bool = True,
        cancel: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> None:
        ensure_models_downloaded(
            include_punctuation=include_punctuation,
            cancel=cancel,
            progress_cb=progress_cb,
        )
        with self._lock:
            if self._recognizer is not None:
                return
            if progress_cb:
                progress_cb(0.02, "Loading offline English speech engine...")
            try:
                import sherpa_onnx
            except ImportError as exc:
                raise RuntimeError(
                    "sherpa-onnx is not installed. Run: pip install sherpa-onnx numpy"
                ) from exc

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
                model=str(ASR_MODEL),
                tokens=str(ASR_TOKENS),
                num_threads=self._threads,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
            )

    def _decode_segment(self, start_sample: int, raw_samples) -> List[WordItem]:
        arr = np.asarray(raw_samples, dtype=np.float32)
        if arr.size < 400:
            return []
        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, arr)
        self._recognizer.decode_stream(stream)
        res = stream.result
        txt = str(getattr(res, "text", "") or "").strip()
        if not txt:
            return []
        toks = getattr(res, "tokens", None)
        ts = getattr(res, "timestamps", None)
        return tokens_to_words(
            list(toks) if toks else None,
            list(ts) if ts else None,
            start_sample / 16000.0,
            (start_sample + arr.size) / 16000.0,
            txt,
        )

    def transcribe_words(
        self,
        video_path: Path,
        ffmpeg_exe: Optional[str] = None,
        include_punctuation: bool = True,
        cancel: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        wav_dest: Optional[Path] = None,
    ) -> Tuple[float, List[WordItem], bool]:
        """Return (duration_sec, word_items, from_cache).

        If wav_dest is provided and the cache hits, wav_dest is only created if needed by caller.
        """
        cached = load_speech_cache(video_path)
        if cached is not None:
            if progress_cb:
                progress_cb(0.75, "Loaded cached word timestamps")
            return cached[0], cached[1], True

        self.ensure_loaded(
            include_punctuation=include_punctuation,
            cancel=cancel,
            progress_cb=progress_cb,
        )
        if cancel and cancel.is_set():
            raise InterruptedError("Scan cancelled.")

        import sherpa_onnx

        def _run_with_wav(wav_file: Path) -> Tuple[float, List[WordItem], bool]:
            if progress_cb:
                progress_cb(0.04, "Extracting 16 kHz audio track...")
            duration = extract_mono_wav(video_path, wav_file, ffmpeg_exe=ffmpeg_exe, cancel=cancel)
            if progress_cb:
                progress_cb(0.08, f"Scanning speech (00:00:00 / {fmt_ts(duration)})...")

            cfg = sherpa_onnx.VadModelConfig()
            cfg.silero_vad.model = str(VAD_PATH)
            cfg.silero_vad.threshold = 0.35
            cfg.silero_vad.min_silence_duration = 0.35
            cfg.silero_vad.min_speech_duration = 0.25
            cfg.silero_vad.max_speech_duration = 20.0
            cfg.silero_vad.window_size = 512
            cfg.sample_rate = 16000
            cfg.num_threads = 1
            cfg.provider = "cpu"

            window_size = int(getattr(cfg.silero_vad, "window_size", 512) or 512)
            vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)

            words: List[WordItem] = []
            t0 = time.monotonic()
            processed_samples = 0
            leftover = np.empty(0, dtype=np.float32)

            def drain_vad() -> None:
                while not vad.empty():
                    if cancel and cancel.is_set():
                        raise InterruptedError("Scan cancelled.")
                    seg = vad.front
                    vad.pop()
                    words.extend(self._decode_segment(int(seg.start), seg.samples))

            with wave.open(str(wav_file), "rb") as wf:
                while raw := wf.readframes(160000):  # 10s chunks
                    if cancel and cancel.is_set():
                        raise InterruptedError("Scan cancelled.")
                    samps = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if leftover.size:
                        samps = np.concatenate((leftover, samps))
                    usable = (samps.size // window_size) * window_size
                    leftover = samps[usable:]
                    for offset in range(0, usable, window_size):
                        vad.accept_waveform(samps[offset : offset + window_size])
                    drain_vad()

                    processed_samples += usable
                    if duration > 0 and progress_cb:
                        pos = min(duration, processed_samples / 16000.0)
                        frac = min(0.99, max(0.0, pos / duration))
                        elapsed = time.monotonic() - t0
                        eta = f" — {fmt_eta(elapsed * (1.0 - frac) / frac)}" if frac >= 0.04 and elapsed >= 1.5 else ""
                        progress_cb(
                            0.08 + 0.72 * frac,
                            f"Scanning speech {fmt_ts(pos)} / {fmt_ts(duration)} ({int(frac * 100)}%){eta}",
                        )

            if leftover.size:
                padded = np.zeros(window_size, dtype=np.float32)
                padded[: leftover.size] = leftover
                vad.accept_waveform(padded)
            # Trailing 0.5s silence ensures final utterance is flushed cleanly by Silero VAD.
            vad.accept_waveform(np.zeros(window_size * 16, dtype=np.float32))
            vad.flush()
            drain_vad()

            words.sort(key=lambda w: (w.start, w.end))
            save_speech_cache(video_path, duration, words)
            return duration, words, False

        if wav_dest is not None:
            return _run_with_wav(wav_dest)

        with tempfile.TemporaryDirectory(prefix="vcj_kw_") as td:
            return _run_with_wav(Path(td) / "audio_16k.wav")
