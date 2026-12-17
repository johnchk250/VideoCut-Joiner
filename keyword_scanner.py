from __future__ import annotations

import difflib
import hashlib
import html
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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


CONFIG_DIR = Path.home() / ".videocut_joiner_premium"
MODELS_DIR = CONFIG_DIR / "models"
SPEECH_CACHE_DIR = CONFIG_DIR / "cache" / "speech"
SETTINGS_FILE = CONFIG_DIR / "keyword_settings.json"
PRESETS_FILE = CONFIG_DIR / "keyword_presets.json"

ASR_ID = "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8"
ASR_ACCURATE_ID = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
ASR_HOTWORDS_ID = "sherpa-onnx-zipformer-en-2023-06-26"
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


@dataclass(frozen=True)
class ASRModelSpec:
    tier: str
    model_id: str
    kind: str  # "nemo_ctc" | "nemo_transducer" | "zipformer_transducer"
    label: str
    size_mb: int
    urls: Tuple[str, ...]
    feature_dim: int = 80
    supports_hotwords: bool = False
    native_punctuation: bool = False

    @property
    def model_dir(self) -> Path:
        return MODELS_DIR / self.model_id


ASR_MODELS: Dict[str, ASRModelSpec] = {
    "fast": ASRModelSpec(
        tier="fast",
        model_id=ASR_ID,
        kind="nemo_ctc",
        label="Fast • Parakeet 110M CTC (~110 MB)",
        size_mb=110,
        urls=tuple(ASR_URLS),
        feature_dim=80,
        supports_hotwords=False,
        native_punctuation=False,
    ),
    "accurate": ASRModelSpec(
        tier="accurate",
        model_id=ASR_ACCURATE_ID,
        kind="nemo_transducer",
        label="Accurate • Parakeet TDT 0.6B (~640 MB)",
        size_mb=640,
        urls=(f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{ASR_ACCURATE_ID}.tar.bz2",),
        feature_dim=128,
        supports_hotwords=False,
        native_punctuation=True,
    ),
    "hotwords": ASRModelSpec(
        tier="hotwords",
        model_id=ASR_HOTWORDS_ID,
        kind="zipformer_transducer",
        label="Keyword-Boosted • Zipformer Hotwords (~295 MB)",
        size_mb=295,
        urls=(f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{ASR_HOTWORDS_ID}.tar.bz2",),
        feature_dim=80,
        supports_hotwords=True,
        native_punctuation=False,
    ),
}


def get_asr_model_spec(tier: str = "fast") -> ASRModelSpec:
    key = str(tier or "fast").strip().lower()
    return ASR_MODELS.get(key, ASR_MODELS["fast"])


def _pick_onnx(model_dir: Path, prefix: str) -> Optional[Path]:
    """Prefer int8 ONNX weights matching prefix, falling back to full-precision ONNX."""
    if not model_dir.is_dir():
        return None
    int8_matches = sorted(model_dir.glob(f"{prefix}*.int8.onnx"))
    if int8_matches:
        return int8_matches[0]
    all_matches = sorted(
        f for f in model_dir.glob(f"{prefix}*.onnx") if not f.name.endswith(".int8.onnx")
    )
    return all_matches[0] if all_matches else None


def _resolve_asr_files(spec: ASRModelSpec) -> Dict[str, Optional[Path]]:
    d = spec.model_dir
    tokens = d / "tokens.txt"
    if spec.kind == "nemo_ctc":
        model = d / "model.int8.onnx"
        if not model.exists():
            model = _pick_onnx(d, "model") or model
        return {"model": model, "tokens": tokens}
    encoder = _pick_onnx(d, "encoder")
    decoder = _pick_onnx(d, "decoder")
    joiner = _pick_onnx(d, "joiner")
    bpe_vocab = d / "bpe.vocab"
    if not bpe_vocab.exists():
        vocabs = sorted(d.glob("*.vocab"))
        bpe_vocab = vocabs[0] if vocabs else None
    return {
        "encoder": encoder,
        "decoder": decoder,
        "joiner": joiner,
        "tokens": tokens,
        "bpe_vocab": bpe_vocab,
    }


def _asr_files_ready(spec: ASRModelSpec) -> bool:
    files = _resolve_asr_files(spec)
    tokens = files.get("tokens")
    if not tokens or not tokens.exists() or tokens.stat().st_size < 100:
        return False
    if spec.kind == "nemo_ctc":
        m = files.get("model")
        return bool(m and m.exists() and m.stat().st_size > 10_000_000)
    enc, dec, joi = files.get("encoder"), files.get("decoder"), files.get("joiner")
    return bool(
        enc and enc.exists() and enc.stat().st_size > 10_000_000
        and dec and dec.exists() and dec.stat().st_size > 100_000
        and joi and joi.exists() and joi.stat().st_size > 100_000
    )


def format_hotwords_text(keywords: Sequence[str], boost: float = 2.0) -> str:
    """Format normalized hotwords lines for sherpa-onnx BPE transducer biasing."""
    lines: List[str] = []
    seen: set[str] = set()
    score = max(0.5, min(6.0, float(boost)))
    for raw in keywords:
        toks = norm_tokens(raw)
        if not toks:
            continue
        phrase = " ".join(toks).upper()
        if phrase in seen:
            continue
        seen.add(phrase)
        lines.append(f"{phrase} :{score:.2f}")
    return "\n".join(lines) + ("\n" if lines else "")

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


TEXT_SUBTITLE_CODECS = {
    "subrip",
    "srt",
    "ass",
    "ssa",
    "webvtt",
    "mov_text",
    "text",
    "ttml",
    "sami",
    "microdvd",
    "jacosub",
    "realtext",
    "subviewer",
    "subviewer1",
    "vplayer",
}

ENGLISH_LANG_TAGS = {"en", "eng", "english"}
UNDETERMINED_LANG_TAGS = {"", "und", "unknown", "none"}

_SUB_TS_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{1,3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{1,3})"
)


def _subprocess_kwargs() -> dict:
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": si,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }


@dataclass(frozen=True)
class SubtitleSource:
    spec: str
    label: str
    language: str
    is_english: bool
    is_embedded: bool
    stream_index: Optional[int] = None
    file_path: Optional[str] = None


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


KEYWORD_SETTINGS_VERSION = 5


@dataclass
class KeywordPresetSettings:
    keywords: List[str] = field(default_factory=list)
    exclude_keywords: List[str] = field(default_factory=list)
    smart_match: bool = True
    use_punctuation: bool = True
    context_sentences: int = 1
    fallback_buffer_sec: float = 3.5
    edge_padding_sec: float = 0.28
    pause_boundary_sec: float = 0.70
    max_sentence_side_sec: float = 15.0
    merge_gap_sec: float = 3.5
    after_effect_hold_sec: float = 1.5
    min_clip_sec: float = 3.2
    silence_snap_ms: int = 150
    auto_save_project: bool = True
    source_mode: str = "auto"
    asr_model_tier: str = "fast"
    hotword_boost: float = 2.0
    preprocess_audio: bool = True
    join_transition: str = "clean"
    settings_version: int = KEYWORD_SETTINGS_VERSION

    def to_dict(self) -> dict:
        data = asdict(self)
        data["settings_version"] = KEYWORD_SETTINGS_VERSION
        return data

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
        raw_excludes = payload.get("exclude_keywords", [])
        if isinstance(raw_excludes, str):
            exclude_keywords = parse_queries(raw_excludes)
        elif isinstance(raw_excludes, list):
            exclude_keywords = parse_queries(", ".join(str(x) for x in raw_excludes))
        else:
            exclude_keywords = []
        raw_source = str(payload.get("source_mode") or "auto").strip()
        if not raw_source:
            raw_source = "auto"
        raw_tier = str(payload.get("asr_model_tier") or "fast").strip().lower()
        if raw_tier not in ASR_MODELS:
            raw_tier = "fast"
        raw_trans = str(payload.get("join_transition") or "clean").strip().lower()
        if raw_trans not in {"clean", "dip_black", "cross_dissolve"}:
            raw_trans = "clean"
        raw_ver = int(payload.get("settings_version", KEYWORD_SETTINGS_VERSION))
        return cls(
            keywords=keywords,
            exclude_keywords=exclude_keywords,
            smart_match=bool(payload.get("smart_match", True)),
            use_punctuation=bool(payload.get("use_punctuation", True)),
            context_sentences=max(0, min(5, int(payload.get("context_sentences", 1)))),
            fallback_buffer_sec=max(0.0, float(payload.get("fallback_buffer_sec", 3.5))),
            edge_padding_sec=max(0.0, float(payload.get("edge_padding_sec", 0.28))),
            pause_boundary_sec=max(0.15, float(payload.get("pause_boundary_sec", 0.70))),
            max_sentence_side_sec=max(2.0, float(payload.get("max_sentence_side_sec", 15.0))),
            merge_gap_sec=max(0.0, float(payload.get("merge_gap_sec", 3.5))),
            after_effect_hold_sec=max(0.0, min(5.0, float(payload.get("after_effect_hold_sec", 1.5)))),
            min_clip_sec=max(0.0, min(20.0, float(payload.get("min_clip_sec", 3.2)))),
            silence_snap_ms=max(0, int(payload.get("silence_snap_ms", 150))),
            auto_save_project=bool(payload.get("auto_save_project", True)),
            source_mode=raw_source,
            asr_model_tier=raw_tier,
            hotword_boost=max(0.5, min(6.0, float(payload.get("hotword_boost", 2.0)))),
            preprocess_audio=bool(payload.get("preprocess_audio", True)),
            join_transition=raw_trans,
            settings_version=raw_ver,
        )

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "KeywordPresetSettings":
        try:
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    return cls()
                raw_ver = int(payload.get("settings_version", 1))
                cfg = cls.from_dict(payload)
                if raw_ver < KEYWORD_SETTINGS_VERSION:
                    # One-time non-destructive upgrade of untouched earlier timing defaults
                    if (
                        abs(cfg.fallback_buffer_sec - 2.0) < 1e-6
                        or abs(cfg.fallback_buffer_sec - 5.5) < 1e-6
                        or abs(cfg.fallback_buffer_sec - 2.5) < 1e-6
                    ):
                        cfg.fallback_buffer_sec = 3.5
                    if abs(cfg.edge_padding_sec - 0.35) < 1e-6 or abs(cfg.edge_padding_sec - 0.20) < 1e-6:
                        cfg.edge_padding_sec = 0.28
                    if (
                        abs(cfg.merge_gap_sec - 0.50) < 1e-6
                        or abs(cfg.merge_gap_sec - 1.0) < 1e-6
                        or abs(cfg.merge_gap_sec - 4.5) < 1e-6
                        or abs(cfg.merge_gap_sec - 2.5) < 1e-6
                    ):
                        cfg.merge_gap_sec = 3.5
                    if abs(cfg.after_effect_hold_sec - 1.8) < 1e-6 or abs(cfg.after_effect_hold_sec - 1.2) < 1e-6:
                        cfg.after_effect_hold_sec = 1.5
                    if abs(cfg.min_clip_sec - 4.0) < 1e-6 or abs(cfg.min_clip_sec - 2.5) < 1e-6:
                        cfg.min_clip_sec = 3.2
                    cfg.settings_version = KEYWORD_SETTINGS_VERSION
                return cfg
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
        return cls()

    def save(self, path: Path = SETTINGS_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(path)


def load_named_presets(path: Path = PRESETS_FILE) -> Dict[str, KeywordPresetSettings]:
    """Load user-saved named keyword profiles from JSON."""
    out: Dict[str, KeywordPresetSettings] = {}
    try:
        if not path.exists():
            return out
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return out
        for name, entry in raw.items():
            clean_name = " ".join(str(name).strip().split())
            if clean_name and isinstance(entry, dict):
                out[clean_name] = KeywordPresetSettings.from_dict(entry)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}
    return out


def save_named_preset(name: str, settings: KeywordPresetSettings, path: Path = PRESETS_FILE) -> str:
    clean_name = " ".join(str(name or "").strip().split())
    if not clean_name:
        raise ValueError("Preset name cannot be empty.")
    presets = load_named_presets(path)
    presets[clean_name] = KeywordPresetSettings.from_dict(settings.to_dict())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps({k: v.to_dict() for k, v in sorted(presets.items(), key=lambda kv: kv[0].lower())}, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)
    return clean_name


def delete_named_preset(name: str, path: Path = PRESETS_FILE) -> bool:
    clean_name = " ".join(str(name or "").strip().split())
    presets = load_named_presets(path)
    if clean_name not in presets:
        return False
    del presets[clean_name]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps({k: v.to_dict() for k, v in sorted(presets.items(), key=lambda kv: kv[0].lower())}, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)
    return True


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
    return lead + re.sub(r"[aeiouyh]", "", dedup[1:])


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
        if (target.endswith("y") and candidate in (target[:-1] + "ies", target[:-1] + "ied")) or (
            candidate.endswith("y") and target in (candidate[:-1] + "ies", candidate[:-1] + "ied")
        ):
            return True
        if (target.endswith("e") and len(target) >= 4 and candidate == target[:-1] + "ing") or (
            candidate.endswith("e") and len(candidate) >= 4 and target == candidate[:-1] + "ing"
        ):
            return True
        if (
            len(target) >= 3
            and candidate in (target + target[-1] + "ed", target + target[-1] + "ing")
        ) or (
            len(candidate) >= 3
            and target in (candidate + candidate[-1] + "ed", candidate + candidate[-1] + "ing")
        ):
            return True
    if len(target) >= 4 and len(candidate) >= 4:
        p1, p2 = phonetic(target), phonetic(candidate)
        ratio = difflib.SequenceMatcher(None, target, candidate).ratio()
        if p1 and p1 == p2:
            if (len(target) >= 5 and len(candidate) >= 5 and ratio >= 0.82) or ratio >= 0.85:
                return True
        if len(target) >= 7 and len(candidate) >= 7 and ratio >= 0.88:
            return True
    return False


def _clean_display_keep_punct(token: str) -> str:
    """Trim surrounding quotes/brackets while preserving trailing sentence/clause punctuation."""
    cleaned = token.strip("\"'()[]{}")
    cleaned = cleaned.lstrip(".,!?;:-–—")
    return cleaned.strip("\"'()[]{}")


def tokens_to_words(
    tokens: Optional[Sequence[str]],
    timestamps: Optional[Sequence[float]],
    s0: float,
    s1: float,
    text: str,
    *,
    durations: Optional[Sequence[float]] = None,
) -> List[WordItem]:
    dur = max(0.0, s1 - s0)
    if not tokens or not timestamps or len(tokens) != len(timestamps):
        raw = [w for w in re.split(r"\s+", text.strip()) if w]
        step = dur / len(raw) if (raw and dur > 0) else 0.0
        out: List[WordItem] = []
        for i, rw in enumerate(raw):
            w_s = s0 + i * step
            w_e = s0 + (i + 1) * step
            parts = [p for p in re.split(r"[\-/—–]+", rw) if p]
            total_chars = sum(len(p) for p in parts) or 1
            cursor = w_s
            for part in parts:
                part_dur = (w_e - w_s) * (len(part) / total_chars)
                disp = _clean_display_keep_punct(part)
                if norm := re.sub(r"[^a-z0-9]", "", disp.lower()):
                    out.append(WordItem(disp, norm, cursor, max(cursor, cursor + part_dur)))
                cursor += part_dur
        return out

    tf = [float(t) for t in timestamps]
    df: Optional[List[float]] = None
    if durations is not None and len(durations) == len(tokens):
        try:
            cand = [max(0.0, float(d)) for d in durations]
            if any(d > 0.0 for d in cand):
                df = cand
        except (TypeError, ValueError):
            df = None

    off = 0.0 if (s0 > 1.0 and max(tf) > dur + 0.5 and min(tf) >= s0 - 0.5) else s0
    grouped: List[Tuple[str, float, float]] = []
    ct = ""
    cs: Optional[float] = None
    last_alnum_t = s0
    last_alnum_piece = ""
    last_alnum_dur: Optional[float] = None

    def flush(next_boundary: float) -> None:
        nonlocal ct, cs, last_alnum_t, last_alnum_piece, last_alnum_dur
        if ct and cs is not None:
            cap_end = min(next_boundary, s1) if s1 > s0 else next_boundary
            if last_alnum_dur is not None and last_alnum_dur > 0.0:
                est_end = last_alnum_t + last_alnum_dur
            else:
                est_dur = min(0.32, max(0.14, 0.05 * max(1, len(last_alnum_piece))))
                est_end = last_alnum_t + est_dur
            we = max(cs, min(cap_end, est_end))
            grouped.append((ct, cs, we))
        ct = ""
        cs = None
        last_alnum_t = s0
        last_alnum_piece = ""
        last_alnum_dur = None

    for i, (tok, rt) in enumerate(zip(tokens, tf)):
        at = max(s0, min(s1 if s1 > s0 else rt + off, rt + off))
        tok_dur = df[i] if df is not None else None
        piece = tok.lstrip(" \u2581")
        if not piece or re.fullmatch(r"[\-/—–]+", piece):
            flush(at)
            continue
        has_alnum = any(ch.isalnum() for ch in piece)
        if tok.startswith((" ", "\u2581")) or cs is None:
            flush(at)
            ct = piece
            cs = at
            last_alnum_t = at
            last_alnum_piece = piece if has_alnum else ""
            last_alnum_dur = tok_dur if has_alnum else None
        else:
            ct += piece
            if has_alnum:
                last_alnum_t = at
                last_alnum_piece = piece
                last_alnum_dur = tok_dur
    flush(s1 if s1 > s0 else (last_alnum_t + (last_alnum_dur or 0.20)))

    words: List[WordItem] = []
    for surf, ws, we in grouped:
        parts = [p for p in re.split(r"[\-/—–]+", surf) if p]
        if not parts:
            continue
        total_chars = sum(len(p) for p in parts) or 1
        cursor = ws
        span = max(0.0, we - ws)
        for part in parts:
            part_dur = span * (len(part) / total_chars)
            disp = _clean_display_keep_punct(part)
            if norm := re.sub(r"[^a-z0-9]", "", disp.lower()):
                words.append(WordItem(disp, norm, cursor, max(cursor, cursor + part_dur)))
            cursor += part_dur
    return words


def refine_word_timestamps_with_audio(
    words: Sequence[WordItem],
    samples: Any,
    sr: int,
    seg_start_sec: float,
    *,
    max_onset_pull_sec: float = 0.14,
    max_tail_extend_sec: float = 0.35,
    frame_ms: int = 20,
    hop_ms: int = 10,
) -> List[WordItem]:
    """Refine CTC/transducer word edges against the local RMS speech envelope.

    CTC token spikes routinely fire 50-140ms after true acoustic word onset and
    heuristic end caps truncate drawn-out final syllables. This walks backward
    from each word start (up to max_onset_pull_sec) and forward from each word
    end (up to max_tail_extend_sec) while frame RMS stays above the local noise
    floor, without ever crossing neighboring words or segment bounds.
    """
    if not words or sr <= 0:
        return list(words)
    arr = np.asarray(samples, dtype=np.float32)
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))
    if arr.size < frame_len:
        return list(words)

    num_frames = 1 + (arr.size - frame_len) // hop_len
    if num_frames < 3:
        return list(words)

    # Vectorized strided RMS computation (~15x faster than Python frame loop)
    stride = arr.strides[0]
    windows = np.lib.stride_tricks.as_strided(
        arr,
        shape=(num_frames, frame_len),
        strides=(hop_len * stride, stride),
    )
    rms = np.sqrt(np.mean(windows * windows, axis=1, dtype=np.float32)).astype(np.float32)

    noise_floor = float(np.percentile(rms, 15))
    peak_rms = float(np.percentile(rms, 95))
    dynamic = max(0.0, peak_rms - noise_floor)
    if dynamic < 1e-4:
        return list(words)

    onset_thresh = noise_floor + max(0.004, 0.12 * dynamic)
    tail_thresh = noise_floor + max(0.003, 0.09 * dynamic)
    seg_end_sec = seg_start_sec + (arr.size / float(sr))

    def _sec_to_frame(t: float) -> int:
        rel = (t - seg_start_sec) * sr - (frame_len * 0.5)
        return max(0, min(num_frames - 1, int(round(rel / hop_len))))

    def _frame_to_sec(fi: int) -> float:
        return seg_start_sec + (fi * hop_len + frame_len * 0.5) / float(sr)

    refined = list(words)
    n = len(refined)
    for i, w in enumerate(refined):
        prev_limit = refined[i - 1].end if i > 0 else seg_start_sec
        next_limit = refined[i + 1].start if (i + 1) < n else seg_end_sec

        # 1) Pull late CTC onset backward to actual acoustic start (if silent valley isn't reached first)
        new_start = w.start
        if max_onset_pull_sec > 0.0 and w.start > prev_limit + 0.01:
            floor_t = max(seg_start_sec, prev_limit + 0.005, w.start - max_onset_pull_sec)
            fi_start = _sec_to_frame(w.start)
            fi_floor = _sec_to_frame(floor_t)
            if rms[fi_start] >= onset_thresh:
                cursor = fi_start
                while cursor > fi_floor and rms[cursor - 1] >= onset_thresh:
                    cursor -= 1
                cand_start = max(floor_t, _frame_to_sec(cursor) - (frame_ms / 2000.0))
                if cand_start < new_start:
                    new_start = cand_start

        # 2) Extend truncated word end forward through trailing syllable energy
        new_end = w.end
        if max_tail_extend_sec > 0.0 and next_limit > w.end + 0.01:
            ceil_t = min(seg_end_sec, next_limit - 0.005, w.end + max_tail_extend_sec)
            fi_end = _sec_to_frame(w.end)
            fi_ceil = _sec_to_frame(ceil_t)
            if rms[fi_end] >= tail_thresh:
                cursor = fi_end
                while cursor < fi_ceil and rms[cursor + 1] >= tail_thresh:
                    cursor += 1
                cand_end = min(ceil_t, _frame_to_sec(cursor) + (frame_ms / 2000.0))
                if cand_end > new_end:
                    new_end = cand_end

        new_start = max(prev_limit, min(new_start, new_end))
        new_end = min(next_limit, max(new_start, new_end))
        refined[i] = WordItem(w.display, w.norm, round(new_start, 4), round(new_end, 4))

    return refined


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
                matched_parts = [w.display.strip(".,!?;:\"'()[]{}") or w.display for w in win]
                matches.append(
                    KeywordMatch(
                        query=raw_q,
                        matched_text=" ".join(matched_parts),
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


def models_status(include_punctuation: bool = True, asr_tier: str = "fast") -> dict[str, bool]:
    spec = get_asr_model_spec(asr_tier)
    vad_ok = VAD_PATH.exists() and VAD_PATH.stat().st_size > 100_000
    asr_ok = _asr_files_ready(spec)
    punct_needed = include_punctuation and not spec.native_punctuation
    punct_ok = PUNCT_MODEL.exists() and PUNCT_VOCAB.exists() and PUNCT_MODEL.stat().st_size > 1_000_000
    return {
        "vad": vad_ok,
        "asr": asr_ok,
        "punctuation": punct_ok,
        "ready": vad_ok and asr_ok and (punct_ok or not punct_needed),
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
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 VideoCutJoiner/2.2"})
            with urllib.request.urlopen(req, timeout=20) as resp:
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
    asr_tier: str = "fast",
) -> None:
    """Download offline English VAD, ASR (selected tier), and Punctuation ONNX models once."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    spec = get_asr_model_spec(asr_tier)
    status = models_status(include_punctuation=include_punctuation, asr_tier=spec.tier)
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
        arc = MODELS_DIR / f"{spec.model_id}.tar.bz2"
        _download_file(
            spec.urls,
            arc,
            f"{spec.label}",
            cancel=cancel,
            progress_cb=progress_cb,
            prog_start=0.05,
            prog_span=0.80,
        )
        if progress_cb:
            progress_cb(0.86, f"Extracting {spec.label}...")
        shutil.rmtree(spec.model_dir, ignore_errors=True)
        with tarfile.open(arc, "r:bz2") as tf:
            try:
                tf.extractall(path=MODELS_DIR, filter="data")
            except TypeError:
                tf.extractall(path=MODELS_DIR)
        arc.unlink(missing_ok=True)
        if not _asr_files_ready(spec):
            raise RuntimeError(f"Speech model files for '{spec.tier}' are missing after extraction.")

    if include_punctuation and not spec.native_punctuation and not status["punctuation"]:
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


def _hotwords_cache_tag(
    spec: ASRModelSpec,
    hotwords: Optional[Sequence[str]] = None,
    hotword_boost: float = 2.0,
) -> str:
    if not spec.supports_hotwords or not hotwords:
        return "nohw"
    formatted = format_hotwords_text(hotwords, boost=hotword_boost)
    if not formatted:
        return "nohw"
    return "hw_" + hashlib.md5(formatted.encode("utf-8")).hexdigest()[:10]


def _speech_cache_path(
    video_path: Path,
    audio_stream_index: Optional[int] = None,
    *,
    asr_tier: str = "fast",
    hotwords: Optional[Sequence[str]] = None,
    hotword_boost: float = 2.0,
    preprocess_audio: bool = True,
) -> Path:
    st = video_path.stat()
    spec = get_asr_model_spec(asr_tier)
    stream_tag = f"a{audio_stream_index}" if audio_stream_index is not None else "default"
    hw_tag = _hotwords_cache_tag(spec, hotwords=hotwords, hotword_boost=hotword_boost)
    pp_tag = "pp1" if preprocess_audio else "pp0"
    key = hashlib.md5(
        f"{video_path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{spec.model_id}|{stream_tag}|{hw_tag}|{pp_tag}|v6".encode()
    ).hexdigest()
    return SPEECH_CACHE_DIR / f"speech_{key}.json"


def load_speech_cache(
    video_path: Path,
    audio_stream_index: Optional[int] = None,
    *,
    asr_tier: str = "fast",
    hotwords: Optional[Sequence[str]] = None,
    hotword_boost: float = 2.0,
    preprocess_audio: bool = True,
) -> Optional[Tuple[float, List[WordItem]]]:
    cp = _speech_cache_path(
        video_path,
        audio_stream_index=audio_stream_index,
        asr_tier=asr_tier,
        hotwords=hotwords,
        hotword_boost=hotword_boost,
        preprocess_audio=preprocess_audio,
    )
    if not cp.exists():
        return None
    try:
        payload = json.loads(cp.read_text(encoding="utf-8"))
        dur = float(payload["d"])
        raw_words = payload.get("w") or []
        if dur <= 0 or not raw_words:
            # Never trust an empty cached transcript (e.g., interrupted/silent failure).
            return None
        words: List[WordItem] = []
        for w in raw_words:
            ws = float(w[2])
            we = max(ws, float(w[3]))
            words.append(WordItem(str(w[0]), str(w[1]), ws, we))
        return (dur, words) if words else None
    except Exception:
        return None


def save_speech_cache(
    video_path: Path,
    duration: float,
    words: Sequence[WordItem],
    audio_stream_index: Optional[int] = None,
    *,
    asr_tier: str = "fast",
    hotwords: Optional[Sequence[str]] = None,
    hotword_boost: float = 2.0,
    preprocess_audio: bool = True,
) -> None:
    if duration <= 0 or not words:
        return
    try:
        SPEECH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cp = _speech_cache_path(
            video_path,
            audio_stream_index=audio_stream_index,
            asr_tier=asr_tier,
            hotwords=hotwords,
            hotword_boost=hotword_boost,
            preprocess_audio=preprocess_audio,
        )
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


def _rms_cache_path(
    video_path: Path,
    audio_stream_index: Optional[int] = None,
    *,
    preprocess_audio: bool = True,
) -> Path:
    st = video_path.stat()
    stream_tag = f"a{audio_stream_index}" if audio_stream_index is not None else "default"
    pp_tag = "pp1" if preprocess_audio else "pp0"
    key = hashlib.md5(
        f"{video_path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{stream_tag}|{pp_tag}|rms_v1".encode()
    ).hexdigest()
    return SPEECH_CACHE_DIR / f"rms_{key}.npz"


def compute_rms_envelope_from_pcm(
    pcm_i16: np.ndarray,
    sr: int = 16000,
    *,
    frame_ms: int = 20,
    hop_ms: int = 10,
) -> Optional[Tuple[np.ndarray, float]]:
    """Compute a compact 100 Hz float32 RMS envelope directly from in-memory int16 PCM."""
    if pcm_i16 is None or pcm_i16.size == 0 or sr <= 0:
        return None
    try:
        frame_len = max(1, int(sr * frame_ms / 1000.0))
        hop_len = max(1, int(sr * hop_ms / 1000.0))
        if pcm_i16.size < frame_len:
            return None
        out_chunks: List[np.ndarray] = []
        block_frames = hop_len * 4000  # ~40s per streaming block to keep peak float32 RAM tiny
        pos = 0
        total = pcm_i16.size
        inv_scale = np.float32(1.0 / 32768.0)
        while pos + frame_len <= total:
            end = min(total, pos + block_frames + frame_len - hop_len)
            samps = pcm_i16[pos:end].astype(np.float32) * inv_scale
            n_win = 1 + (samps.size - frame_len) // hop_len
            if n_win <= 0:
                break
            stride = samps.strides[0]
            windows = np.lib.stride_tricks.as_strided(
                samps,
                shape=(n_win, frame_len),
                strides=(hop_len * stride, stride),
            )
            rms_block = np.sqrt(np.mean(windows * windows, axis=1, dtype=np.float32)).astype(np.float32)
            out_chunks.append(rms_block)
            pos += n_win * hop_len
        if not out_chunks:
            return None
        return np.concatenate(out_chunks), hop_len / float(sr)
    except Exception:
        return None


def compute_rms_envelope_from_wav(
    wav_path: Path,
    *,
    frame_ms: int = 20,
    hop_ms: int = 10,
) -> Optional[Tuple[np.ndarray, float]]:
    """Compute a compact 100 Hz float32 RMS envelope from a mono 16 kHz WAV file."""
    if not wav_path.exists():
        return None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate() or 16000
            total_frames = wf.getnframes()
            frame_len = max(1, int(sr * frame_ms / 1000.0))
            hop_len = max(1, int(sr * hop_ms / 1000.0))
            if total_frames < frame_len:
                return None
            out_chunks: List[np.ndarray] = []
            tail = np.empty(0, dtype=np.float32)
            block_frames = hop_len * 4000  # ~40s per streaming block
            while raw := wf.readframes(block_frames):
                samps = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if tail.size:
                    samps = np.concatenate((tail, samps))
                if samps.size < frame_len:
                    tail = samps
                    continue
                n_win = 1 + (samps.size - frame_len) // hop_len
                # Vectorized strided window RMS
                stride = samps.strides[0]
                windows = np.lib.stride_tricks.as_strided(
                    samps,
                    shape=(n_win, frame_len),
                    strides=(hop_len * stride, stride),
                )
                rms_block = np.sqrt(np.mean(windows * windows, axis=1)).astype(np.float32)
                out_chunks.append(rms_block)
                consumed = n_win * hop_len
                tail = samps[consumed:].copy()
        if not out_chunks:
            return None
        return np.concatenate(out_chunks), hop_len / float(sr)
    except Exception:
        return None


def save_rms_envelope_cache(
    video_path: Path,
    rms: np.ndarray,
    hop_sec: float,
    audio_stream_index: Optional[int] = None,
    *,
    preprocess_audio: bool = True,
) -> None:
    if rms is None or rms.size == 0 or hop_sec <= 0.0:
        return
    try:
        SPEECH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cp = _rms_cache_path(video_path, audio_stream_index=audio_stream_index, preprocess_audio=preprocess_audio)
        quant = np.clip(np.round(rms * 65535.0), 0, 65535).astype(np.uint16)
        tmp = cp.with_name(cp.stem + ".tmp.npz")
        np.savez_compressed(tmp, q=quant, hop=np.float64(hop_sec))
        tmp.replace(cp)
    except Exception:
        pass


def load_rms_envelope_cache(
    video_path: Path,
    audio_stream_index: Optional[int] = None,
    *,
    preprocess_audio: bool = True,
) -> Optional[Tuple[np.ndarray, float]]:
    try:
        cp = _rms_cache_path(video_path, audio_stream_index=audio_stream_index, preprocess_audio=preprocess_audio)
        if not cp.exists():
            return None
        with np.load(cp) as data:
            q = data["q"]
            hop = float(data["hop"])
        if q.size == 0 or hop <= 0.0:
            return None
        return (q.astype(np.float32) / 65535.0), hop
    except Exception:
        return None


def _optimal_asr_workers(asr_tier: str = "fast") -> int:
    """Choose optimal concurrent ASR worker count for lock-free single-thread ONNX decoding."""
    cpus = os.cpu_count() or 4
    if cpus <= 4:
        base = max(1, cpus)
    elif cpus <= 8:
        base = cpus - 1
    else:
        base = min(12, max(4, cpus - 2))
    # Accurate 0.6B transducer uses larger per-stream activation buffers
    if asr_tier == "accurate":
        return max(1, min(base, 6))
    return max(1, base)


def _optimal_vad_workers() -> int:
    cpus = os.cpu_count() or 4
    return max(1, min(6, cpus // 3 if cpus >= 6 else max(1, cpus // 2)))


def _run_silero_vad_slice(
    pcm_i16: np.ndarray,
    start_sample: int,
    *,
    sr: int = 16000,
    threshold: float = 0.35,
    min_silence_duration: float = 0.45,
    min_speech_duration: float = 0.20,
    max_speech_duration: float = 18.0,
    window_size: int = 512,
    cancel: Optional[threading.Event] = None,
) -> List[Tuple[int, int]]:
    """Run Silero VAD over an int16 PCM slice using exact window_size frames."""
    import sherpa_onnx

    if cancel and cancel.is_set():
        raise InterruptedError("Scan cancelled.")
    if pcm_i16.size == 0:
        return []

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD_PATH)
    cfg.silero_vad.threshold = threshold
    cfg.silero_vad.min_silence_duration = min_silence_duration
    cfg.silero_vad.min_speech_duration = min_speech_duration
    cfg.silero_vad.max_speech_duration = max_speech_duration
    cfg.silero_vad.window_size = window_size
    cfg.sample_rate = sr
    cfg.num_threads = 1
    cfg.provider = "cpu"

    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)
    out: List[Tuple[int, int]] = []
    accept = vad.accept_waveform
    empty = vad.empty
    pop = vad.pop

    def _drain() -> None:
        while not empty():
            seg = vad.front
            s_start = start_sample + int(seg.start)
            s_len = len(seg.samples)
            pop()
            if s_len >= 400:
                out.append((s_start, s_start + s_len))

    # Process in 10s float32 blocks to keep per-worker memory tiny
    inv_scale = np.float32(1.0 / 32768.0)
    block_samps = (sr * 10 // window_size) * window_size
    n = pcm_i16.size
    for pos in range(0, n, block_samps):
        if cancel and cancel.is_set():
            raise InterruptedError("Scan cancelled.")
        block_f32 = pcm_i16[pos : min(n, pos + block_samps)].astype(np.float32) * inv_scale
        n_win = block_f32.size // window_size
        if n_win > 0:
            mat = block_f32[: n_win * window_size].reshape(n_win, window_size)
            for i in range(n_win):
                accept(mat[i])
                if (i & 63) == 63:
                    if cancel and cancel.is_set():
                        raise InterruptedError("Scan cancelled.")
                    _drain()
            _drain()
        rem = block_f32.size - (n_win * window_size)
        if rem > 0:
            padded = np.zeros(window_size, dtype=np.float32)
            padded[:rem] = block_f32[n_win * window_size :]
            accept(padded)
            _drain()

    accept(np.zeros(window_size * 16, dtype=np.float32))
    vad.flush()
    _drain()
    return out


def run_parallel_silero_vad_pcm(
    pcm_i16: np.ndarray,
    *,
    sr: int = 16000,
    threshold: float = 0.35,
    min_silence_duration: float = 0.45,
    min_speech_duration: float = 0.20,
    max_speech_duration: float = 18.0,
    window_size: int = 512,
    workers: Optional[int] = None,
    cancel: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> List[Tuple[int, int]]:
    """Run Silero VAD across overlapped PCM slices in parallel (~2.1x faster, zero dropped words)."""
    n = pcm_i16.size
    if n == 0:
        return []
    n_workers = _optimal_vad_workers() if workers is None else max(1, int(workers))
    # Short clips (< 45s) run faster single-threaded without worker startup overhead
    if n_workers <= 1 or n < sr * 45:
        ivs = _run_silero_vad_slice(
            pcm_i16,
            0,
            sr=sr,
            threshold=threshold,
            min_silence_duration=min_silence_duration,
            min_speech_duration=min_speech_duration,
            max_speech_duration=max_speech_duration,
            window_size=window_size,
            cancel=cancel,
        )
        if progress_cb:
            progress_cb(1.0)
        return ivs

    ov = sr * 3  # 3.0s overlap per side guarantees Silero warm-up across every slice boundary
    part = n // n_workers
    slices: List[Tuple[int, np.ndarray]] = []
    for i in range(n_workers):
        a = max(0, i * part - (ov if i > 0 else 0))
        b = min(n, (i + 1) * part + ov) if (i + 1) < n_workers else n
        slices.append((a, pcm_i16[a:b]))

    raw: List[Tuple[int, int]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [
            ex.submit(
                _run_silero_vad_slice,
                seg,
                start_s,
                sr=sr,
                threshold=threshold,
                min_silence_duration=min_silence_duration,
                min_speech_duration=min_speech_duration,
                max_speech_duration=max_speech_duration,
                window_size=window_size,
                cancel=cancel,
            )
            for start_s, seg in slices
        ]
        pending = set(futs)
        while pending:
            if cancel and cancel.is_set():
                for f in pending:
                    f.cancel()
                raise InterruptedError("Scan cancelled.")
            finished, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            for f in finished:
                raw.extend(f.result())
                done += 1
                if progress_cb:
                    progress_cb(min(1.0, done / float(len(slices))))

    raw.sort(key=lambda x: (x[0], x[1]))
    merged: List[Tuple[int, int]] = []
    for a, b in raw:
        if b - a < 400:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def detect_speech_ranges(
    video_path: Path,
    ffmpeg_exe: Optional[str] = None,
    *,
    min_silence_sec: float = 0.80,
    pad_sec: float = 0.25,
    min_speech_sec: float = 0.35,
    merge_gap_sec: float = 0.50,
    audio_stream_index: Optional[int] = None,
    preprocess_audio: bool = True,
    cancel: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[float, List[Tuple[float, float]]]:
    """Fast offline Silero VAD speech detector for one-click silence removal (no ASR needed)."""
    if cancel and cancel.is_set():
        raise InterruptedError("Silence analysis cancelled.")
    ensure_models_downloaded(include_punctuation=False, cancel=cancel, progress_cb=None, asr_tier="fast")
    import sherpa_onnx

    with tempfile.TemporaryDirectory(prefix="vcj_vad_") as td:
        wav_file = Path(td) / "vad_16k.wav"
        if progress_cb:
            progress_cb(0.10, "Extracting audio for silence detection...")
        duration = extract_mono_wav(
            video_path,
            wav_file,
            ffmpeg_exe=ffmpeg_exe,
            cancel=cancel,
            audio_stream_index=audio_stream_index,
            preprocess_audio=preprocess_audio,
        )
        if progress_cb:
            progress_cb(0.35, f"Scanning speech regions ({fmt_ts(duration)})...")

        with wave.open(str(wav_file), "rb") as wf:
            total_samps = wf.getnframes()
            pcm_i16 = (
                np.frombuffer(wf.readframes(total_samps), dtype=np.int16)
                if 0 < total_samps <= 180_000_000
                else None
            )

        raw_intervals: List[Tuple[float, float]] = []
        if pcm_i16 is not None:
            def _vad_prog(frac: float) -> None:
                if progress_cb:
                    progress_cb(0.35 + 0.60 * frac, f"Scanning speech regions ({int(frac * 100)}%)...")

            samp_intervals = run_parallel_silero_vad_pcm(
                pcm_i16,
                sr=16000,
                threshold=0.35,
                min_silence_duration=max(0.25, float(min_silence_sec)),
                min_speech_duration=max(0.15, float(min_speech_sec)),
                max_speech_duration=60.0,
                window_size=512,
                cancel=cancel,
                progress_cb=_vad_prog,
            )
            for s0_i, s1_i in samp_intervals:
                s0, s1 = s0_i / 16000.0, s1_i / 16000.0
                if s1 - s0 >= 0.05:
                    raw_intervals.append((s0, s1))
        else:
            cfg = sherpa_onnx.VadModelConfig()
            cfg.silero_vad.model = str(VAD_PATH)
            cfg.silero_vad.threshold = 0.35
            cfg.silero_vad.min_silence_duration = max(0.25, float(min_silence_sec))
            cfg.silero_vad.min_speech_duration = max(0.15, float(min_speech_sec))
            cfg.silero_vad.max_speech_duration = 60.0
            cfg.silero_vad.window_size = 512
            cfg.sample_rate = 16000
            cfg.num_threads = 1
            cfg.provider = "cpu"

            window_size = int(getattr(cfg.silero_vad, "window_size", 512) or 512)
            vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)
            leftover = np.empty(0, dtype=np.float32)

            def _drain() -> None:
                while not vad.empty():
                    if cancel and cancel.is_set():
                        raise InterruptedError("Silence analysis cancelled.")
                    seg = vad.front
                    s0 = int(seg.start) / 16000.0
                    s1 = (int(seg.start) + len(seg.samples)) / 16000.0
                    vad.pop()
                    if s1 - s0 >= 0.05:
                        raw_intervals.append((s0, s1))

            with wave.open(str(wav_file), "rb") as wf:
                total_samps = max(1, wf.getnframes())
                seen_samps = 0
                while raw := wf.readframes(160000):
                    if cancel and cancel.is_set():
                        raise InterruptedError("Silence analysis cancelled.")
                    samps = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    seen_samps += samps.size
                    if leftover.size:
                        samps = np.concatenate((leftover, samps))
                    usable = (samps.size // window_size) * window_size
                    leftover = samps[usable:]
                    for off in range(0, usable, window_size):
                        vad.accept_waveform(samps[off : off + window_size])
                    _drain()
                    if progress_cb:
                        frac = min(1.0, seen_samps / float(total_samps))
                        progress_cb(0.35 + 0.60 * frac, f"Scanning speech regions ({int(frac * 100)}%)...")

            if leftover.size:
                padded = np.zeros(window_size, dtype=np.float32)
                padded[: leftover.size] = leftover
                vad.accept_waveform(padded)
            vad.accept_waveform(np.zeros(window_size * 16, dtype=np.float32))
            vad.flush()
            _drain()

    merged: List[Tuple[float, float]] = []
    for s0, s1 in sorted(raw_intervals):
        a = max(0.0, s0 - max(0.0, pad_sec))
        b = min(duration, s1 + max(0.0, pad_sec))
        if b - a < min_speech_sec:
            continue
        if merged and a <= merged[-1][1] + max(0.0, merge_gap_sec):
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((round(a, 3), round(b, 3)))
    if progress_cb:
        progress_cb(1.0, f"Found {len(merged)} active speech section(s)")
    return duration, merged


def is_audio_non_english(media_info: Any) -> bool:
    """Return True when media_info explicitly tags audio stream(s) as non-English."""
    streams = getattr(media_info, "streams", None) or ()
    audio_streams = [s for s in streams if getattr(s, "codec_type", "") == "audio"]
    if not audio_streams:
        return False
    explicit_langs = [str(getattr(s, "language", "") or "").strip().lower() for s in audio_streams]
    explicit_langs = [lang for lang in explicit_langs if lang not in UNDETERMINED_LANG_TAGS]
    if not explicit_langs:
        return False
    return not any(lang in ENGLISH_LANG_TAGS for lang in explicit_langs)


def preferred_english_audio_stream(media_info: Any) -> Optional[int]:
    """When multiple audio streams exist and default is non-English, return English audio stream index."""
    streams = getattr(media_info, "streams", None) or ()
    audio_streams = [s for s in streams if getattr(s, "codec_type", "") == "audio"]
    if len(audio_streams) <= 1:
        return None
    default_stream = next((s for s in audio_streams if getattr(s, "disposition_default", False)), audio_streams[0])
    default_lang = str(getattr(default_stream, "language", "") or "").strip().lower()
    if default_lang in ENGLISH_LANG_TAGS or default_lang in UNDETERMINED_LANG_TAGS:
        return None
    for s in audio_streams:
        lang = str(getattr(s, "language", "") or "").strip().lower()
        if lang in ENGLISH_LANG_TAGS:
            return int(getattr(s, "index"))
    return None


def _probe_subtitle_streams(video_path: Path, ffprobe_exe: Optional[str] = None) -> List[dict]:
    exe = ffprobe_exe or shutil.which("ffprobe")
    if not exe:
        return []
    cmd = [
        exe,
        "-v",
        "error",
        "-select_streams",
        "s",
        "-show_entries",
        "stream=index,codec_name:stream_tags=language,title",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            **_subprocess_kwargs(),
        )
        if proc.returncode != 0:
            return []
        payload = json.loads(proc.stdout or "{}")
        return list(payload.get("streams") or [])
    except Exception:
        return []


def list_subtitle_sources(
    video_path: Path,
    media_info: Any = None,
    ffprobe_exe: Optional[str] = None,
) -> List[SubtitleSource]:
    """List available embedded text subtitle streams and matching sidecar .srt/.vtt files."""
    sources: List[SubtitleSource] = []
    sub_num = 0
    streams = getattr(media_info, "streams", None)
    if streams is not None:
        for s in streams:
            if getattr(s, "codec_type", "") != "subtitle":
                continue
            codec = str(getattr(s, "codec_name", "") or "").lower()
            if codec not in TEXT_SUBTITLE_CODECS:
                continue
            sub_num += 1
            lang = str(getattr(s, "language", "") or "").strip().lower()
            title = str(getattr(s, "title", "") or "").strip()
            is_eng = lang in ENGLISH_LANG_TAGS or "english" in title.lower()
            tag_parts = [p for p in (lang.upper() if lang else "", codec.upper(), title) if p]
            desc = " • ".join(tag_parts) if tag_parts else f"Track {sub_num}"
            sources.append(
                SubtitleSource(
                    spec=f"sub:{int(getattr(s, 'index'))}",
                    label=f"Subtitles #{sub_num} ({desc})",
                    language=lang,
                    is_english=is_eng,
                    is_embedded=True,
                    stream_index=int(getattr(s, "index")),
                )
            )
    elif video_path.is_file():
        for raw_s in _probe_subtitle_streams(video_path, ffprobe_exe=ffprobe_exe):
            codec = str(raw_s.get("codec_name") or "").lower()
            if codec not in TEXT_SUBTITLE_CODECS:
                continue
            idx = raw_s.get("index")
            if idx is None:
                continue
            sub_num += 1
            tags = raw_s.get("tags") or {}
            lang = str(tags.get("language") or "").strip().lower()
            title = str(tags.get("title") or "").strip()
            is_eng = lang in ENGLISH_LANG_TAGS or "english" in title.lower()
            tag_parts = [p for p in (lang.upper() if lang else "", codec.upper(), title) if p]
            desc = " • ".join(tag_parts) if tag_parts else f"Track {sub_num}"
            sources.append(
                SubtitleSource(
                    spec=f"sub:{int(idx)}",
                    label=f"Subtitles #{sub_num} ({desc})",
                    language=lang,
                    is_english=is_eng,
                    is_embedded=True,
                    stream_index=int(idx),
                )
            )

    # Check matching sidecar .srt / .vtt files beside the video
    try:
        parent = video_path.parent
        stem_cf = video_path.stem.casefold()
        if parent.is_dir():
            for cand in sorted(parent.iterdir()):
                if not cand.is_file() or cand.suffix.lower() not in {".srt", ".vtt"}:
                    continue
                c_stem = cand.stem.casefold()
                if c_stem != stem_cf and not c_stem.startswith(stem_cf + "."):
                    continue
                suffix_hint = c_stem[len(stem_cf) :].strip(".").lower()
                is_eng = (not suffix_hint) or any(tok in ENGLISH_LANG_TAGS for tok in re.split(r"[\._\-\s]+", suffix_hint))
                sources.append(
                    SubtitleSource(
                        spec=f"subfile:{cand.resolve()}",
                        label=f"Sidecar Subtitle ({cand.name})",
                        language="eng" if is_eng else suffix_hint,
                        is_english=is_eng,
                        is_embedded=False,
                        file_path=str(cand.resolve()),
                    )
                )
    except OSError:
        pass

    sources.sort(key=lambda item: (not item.is_english, not item.is_embedded, item.label.lower()))
    return sources


def _parse_sub_ts(h: Optional[str], m: str, s: str, ms: str) -> float:
    ms_val = int(ms.ljust(3, "0")[:3])
    return (int(h) if h else 0) * 3600.0 + int(m) * 60.0 + int(s) + ms_val / 1000.0


def parse_srt_or_vtt_words(raw_text: str) -> Tuple[float, List[WordItem]]:
    """Parse SRT or WebVTT text into chronologically ordered WordItems."""
    if not raw_text:
        return 0.0, []
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    blocks = re.split(r"\n\s*\n+", normalized)
    words: List[WordItem] = []
    max_end = 0.0

    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        ts_idx = -1
        ts_match = None
        for idx, ln in enumerate(lines):
            m = _SUB_TS_RE.search(ln)
            if m:
                ts_idx = idx
                ts_match = m
                break
        if ts_match is None or ts_idx + 1 >= len(lines):
            continue
        c_start = _parse_sub_ts(ts_match.group(1), ts_match.group(2), ts_match.group(3), ts_match.group(4))
        c_end = _parse_sub_ts(ts_match.group(5), ts_match.group(6), ts_match.group(7), ts_match.group(8))
        if c_end <= c_start:
            c_end = c_start + 0.5
        max_end = max(max_end, c_end)

        text_lines = lines[ts_idx + 1 :]
        cue_text = " ".join(text_lines)
        cue_text = re.sub(r"\{\\[^}]*\}", "", cue_text)
        cue_text = re.sub(r"<[^>]+>", "", cue_text)
        cue_text = html.unescape(cue_text)
        cue_text = re.sub(r"\s+", " ", cue_text).strip()
        if not cue_text:
            continue

        raw_toks = [t for t in re.split(r"\s+", cue_text) if t]
        sub_parts: List[Tuple[str, str]] = []
        for rt in raw_toks:
            for part in (p for p in re.split(r"[\-/—–]+", rt) if p):
                disp = _clean_display_keep_punct(part)
                norm = re.sub(r"[^a-z0-9]", "", disp.lower())
                if norm:
                    sub_parts.append((disp, norm))
        if not sub_parts:
            continue

        span = max(0.05, c_end - c_start)
        total_weight = sum(max(1, len(n)) for _, n in sub_parts)
        cursor = c_start
        for disp, norm in sub_parts:
            w_dur = span * (max(1, len(norm)) / total_weight)
            w_end = min(c_end, max(cursor, cursor + w_dur))
            words.append(WordItem(disp, norm, cursor, w_end))
            cursor = w_end

    words.sort(key=lambda w: (w.start, w.end))
    return max_end, words


_SUBTITLE_WORDS_CACHE: Dict[str, Tuple[float, List[WordItem]]] = {}
_SUBTITLE_CACHE_LOCK = threading.Lock()


def _subtitle_cache_key(video_path: Path, source: SubtitleSource) -> Optional[str]:
    try:
        target = Path(source.file_path) if source.file_path else video_path
        st = target.stat()
        return f"{target.resolve()}|{st.st_size}|{st.st_mtime_ns}|{source.spec}"
    except OSError:
        return None


def extract_subtitle_words(
    video_path: Path,
    source: SubtitleSource,
    ffmpeg_exe: Optional[str] = None,
    cancel: Optional[threading.Event] = None,
    duration_hint: float = 0.0,
) -> Tuple[float, List[WordItem]]:
    """Extract WordItems from an embedded subtitle stream or sidecar .srt/.vtt file."""
    if cancel and cancel.is_set():
        raise InterruptedError("Scan cancelled.")
    cache_key = _subtitle_cache_key(video_path, source)
    if cache_key is not None:
        with _SUBTITLE_CACHE_LOCK:
            cached = _SUBTITLE_WORDS_CACHE.get(cache_key)
        if cached is not None:
            return max(float(duration_hint or 0.0), cached[0]), list(cached[1])
    raw_text = ""
    if source.file_path:
        fp = Path(source.file_path)
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                raw_text = fp.read_text(encoding=enc)
                break
            except UnicodeDecodeError:
                continue
    elif source.stream_index is not None:
        exe = ffmpeg_exe or shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("FFmpeg was not found for subtitle extraction.")
        cmd = [
            exe,
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-map",
            f"0:{source.stream_index}",
            "-f",
            "srt",
            "pipe:1",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **_subprocess_kwargs(),
        )
        out_chunks: List[bytes] = []
        err_chunks: List[bytes] = []

        def _drain(stream, bucket: List[bytes]) -> None:
            try:
                data = stream.read()
                if data:
                    bucket.append(data)
            except Exception:
                pass

        t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
        t_out.start()
        t_err.start()
        while proc.poll() is None:
            if cancel and cancel.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise InterruptedError("Subtitle extraction cancelled.")
            time.sleep(0.04)
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        if proc.returncode != 0:
            err_msg = b"".join(err_chunks).decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"Could not extract subtitle track.\n{err_msg}")
        raw_text = b"".join(out_chunks).decode("utf-8", errors="replace")
    else:
        raise RuntimeError("Invalid subtitle source.")

    sub_max_end, words = parse_srt_or_vtt_words(raw_text)
    duration = max(float(duration_hint or 0.0), sub_max_end)
    if cache_key is not None and words:
        with _SUBTITLE_CACHE_LOCK:
            if len(_SUBTITLE_WORDS_CACHE) >= 8:
                _SUBTITLE_WORDS_CACHE.pop(next(iter(_SUBTITLE_WORDS_CACHE)))
            _SUBTITLE_WORDS_CACHE[cache_key] = (duration, list(words))
    return duration, words


SPEECH_PREPROCESS_FILTER = (
    "aformat=channel_layouts=mono,aresample=16000,"
    "highpass=f=80,lowpass=f=7600,dynaudnorm=f=150:g=15:p=0.90:m=10"
)


def build_audio_extract_cmd(
    exe: str,
    video_path: Path,
    wav_path: Path,
    *,
    audio_stream_index: Optional[int] = None,
    preprocess_audio: bool = True,
) -> List[str]:
    cmd = [
        exe,
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
    ]
    if audio_stream_index is not None:
        cmd.extend(["-map", f"0:{audio_stream_index}"])
    cmd.append("-vn")
    if preprocess_audio:
        cmd.extend(["-af", SPEECH_PREPROCESS_FILTER])
    cmd.extend([
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ])
    return cmd


def _run_ffmpeg_extract(cmd: List[str], cancel: Optional[threading.Event] = None) -> Tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **_subprocess_kwargs(),
    )
    while proc.poll() is None:
        if cancel and cancel.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise InterruptedError("Audio extraction cancelled.")
        time.sleep(0.02)
    _, err = proc.communicate()
    return proc.returncode, err.decode("utf-8", errors="ignore").strip()


def extract_mono_wav(
    video_path: Path,
    wav_path: Path,
    ffmpeg_exe: Optional[str] = None,
    cancel: Optional[threading.Event] = None,
    audio_stream_index: Optional[int] = None,
    preprocess_audio: bool = True,
) -> float:
    exe = ffmpeg_exe or shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg  # type: ignore

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as exc:
            raise RuntimeError("FFmpeg was not found for audio extraction.") from exc

    cmd = build_audio_extract_cmd(
        exe,
        video_path,
        wav_path,
        audio_stream_index=audio_stream_index,
        preprocess_audio=preprocess_audio,
    )
    rc, err_msg = _run_ffmpeg_extract(cmd, cancel=cancel)
    if rc != 0 and preprocess_audio:
        # Fallback if a custom FFmpeg build omits dynaudnorm/highpass filters
        fallback_cmd = build_audio_extract_cmd(
            exe,
            video_path,
            wav_path,
            audio_stream_index=audio_stream_index,
            preprocess_audio=False,
        )
        rc, err_msg = _run_ffmpeg_extract(fallback_cmd, cancel=cancel)

    if rc != 0:
        raise RuntimeError(
            "Could not extract audio from this video.\n" + err_msg
        )
    if not wav_path.exists() or wav_path.stat().st_size < 100:
        raise RuntimeError("This video does not appear to have an audio track.")
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate() or 16000)


@dataclass(frozen=True)
class PlannedAudioChunk:
    start_sample: int
    end_sample: int
    keep_start_sec: float
    keep_end_sec: float


def plan_padded_vad_chunks(
    intervals: Sequence[Tuple[int, int]],
    total_samples: int,
    *,
    sr: int = 16000,
    pad_sec: float = 0.25,
    max_chunk_sec: float = 18.0,
    overlap_sec: float = 1.5,
) -> List[PlannedAudioChunk]:
    """Expand raw Silero VAD intervals with pre/post context and overlap-safe splits.

    - Adds ±pad_sec of acoustic context so soft word onsets/offsets are never clipped.
    - Merges adjacent padded windows whose combined duration stays <= max_chunk_sec.
    - Splits long continuous segments (e.g. music-backed speech hitting VAD max duration)
      into overlapping windows with midpoint ownership bounds (keep_start_sec..keep_end_sec)
      so boundary words are never cut in half or duplicated.
    """
    if not intervals or total_samples <= 0 or sr <= 0:
        return []

    pad_samps = max(0, int(round(pad_sec * sr)))
    max_samps = max(sr * 2, int(round(max_chunk_sec * sr)))
    ov_samps = max(0, min(max_samps // 3, int(round(overlap_sec * sr))))

    # Clamp, sort, and expand each VAD interval by ±pad_sec
    expanded: List[List[int]] = []
    for s0, s1 in sorted(intervals, key=lambda x: (x[0], x[1])):
        a = max(0, min(total_samples, int(s0) - pad_samps))
        b = max(a, min(total_samples, int(s1) + pad_samps))
        if b - a < int(0.05 * sr):
            continue
        if expanded and a <= expanded[-1][1] and (max(expanded[-1][1], b) - expanded[-1][0]) <= max_samps:
            expanded[-1][1] = max(expanded[-1][1], b)
        elif expanded and a < expanded[-1][1]:
            # Overlap without exceeding max_samps: split cleanly at midpoint unless overlap needed
            expanded.append([a, b])
        else:
            expanded.append([a, b])

    planned: List[PlannedAudioChunk] = []
    for a, b in expanded:
        if (b - a) <= max_samps:
            planned.append(
                PlannedAudioChunk(
                    start_sample=a,
                    end_sample=b,
                    keep_start_sec=a / float(sr),
                    keep_end_sec=b / float(sr),
                )
            )
            continue

        # Long continuous block: tile with overlap_sec and assign ownership at overlap midpoints
        step = max(sr, max_samps - ov_samps)
        cur = a
        sub_windows: List[Tuple[int, int]] = []
        while cur < b:
            end = min(b, cur + max_samps)
            sub_windows.append((cur, end))
            if end >= b:
                break
            cur += step

        for idx, (ws, we) in enumerate(sub_windows):
            if idx == 0:
                keep_s = ws / float(sr)
            else:
                prev_end = sub_windows[idx - 1][1]
                keep_s = ((ws + prev_end) * 0.5) / float(sr)
            if idx == len(sub_windows) - 1:
                keep_e = we / float(sr)
            else:
                next_start = sub_windows[idx + 1][0]
                keep_e = ((next_start + we) * 0.5) / float(sr)
            planned.append(
                PlannedAudioChunk(
                    start_sample=ws,
                    end_sample=we,
                    keep_start_sec=keep_s,
                    keep_end_sec=keep_e,
                )
            )

    # Ensure adjacent non-split overlapping windows also have non-overlapping ownership
    for i in range(len(planned) - 1):
        curr_c = planned[i]
        next_c = planned[i + 1]
        if curr_c.keep_end_sec > next_c.keep_start_sec:
            mid = 0.5 * (curr_c.keep_end_sec + next_c.keep_start_sec)
            planned[i] = PlannedAudioChunk(curr_c.start_sample, curr_c.end_sample, curr_c.keep_start_sec, mid)
            planned[i + 1] = PlannedAudioChunk(next_c.start_sample, next_c.end_sample, mid, next_c.keep_end_sec)
    return planned


def merge_overlapped_words(
    chunk_results: Sequence[Tuple[PlannedAudioChunk, Sequence[WordItem]]],
    *,
    dedup_window_sec: float = 0.25,
) -> List[WordItem]:
    """Reconcile words decoded from padded/overlapping chunks without boundary drops or duplicates."""
    merged: List[WordItem] = []
    for chunk, chunk_words in chunk_results:
        for w in chunk_words:
            mid = 0.5 * (w.start + w.end)
            if mid < chunk.keep_start_sec - 1e-4 or mid > chunk.keep_end_sec + 1e-4:
                continue
            if merged:
                prev = merged[-1]
                if prev.norm == w.norm and abs(w.start - prev.start) <= dedup_window_sec:
                    continue
                if w.start < prev.end and prev.norm == w.norm and (prev.end - w.start) > 0.02:
                    continue
            merged.append(w)
    merged.sort(key=lambda item: (item.start, item.end))
    return merged


class OfflineSpeechScanner:
    """Thread-safe offline English VAD + multi-tier ASR word-timestamp scanner."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recognizers: Dict[Tuple[str, str], Any] = {}
        self._hotword_files: List[Path] = []
        # Use 1 intra-op thread per ONNX session and parallelize across independent speech chunks:
        # eliminates hybrid P+E core sync barrier stalls and batch zero-padding waste (~8-10x faster,
        # zero extra model RAM, bit-for-bit identical output).
        self._threads = 1

    def _create_recognizer(
        self,
        spec: ASRModelSpec,
        hotwords: Optional[Sequence[str]] = None,
        hotword_boost: float = 2.0,
    ) -> Any:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx is not installed. Run: pip install sherpa-onnx numpy"
            ) from exc

        files = _resolve_asr_files(spec)
        session_threads = 1 if _optimal_asr_workers(spec.tier) > 1 else max(1, min(4, os.cpu_count() or 1))
        if spec.kind == "nemo_ctc":
            return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
                model=str(files["model"]),
                tokens=str(files["tokens"]),
                num_threads=session_threads,
                sample_rate=16000,
                feature_dim=spec.feature_dim,
                decoding_method="greedy_search",
                provider="cpu",
            )

        if spec.kind == "nemo_transducer":
            kwargs = dict(
                encoder=str(files["encoder"]),
                decoder=str(files["decoder"]),
                joiner=str(files["joiner"]),
                tokens=str(files["tokens"]),
                num_threads=session_threads,
                sample_rate=16000,
                feature_dim=spec.feature_dim,
                decoding_method="greedy_search",
                model_type="nemo_transducer",
                provider="cpu",
            )
            try:
                return sherpa_onnx.OfflineRecognizer.from_transducer(**kwargs)
            except Exception:
                # Some exports expect 80-dim features instead of 128
                kwargs["feature_dim"] = 80 if spec.feature_dim != 80 else 128
                return sherpa_onnx.OfflineRecognizer.from_transducer(**kwargs)

        # Zipformer transducer with optional hotword contextual biasing
        hw_text = format_hotwords_text(hotwords or (), boost=hotword_boost) if spec.supports_hotwords else ""
        bpe_vocab = files.get("bpe_vocab")
        if hw_text and bpe_vocab and bpe_vocab.exists():
            SPEECH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            hw_hash = hashlib.md5(hw_text.encode("utf-8")).hexdigest()[:12]
            hw_path = SPEECH_CACHE_DIR / f"hotwords_{hw_hash}.txt"
            hw_path.write_text(hw_text, encoding="utf-8")
            self._hotword_files.append(hw_path)
            return sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(files["encoder"]),
                decoder=str(files["decoder"]),
                joiner=str(files["joiner"]),
                tokens=str(files["tokens"]),
                num_threads=session_threads,
                sample_rate=16000,
                feature_dim=spec.feature_dim,
                decoding_method="modified_beam_search",
                max_active_paths=4,
                modeling_unit="bpe",
                bpe_vocab=str(bpe_vocab),
                hotwords_file=str(hw_path),
                hotwords_score=max(0.5, min(6.0, float(hotword_boost))),
                provider="cpu",
            )

        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(files["encoder"]),
            decoder=str(files["decoder"]),
            joiner=str(files["joiner"]),
            tokens=str(files["tokens"]),
            num_threads=session_threads,
            sample_rate=16000,
            feature_dim=spec.feature_dim,
            decoding_method="greedy_search",
            provider="cpu",
        )

    def ensure_loaded(
        self,
        include_punctuation: bool = True,
        cancel: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        *,
        asr_tier: str = "fast",
        hotwords: Optional[Sequence[str]] = None,
        hotword_boost: float = 2.0,
    ) -> Any:
        spec = get_asr_model_spec(asr_tier)
        ensure_models_downloaded(
            include_punctuation=include_punctuation,
            cancel=cancel,
            progress_cb=progress_cb,
            asr_tier=spec.tier,
        )
        hw_tag = _hotwords_cache_tag(spec, hotwords=hotwords, hotword_boost=hotword_boost)
        cache_key = (spec.tier, hw_tag)
        with self._lock:
            existing = self._recognizers.get(cache_key)
            if existing is not None:
                return existing
            if progress_cb:
                progress_cb(0.02, f"Loading {spec.label}...")
            rec = self._create_recognizer(spec, hotwords=hotwords, hotword_boost=hotword_boost)
            # Keep at most 2 recognizers resident in RAM
            if len(self._recognizers) >= 2:
                self._recognizers.pop(next(iter(self._recognizers)))
            self._recognizers[cache_key] = rec
            return rec

    def _decode_segment(
        self,
        recognizer: Any,
        start_sample: int,
        raw_samples,
        *,
        refine_edges: bool = True,
    ) -> List[WordItem]:
        arr = np.asarray(raw_samples, dtype=np.float32)
        if arr.size < 400:
            return []
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, arr)
        recognizer.decode_stream(stream)
        res = stream.result
        txt = str(getattr(res, "text", "") or "").strip()
        if not txt:
            return []
        toks = getattr(res, "tokens", None)
        ts = getattr(res, "timestamps", None)
        durs = getattr(res, "durations", None)
        toks_list = list(toks) if toks else None
        ts_list = list(ts) if ts else None
        durs_list = list(durs) if durs else None
        seg_start = start_sample / 16000.0
        seg_end = (start_sample + arr.size) / 16000.0
        words = tokens_to_words(
            toks_list,
            ts_list,
            seg_start,
            seg_end,
            txt,
            durations=durs_list,
        )
        if refine_edges and words:
            words = refine_word_timestamps_with_audio(words, arr, 16000, seg_start)
        return words

    def _decode_segments_batch(
        self,
        recognizer: Any,
        items: Sequence[Tuple[int, np.ndarray]],
        *,
        refine_edges: bool = True,
    ) -> List[List[WordItem]]:
        """Decode multiple speech chunks in parallel across threads using lock-free single-stream calls."""
        if not items:
            return []
        if len(items) == 1:
            return [self._decode_segment(recognizer, items[0][0], items[0][1], refine_edges=refine_edges)]
        workers = min(len(items), _optimal_asr_workers("fast"))
        if workers <= 1:
            return [
                self._decode_segment(recognizer, start_s, samps, refine_edges=refine_edges)
                for start_s, samps in items
            ]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(
                ex.map(
                    lambda pair: self._decode_segment(recognizer, pair[0], pair[1], refine_edges=refine_edges),
                    items,
                )
            )

    def transcribe_words(
        self,
        video_path: Path,
        ffmpeg_exe: Optional[str] = None,
        include_punctuation: bool = True,
        cancel: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        wav_dest: Optional[Path] = None,
        force_rescan: bool = False,
        audio_stream_index: Optional[int] = None,
        *,
        asr_tier: str = "fast",
        hotwords: Optional[Sequence[str]] = None,
        hotword_boost: float = 2.0,
        preprocess_audio: bool = True,
    ) -> Tuple[float, List[WordItem], bool]:
        """Return (duration_sec, word_items, from_cache).

        If wav_dest is provided and the cache hits, wav_dest is only created if needed by caller.
        """
        if cancel and cancel.is_set():
            raise InterruptedError("Scan cancelled.")

        spec = get_asr_model_spec(asr_tier)
        if not force_rescan:
            cached = load_speech_cache(
                video_path,
                audio_stream_index=audio_stream_index,
                asr_tier=spec.tier,
                hotwords=hotwords,
                hotword_boost=hotword_boost,
                preprocess_audio=preprocess_audio,
            )
            if cached is not None:
                if progress_cb:
                    progress_cb(0.75, f"Loaded {len(cached[1]):,} cached word timestamps")
                return cached[0], cached[1], True

        # Download missing models upfront so download progress reports cleanly before audio extract.
        if not models_status(include_punctuation=include_punctuation, asr_tier=spec.tier)["ready"]:
            ensure_models_downloaded(
                include_punctuation=include_punctuation,
                cancel=cancel,
                progress_cb=progress_cb,
                asr_tier=spec.tier,
            )
        if cancel and cancel.is_set():
            raise InterruptedError("Scan cancelled.")

        import sherpa_onnx

        hw_tag = _hotwords_cache_tag(spec, hotwords=hotwords, hotword_boost=hotword_boost)
        cache_key = (spec.tier, hw_tag)

        def _run_with_wav(wav_file: Path) -> Tuple[float, List[WordItem], bool]:
            # Overlap ONNX model initialization with FFmpeg audio extraction when not yet cached in RAM.
            with self._lock:
                recognizer = self._recognizers.get(cache_key)

            model_exec: Optional[ThreadPoolExecutor] = None
            model_fut = None
            if recognizer is None:
                model_exec = ThreadPoolExecutor(max_workers=1)
                model_fut = model_exec.submit(
                    self.ensure_loaded,
                    include_punctuation,
                    cancel,
                    None,
                    asr_tier=spec.tier,
                    hotwords=hotwords,
                    hotword_boost=hotword_boost,
                )

            try:
                if progress_cb:
                    pp_note = " (speech-normalized)" if preprocess_audio else ""
                    progress_cb(0.04, f"Extracting 16 kHz audio track{pp_note}...")
                duration = extract_mono_wav(
                    video_path,
                    wav_file,
                    ffmpeg_exe=ffmpeg_exe,
                    cancel=cancel,
                    audio_stream_index=audio_stream_index,
                    preprocess_audio=preprocess_audio,
                )
                if cancel and cancel.is_set():
                    raise InterruptedError("Scan cancelled.")
            except Exception:
                if model_exec is not None:
                    model_exec.shutdown(wait=False, cancel_futures=True)
                raise

            if progress_cb:
                progress_cb(0.08, f"Detecting speech regions (00:00:00 / {fmt_ts(duration)})...")

            # Read extracted 16 kHz mono WAV once into RAM (~1.9 MB/min; <=3.1h) to eliminate
            # repeated disk passes across VAD, RMS envelope caching, and parallel ASR decoding.
            with wave.open(str(wav_file), "rb") as wf:
                total_samples = wf.getnframes()
                pcm_i16 = (
                    np.frombuffer(wf.readframes(total_samples), dtype=np.int16)
                    if 0 < total_samples <= 180_000_000
                    else None
                )

            # Overlap 100 Hz RMS envelope caching with parallel Silero VAD (zero extra wall time).
            rms_exec = ThreadPoolExecutor(max_workers=1)
            if pcm_i16 is not None:
                rms_fut = rms_exec.submit(compute_rms_envelope_from_pcm, pcm_i16, 16000)
            else:
                rms_fut = rms_exec.submit(compute_rms_envelope_from_wav, wav_file)

            try:
                if pcm_i16 is not None:
                    raw_intervals = run_parallel_silero_vad_pcm(
                        pcm_i16,
                        sr=16000,
                        threshold=0.35,
                        min_silence_duration=0.45,
                        min_speech_duration=0.20,
                        max_speech_duration=18.0,
                        window_size=512,
                        cancel=cancel,
                    )
                else:
                    cfg = sherpa_onnx.VadModelConfig()
                    cfg.silero_vad.model = str(VAD_PATH)
                    cfg.silero_vad.threshold = 0.35
                    cfg.silero_vad.min_silence_duration = 0.45
                    cfg.silero_vad.min_speech_duration = 0.20
                    cfg.silero_vad.max_speech_duration = 18.0
                    cfg.silero_vad.window_size = 512
                    cfg.sample_rate = 16000
                    cfg.num_threads = 1
                    cfg.provider = "cpu"

                    window_size = int(getattr(cfg.silero_vad, "window_size", 512) or 512)
                    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)

                    raw_intervals = []
                    leftover = np.empty(0, dtype=np.float32)

                    def drain_intervals() -> None:
                        while not vad.empty():
                            if cancel and cancel.is_set():
                                raise InterruptedError("Scan cancelled.")
                            seg = vad.front
                            seg_start = int(seg.start)
                            seg_len = len(seg.samples)
                            vad.pop()
                            if seg_len >= 400:
                                raw_intervals.append((seg_start, seg_start + seg_len))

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
                            drain_intervals()

                    if leftover.size:
                        padded = np.zeros(window_size, dtype=np.float32)
                        padded[: leftover.size] = leftover
                        vad.accept_waveform(padded)
                    vad.accept_waveform(np.zeros(window_size * 16, dtype=np.float32))
                    vad.flush()
                    drain_intervals()

                # Collect background RMS envelope and persist cache
                env_res = rms_fut.result()
                if env_res is not None:
                    save_rms_envelope_cache(
                        video_path,
                        env_res[0],
                        env_res[1],
                        audio_stream_index=audio_stream_index,
                        preprocess_audio=preprocess_audio,
                    )

                # Collect background recognizer load (already finished in most cases)
                if recognizer is None and model_fut is not None:
                    recognizer = model_fut.result()
            finally:
                rms_exec.shutdown(wait=False, cancel_futures=True)
                if model_exec is not None:
                    model_exec.shutdown(wait=False, cancel_futures=True)

            if cancel and cancel.is_set():
                raise InterruptedError("Scan cancelled.")

            # Build padded & overlap-safe chunks from raw VAD intervals
            chunks = plan_padded_vad_chunks(
                raw_intervals,
                total_samples,
                sr=16000,
                pad_sec=0.25,
                max_chunk_sec=18.0,
                overlap_sec=1.5,
            )

            t0 = time.monotonic()
            total_chunks = len(chunks)
            decoded_by_idx: List[Optional[List[WordItem]]] = [None] * total_chunks
            if total_chunks > 0:
                workers = min(total_chunks, _optimal_asr_workers(spec.tier))
                # Longest-Processing-Time-First (LPT) scheduling eliminates tail stragglers
                ordered_indices = sorted(
                    range(total_chunks),
                    key=lambda idx: chunks[idx].end_sample - chunks[idx].start_sample,
                    reverse=True,
                )
                total_speech_sec = max(
                    1e-3, sum((c.end_sample - c.start_sample) / 16000.0 for c in chunks)
                )
                inv_scale = np.float32(1.0 / 32768.0)
                wav_lock = threading.Lock()
                wf_fallback = wave.open(str(wav_file), "rb") if pcm_i16 is None else None

                def _decode_chunk_idx(c_idx: int) -> Tuple[int, float, List[WordItem]]:
                    if cancel and cancel.is_set():
                        raise InterruptedError("Scan cancelled.")
                    ch = chunks[c_idx]
                    n_samps = max(0, ch.end_sample - ch.start_sample)
                    if pcm_i16 is not None:
                        samps = pcm_i16[ch.start_sample : ch.end_sample].astype(np.float32) * inv_scale
                    else:
                        assert wf_fallback is not None
                        with wav_lock:
                            wf_fallback.setpos(ch.start_sample)
                            raw_bytes = wf_fallback.readframes(n_samps)
                        samps = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) * inv_scale
                    c_words = self._decode_segment(recognizer, ch.start_sample, samps, refine_edges=True)
                    return c_idx, n_samps / 16000.0, c_words

                done_speech_sec = 0.0
                done_chunks = 0
                last_emit = 0.0
                try:
                    if workers <= 1:
                        for c_idx in ordered_indices:
                            if cancel and cancel.is_set():
                                raise InterruptedError("Scan cancelled.")
                            idx_out, ch_sec, c_words = _decode_chunk_idx(c_idx)
                            decoded_by_idx[idx_out] = c_words
                            done_speech_sec += ch_sec
                            done_chunks += 1
                            if duration > 0 and progress_cb:
                                frac = min(0.99, max(0.0, done_speech_sec / total_speech_sec))
                                elapsed = time.monotonic() - t0
                                eta = f" — {fmt_eta(elapsed * (1.0 - frac) / frac)}" if frac >= 0.05 and elapsed >= 1.0 else ""
                                progress_cb(
                                    0.12 + 0.68 * frac,
                                    f"Transcribing {fmt_ts(duration * frac)} / {fmt_ts(duration)} ({int(frac * 100)}%){eta}",
                                )
                    else:
                        # Bounded in-flight window ensures rapid cancellation without over-queuing
                        max_in_flight = workers * 2
                        idx_iter = iter(ordered_indices)
                        with ThreadPoolExecutor(max_workers=workers) as ex:
                            in_flight = set()
                            try:
                                for _ in range(min(max_in_flight, total_chunks)):
                                    in_flight.add(ex.submit(_decode_chunk_idx, next(idx_iter)))
                                while in_flight:
                                    if cancel and cancel.is_set():
                                        raise InterruptedError("Scan cancelled.")
                                    finished, in_flight = wait(in_flight, timeout=0.1, return_when=FIRST_COMPLETED)
                                    for fut in finished:
                                        idx_out, ch_sec, c_words = fut.result()
                                        decoded_by_idx[idx_out] = c_words
                                        done_speech_sec += ch_sec
                                        done_chunks += 1
                                        try:
                                            nxt = next(idx_iter)
                                            if not (cancel and cancel.is_set()):
                                                in_flight.add(ex.submit(_decode_chunk_idx, nxt))
                                        except StopIteration:
                                            pass
                                    now = time.monotonic()
                                    if (
                                        duration > 0
                                        and progress_cb
                                        and (now - last_emit >= 0.12 or done_chunks >= total_chunks)
                                    ):
                                        last_emit = now
                                        frac = min(0.99, max(0.0, done_speech_sec / total_speech_sec))
                                        elapsed = now - t0
                                        eta = (
                                            f" — {fmt_eta(elapsed * (1.0 - frac) / frac)}"
                                            if frac >= 0.05 and elapsed >= 1.0
                                            else ""
                                        )
                                        progress_cb(
                                            0.12 + 0.68 * frac,
                                            f"Transcribing {fmt_ts(duration * frac)} / {fmt_ts(duration)} ({int(frac * 100)}%){eta}",
                                        )
                            except BaseException:
                                for fut in in_flight:
                                    fut.cancel()
                                raise
                finally:
                    if wf_fallback is not None:
                        wf_fallback.close()

            chunk_results: List[Tuple[PlannedAudioChunk, List[WordItem]]] = [
                (chunks[i], decoded_by_idx[i] or []) for i in range(total_chunks)
            ]

            words = merge_overlapped_words(chunk_results)
            save_speech_cache(
                video_path,
                duration,
                words,
                audio_stream_index=audio_stream_index,
                asr_tier=spec.tier,
                hotwords=hotwords,
                hotword_boost=hotword_boost,
                preprocess_audio=preprocess_audio,
            )
            return duration, words, False

        if wav_dest is not None:
            return _run_with_wav(wav_dest)

        with tempfile.TemporaryDirectory(prefix="vcj_kw_") as td:
            return _run_with_wav(Path(td) / "audio_16k.wav")
