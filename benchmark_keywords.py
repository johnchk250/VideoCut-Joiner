#!/usr/bin/env python3
"""Objective real-audio benchmark harness for VideoCut Joiner keyword detection & segmentation.

Manifest JSON schema:
[
  {
    "name": "clean_interview",
    "media": "path/to/clip.mp4",
    "keywords": ["important", "takeaway"],
    "expected": [
      {"keyword": "important", "kw_start": 4.10, "kw_end": 4.65, "clip_start": 2.80, "clip_end": 6.40}
    ]
  }
]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from auto_vcj import run_keyword_video_scan
from keyword_scanner import ASR_MODELS, KeywordPresetSettings, norm_tokens
from sentence_segmenter import SentenceClip
from video_engine import FFmpegTools, probe_media


@dataclass(frozen=True)
class ExpectedKeywordHit:
    keyword: str
    kw_start: float
    kw_end: float
    clip_start: Optional[float] = None
    clip_end: Optional[float] = None


@dataclass(frozen=True)
class BenchmarkMetrics:
    case_name: str
    asr_tier: str
    preprocess_audio: bool
    duration_sec: float
    elapsed_sec: float
    rtf: float
    expected_count: int
    predicted_count: int
    true_positives: int
    precision: float
    recall: float
    f1: float
    clipped_keyword_count: int
    clipped_keyword_rate: float
    boundary_start_mae_ms: Optional[float]
    boundary_end_mae_ms: Optional[float]


def _norm_kw(text: str) -> str:
    return " ".join(norm_tokens(text))


def evaluate_benchmark_case(
    case_name: str,
    expected: Sequence[ExpectedKeywordHit],
    clips: Sequence[SentenceClip],
    *,
    asr_tier: str = "fast",
    preprocess_audio: bool = True,
    duration_sec: float = 0.0,
    elapsed_sec: float = 0.0,
    match_tolerance_sec: float = 1.0,
) -> BenchmarkMetrics:
    """Compute keyword detection precision/recall/F1, clipped-keyword rate, and boundary MAE."""
    used_clips: set[int] = set()
    tp = 0
    clipped = 0
    start_errs_ms: List[float] = []
    end_errs_ms: List[float] = []

    for exp in expected:
        exp_norm = _norm_kw(exp.keyword)
        best_idx: Optional[int] = None
        best_dist = float("inf")
        exp_mid = 0.5 * (exp.kw_start + exp.kw_end)

        for idx, clip in enumerate(clips):
            if idx in used_clips:
                continue
            clip_kws = {_norm_kw(k) for k in clip.keywords}
            if exp_norm and exp_norm not in clip_kws:
                continue
            # Clip overlaps or sits within match_tolerance_sec of ground-truth keyword span
            if clip.end >= exp.kw_start - match_tolerance_sec and clip.start <= exp.kw_end + match_tolerance_sec:
                clip_mid = 0.5 * (clip.start + clip.end)
                dist = abs(clip_mid - exp_mid)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

        if best_idx is not None:
            used_clips.add(best_idx)
            tp += 1
            clip = clips[best_idx]
            # Clipped if cut boundaries slice inside the actual spoken keyword span (with 30ms tolerance)
            if clip.start > exp.kw_start + 0.03 or clip.end < exp.kw_end - 0.03:
                clipped += 1
            if exp.clip_start is not None:
                start_errs_ms.append(abs(clip.start - exp.clip_start) * 1000.0)
            if exp.clip_end is not None:
                end_errs_ms.append(abs(clip.end - exp.clip_end) * 1000.0)

    exp_n = len(expected)
    pred_n = len(clips)
    precision = (tp / float(pred_n)) if pred_n > 0 else (1.0 if exp_n == 0 else 0.0)
    recall = (tp / float(exp_n)) if exp_n > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    clipped_rate = (clipped / float(tp)) if tp > 0 else 0.0
    rtf = (elapsed_sec / duration_sec) if duration_sec > 0 else 0.0

    return BenchmarkMetrics(
        case_name=case_name,
        asr_tier=asr_tier,
        preprocess_audio=preprocess_audio,
        duration_sec=round(duration_sec, 3),
        elapsed_sec=round(elapsed_sec, 3),
        rtf=round(rtf, 4),
        expected_count=exp_n,
        predicted_count=pred_n,
        true_positives=tp,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        clipped_keyword_count=clipped,
        clipped_keyword_rate=round(clipped_rate, 4),
        boundary_start_mae_ms=round(sum(start_errs_ms) / len(start_errs_ms), 1) if start_errs_ms else None,
        boundary_end_mae_ms=round(sum(end_errs_ms) / len(end_errs_ms), 1) if end_errs_ms else None,
    )


def load_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Benchmark manifest must be a JSON list of test cases.")
    return raw


def run_manifest_benchmark(
    manifest_path: Path,
    tiers: Sequence[str] = ("fast",),
    *,
    preprocess_audio: bool = True,
    force_rescan: bool = True,
) -> List[BenchmarkMetrics]:
    cases = load_manifest(manifest_path)
    base_dir = manifest_path.resolve().parent
    tools = FFmpegTools.resolve(Path(__file__).resolve().parent)
    results: List[BenchmarkMetrics] = []

    for tier in tiers:
        for case in cases:
            name = str(case.get("name") or Path(case["media"]).stem)
            media_path = Path(case["media"])
            if not media_path.is_absolute():
                media_path = (base_dir / media_path).resolve()
            keywords = [str(k) for k in case.get("keywords") or []]
            expected = [
                ExpectedKeywordHit(
                    keyword=str(item["keyword"]),
                    kw_start=float(item["kw_start"]),
                    kw_end=float(item["kw_end"]),
                    clip_start=float(item["clip_start"]) if item.get("clip_start") is not None else None,
                    clip_end=float(item["clip_end"]) if item.get("clip_end") is not None else None,
                )
                for item in (case.get("expected") or [])
            ]
            cfg = KeywordPresetSettings(
                keywords=keywords,
                asr_model_tier=tier,
                preprocess_audio=preprocess_audio,
                source_mode="speech",
            )
            media = probe_media(tools, str(media_path))
            t0 = time.monotonic()
            scan = run_keyword_video_scan(
                media_path,
                cfg,
                ffmpeg_exe=tools.ffmpeg,
                ffprobe_exe=tools.ffprobe,
                save_project=False,
                force_rescan=force_rescan,
                media_info=media,
            )
            elapsed = time.monotonic() - t0
            metrics = evaluate_benchmark_case(
                name,
                expected,
                scan.clips,
                asr_tier=tier,
                preprocess_audio=preprocess_audio,
                duration_sec=scan.duration,
                elapsed_sec=elapsed,
            )
            results.append(metrics)
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark VideoCut Joiner speech keyword detection & segmentation on real media."
    )
    parser.add_argument("manifest", help="Path to benchmark JSON manifest")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(ASR_MODELS.keys()),
        default=["fast"],
        help="One or more ASR tiers to compare (e.g. --models fast accurate hotwords)",
    )
    parser.add_argument("--no-preprocess", action="store_true", help="Disable audio normalization preprocessing")
    parser.add_argument("--use-cache", action="store_true", help="Allow speech cache hits instead of forcing fresh ASR")
    parser.add_argument("--json-out", default="", help="Optional path to write detailed JSON report")
    args = parser.parse_args(argv)

    metrics = run_manifest_benchmark(
        Path(args.manifest),
        tiers=args.models,
        preprocess_audio=not args.no_preprocess,
        force_rescan=not args.use_cache,
    )
    print(f"{'Case':<22} {'Tier':<10} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Clipped':>8} {'StartMAE':>9} {'EndMAE':>9} {'RTF':>6}")
    print("-" * 92)
    for m in metrics:
        s_mae = f"{m.boundary_start_mae_ms:.0f}ms" if m.boundary_start_mae_ms is not None else "-"
        e_mae = f"{m.boundary_end_mae_ms:.0f}ms" if m.boundary_end_mae_ms is not None else "-"
        print(
            f"{m.case_name[:22]:<22} {m.asr_tier:<10} {m.precision:>6.2f} {m.recall:>6.2f} "
            f"{m.f1:>6.2f} {m.clipped_keyword_rate*100:>7.1f}% {s_mae:>9} {e_mae:>9} {m.rtf:>6.2f}"
        )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps([asdict(m) for m in metrics], indent=2), encoding="utf-8")
        print(f"\nSaved JSON benchmark report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
