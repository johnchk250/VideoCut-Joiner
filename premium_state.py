from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Sequence

from video_engine import MediaInfo, TimeRange, complement_ranges, normalize_join_transition, normalize_ranges


PROJECT_VERSION = 2


@dataclass(frozen=True)
class ExportSettings:
    mode: str = "Smart Auto"
    hardware_preference: str = "auto"
    deep_validation: bool = False
    join_transition: str = "clean"

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "hardware_preference": self.hardware_preference,
            "deep_validation": self.deep_validation,
            "join_transition": normalize_join_transition(self.join_transition),
        }

    @staticmethod
    def from_dict(payload: dict | None) -> "ExportSettings":
        payload = payload or {}
        return ExportSettings(
            mode=str(payload.get("mode") or "Smart Auto"),
            hardware_preference=str(payload.get("hardware_preference") or "auto"),
            deep_validation=bool(payload.get("deep_validation", False)),
            join_transition=normalize_join_transition(payload.get("join_transition")),
        )


@dataclass(frozen=True)
class EditDecisionList:
    ranges: tuple[TimeRange, ...] = ()
    remove_marked: bool = False

    def normalized(self, duration: float) -> "EditDecisionList":
        return replace(self, ranges=tuple(normalize_ranges(self.ranges, duration)))

    def retained_ranges(self, duration: float) -> tuple[TimeRange, ...]:
        if self.remove_marked:
            return tuple(complement_ranges(self.ranges, duration))
        return tuple(normalize_ranges(self.ranges, duration))

    def with_mode(self, remove_marked: bool) -> "EditDecisionList":
        return replace(self, remove_marked=bool(remove_marked))

    def with_ranges(self, ranges: Iterable[TimeRange], duration: float) -> "EditDecisionList":
        return replace(self, ranges=tuple(normalize_ranges(ranges, duration)))

    def add(self, item: TimeRange, duration: float) -> "EditDecisionList":
        return self.with_ranges((*self.ranges, item), duration)

    def delete_indices(self, indices: Iterable[int], duration: float) -> "EditDecisionList":
        selected = set(int(value) for value in indices)
        return self.with_ranges(
            (item for index, item in enumerate(self.ranges) if index not in selected),
            duration,
        )

    def replace_range(self, index: int, item: TimeRange, duration: float) -> "EditDecisionList":
        values = list(self.ranges)
        if not 0 <= index < len(values):
            return self
        values[index] = item
        return self.with_ranges(values, duration)


@dataclass(frozen=True)
class ProjectState:
    source: str = ""
    output: str = ""
    edl: EditDecisionList = field(default_factory=EditDecisionList)
    export: ExportSettings = field(default_factory=ExportSettings)
    position: float = 0.0
    zoom_seconds: float = 120.0
    range_meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "version": PROJECT_VERSION,
            "source": self.source,
            "output": self.output,
            "edit_mode": "remove" if self.edl.remove_marked else "keep",
            "ranges": [{"start": item.start, "end": item.end} for item in self.edl.ranges],
            "export": self.export.to_dict(),
            "position": self.position,
            "zoom_seconds": self.zoom_seconds,
        }
        if self.range_meta:
            payload["range_meta"] = dict(self.range_meta)
        return payload

    @staticmethod
    def from_dict(payload: dict) -> "ProjectState":
        ranges = tuple(
            TimeRange(float(item["start"]), float(item["end"]))
            for item in payload.get("ranges", [])
            if isinstance(item, dict) and "start" in item and "end" in item
        )
        legacy_mode = str(payload.get("edit_mode") or "keep").lower()
        remove_marked = legacy_mode not in {"keep", "keep marked parts"}
        export_payload = payload.get("export")
        if not isinstance(export_payload, dict):
            export_payload = {
                "mode": payload.get("export_mode") or "Smart Auto",
                "hardware_preference": "auto",
            }
        return ProjectState(
            source=str(payload.get("source") or ""),
            output=str(payload.get("output") or ""),
            edl=EditDecisionList(ranges=ranges, remove_marked=remove_marked),
            export=ExportSettings.from_dict(export_payload),
            position=max(0.0, float(payload.get("position") or 0.0)),
            zoom_seconds=max(5.0, float(payload.get("zoom_seconds") or 120.0)),
            range_meta=dict(payload.get("range_meta")) if isinstance(payload.get("range_meta"), dict) else {},
        )

    @staticmethod
    def load(path: str | Path) -> "ProjectState":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Invalid project file")
        return ProjectState.from_dict(payload)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        temporary.replace(destination)


@dataclass(frozen=True)
class ExportJobSnapshot:
    media: MediaInfo
    retained_ranges: tuple[TimeRange, ...]
    output_path: str
    requested_mode: str
    keyframes: tuple[float, ...]
    hardware_preference: str = "auto"
    deep_validation: bool = False
    join_transition: str = "clean"
    chapter_titles: tuple[str, ...] = ()

    @staticmethod
    def create(
        media: MediaInfo,
        ranges: Sequence[TimeRange],
        output_path: str,
        requested_mode: str,
        keyframes: Sequence[float],
        hardware_preference: str,
        deep_validation: bool = False,
        join_transition: str = "clean",
        chapter_titles: Sequence[str] = (),
    ) -> "ExportJobSnapshot":
        # MediaInfo is treated as read-only after probing. Copy primitive fields
        # so the export worker never reads mutable application state.
        copied = replace(media, streams=tuple(media.streams))
        return ExportJobSnapshot(
            media=copied,
            retained_ranges=tuple(ranges),
            output_path=str(output_path),
            requested_mode=str(requested_mode),
            keyframes=tuple(float(value) for value in keyframes),
            hardware_preference=str(hardware_preference),
            deep_validation=bool(deep_validation),
            join_transition=normalize_join_transition(join_transition),
            chapter_titles=tuple(str(t) for t in chapter_titles),
        )
