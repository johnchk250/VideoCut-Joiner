from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QToolTip, QWidget

from video_engine import TimeRange, format_time


class PremiumTimeline(QWidget):
    seekRequested = Signal(float)
    seekRelativeRequested = Signal(float)
    rangeSelected = Signal(int)
    rangeBoundaryChanged = Signal(int, float, float)
    rangeCreateRequested = Signal(float, float)
    viewChanged = Signal(float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(0)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        self.duration = 0.0
        self.position = 0.0
        self.visual_position = 0.0
        self._animating_playhead = False
        self.ranges: tuple[TimeRange, ...] = ()
        self.range_meta: dict = {}
        self.remove_marked = True
        self.selected_index = -1
        self.in_point = 0.0
        self.out_point = 0.0
        self.scene_markers: tuple[float, ...] = ()
        self.black_ranges: tuple[TimeRange, ...] = ()

        self.view_start = 0.0
        self.view_end = 1.0
        self.thumbnail = QPixmap()
        self.thumbnail_start = 0.0
        self.thumbnail_end = 0.0
        self.waveform = QPixmap()

        self._drag_edge: tuple[int, str] | None = None
        self._drag_original: TimeRange | None = None
        self._selection_start: float | None = None
        self._selection_end: float | None = None
        self._hover_time: float | None = None

    def sizeHint(self) -> QSize:
        if not self.duration:
            return QSize(200, 48)
        return QSize(200, 66 if (not self.thumbnail.isNull() or not self.waveform.isNull()) else 54)

    def set_media_duration(self, duration: float, position: float = 0.0) -> None:
        self.duration = max(0.0, float(duration))
        self.position = min(max(0.0, float(position)), self.duration) if self.duration else 0.0
        self.visual_position = self.position
        self._animating_playhead = False
        self.view_start = 0.0
        self.view_end = self.duration if self.duration else 1.0
        self.updateGeometry()
        self.update()
        self.viewChanged.emit(self.view_start, self.view_end)

    def set_ranges(self, ranges, remove_marked: bool, selected_index: int = -1, range_meta: dict | None = None) -> None:
        self.ranges = tuple(ranges)
        self.remove_marked = bool(remove_marked)
        self.selected_index = selected_index
        if range_meta is not None:
            self.range_meta = dict(range_meta)
        self.update()

    def set_position(self, position: float, ensure_visible: bool = False) -> None:
        if not self.duration:
            return
        self.position = min(max(0.0, float(position)), self.duration)
        if not self._animating_playhead:
            self.visual_position = self.position
        if ensure_visible and not self.view_start <= self.position <= self.view_end:
            span = self._span()
            self._set_view(self.position - span * 0.35, self.position + span * 0.65)
        self.update()

    def set_visual_position(self, position: float, animating: bool = True, ensure_visible: bool = False) -> None:
        if not self.duration:
            return
        self.visual_position = min(max(0.0, float(position)), self.duration)
        self._animating_playhead = bool(animating)
        if ensure_visible and not self.view_start <= self.visual_position <= self.view_end:
            span = self._span()
            self._set_view(self.visual_position - span * 0.35, self.visual_position + span * 0.65)
        self.update()

    def set_markers(self, in_point: float, out_point: float) -> None:
        self.in_point = max(0.0, float(in_point))
        self.out_point = max(0.0, float(out_point))
        self.update()

    def set_suggestions(self, scenes, black_ranges) -> None:
        self.scene_markers = tuple(float(value) for value in scenes)
        self.black_ranges = tuple(black_ranges)
        self.update()

    def set_assets(self, thumbnail_path: str = "", waveform_path: str = "", start: float = 0.0, end: float = 0.0) -> None:
        self.thumbnail = QPixmap(thumbnail_path) if thumbnail_path and Path(thumbnail_path).exists() else QPixmap()
        self.thumbnail_start = float(start)
        self.thumbnail_end = float(end)
        self.waveform = QPixmap(waveform_path) if waveform_path and Path(waveform_path).exists() else QPixmap()
        self.updateGeometry()
        self.update()

    def visible_range(self) -> tuple[float, float]:
        return self.view_start, self.view_end

    def zoom_to(self, seconds: float, center: float | None = None) -> None:
        if not self.duration:
            return
        span = min(self.duration, max(2.0, float(seconds)))
        center = self.position if center is None else min(max(0.0, float(center)), self.duration)
        self._set_view(center - span / 2, center + span / 2)

    def zoom_fit(self) -> None:
        if self.duration:
            self._set_view(0.0, self.duration)

    def _span(self) -> float:
        return max(0.001, self.view_end - self.view_start)

    def _set_view(self, start: float, end: float) -> None:
        if not self.duration:
            return
        span = min(self.duration, max(2.0, end - start))
        start = min(max(0.0, start), max(0.0, self.duration - span))
        end = min(self.duration, start + span)
        if abs(start - self.view_start) < 0.001 and abs(end - self.view_end) < 0.001:
            return
        self.view_start, self.view_end = start, end
        self.update()
        self.viewChanged.emit(start, end)

    def _x_for_time(self, value: float) -> float:
        return (value - self.view_start) / self._span() * max(1, self.width())

    def _time_for_x(self, x: float) -> float:
        value = self.view_start + min(max(x / max(1, self.width()), 0.0), 1.0) * self._span()
        return min(max(0.0, value), self.duration)

    @staticmethod
    def _tick_step(span: float, width: int) -> float:
        target = max(4, width // 120)
        raw = span / target
        magnitude = 10 ** math.floor(math.log10(max(raw, 1e-9)))
        normalized = raw / magnitude
        if normalized <= 1:
            nice = 1
        elif normalized <= 2:
            nice = 2
        elif normalized <= 5:
            nice = 5
        else:
            nice = 10
        return nice * magnitude

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect())
        painter.fillRect(rect, QColor("#0a0f18"))

        if not self.duration:
            ruler_y = max(16.0, self.height() - 15.0)
            track_rect = QRectF(1.0, 4.0, max(2.0, self.width() - 2.0), max(12.0, ruler_y - 8.0))
            painter.fillRect(track_rect, QColor("#101824"))
            painter.setPen(QPen(QColor("#1e2b3c"), 1))
            painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
            painter.setPen(QPen(QColor("#223044"), 1))
            painter.drawLine(QPointF(0, ruler_y), QPointF(self.width(), ruler_y))
            painter.setFont(QFont("Segoe UI", 8))
            painter.setPen(QColor("#6d7f96"))
            painter.drawText(
                track_rect,
                Qt.AlignmentFlag.AlignCenter,
                "Open a video to view timeline, keyframes & audio waveform",
            )
            return

        has_thumbnail = not self.thumbnail.isNull()
        has_waveform = not self.waveform.isNull()
        ruler_y = self.height() - 16
        gap = 2
        thumb_height = 16 if has_thumbnail else 0
        track_top = thumb_height + gap if has_thumbnail else 0
        track_height = min(22, max(16, ruler_y - track_top - gap - (8 if has_waveform else 0)))
        wave_top = track_top + track_height + gap
        wave_height = max(0, ruler_y - wave_top - gap) if has_waveform else 0
        thumb_rect = QRectF(0, 0, self.width(), thumb_height)
        track_rect = QRectF(0, track_top, self.width(), track_height)
        wave_rect = QRectF(0, wave_top, self.width(), wave_height)

        if has_thumbnail and abs(self.thumbnail_start - self.view_start) < 0.05 and abs(self.thumbnail_end - self.view_end) < 0.05:
            painter.setOpacity(0.78)
            painter.drawPixmap(thumb_rect, self.thumbnail, QRectF(self.thumbnail.rect()))
            painter.setOpacity(1.0)
        elif has_thumbnail:
            painter.fillRect(thumb_rect, QColor("#111a28"))

        painter.fillRect(track_rect, QColor("#121c2a"))
        if has_waveform:
            painter.fillRect(wave_rect, QColor("#0d1521"))

        if has_waveform and self.duration > 0:
            source_x = self.view_start / self.duration * self.waveform.width()
            source_w = self._span() / self.duration * self.waveform.width()
            painter.setOpacity(0.34)
            painter.drawPixmap(wave_rect, self.waveform, QRectF(source_x, 0, source_w, self.waveform.height()))
            painter.setOpacity(1.0)

        for item in self.black_ranges:
            if item.end < self.view_start or item.start > self.view_end:
                continue
            x1 = self._x_for_time(max(item.start, self.view_start))
            x2 = self._x_for_time(min(item.end, self.view_end))
            painter.fillRect(QRectF(x1, 0, max(1, x2 - x1), self.height()), QColor(255, 191, 91, 18))

        for value in self.scene_markers:
            if self.view_start <= value <= self.view_end:
                x = self._x_for_time(value)
                painter.setPen(QPen(QColor("#7c8ba0"), 1, Qt.PenStyle.DotLine))
                painter.drawLine(QPointF(x, thumb_height), QPointF(x, ruler_y))

        marked_color = QColor("#ef5d73") if self.remove_marked else QColor("#35d4a0")
        for index, item in enumerate(self.ranges):
            if item.end < self.view_start or item.start > self.view_end:
                continue
            x1 = self._x_for_time(max(item.start, self.view_start))
            x2 = self._x_for_time(min(item.end, self.view_end))
            block_pad = max(3.0, min(5.0, track_rect.height() * 0.22))
            block = QRectF(x1, track_rect.top() + block_pad, max(2, x2 - x1), max(4, track_rect.height() - block_pad * 2))
            fill = QColor(marked_color)
            fill.setAlpha(205 if index == self.selected_index else 155)
            painter.setBrush(fill)
            painter.setPen(QPen(QColor("#ffffff") if index == self.selected_index else marked_color, 2 if index == self.selected_index else 1))
            painter.drawRoundedRect(block, 6, 6)
            if block.width() > 70:
                painter.setPen(QColor("#071015"))
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
                painter.drawText(block, Qt.AlignmentFlag.AlignCenter, "REMOVE" if self.remove_marked else "KEEP")
            if block.width() >= 12 or (index == self.selected_index and block.width() >= 8):
                for x in (x1, x2):
                    painter.fillRect(QRectF(x - 2, track_rect.top() + 2, 4, max(4, track_rect.height() - 4)), QColor("#f7f9fc"))

        if self._selection_start is not None and self._selection_end is not None:
            x1 = self._x_for_time(min(self._selection_start, self._selection_end))
            x2 = self._x_for_time(max(self._selection_start, self._selection_end))
            selection = QRectF(x1, track_rect.top() + 2, max(2, x2 - x1), max(4, track_rect.height() - 4))
            painter.fillRect(selection, QColor(91, 140, 255, 60))
            painter.setPen(QPen(QColor("#79a7ff"), 1, Qt.PenStyle.DashLine))
            painter.drawRect(selection)

        for value, color in ((self.in_point, "#35d4a0"), (self.out_point, "#ffbf5b")):
            if self.view_start <= value <= self.view_end:
                x = self._x_for_time(value)
                painter.setPen(QPen(QColor(color), 2))
                painter.drawLine(QPointF(x, thumb_height), QPointF(x, ruler_y))

        playhead_time = self.visual_position if self._animating_playhead else self.position
        if self._animating_playhead and abs(self.position - self.visual_position) > 0.02:
            target_x = self._x_for_time(min(max(self.position, self.view_start), self.view_end))
            current_x = self._x_for_time(min(max(self.visual_position, self.view_start), self.view_end))
            trail_left = min(target_x, current_x)
            trail_width = abs(target_x - current_x)
            painter.fillRect(QRectF(trail_left, track_rect.top(), trail_width, track_rect.height()), QColor(91, 140, 255, 45))

        if self.view_start <= playhead_time <= self.view_end:
            x = self._x_for_time(playhead_time)
            painter.setPen(QPen(QColor("#5b8cff"), 2))
            painter.drawLine(QPointF(x, 0), QPointF(x, ruler_y))
            path = QPainterPath()
            path.moveTo(x - 6, 0)
            path.lineTo(x + 6, 0)
            path.lineTo(x, 8)
            path.closeSubpath()
            painter.fillPath(path, QColor("#5b8cff"))

        tick_step = self._tick_step(self._span(), self.width())
        first = math.ceil(self.view_start / tick_step) * tick_step
        tick_font = QFont("Segoe UI", 8)
        painter.setFont(tick_font)
        tick_metrics = painter.fontMetrics()
        show_media_end = abs(self.view_end - self.duration) < 0.001
        end_label = format_time(self.duration, with_ms=tick_step < 1.0) if show_media_end else ""
        end_label_width = tick_metrics.horizontalAdvance(end_label) if end_label else 0
        end_label_left = max(2.0, self.width() - end_label_width - 4.0) if end_label else float(self.width())
        last_label_end = -1.0
        value = first
        while value <= self.view_end + tick_step * 0.01:
            x = self._x_for_time(value)
            painter.setPen(QPen(QColor("#334156"), 1))
            painter.drawLine(QPointF(x, ruler_y - 6), QPointF(x, ruler_y))
            painter.setPen(QColor("#8695aa"))
            label = format_time(value, with_ms=tick_step < 1.0)
            label_width = tick_metrics.horizontalAdvance(label)
            label_left = x + 4
            label_right = label_left + label_width
            leaves_end_label_clear = not end_label or label_right <= end_label_left - 6
            if label_left >= last_label_end + 4 and label_right <= self.width() - 2 and leaves_end_label_clear:
                painter.drawText(QRectF(label_left, ruler_y - 9, label_width, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
                last_label_end = label_right
            value += tick_step

        if end_label:
            x = max(0.0, self.width() - 1.0)
            painter.setPen(QPen(QColor("#52627a"), 1))
            painter.drawLine(QPointF(x, ruler_y - 7), QPointF(x, ruler_y))
            painter.setPen(QColor("#a7b5c8"))
            painter.drawText(
                QRectF(end_label_left, ruler_y - 9, end_label_width, 18),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                end_label,
            )

        if self._hover_time is not None:
            x = self._x_for_time(self._hover_time)
            label = format_time(self._hover_time)
            box = QRectF(min(self.width() - 106, max(4, x - 50)), 4, 102, 22)
            painter.setBrush(QColor("#172132"))
            painter.setPen(QColor("#40516a"))
            painter.drawRoundedRect(box, 5, 5)
            painter.setPen(QColor("#f7f9fc"))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, label)

    def mouseMoveEvent(self, event) -> None:
        self._hover_time = self._time_for_x(event.position().x()) if self.duration else None
        if self._drag_edge and self._drag_original:
            index, edge = self._drag_edge
            value = self._time_for_x(event.position().x())
            minimum = 0.005
            original = self._drag_original
            if edge == "start":
                preview = TimeRange(min(value, original.end - minimum), original.end)
            else:
                preview = TimeRange(original.start, max(value, original.start + minimum))
            values = list(self.ranges)
            if 0 <= index < len(values):
                values[index] = preview
                self.ranges = tuple(values)
            self.update()
            return
        if self._selection_start is not None:
            self._selection_end = self._time_for_x(event.position().x())
            self.update()
            return
        if self._hover_time is not None:
            tip = ""
            t = self._hover_time
            for idx, item in enumerate(self.ranges):
                if item.start <= t <= item.end:
                    key = f"{item.start:.3f}-{item.end:.3f}"
                    entry = self.range_meta.get(key) if isinstance(self.range_meta, dict) else None
                    kind = "Remove" if self.remove_marked else "Keep"
                    tip = f"{kind} #{idx + 1} • {format_time(item.start, with_ms=False)} → {format_time(item.end, with_ms=False)} ({item.duration:.1f}s)"
                    if isinstance(entry, dict):
                        kws = ", ".join(str(k) for k in (entry.get("keywords") or ()) if k)
                        sent = str(entry.get("sentence") or "").strip()
                        if kws:
                            tip += f"\nKeywords: {kws}"
                        if sent:
                            tip += f"\n{sent[:120]}{'…' if len(sent) > 120 else ''}"
                    break
            if tip:
                QToolTip.showText(event.globalPosition().toPoint(), tip, self)
            else:
                QToolTip.hideText()
        self.update()

    def mousePressEvent(self, event) -> None:
        if not self.duration or event.button() != Qt.MouseButton.LeftButton:
            return
        value = self._time_for_x(event.position().x())
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._selection_start = value
            self._selection_end = value
            self.update()
            return

        x = event.position().x()
        hit: tuple[float, int, str] | None = None
        range_hit = -1
        for index, item in enumerate(self.ranges):
            if item.end < self.view_start or item.start > self.view_end:
                continue
            x1 = self._x_for_time(item.start)
            x2 = self._x_for_time(item.end)
            can_drag_edge = (x2 - x1) >= 10 or index == self.selected_index
            if can_drag_edge:
                for edge_x, edge_name in ((x1, "start"), (x2, "end")):
                    distance = abs(x - edge_x)
                    if distance <= 9 and (hit is None or distance < hit[0]):
                        hit = (distance, index, edge_name)
            if x1 - 4 <= x <= x2 + 4:
                range_hit = index
        if hit:
            _, index, edge = hit
            self._drag_edge = (index, edge)
            self._drag_original = self.ranges[index]
            self.selected_index = index
            self.rangeSelected.emit(index)
            self.update()
            return
        if range_hit >= 0:
            self.selected_index = range_hit
            self.rangeSelected.emit(range_hit)
        self.seekRequested.emit(value)
        self.setFocus()
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._drag_edge and self._drag_original:
            index, _edge = self._drag_edge
            if 0 <= index < len(self.ranges):
                item = self.ranges[index]
                self.rangeBoundaryChanged.emit(index, item.start, item.end)
            self._drag_edge = None
            self._drag_original = None
        if self._selection_start is not None and self._selection_end is not None:
            start = min(self._selection_start, self._selection_end)
            end = max(self._selection_start, self._selection_end)
            if end - start >= 0.01:
                self.rangeCreateRequested.emit(start, end)
            self._selection_start = None
            self._selection_end = None
        self.update()

    def leaveEvent(self, _event) -> None:
        self._hover_time = None
        self.update()

    def wheelEvent(self, event) -> None:
        if not self.duration:
            return
        delta = event.angleDelta().y()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            anchor = self._time_for_x(event.position().x())
            factor = 0.78 if delta > 0 else 1.28
            new_span = min(self.duration, max(2.0, self._span() * factor))
            anchor_fraction = (anchor - self.view_start) / self._span()
            new_start = anchor - new_span * anchor_fraction
            self._set_view(new_start, new_start + new_span)
        else:
            shift = self._span() * (-0.12 if delta > 0 else 0.12)
            self._set_view(self.view_start + shift, self.view_end + shift)
        event.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Left and event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier):
            self.seekRelativeRequested.emit(-5.0)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right and event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier):
            self.seekRelativeRequested.emit(5.0)
            event.accept()
            return
        if event.key() in {Qt.Key.Key_Plus, Qt.Key.Key_Equal}:
            self.zoom_to(self._span() * 0.72)
            return
        if event.key() == Qt.Key.Key_Minus:
            self.zoom_to(self._span() * 1.38)
            return
        if event.key() == Qt.Key.Key_0:
            self.zoom_fit()
            return
        super().keyPressEvent(event)
