from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["VCJ_TEST_HEADLESS"] = "1"

from PySide6.QtCore import QPoint, QRect, QSize  # noqa: E402
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox, QLineEdit, QPushButton, QStyleFactory, QTableWidgetItem, QToolButton  # noqa: E402

import premium_app  # noqa: E402
from premium_app import PremiumMainWindow  # noqa: E402
from video_engine import TimeRange  # noqa: E402


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "ui_layout_checks"


def main() -> None:
    app = QApplication([])
    app.setStyle(QStyleFactory.create("Fusion"))
    font_path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "segoeui.ttf"
    if font_path.exists():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id >= 0:
            app.setFont(QFont("Segoe UI", 10))

    class IsolatedSettings:
        values: dict[str, object] = {}

        def __init__(self, *_args) -> None:
            pass

        def value(self, key: str, default=None):
            return self.values.get(key, default)

        def setValue(self, key: str, value) -> None:
            self.values[key] = value

    premium_app.QSettings = IsolatedSettings  # type: ignore[assignment]
    with tempfile.TemporaryDirectory(prefix="vcj-render-") as isolated:
        premium_app.RECOVERY_FILE = Path(isolated) / "recovery.vcj.json"
        window = PremiumMainWindow()
        window.show()
        app.processEvents()
        OUTPUT.mkdir(exist_ok=True)
        capture_prefix = "_scale15" if os.environ.get("QT_SCALE_FACTOR") == "1.5" else ""

        def check_size(width: int, height: int, suffix: str = "", populated: bool = False) -> None:
            window.resize(width, height)
            app.processEvents()
            actual = window.size()
            if actual != QSize(width, height):
                raise AssertionError(f"outer size requested {width}x{height}, got {actual.width()}x{actual.height()}")
            if not 340 <= window.splitter.widget(1).width() <= 360:
                raise AssertionError(f"default sidebar width is {window.splitter.widget(1).width()}, expected 340-360")
            if populated and not 52 <= window.timeline.height() <= 72:
                raise AssertionError(f"populated timeline body is {window.timeline.height()}, expected 52-72")
            if not populated and not 40 <= window.timeline.height() <= 56:
                raise AssertionError(f"empty timeline body is {window.timeline.height()}, expected 40-56")

            overflow: list[tuple[str, str, int, int]] = []
            for widget_type in (QPushButton, QToolButton, QComboBox):
                for widget in window.findChildren(widget_type):
                    label = widget.currentText() if isinstance(widget, QComboBox) else widget.text()
                    if not widget.isVisible() or not label:
                        continue
                    padding = 34 if isinstance(widget, QComboBox) else 12
                    text_width = widget.fontMetrics().horizontalAdvance(label)
                    if text_width + padding > widget.contentsRect().width():
                        overflow.append((widget.objectName() or type(widget).__name__, label, widget.width(), text_width))
            if overflow:
                raise AssertionError(f"{width}x{height} text overflow: {overflow}")

            for field in (window.position_edit, window.in_edit, window.out_edit):
                if field.fontMetrics().horizontalAdvance(field.text()) + 16 > field.contentsRect().width():
                    raise AssertionError(f"time field clips text: {field.objectName()} {field.geometry()}")
                ancestor = field.parentWidget()
                while ancestor is not None and ancestor is not window:
                    top_left = field.mapTo(ancestor, QPoint(0, 0))
                    bounds = QRect(top_left, field.size())
                    if not ancestor.rect().contains(bounds):
                        raise AssertionError(f"time field escapes ancestor {ancestor.objectName() or type(ancestor).__name__}: {bounds} in {ancestor.rect()}")
                    ancestor = ancestor.parentWidget()

            if window.video_surface.parentWidget() is None:
                raise AssertionError("preview has no QWidget parent")
            for ancestor in (window.video_surface.parentWidget(), window.video_surface.parentWidget().parentWidget()):
                if ancestor is None:
                    continue
                top_left = window.video_surface.mapTo(ancestor, QPoint(0, 0))
                bounds = QRect(top_left, window.video_surface.size())
                if not ancestor.rect().contains(bounds):
                    raise AssertionError(f"preview escapes ancestor {ancestor.objectName() or type(ancestor).__name__}: {bounds} in {ancestor.rect()}")

            cards = [child for child in window.splitter.widget(0).findChildren(type(window.video_surface.parentWidget())) if child.objectName() == "card"]
            for first, second in zip(cards, cards[1:]):
                if first.geometry().intersects(second.geometry()):
                    raise AssertionError(f"left-pane cards overlap: {first.geometry()} and {second.geometry()}")
            viewer_card = window.video_surface.parentWidget()
            timeline_card = window.timeline.parentWidget()
            transport_card = window.jump_back_button.parentWidget().parentWidget()
            if not (viewer_card.geometry().bottom() < timeline_card.geometry().top() < transport_card.geometry().top()):
                raise AssertionError(
                    f"left-pane order is not preview -> timeline -> transport: "
                    f"{viewer_card.geometry()}, {timeline_card.geometry()}, {transport_card.geometry()}"
                )

            if not window.seek_slider.isVisible() or window.seek_slider.width() < 200:
                raise AssertionError(f"video seeker bar not properly sized: {window.seek_slider.geometry()}")

            for left, right in (
                (window.jump_back_button, window.jump_forward_button),
                (window.jump_10_back_button, window.jump_10_forward_button),
                (window.jump_20_back_button, window.jump_20_forward_button),
                (window.jump_minute_back_button, window.jump_minute_forward_button),
            ):
                if left.width() != right.width() or left.height() != right.height() or left.y() != right.y() or left.x() >= right.x():
                    raise AssertionError(f"seek pair misaligned: {left.geometry()} / {right.geometry()}")

            screenshot = OUTPUT / f"premium_ui{suffix}_{width}x{height}.png" if suffix else OUTPUT / f"premium_ui_{width}x{height}.png"
            if not window.grab().save(str(screenshot)):
                raise RuntimeError(f"Could not save {screenshot}")
            print(
                f"{width}x{height}{suffix}: outer={actual.width()}x{actual.height()} "
                f"sidebar={window.splitter.widget(1).width()} preview={window.video_surface.width()}x{window.video_surface.height()} "
                f"seeker={window.seek_slider.width()}x{window.seek_slider.height()} "
                f"transport={transport_card.height()} timeline={window.timeline.width()}x{window.timeline.height()} "
                f"text_overflow=0 screenshot={screenshot.resolve()}"
            )

        for width, height in ((1120, 700), (1280, 800), (1920, 1080)):
            check_size(width, height, capture_prefix)

        window.source_field.setText(r"C:\captures\2026\very-long-session-name-with-camera-and-microphone-take-014-final.mp4")
        window.source_field.setToolTip(window.source_field.text())
        window._metadata_full_text = "H.264 + AAC   •   3840×2160   •   59.940 fps   •   01:42:18.250   •   camera-main-long-metadata   •   studio-multicam-recording   •   HDR10+   •   48 kHz stereo"
        window._update_metadata_label()
        window.metadata_label.setToolTip(window._metadata_full_text)
        long_duration = 6138.25
        window.timeline.set_media_duration(long_duration, 24.5)
        if window.timeline.visible_range() != (0.0, long_duration):
            raise AssertionError(f"timeline did not default to full media duration: {window.timeline.visible_range()}")
        if abs(window.timeline._time_for_x(window.timeline.width()) - long_duration) > 0.001:
            raise AssertionError("timeline right edge does not map to the end of the media")
        window.timeline.set_ranges((TimeRange(4.0, 11.5), TimeRange(36.0, 42.25)), True, 0)
        window.timeline.set_markers(4.0, 11.5)
        window.timeline.set_suggestions((18.0, 52.0, 81.0), (TimeRange(62.0, 64.0),))
        thumb = Path(isolated) / "thumb.png"
        waveform = Path(isolated) / "waveform.png"
        thumb_image = QImage(720, 90, QImage.Format.Format_RGB32)
        thumb_image.fill(QColor("#1b304a"))
        thumb_painter = QPainter(thumb_image)
        thumb_painter.fillRect(0, 20, 720, 42, QColor("#3d78a8"))
        thumb_painter.end()
        thumb_image.save(str(thumb))
        waveform_image = QImage(720, 36, QImage.Format.Format_RGB32)
        waveform_image.fill(QColor("#152b35"))
        waveform_painter = QPainter(waveform_image)
        waveform_painter.setPen(QColor("#4ad0b0"))
        for x in range(0, 720, 8):
            waveform_painter.drawLine(x, 18, x, 8 + ((x * 13) % 20))
        waveform_painter.end()
        waveform_image.save(str(waveform))
        window.timeline.set_assets(str(thumb), str(waveform), 0.0, long_duration)
        window.stream_note.setText("All streams preserved")
        window.stream_table.setRowCount(4)
        for row, values in enumerate((("Video", "H264", "und", "Preserve"), ("Audio", "AAC", "eng", "Preserve"), ("Audio", "AAC", "spa", "Preserve"), ("Subtitle", "ASS", "eng", "Preserve"))):
            for column, value in enumerate(values):
                window.stream_table.setItem(row, column, QTableWidgetItem(value))
        window.resize(1280, 800)
        app.processEvents()
        window.splitter.setSizes([580, max(350, window.splitter.width() - 580)])
        app.processEvents()
        if "…" not in window.metadata_label.text() or window.metadata_label.toolTip() != window._metadata_full_text:
            raise AssertionError(f"narrow metadata was not elided with tooltip: {window.metadata_label.text()!r}")
        narrow = OUTPUT / f"premium_ui{capture_prefix}_metadata_narrow_1280x800.png"
        window.grab().save(str(narrow))
        window.splitter.setSizes([max(0, window.splitter.width() - 350), 350])
        app.processEvents()
        check_size(1280, 800, f"{capture_prefix}_populated", populated=True)

        window.close()
        app.processEvents()


if __name__ == "__main__":
    main()
