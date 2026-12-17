from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import QEvent, QPointF, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QStatusBar,
    QStyle,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from embedded_player import EmbeddedPlayerError, LibVLCPlayer
from premium_jobs import JobController
from premium_state import EditDecisionList, ExportJobSnapshot, ExportSettings, ProjectState
from premium_timeline import PremiumTimeline
from video_engine import (
    FFmpegTools,
    MediaInfo,
    TimeRange,
    VideoEngineError,
    available_hardware_encoders,
    build_export_plan,
    format_time,
    parse_timecode,
    planned_output_duration,
    total_duration,
)


APP_NAME = "VideoCut Joiner Premium"
APP_VERSION = "2.2"
UI_LAYOUT_VERSION = 3
SEEK_STEP_SECONDS = 5.0
APP_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
CONFIG_DIR = Path.home() / ".videocut_joiner_premium"
RECOVERY_FILE = CONFIG_DIR / "recovery.vcj.json"
RECOVERY_HISTORY_FILE = CONFIG_DIR / "recovery_history.json"
MAX_RECOVERY_PROJECTS = 3


STYLE = """
QMainWindow, QWidget { background: #080d15; color: #eef3fa; font-family: 'Segoe UI'; font-size: 10pt; }
QLabel { background: transparent; }
QWidget#transportDeck { background: transparent; }
QCheckBox { background: transparent; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #52627a; border-radius: 3px; background: #0b121d; }
QCheckBox::indicator:checked { background: #5b8cff; border-color: #82a9ff; }
QFrame#card { background: #111925; border: 1px solid #202d3e; border-radius: 10px; }
QFrame#toolbar { background: #0d141f; border-bottom: 1px solid #202d3e; }
QFrame#videoSurface { background: #020407; border: 1px solid #26364b; border-radius: 10px; }
QLabel#muted { color: #8999ae; }
QLabel#eyebrow { color: #73849a; font-size: 8pt; font-weight: 700; }
QLabel#seekerBadge { background: #132238; border: 1px solid #2f4d74; border-radius: 6px; padding: 3px 8px; color: #8eb7ff; font-size: 8pt; font-weight: 700; }
QLabel#title { font-size: 14pt; font-weight: 700; }
QLabel#sectionTitle { font-size: 11pt; font-weight: 700; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: #0b121d; border: 1px solid #2a394e; border-radius: 7px; padding: 5px 8px; selection-background-color: #416fdc; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border: 1px solid #6594ff; }
QPushButton, QToolButton { background: #192537; border: 1px solid #2a3a51; border-radius: 7px; padding: 4px 7px; color: #e8eef7; }
QPushButton:hover, QToolButton:hover { background: #22324a; border-color: #3b5270; }
QPushButton:pressed, QToolButton:pressed { background: #2a3d59; }
QPushButton:disabled, QToolButton:disabled { color: #647389; background: #121a26; border-color: #1c2736; }
QPushButton#primary { background: #5b8cff; border-color: #6b98ff; color: #07101e; font-weight: 700; }
QPushButton#primary:hover { background: #74a0ff; }
QPushButton#inButton { background: #136348; border-color: #268565; color: #d9fff2; font-weight: 700; padding: 6px 8px; }
QPushButton#inButton:hover { background: #187a59; border-color: #31a07b; }
QPushButton#outButton { background: #765817; border-color: #a07c2b; color: #fff4ca; font-weight: 700; padding: 6px 8px; }
QPushButton#outButton:hover { background: #8e6b1d; border-color: #bd9436; }
QPushButton#step5Button, QToolButton#step5Button { background: #1f3047; border-color: #38557a; color: #f0f6ff; font-weight: 700; }
QPushButton#step5Button:hover, QToolButton#step5Button:hover { background: #283e5c; border-color: #4d73a3; }
QPushButton#seekerButton { background: #192638; border-color: #2d425e; color: #dce8fa; font-weight: 700; padding: 3px 6px; }
QPushButton#seekerButton:hover { background: #23354f; border-color: #416188; }
QToolButton#recoveryButton { min-width: 30px; max-width: 30px; min-height: 30px; max-height: 30px; padding: 0; border-radius: 15px; background: #20334b; border-color: #38557a; color: #dce8fa; font-weight: 700; }
QToolButton#recoveryButton:hover { background: #2a4261; border-color: #4d73a3; }
QPushButton#danger { background: #3a202a; border-color: #65323f; color: #ffb3bd; }
QPushButton#danger:hover { background: #4b2835; border-color: #7d3e4e; }
QPushButton#segment { background: #0d1521; color: #93a2b7; border-radius: 6px; padding: 5px 8px; }
QPushButton#segment:checked { background: #294a7d; color: white; border-color: #4774b7; font-weight: 700; }
QTableWidget { background: #0b121c; border: 1px solid #26364a; border-radius: 7px; gridline-color: #1d2938; selection-background-color: #2d4f82; }
QHeaderView::section { background: #172235; color: #9aabc0; border: 0; padding: 6px; font-weight: 700; }
QSlider::groove:horizontal { height: 6px; background: #1c293b; border: 1px solid #293b52; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #5b8cff; border-radius: 3px; }
QSlider::handle:horizontal { width: 14px; margin: -5px 0; border-radius: 7px; background: #f4f7fb; border: 2px solid #82a9ff; }
QSlider::groove:vertical { width: 6px; background: #26364a; border-radius: 3px; }
QSlider::sub-page:vertical { background: #26364a; border-radius: 3px; }
QSlider::add-page:vertical { background: #5b8cff; border-radius: 3px; }
QSlider::handle:vertical { height: 14px; margin: 0 -5px; border-radius: 7px; background: #f4f7fb; border: 2px solid #82a9ff; }
QProgressBar { background: #111a28; border: 1px solid #26364a; border-radius: 6px; text-align: center; min-height: 14px; }
QProgressBar::chunk { background: #5b8cff; border-radius: 5px; }
QSplitter::handle { background: #0a1019; width: 7px; }
QSplitter::handle:vertical { background: #1a2636; height: 6px; border-radius: 3px; }
QSplitter::handle:vertical:hover { background: #365072; }
QDialog { background: #080d15; color: #eef3fa; }
QScrollArea { background: transparent; border: none; }
QWidget#dialogScrollBody, QWidget#transparentPanel { background: transparent; }
QFrame#subtleDivider { background: #202d3e; max-height: 1px; border: none; }
QPushButton#subtleToggle { background: #141f2f; border: 1px solid #283a52; color: #b7cae4; font-size: 9pt; padding: 3px 9px; }
QPushButton#subtleToggle:hover { background: #1c2c42; border-color: #3d587c; color: #eef3fa; }
QPushButton#subtleToggle:checked { background: #1d3252; border-color: #4a72ad; color: #eef3fa; }
QTextBrowser { background: #0b121c; border: 1px solid #26364a; border-radius: 7px; padding: 4px 6px; color: #dce6f4; selection-background-color: #416fdc; }
QScrollBar:vertical { background: #0b121c; width: 10px; margin: 2px 0; border-radius: 5px; }
QScrollBar::handle:vertical { background: #26374e; min-height: 24px; border-radius: 5px; }
QScrollBar::handle:vertical:hover { background: #3a5273; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; height: 0px; }
QScrollBar:horizontal { background: #0b121c; height: 10px; margin: 0 2px; border-radius: 5px; }
QScrollBar::handle:horizontal { background: #26374e; min-width: 24px; border-radius: 5px; }
QScrollBar::handle:horizontal:hover { background: #3a5273; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal, QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: none; width: 0px; }
QStatusBar { background: #0b111b; border-top: 1px solid #202d3e; color: #94a5ba; }
QToolTip { background: #172132; color: #f5f8fc; border: 1px solid #354761; padding: 5px; }

/* ---- Right Inspector Sidebar (scoped) ---- */
QFrame#sidebarRangesCard { background: #111926; border: 1px solid #223146; border-radius: 10px; }
QFrame#sidebarMutedCard { background: #0c131e; border: 1px solid #1a2638; border-radius: 8px; }
QFrame#sidebarExportCard { background: #101824; border: 1px solid #202e42; border-radius: 10px; }
QFrame#cutModeBar { background: #0b121d; border: 1px solid #1b283b; border-radius: 7px; }
QFrame#cutModePill { background: #080d16; border: 1px solid #1a2739; border-radius: 6px; }
QLabel#sidebarTitle { color: #eef4fc; font-size: 10.5pt; font-weight: 700; }
QLabel#rangeSummaryBadge { background: #0b121d; border: 1px solid #1d2b40; border-radius: 6px; padding: 2px 7px; color: #8fa4be; font-size: 8pt; font-weight: 600; }
QLabel#cutModeHint { color: #7a8ea8; font-size: 8.5pt; }
QLabel#selectionHint { color: #6e839e; font-size: 8pt; }
QLabel#sidebarSubEyebrow { color: #6c809a; font-size: 7.5pt; font-weight: 700; }
QLabel#sidebarFieldLabel { color: #8397b0; font-size: 8.5pt; }
QLabel#streamSummary { color: #7488a2; font-size: 8.5pt; }
QPushButton#cutModeKeep, QPushButton#cutModeRemove { background: transparent; border: 1px solid transparent; border-radius: 5px; padding: 2px 10px; color: #7e92ac; font-size: 8.5pt; font-weight: 600; }
QPushButton#cutModeKeep:hover, QPushButton#cutModeRemove:hover { color: #cfdcf0; background: #121d2e; }
QPushButton#cutModeKeep:checked { background: #163d35; border-color: #276e5e; color: #c8fae9; font-weight: 700; }
QPushButton#cutModeRemove:checked { background: #421f2c; border-color: #74364a; color: #ffd0d7; font-weight: 700; }
QPushButton#cutModeKeep:disabled, QPushButton#cutModeRemove:disabled { color: #536378; background: transparent; border-color: transparent; }
QPushButton#cutModeKeep:checked:disabled { background: #122926; border-color: #1f443d; color: #7da69a; }
QPushButton#cutModeRemove:checked:disabled { background: #2c1820; border-color: #492531; color: #9c717a; }
QTableWidget#rangesTable { background: #0a101a; alternate-background-color: #0e1624; border: 1px solid #1d2b3e; border-radius: 7px; gridline-color: transparent; selection-background-color: #203f6c; selection-color: #f4f8ff; outline: 0; }
QTableWidget#rangesTable::item { padding: 1px 4px; border-bottom: 1px solid #131e2e; }
QTableWidget#rangesTable::item:hover { background: #142235; }
QTableWidget#rangesTable::item:selected { background: #203f6c; color: #f6f9ff; border-bottom: 1px solid #2c548c; }
QTableWidget#rangesTable QHeaderView::section { background: #121c2c; color: #7c91ab; border: 0; border-bottom: 1px solid #1e2d42; padding: 3px 4px; font-size: 8pt; font-weight: 700; }
QTableWidget#streamsTable { background: #090f18; alternate-background-color: #0c1420; border: 1px solid #192536; border-radius: 6px; gridline-color: transparent; outline: 0; font-size: 8.5pt; color: #9ab0c8; }
QTableWidget#streamsTable::item { padding: 1px 4px; border-bottom: 1px solid #121c2a; }
QTableWidget#streamsTable QHeaderView::section { background: #101927; color: #6e829c; border: 0; border-bottom: 1px solid #1b283b; padding: 2px 4px; font-size: 7.5pt; font-weight: 700; }
QTableWidget#rangesTable QScrollBar:vertical, QTableWidget#streamsTable QScrollBar:vertical { background: #0a101a; width: 7px; margin: 2px 1px; border-radius: 3px; }
QTableWidget#rangesTable QScrollBar::handle:vertical, QTableWidget#streamsTable QScrollBar::handle:vertical { background: #233349; min-height: 22px; border-radius: 3px; }
QTableWidget#rangesTable QScrollBar::handle:vertical:hover, QTableWidget#streamsTable QScrollBar::handle:vertical:hover { background: #364e6e; }
QPushButton#compactAction { background: #131d2c; border: 1px solid #223146; border-radius: 6px; padding: 2px 8px; color: #b7c9df; font-size: 8.5pt; }
QPushButton#compactAction:hover { background: #1b2a40; border-color: #344b69; color: #edf3fb; }
QPushButton#compactAction:pressed { background: #22344f; }
QPushButton#compactAction:disabled { background: #0e1520; border-color: #182231; color: #516176; }
QPushButton#compactDanger { background: #2e1922; border: 1px solid #572b38; border-radius: 6px; padding: 2px 8px; color: #f4a8b3; font-size: 8.5pt; }
QPushButton#compactDanger:hover { background: #3f212d; border-color: #75394a; color: #ffd1d8; }
QPushButton#compactDanger:pressed { background: #4d2837; }
QPushButton#compactDanger:disabled { background: #0e1520; border-color: #182231; color: #516176; }
QPushButton#disclosureHeader { background: transparent; border: none; border-radius: 5px; padding: 2px 9px; color: #8fa3bd; font-size: 8.5pt; font-weight: 700; text-align: left; }
QPushButton#disclosureHeader:hover { color: #d5e2f3; background: #142033; }
QPushButton#miniToggle { background: #0d1522; border: 1px solid #1e2c40; border-radius: 5px; padding: 1px 8px; color: #7e93ad; font-size: 8pt; font-weight: 600; }
QPushButton#miniToggle:hover { background: #152236; border-color: #314866; color: #cedcf0; }
QPushButton#miniToggle:checked { background: #172840; border-color: #375782; color: #d9e7fa; }
QComboBox#sidebarCombo { background: #0a111c; border: 1px solid #233348; border-radius: 6px; padding: 2px 8px; color: #dce7f5; font-size: 9pt; }
QComboBox#sidebarCombo:hover { border-color: #344b69; }
QComboBox#sidebarCombo:focus { border-color: #5b8cff; }
QComboBox#sidebarCombo:disabled { background: #0c121c; border-color: #182230; color: #5c6c82; }
QLineEdit#sidebarInput { background: #0a111c; border: 1px solid #233348; border-radius: 6px; padding: 2px 7px; color: #dce7f5; font-size: 9pt; selection-background-color: #416fdc; }
QLineEdit#sidebarInput:focus { border-color: #5b8cff; }
QLineEdit#sidebarInput:disabled { background: #0c121c; border-color: #182230; color: #5c6c82; }
QCheckBox#sidebarCheck { color: #8da2bc; font-size: 8.5pt; spacing: 6px; }
QCheckBox#sidebarCheck:disabled { color: #536378; }
QFrame#planBox { background: #0a101a; border: 1px solid #182334; border-radius: 6px; }
QLabel#planSummary { color: #8499b3; font-size: 8pt; }
QLabel#planWarning { color: #cda667; font-size: 8pt; }
QLabel#exportDetailNote { color: #7387a0; font-size: 8pt; }
QProgressBar#exportProgressBar { background: #0c1421; border: 1px solid #24364e; border-radius: 6px; text-align: center; color: #e8f0fc; font-size: 8.5pt; font-weight: 700; }
QProgressBar#exportProgressBar::chunk { background: #5b8cff; border-radius: 5px; }
"""


class VideoSurface(QFrame):
    clicked = Signal()
    stepSeekRequested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def mousePressEvent(self, event) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Left:
            self.stepSeekRequested.emit(-SEEK_STEP_SECONDS)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            self.stepSeekRequested.emit(SEEK_STEP_SECONDS)
            event.accept()
            return
        super().keyPressEvent(event)


class SmoothSeekSlider(QSlider):
    """Interactive video seeker bar with click-to-seek, cut-range highlights, and hover timecode."""

    seekFractionRequested = Signal(float)
    stepSeekRequested = Signal(float)

    def __init__(self, orientation: Qt.Orientation = Qt.Orientation.Horizontal, parent: QWidget | None = None) -> None:
        super().__init__(orientation, parent)
        self.setRange(0, 10000)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMinimumHeight(24)
        self.duration: float = 0.0
        self.in_point: float = 0.0
        self.out_point: float = 0.0
        self.ranges: tuple[TimeRange, ...] = ()
        self.remove_marked: bool = False
        self._dragging: bool = False

    @property
    def is_dragging(self) -> bool:
        return self._dragging

    def set_overlay_state(
        self,
        duration: float,
        ranges: tuple[TimeRange, ...],
        remove_marked: bool,
        in_point: float,
        out_point: float,
    ) -> None:
        self.duration = max(0.0, float(duration))
        self.ranges = tuple(ranges)
        self.remove_marked = bool(remove_marked)
        self.in_point = max(0.0, float(in_point))
        self.out_point = max(0.0, float(out_point))
        self.update()

    def _fraction_for_x(self, x: float) -> float:
        pad = 8.0
        usable = max(1.0, float(self.width()) - pad * 2.0)
        return min(1.0, max(0.0, (float(x) - pad) / usable))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._dragging = True
            fraction = self._fraction_for_x(event.position().x())
            self.setValue(int(round(fraction * self.maximum())))
            self.seekFractionRequested.emit(fraction)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        fraction = self._fraction_for_x(event.position().x())
        if self.duration > 0:
            hover_time = format_time(fraction * self.duration)
            QToolTip.showText(event.globalPosition().toPoint(), f"{hover_time}  (←/→ 5s step)", self)
        if self._dragging and self.isEnabled():
            self.setValue(int(round(fraction * self.maximum())))
            self.seekFractionRequested.emit(fraction)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            fraction = self._fraction_for_x(event.position().x())
            self.setValue(int(round(fraction * self.maximum())))
            self.seekFractionRequested.emit(fraction)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Left:
            self.stepSeekRequested.emit(-SEEK_STEP_SECONDS)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            self.stepSeekRequested.emit(SEEK_STEP_SECONDS)
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.duration <= 0 or not self.ranges:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pad = 8.0
        usable = max(1.0, float(self.width()) - pad * 2.0)
        groove_y = self.height() / 2.0 - 2.0
        color = QColor("#ef5d73") if self.remove_marked else QColor("#35d4a0")
        color.setAlpha(175)
        for item in self.ranges:
            x1 = pad + min(1.0, max(0.0, item.start / self.duration)) * usable
            x2 = pad + min(1.0, max(0.0, item.end / self.duration)) * usable
            painter.fillRect(QRectF(x1, groove_y, max(2.0, x2 - x1), 4.0), color)
        painter.end()


class ElidedLabel(QLabel):
    def __init__(self, text: str = "", parent: QWidget | None = None, elide_mode: Qt.TextElideMode = Qt.TextElideMode.ElideMiddle) -> None:
        super().__init__(parent)
        self._elide_mode = elide_mode
        self.full_text = text
        self.setToolTip(text)
        self._update_elision()

    def setFullText(self, text: str) -> None:
        self.full_text = text
        self.setToolTip(text)
        self._update_elision()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_elision()

    def _update_elision(self) -> None:
        if not self.full_text:
            super().setText("")
            return
        width = max(0, self.contentsRect().width())
        if width < 24:
            super().setText(self.full_text)
            return
        super().setText(QFontMetrics(self.font()).elidedText(self.full_text, self._elide_mode, width))


class AutoElidedLabel(ElidedLabel):
    """Elided label whose setText() updates the elided source text and tooltip automatically."""

    def setText(self, text: str) -> None:
        self.setFullText(text)


def card(parent: QWidget | None = None) -> QFrame:
    frame = QFrame(parent)
    frame.setObjectName("card")
    return frame


class PremiumMainWindow(QMainWindow):
    def __init__(self, tools: FFmpegTools | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.setMinimumSize(1120, 700)
        self.resize(1500, 920)
        icon = APP_DIR / "assets" / "video_cut_joiner.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.tools = tools or FFmpegTools.resolve(APP_DIR)
        self.jobs = JobController(self.tools, self)
        self.settings = QSettings("VideoCutJoiner", "Premium")
        self.project = ProjectState()
        self.pending_project: ProjectState | None = None
        self.project_path: Path | None = None
        self.media: MediaInfo | None = None
        self.keyframes: list[float] = []
        self.player: LibVLCPlayer | None = None
        self.player_error = ""
        self.mark_in_active = False
        self.in_point = 0.0
        self.out_point = 0.0
        self.current_position = 0.0
        self._visual_position = 0.0
        self._last_seek_wallclock = 0.0
        self._last_player_seek_wallclock = 0.0
        self._last_key_event_wallclock = 0.0
        self._last_qt_key_wallclock = 0.0
        self._win_key_down_since: dict[int, float] = {}
        self._win_key_last_step: dict[int, float] = {}
        self.selected_range = -1
        self.scene_markers: list[float] = []
        self.black_ranges: list[TimeRange] = []
        self.undo_stack: list[tuple[EditDecisionList, dict]] = []
        self.redo_stack: list[tuple[EditDecisionList, dict]] = []
        self._clip_preview_end: float | None = None
        self._loading_token = 0
        self._keyframe_token = 0
        self._asset_token = 0
        self._frame_token = 0
        self._preview_token = 0
        self._suggestion_token = 0
        self._keyword_token = 0
        self._keyword_dialog = None
        self._batch_token = 0
        self._batch_dialog = None
        self._closing = False
        self._metadata_full_text = "No source loaded"
        self._play_button_playing: bool | None = None

        self.setStyleSheet(STYLE)
        self._build_ui()
        self._connect_jobs()
        self._bind_shortcuts()
        self._restore_ui_settings()

        self.installEventFilter(self)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(40)
        self.poll_timer.timeout.connect(self._poll_player)
        self.poll_timer.start()

        self._smooth_seek_timer = QTimer(self)
        self._smooth_seek_timer.setInterval(16)
        self._smooth_seek_timer.timeout.connect(self._tick_smooth_seek)

        self._player_seek_timer = QTimer(self)
        self._player_seek_timer.setSingleShot(True)
        self._player_seek_timer.setInterval(40)
        self._player_seek_timer.timeout.connect(self._commit_player_seek)

        self.asset_timer = QTimer(self)
        self.asset_timer.setSingleShot(True)
        self.asset_timer.setInterval(260)
        self.asset_timer.timeout.connect(self._request_timeline_assets)

        self.autosave_timer = QTimer(self)
        self.autosave_timer.setSingleShot(True)
        self.autosave_timer.setInterval(700)
        self.autosave_timer.timeout.connect(self._write_recovery)

        self.video_surface.setFocus()
        QTimer.singleShot(60, self._initialize_player)

    # ------------------------------- UI ---------------------------------

    def _build_ui(self) -> None:
        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.setCentralWidget(central)

        toolbar = QFrame()
        toolbar.setObjectName("toolbar")
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(14, 7, 14, 7)
        toolbar_layout.setSpacing(8)
        brand = QVBoxLayout()
        brand.setSpacing(0)
        title = QLabel("VideoCut Joiner")
        title.setObjectName("title")
        brand.addWidget(title)
        toolbar_layout.addLayout(brand)
        toolbar_layout.addSpacing(8)

        self.source_field = QLineEdit()
        self.source_field.setReadOnly(True)
        self.source_field.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.source_field.setPlaceholderText("Drop a recording here or open a video")
        toolbar_layout.addWidget(self.source_field, 1)

        self.open_button = QPushButton("Open video")
        self.open_button.setObjectName("primary")
        self.open_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.open_button.setToolTip("Open a video file (Ctrl+O)")
        self.open_button.clicked.connect(self.open_video)
        toolbar_layout.addWidget(self.open_button)
        self.load_project_button = QPushButton("Load project")
        self.load_project_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.load_project_button.setToolTip("Load a saved .vcj.json cut project")
        self.load_project_button.clicked.connect(self.load_project)
        toolbar_layout.addWidget(self.load_project_button)
        self.save_project_button = QPushButton("Save project")
        self.save_project_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.save_project_button.setToolTip("Save current cut project (Ctrl+S)")
        self.save_project_button.clicked.connect(self.save_project)
        toolbar_layout.addWidget(self.save_project_button)

        self.keywords_button = QPushButton("Keywords")
        self.keywords_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.keywords_button.setToolTip("Auto-find fixed English keywords & cut full sentences (Ctrl+K)")
        self.keywords_button.clicked.connect(self.open_keyword_finder)
        toolbar_layout.addWidget(self.keywords_button)

        self.cut_silence_button = QPushButton("Cut Silence")
        self.cut_silence_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cut_silence_button.setToolTip("Automatically keep active speech and remove silent dead air (offline Silero VAD)")
        self.cut_silence_button.clicked.connect(self.run_cut_silence)
        toolbar_layout.addWidget(self.cut_silence_button)

        self.batch_button = QPushButton("Batch")
        self.batch_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.batch_button.setToolTip("Drop or queue multiple videos to create .vcj.json projects + trimmed video exports (Ctrl+Shift+K)")
        self.batch_button.clicked.connect(lambda: self.open_batch_processor())
        toolbar_layout.addWidget(self.batch_button)

        self.recovery_button = QToolButton()
        self.recovery_button.setObjectName("recoveryButton")
        self.recovery_button.setText("R")
        self.recovery_button.setFixedSize(30, 30)
        self.recovery_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.recovery_button.setToolTip("Recover one of the last 3 edited videos")
        self.recovery_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.recovery_menu = QMenu(self.recovery_button)
        self.recovery_menu.aboutToShow.connect(self._populate_recovery_menu)
        self.recovery_button.setMenu(self.recovery_menu)
        toolbar_layout.addWidget(self.recovery_button)
        root.addWidget(toolbar)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(10, 9, 10, 8)
        content_layout.setSpacing(8)
        root.addWidget(content, 1)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.splitterMoved.connect(lambda *_args: self._update_metadata_label())
        content_layout.addWidget(self.splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 5, 0)
        left_layout.setSpacing(6)
        left.setMinimumWidth(0)
        self.splitter.addWidget(left)

        viewer_card = card()
        viewer_layout = QVBoxLayout(viewer_card)
        viewer_layout.setContentsMargins(7, 7, 7, 6)
        viewer_layout.setSpacing(5)
        self.video_surface = VideoSurface()
        self.video_surface.setObjectName("videoSurface")
        self.video_surface.setMinimumHeight(0)
        video_layout = QVBoxLayout(self.video_surface)
        video_layout.setContentsMargins(0, 0, 0, 0)
        self.video_placeholder = QLabel("DROP A VIDEO HERE\n\nor choose Open video")
        self.video_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_placeholder.setObjectName("muted")
        video_layout.addWidget(self.video_placeholder, 1)
        self.video_surface.clicked.connect(self.toggle_playback)
        self.video_surface.stepSeekRequested.connect(self.keyboard_seek)
        viewer_layout.addWidget(self.video_surface, 1)

        # Dedicated Video Seeker Bar with 5s rapid smooth step controls
        seeker_row = QHBoxLayout()
        seeker_row.setContentsMargins(0, 1, 0, 0)
        seeker_row.setSpacing(6)
        self.seeker_back_button = QPushButton("‹ 5s")
        self.seeker_back_button.setObjectName("seekerButton")
        self.seeker_back_button.setFixedSize(50, 24)
        self.seeker_back_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.seeker_back_button.setToolTip("Rapid smooth seek back 5 seconds (Left Arrow)")
        self.seeker_back_button.clicked.connect(lambda: self.keyboard_seek(-SEEK_STEP_SECONDS))
        seeker_row.addWidget(self.seeker_back_button)

        self.seek_slider = SmoothSeekSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setToolTip(
            "Video Seeker: Click or drag to scrub smoothly • Use Left / Right arrow keys for rapid 5-second steps"
        )
        self.seek_slider.seekFractionRequested.connect(self._seeker_fraction_requested)
        self.seek_slider.stepSeekRequested.connect(self.keyboard_seek)
        seeker_row.addWidget(self.seek_slider, 1)

        self.seeker_forward_button = QPushButton("5s ›")
        self.seeker_forward_button.setObjectName("seekerButton")
        self.seeker_forward_button.setFixedSize(50, 24)
        self.seeker_forward_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.seeker_forward_button.setToolTip("Rapid smooth seek forward 5 seconds (Right Arrow)")
        self.seeker_forward_button.clicked.connect(lambda: self.keyboard_seek(SEEK_STEP_SECONDS))
        seeker_row.addWidget(self.seeker_forward_button)

        self.seeker_badge = QLabel("Left/Right: 5s Seek")
        self.seeker_badge.setObjectName("seekerBadge")
        self.seeker_badge.setFixedHeight(24)
        self.seeker_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.seeker_badge.setToolTip(
            "Press or hold the keyboard Left / Right arrow buttons to rapidly move playback in 5-second steps with smooth transition"
        )
        seeker_row.addWidget(self.seeker_badge)
        viewer_layout.addLayout(seeker_row)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(1, 0, 1, 0)
        self.metadata_label = ElidedLabel("No source loaded")
        self.metadata_label.setObjectName("muted")
        self.metadata_label.setMinimumWidth(0)
        self.metadata_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        meta_row.addWidget(self.metadata_label, 1)
        self.position_label = QLabel("00:00:00.000")
        self.position_label.setStyleSheet("font-family: Consolas; font-size: 10.5pt; font-weight: 700; color: #dce8fa;")
        meta_row.addWidget(self.position_label)
        self.duration_label = QLabel("/ 00:00:00.000")
        self.duration_label.setStyleSheet("font-family: Consolas; font-size: 9.5pt; color: #8999ae;")
        meta_row.addWidget(self.duration_label)
        viewer_layout.addLayout(meta_row)
        left_layout.addWidget(viewer_card, 1)

        transport = card()
        transport.setMaximumHeight(168)
        transport_layout = QGridLayout(transport)
        transport_layout.setContentsMargins(10, 6, 10, 6)
        transport_layout.setHorizontalSpacing(8)
        transport_layout.setVerticalSpacing(4)
        transport_layout.setColumnMinimumWidth(0, 178)
        transport_layout.setColumnStretch(1, 1)
        transport_layout.setColumnMinimumWidth(2, 172)

        # Left deck: Position, Rate, Auto-add, and unclipped Volume slider + readout
        left_controls = QWidget()
        left_controls.setObjectName("transportDeck")
        left_controls.setFixedWidth(180)
        left_controls_layout = QGridLayout(left_controls)
        left_controls_layout.setContentsMargins(0, 0, 0, 0)
        left_controls_layout.setHorizontalSpacing(8)
        left_controls_layout.setVerticalSpacing(4)
        left_controls_layout.setColumnMinimumWidth(0, 132)
        left_controls_layout.setColumnMinimumWidth(1, 40)

        position_title = QLabel("POSITION")
        position_title.setObjectName("eyebrow")
        left_controls_layout.addWidget(position_title, 0, 0)
        volume_title = QLabel("VOL")
        volume_title.setObjectName("eyebrow")
        volume_title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        left_controls_layout.addWidget(volume_title, 0, 1)

        self.position_edit = QLineEdit("00:00:00.000")
        self.position_edit.setFixedWidth(132)
        self.position_edit.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.position_edit.setToolTip("Current playhead timecode — press Enter to jump to timestamp")
        self.position_edit.returnPressed.connect(self._position_entry_commit)
        left_controls_layout.addWidget(self.position_edit, 1, 0)

        self.volume_slider = QSlider(Qt.Orientation.Vertical)
        self.volume_slider.setRange(0, 125)
        self.volume_slider.setValue(80)
        self.volume_slider.setMinimumHeight(58)
        self.volume_slider.setMaximumHeight(72)
        self.volume_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.volume_slider.setToolTip("Playback volume (0% – 125%)")
        self.volume_slider.valueChanged.connect(self._volume_changed)
        left_controls_layout.addWidget(self.volume_slider, 1, 1, 2, 1, Qt.AlignmentFlag.AlignHCenter)

        rate_row = QHBoxLayout()
        rate_row.setContentsMargins(0, 0, 0, 0)
        rate_row.setSpacing(6)
        rate_label = QLabel("RATE")
        rate_label.setObjectName("eyebrow")
        rate_row.addWidget(rate_label)
        self.rate_combo = QComboBox()
        self.rate_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.rate_combo.setToolTip("Playback speed multiplier")
        for label, value in (("0.5×", 0.5), ("1×", 1.0), ("1.5×", 1.5), ("2×", 2.0), ("3×", 3.0)):
            self.rate_combo.addItem(label, value)
        self.rate_combo.setCurrentIndex(1)
        self.rate_combo.currentIndexChanged.connect(self._rate_changed)
        rate_row.addWidget(self.rate_combo, 1)
        left_controls_layout.addLayout(rate_row, 2, 0)

        self.auto_add_checkbox = QCheckBox("Auto-add")
        self.auto_add_checkbox.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.auto_add_checkbox.setToolTip("Automatically add the marked range when Set Out or Down Arrow is pressed")
        self.auto_add_checkbox.setChecked(True)
        left_controls_layout.addWidget(self.auto_add_checkbox, 3, 0)

        self.volume_value_label = QLabel("80%")
        self.volume_value_label.setObjectName("muted")
        self.volume_value_label.setStyleSheet("font-size: 8pt;")
        self.volume_value_label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        left_controls_layout.addWidget(self.volume_value_label, 3, 1)

        self.preview_edit_checkbox = QCheckBox("Preview edit")
        self.preview_edit_checkbox.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.preview_edit_checkbox.setToolTip(
            "Preview Final Edit: skip excluded sections during playback so you hear how your cuts flow (Shift+P)"
        )
        self.preview_edit_checkbox.setChecked(False)
        self.preview_edit_checkbox.toggled.connect(self._preview_edit_toggled)
        left_controls_layout.addWidget(self.preview_edit_checkbox, 4, 0, 1, 2)
        left_controls_layout.setRowStretch(5, 1)
        transport_layout.addWidget(left_controls, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        # Center deck: Primary Mark/Play row + symmetric 2x4 multi-second & minute navigation grid
        navigation = QWidget()
        navigation.setObjectName("transportDeck")
        navigation.setFixedWidth(262)
        navigation_layout = QVBoxLayout(navigation)
        navigation_layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout.setSpacing(5)

        primary = QHBoxLayout()
        primary.setContentsMargins(0, 0, 0, 0)
        primary.setSpacing(5)
        self.set_in_button = QPushButton("IN  [I/↑]")
        self.set_in_button.setObjectName("inButton")
        self.set_in_button.setMinimumHeight(36)
        self.set_in_button.setFixedWidth(100)
        self.set_in_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.set_in_button.setToolTip("Mark In point at current playback position (I or Up Arrow)")
        self.set_in_button.clicked.connect(self.set_in)
        primary.addWidget(self.set_in_button)

        self.play_button = QPushButton()
        self.play_button.setObjectName("primary")
        self.play_button.setFixedSize(52, 34)
        self.play_button.setIconSize(QSize(18, 18))
        self.play_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._set_play_button(False)
        self.play_button.setToolTip("Play or pause playback (Space)")
        self.play_button.clicked.connect(self.toggle_playback)
        primary.addWidget(self.play_button, 0, Qt.AlignmentFlag.AlignVCenter)

        self.set_out_button = QPushButton("OUT  [O/↓]")
        self.set_out_button.setObjectName("outButton")
        self.set_out_button.setMinimumHeight(36)
        self.set_out_button.setFixedWidth(100)
        self.set_out_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.set_out_button.setToolTip("Mark Out point at current playback position (O or Down Arrow)")
        self.set_out_button.clicked.connect(self.set_out)
        primary.addWidget(self.set_out_button)
        navigation_layout.addLayout(primary)

        # Refined 2-row x 4-column navigation grid:
        # Row 0 (Fine & Medium Seconds): [ -10s ] [ -5s ] [ +5s ] [ +10s ]
        # Row 1 (Coarse Seconds & Min):  [ -1m  ] [ -20s] [ +20s] [ +1m  ]
        jump_grid = QGridLayout()
        jump_grid.setContentsMargins(0, 0, 0, 0)
        jump_grid.setHorizontalSpacing(6)
        jump_grid.setVerticalSpacing(4)
        for column in range(4):
            jump_grid.setColumnMinimumWidth(column, 61)
        jump_grid.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        self.jump_10_back_button = QToolButton()
        self.jump_10_back_button.setText("−10s")
        self.jump_10_back_button.setFixedSize(61, 28)
        self.jump_10_back_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.jump_10_back_button.setToolTip("Seek back 10 seconds (Ctrl+Left)")
        self.jump_10_back_button.clicked.connect(lambda: self.seek_relative(-10.0))
        jump_grid.addWidget(self.jump_10_back_button, 0, 0)

        self.jump_back_button = QToolButton()
        self.jump_back_button.setObjectName("step5Button")
        self.jump_back_button.setText("−5s")
        self.jump_back_button.setFixedSize(61, 28)
        self.jump_back_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.jump_back_button.setToolTip("Rapid seek back 5 seconds (Left Arrow)")
        self.jump_back_button.clicked.connect(lambda: self.seek_relative(-5.0))
        jump_grid.addWidget(self.jump_back_button, 0, 1)

        self.jump_forward_button = QToolButton()
        self.jump_forward_button.setObjectName("step5Button")
        self.jump_forward_button.setText("+5s")
        self.jump_forward_button.setFixedSize(61, 28)
        self.jump_forward_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.jump_forward_button.setToolTip("Rapid seek forward 5 seconds (Right Arrow)")
        self.jump_forward_button.clicked.connect(lambda: self.seek_relative(5.0))
        jump_grid.addWidget(self.jump_forward_button, 0, 2)

        self.jump_10_forward_button = QToolButton()
        self.jump_10_forward_button.setText("+10s")
        self.jump_10_forward_button.setFixedSize(61, 28)
        self.jump_10_forward_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.jump_10_forward_button.setToolTip("Seek forward 10 seconds (Ctrl+Right)")
        self.jump_10_forward_button.clicked.connect(lambda: self.seek_relative(10.0))
        jump_grid.addWidget(self.jump_10_forward_button, 0, 3)

        self.jump_minute_back_button = QToolButton()
        self.jump_minute_back_button.setText("−1m")
        self.jump_minute_back_button.setFixedSize(61, 28)
        self.jump_minute_back_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.jump_minute_back_button.setToolTip("Seek back 1 minute (Ctrl+Shift+Left)")
        self.jump_minute_back_button.clicked.connect(lambda: self.seek_relative(-60.0))
        jump_grid.addWidget(self.jump_minute_back_button, 1, 0)

        self.jump_20_back_button = QToolButton()
        self.jump_20_back_button.setText("−20s")
        self.jump_20_back_button.setFixedSize(61, 28)
        self.jump_20_back_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.jump_20_back_button.setToolTip("Seek back 20 seconds (Shift+Left)")
        self.jump_20_back_button.clicked.connect(lambda: self.seek_relative(-20.0))
        jump_grid.addWidget(self.jump_20_back_button, 1, 1)

        self.jump_20_forward_button = QToolButton()
        self.jump_20_forward_button.setText("+20s")
        self.jump_20_forward_button.setFixedSize(61, 28)
        self.jump_20_forward_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.jump_20_forward_button.setToolTip("Seek forward 20 seconds (Shift+Right)")
        self.jump_20_forward_button.clicked.connect(lambda: self.seek_relative(20.0))
        jump_grid.addWidget(self.jump_20_forward_button, 1, 2)

        self.jump_minute_forward_button = QToolButton()
        self.jump_minute_forward_button.setText("+1m")
        self.jump_minute_forward_button.setFixedSize(61, 28)
        self.jump_minute_forward_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.jump_minute_forward_button.setToolTip("Seek forward 1 minute (Ctrl+Shift+Right)")
        self.jump_minute_forward_button.clicked.connect(lambda: self.seek_relative(60.0))
        jump_grid.addWidget(self.jump_minute_forward_button, 1, 3)

        navigation_layout.addLayout(jump_grid)
        transport_layout.addWidget(navigation, 0, 1, Qt.AlignmentFlag.AlignCenter)

        # Right deck: IN/OUT timecodes + full-width aligned Add Range button
        mark_controls = QWidget()
        mark_controls.setObjectName("transportDeck")
        mark_controls.setFixedWidth(172)
        mark_controls_layout = QGridLayout(mark_controls)
        mark_controls_layout.setContentsMargins(0, 0, 0, 0)
        mark_controls_layout.setHorizontalSpacing(6)
        mark_controls_layout.setVerticalSpacing(4)
        in_title = QLabel("IN")
        in_title.setObjectName("eyebrow")
        mark_controls_layout.addWidget(in_title, 0, 0)
        self.in_edit = QLineEdit("00:00:00.000")
        self.in_edit.setFixedWidth(132)
        self.in_edit.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.in_edit.setToolTip("Marked In timestamp — press Enter to update")
        self.in_edit.returnPressed.connect(self._in_entry_commit)
        mark_controls_layout.addWidget(self.in_edit, 0, 1)

        out_title = QLabel("OUT")
        out_title.setObjectName("eyebrow")
        mark_controls_layout.addWidget(out_title, 1, 0)
        self.out_edit = QLineEdit("00:00:00.000")
        self.out_edit.setFixedWidth(132)
        self.out_edit.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.out_edit.setToolTip("Marked Out timestamp — press Enter to update")
        self.out_edit.returnPressed.connect(self._out_entry_commit)
        mark_controls_layout.addWidget(self.out_edit, 1, 1)

        self.add_range_button = QPushButton("Add Range [A]")
        self.add_range_button.setFixedWidth(132)
        self.add_range_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.add_range_button.setToolTip("Add the current In/Out range to the edit list (A)")
        self.add_range_button.clicked.connect(self.add_range)
        mark_controls_layout.addWidget(self.add_range_button, 2, 1)
        transport_layout.addWidget(mark_controls, 0, 2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        timeline_card = card()
        timeline_layout = QVBoxLayout(timeline_card)
        timeline_layout.setContentsMargins(7, 5, 7, 6)
        timeline_layout.setSpacing(4)
        timeline_tools = QHBoxLayout()
        timeline_tools.setSpacing(4)
        label = QLabel("Timeline")
        label.setObjectName("sectionTitle")
        timeline_tools.addWidget(label)
        timeline_tools.addStretch(1)

        self.frame_back_button = QToolButton()
        self.frame_back_button.setText("‹ Frame")
        self.frame_back_button.setFixedHeight(26)
        self.frame_back_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.frame_back_button.setToolTip("Step back 1 exact video frame (, or Alt+Left)")
        self.frame_back_button.clicked.connect(lambda: self.frame_step(-1))
        timeline_tools.addWidget(self.frame_back_button)

        self.frame_forward_button = QToolButton()
        self.frame_forward_button.setText("Frame ›")
        self.frame_forward_button.setFixedHeight(26)
        self.frame_forward_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.frame_forward_button.setToolTip("Step forward 1 exact video frame (. or Alt+Right)")
        self.frame_forward_button.clicked.connect(lambda: self.frame_step(1))
        timeline_tools.addWidget(self.frame_forward_button)

        self.prev_scene_button = QToolButton()
        self.prev_scene_button.setText("‹ Scene")
        self.prev_scene_button.setFixedHeight(26)
        self.prev_scene_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.prev_scene_button.setToolTip("Jump to previous detected scene cut")
        self.prev_scene_button.clicked.connect(lambda: self.seek_scene(-1))
        timeline_tools.addWidget(self.prev_scene_button)

        self.next_scene_button = QToolButton()
        self.next_scene_button.setText("Scene ›")
        self.next_scene_button.setFixedHeight(26)
        self.next_scene_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.next_scene_button.setToolTip("Jump to next detected scene cut")
        self.next_scene_button.clicked.connect(lambda: self.seek_scene(1))
        timeline_tools.addWidget(self.next_scene_button)

        self.analyze_button = QPushButton("Analyze")
        self.analyze_button.setFixedHeight(26)
        self.analyze_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.analyze_button.setToolTip("Analyze scene changes and black frames across the video")
        self.analyze_button.clicked.connect(self.analyze_suggestions)
        timeline_tools.addWidget(self.analyze_button)

        zoom_label = QLabel("ZOOM")
        zoom_label.setObjectName("eyebrow")
        zoom_label.setContentsMargins(4, 0, 2, 0)
        timeline_tools.addWidget(zoom_label)

        for text, seconds in (("10s", 10.0), ("30s", 30.0), ("2m", 120.0)):
            button = QToolButton()
            button.setText(text)
            button.setFixedHeight(26)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setToolTip(f"Zoom timeline view to {text} window around playhead")
            button.clicked.connect(lambda _checked=False, seconds=seconds: self.timeline.zoom_to(seconds))
            timeline_tools.addWidget(button)
        fit = QToolButton()
        fit.setText("Fit")
        fit.setFixedHeight(26)
        fit.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        fit.setToolTip("Fit entire video duration in timeline (0)")
        fit.clicked.connect(self.timeline_zoom_fit)
        timeline_tools.addWidget(fit)
        timeline_layout.addLayout(timeline_tools)

        self.timeline = PremiumTimeline()
        self.timeline.seekRequested.connect(self.seek_to)
        self.timeline.seekRelativeRequested.connect(self.keyboard_seek)
        self.timeline.rangeSelected.connect(self._timeline_range_selected)
        self.timeline.rangeBoundaryChanged.connect(self._timeline_boundary_changed)
        self.timeline.rangeCreateRequested.connect(self._timeline_range_created)
        self.timeline.viewChanged.connect(self._timeline_view_changed)
        timeline_layout.addWidget(self.timeline)
        self.timeline.setToolTip(
            "Left/Right: 5s seek • Up/Down: mark In/Out • Ctrl+wheel: zoom • wheel: pan • Shift+drag: create range • drag edges: trim"
        )
        timeline_card.setMaximumHeight(138)
        left_layout.addWidget(timeline_card, 0)
        left_layout.addWidget(transport)

        right = QWidget()
        self._right_panel = right
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(5, 0, 0, 0)
        right_layout.setSpacing(7)
        right.setMinimumWidth(300)
        self.splitter.addWidget(right)

        # ---- Primary Hero: Marked Ranges & Inline Cut Mode ----
        ranges_card = QFrame()
        ranges_card.setObjectName("sidebarRangesCard")
        ranges_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        ranges_layout = QVBoxLayout(ranges_card)
        ranges_layout.setContentsMargins(10, 9, 10, 9)
        ranges_layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        ranges_title = QLabel("Marked ranges")
        ranges_title.setObjectName("sidebarTitle")
        header.addWidget(ranges_title)
        header.addStretch(1)
        self.range_summary = QLabel("0 ranges")
        self.range_summary.setObjectName("rangeSummaryBadge")
        header.addWidget(self.range_summary)
        ranges_layout.addLayout(header)

        # Compact, muted inline Cut Mode strip (belongs directly to the range list)
        mode_bar = QFrame()
        mode_bar.setObjectName("cutModeBar")
        mode_bar.setFixedHeight(32)
        mode_bar_layout = QHBoxLayout(mode_bar)
        mode_bar_layout.setContentsMargins(8, 3, 4, 3)
        mode_bar_layout.setSpacing(6)
        mode_eyebrow = QLabel("MODE")
        mode_eyebrow.setObjectName("sidebarSubEyebrow")
        mode_bar_layout.addWidget(mode_eyebrow)
        self.mode_summary_label = QLabel("Keep marked")
        self.mode_summary_label.setObjectName("cutModeHint")
        mode_bar_layout.addWidget(self.mode_summary_label)
        mode_bar_layout.addStretch(1)

        mode_pill = QFrame()
        mode_pill.setObjectName("cutModePill")
        mode_row = QHBoxLayout(mode_pill)
        mode_row.setContentsMargins(2, 2, 2, 2)
        mode_row.setSpacing(2)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Remove the marked sections and join the remaining video")
        self.remove_button.setObjectName("cutModeRemove")
        self.remove_button.setCheckable(True)
        self.remove_button.setFixedSize(68, 22)
        self.remove_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.keep_button = QPushButton("Keep")
        self.keep_button.setToolTip("Keep only the marked sections and join them together")
        self.keep_button.setObjectName("cutModeKeep")
        self.keep_button.setCheckable(True)
        self.keep_button.setFixedSize(60, 22)
        self.keep_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.remove_button, 0)
        self.mode_group.addButton(self.keep_button, 1)
        self.keep_button.setChecked(True)
        self.mode_group.idClicked.connect(self._mode_changed)
        mode_row.addWidget(self.remove_button)
        mode_row.addWidget(self.keep_button)
        mode_bar_layout.addWidget(mode_pill)
        ranges_layout.addWidget(mode_bar)

        self.range_table = QTableWidget(0, 4)
        self.range_table.setObjectName("rangesTable")
        self.range_table.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.range_table.setHorizontalHeaderLabels(["#", "Start", "End", "Length"])
        self.range_table.setShowGrid(False)
        self.range_table.setAlternatingRowColors(True)
        self.range_table.setWordWrap(False)
        self.range_table.setCornerButtonEnabled(False)
        self.range_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.range_table.horizontalHeader().setFixedHeight(24)
        self.range_table.horizontalHeader().setHighlightSections(False)
        self.range_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.range_table.setColumnWidth(0, 30)
        for column in (1, 2, 3):
            self.range_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        self.range_table.verticalHeader().setVisible(False)
        self.range_table.verticalHeader().setDefaultSectionSize(24)
        self.range_table.verticalHeader().setMinimumSectionSize(24)
        self.range_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.range_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.range_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.range_table.setMinimumHeight(110)
        self.range_table.itemSelectionChanged.connect(self._range_selection_changed)
        self.range_table.cellDoubleClicked.connect(self._range_double_clicked)
        ranges_layout.addWidget(self.range_table, 1)

        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(4)
        self.undo_button = QPushButton("Undo")
        self.undo_button.setObjectName("compactAction")
        self.undo_button.setFixedHeight(25)
        self.undo_button.setMinimumWidth(48)
        self.undo_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.undo_button.setToolTip("Undo range edit (Ctrl+Z)")
        self.undo_button.clicked.connect(self.undo)
        self.redo_button = QPushButton("Redo")
        self.redo_button.setObjectName("compactAction")
        self.redo_button.setFixedHeight(25)
        self.redo_button.setMinimumWidth(48)
        self.redo_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.redo_button.setToolTip("Redo range edit (Ctrl+Y)")
        self.redo_button.clicked.connect(self.redo)
        self.selection_hint_label = QLabel("")
        self.selection_hint_label.setObjectName("selectionHint")
        self.selection_hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("compactDanger")
        self.delete_button.setFixedHeight(25)
        self.delete_button.setMinimumWidth(54)
        self.delete_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.delete_button.setToolTip("Delete selected range(s) (Delete)")
        self.delete_button.clicked.connect(self.delete_selected_ranges)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setObjectName("compactAction")
        self.clear_button.setFixedHeight(25)
        self.clear_button.setMinimumWidth(48)
        self.clear_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clear_button.setToolTip("Clear all marked ranges")
        self.clear_button.clicked.connect(self.clear_ranges)
        action_row.addWidget(self.undo_button)
        action_row.addWidget(self.redo_button)
        action_row.addWidget(self.selection_hint_label, 1)
        action_row.addWidget(self.delete_button)
        action_row.addWidget(self.clear_button)
        ranges_layout.addLayout(action_row)
        right_layout.addWidget(ranges_card, 1)

        # ---- Secondary Muted Disclosure: Streams (collapsed by default) ----
        stream_card = QFrame()
        self._stream_card = stream_card
        stream_card.setObjectName("sidebarMutedCard")
        stream_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        stream_layout = QVBoxLayout(stream_card)
        stream_layout.setContentsMargins(6, 4, 8, 4)
        stream_layout.setSpacing(5)
        stream_header = QHBoxLayout()
        stream_header.setContentsMargins(0, 0, 0, 0)
        stream_header.setSpacing(6)
        self.streams_toggle_button = QPushButton("► Streams")
        self.streams_toggle_button.setObjectName("disclosureHeader")
        self.streams_toggle_button.setCheckable(True)
        self.streams_toggle_button.setChecked(False)
        self.streams_toggle_button.setFixedHeight(22)
        self.streams_toggle_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.streams_toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.streams_toggle_button.setToolTip("Show or hide source video/audio/subtitle stream details")
        self.streams_toggle_button.toggled.connect(self._toggle_streams_drawer)
        stream_header.addWidget(self.streams_toggle_button)
        self.stream_note = AutoElidedLabel("No source", elide_mode=Qt.TextElideMode.ElideRight)
        self.stream_note.setObjectName("streamSummary")
        self.stream_note.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.stream_note.setMinimumWidth(0)
        self.stream_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        stream_header.addWidget(self.stream_note, 1)
        stream_layout.addLayout(stream_header)

        self.stream_table = QTableWidget(0, 4)
        self.stream_table.setObjectName("streamsTable")
        self.stream_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stream_table.setHorizontalHeaderLabels(["Type", "Codec", "Lang", "Export"])
        self.stream_table.setShowGrid(False)
        self.stream_table.setAlternatingRowColors(True)
        self.stream_table.setWordWrap(False)
        self.stream_table.setCornerButtonEnabled(False)
        self.stream_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.stream_table.horizontalHeader().setFixedHeight(22)
        self.stream_table.horizontalHeader().setHighlightSections(False)
        self.stream_table.verticalHeader().setVisible(False)
        self.stream_table.verticalHeader().setDefaultSectionSize(22)
        self.stream_table.verticalHeader().setMinimumSectionSize(22)
        self.stream_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.stream_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stream_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.stream_table.setFixedHeight(68)
        self.stream_table.hide()
        stream_layout.addWidget(self.stream_table)
        right_layout.addWidget(stream_card, 0)

        # ---- Structured, Unclippable Export Panel ----
        export_card = QFrame()
        self._export_card = export_card
        export_card.setObjectName("sidebarExportCard")
        export_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        export_layout = QVBoxLayout(export_card)
        export_layout.setContentsMargins(10, 8, 10, 9)
        export_layout.setSpacing(6)

        export_header = QHBoxLayout()
        export_header.setContentsMargins(0, 0, 0, 0)
        export_header.setSpacing(6)
        export_title = QLabel("Export")
        export_title.setObjectName("sidebarTitle")
        export_header.addWidget(export_title)
        export_header.addStretch(1)
        self.export_options_toggle = QPushButton("Options ►")
        self.export_options_toggle.setObjectName("miniToggle")
        self.export_options_toggle.setCheckable(True)
        self.export_options_toggle.setChecked(False)
        self.export_options_toggle.setFixedHeight(21)
        self.export_options_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.export_options_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_options_toggle.setToolTip("Show or hide advanced validation and detailed export plan info")
        self.export_options_toggle.toggled.connect(self._toggle_export_options)
        export_header.addWidget(self.export_options_toggle)
        export_layout.addLayout(export_header)

        # Compact 2-column row: Mode + Encoder
        pair_grid = QGridLayout()
        pair_grid.setContentsMargins(0, 0, 0, 0)
        pair_grid.setHorizontalSpacing(6)
        pair_grid.setVerticalSpacing(2)
        pair_grid.setColumnStretch(0, 1)
        pair_grid.setColumnStretch(1, 1)

        mode_lbl = QLabel("MODE")
        mode_lbl.setObjectName("sidebarSubEyebrow")
        pair_grid.addWidget(mode_lbl, 0, 0)
        enc_lbl = QLabel("ENCODER")
        enc_lbl.setObjectName("sidebarSubEyebrow")
        pair_grid.addWidget(enc_lbl, 0, 1)

        self.export_mode_combo = QComboBox()
        self.export_mode_combo.setObjectName("sidebarCombo")
        self.export_mode_combo.setFixedHeight(27)
        self.export_mode_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.export_mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.export_mode_combo.setMinimumContentsLength(10)
        self.export_mode_combo.addItem("Smart", "Smart Auto")
        self.export_mode_combo.addItem("Copy · keyframes", "Fast Copy (keyframes)")
        self.export_mode_combo.addItem("Accurate", "Accurate Same-Format")
        self.export_mode_combo.setToolTip(
            "Smart chooses the safest export path; Copy uses keyframes and may re-encode audio for B-frame sync; "
            "Accurate renders frame precisely."
        )
        self.export_mode_combo.currentIndexChanged.connect(self._export_settings_changed)
        pair_grid.addWidget(self.export_mode_combo, 1, 0)

        self.encoder_combo = QComboBox()
        self.encoder_combo.setObjectName("sidebarCombo")
        self.encoder_combo.setFixedHeight(27)
        self.encoder_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.encoder_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.encoder_combo.setMinimumContentsLength(10)
        self.encoder_combo.addItem("Auto GPU", "auto")
        self.encoder_combo.addItem("Software", "software")
        self.encoder_combo.addItem("GPU preferred", "hardware")
        self.encoder_combo.setToolTip("Choose automatic, software, or GPU-preferred encoding.")
        self.encoder_combo.currentIndexChanged.connect(self._export_settings_changed)
        pair_grid.addWidget(self.encoder_combo, 1, 1)
        export_layout.addLayout(pair_grid)

        # Compact inline rows: Transition + Output
        form = QGridLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(5)
        form.setColumnMinimumWidth(0, 56)
        form.setColumnStretch(1, 1)

        trans_lbl = QLabel("Transition")
        trans_lbl.setObjectName("sidebarFieldLabel")
        form.addWidget(trans_lbl, 0, 0)
        self.transition_combo = QComboBox()
        self.transition_combo.setObjectName("sidebarCombo")
        self.transition_combo.setFixedHeight(27)
        self.transition_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.transition_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.transition_combo.setMinimumContentsLength(14)
        self.transition_combo.addItem("Clean cut (audio fade)", "clean")
        self.transition_combo.addItem("Soft dip to black", "dip_black")
        self.transition_combo.addItem("Cross-dissolve", "cross_dissolve")
        self.transition_combo.setToolTip(
            "Join transition between cut clips: Clean cut adds a subtle 60 ms audio fade (smallest/fastest); "
            "Soft dip to black adds a brief 0.28 s fade out/in; Cross-dissolve blends adjacent clips smoothly."
        )
        self.transition_combo.currentIndexChanged.connect(self._export_settings_changed)
        form.addWidget(self.transition_combo, 0, 1, 1, 2)

        output_lbl = QLabel("Output")
        output_lbl.setObjectName("sidebarFieldLabel")
        form.addWidget(output_lbl, 1, 0)
        self.output_edit = QLineEdit()
        self.output_edit.setObjectName("sidebarInput")
        self.output_edit.setFixedHeight(27)
        self.output_edit.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.output_edit.setPlaceholderText("Output video path…")
        self.output_edit.setToolTip("Destination file path for the exported video")
        self.output_edit.textChanged.connect(self._output_changed)
        self.output_edit.returnPressed.connect(lambda: self.video_surface.setFocus())
        form.addWidget(self.output_edit, 1, 1)
        self.output_browse_button = QPushButton("Browse")
        self.output_browse_button.setObjectName("compactAction")
        self.output_browse_button.setFixedSize(62, 27)
        self.output_browse_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.output_browse_button.setToolTip("Choose output filename and folder")
        self.output_browse_button.clicked.connect(self.choose_output)
        form.addWidget(self.output_browse_button, 1, 2)
        export_layout.addLayout(form)

        # Collapsible muted advanced options (Full decode validation + full plan/GPU details)
        self.export_options_panel = QWidget()
        self.export_options_panel.setObjectName("transparentPanel")
        self.export_options_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        opt_layout = QVBoxLayout(self.export_options_panel)
        opt_layout.setContentsMargins(0, 2, 0, 2)
        opt_layout.setSpacing(4)
        self.deep_validation = QCheckBox("Full decode validation")
        self.deep_validation.setObjectName("sidebarCheck")
        self.deep_validation.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.deep_validation.setToolTip("Decode the complete fast-copy output to validate it after export")
        self.deep_validation.toggled.connect(self._export_settings_changed)
        opt_layout.addWidget(self.deep_validation)
        self.export_detail_label = QLabel("")
        self.export_detail_label.setObjectName("exportDetailNote")
        self.export_detail_label.setWordWrap(True)
        self.export_detail_label.hide()
        opt_layout.addWidget(self.export_detail_label)
        self.export_options_panel.hide()
        export_layout.addWidget(self.export_options_panel)

        # Compact muted plan summary box (1 crisp line + optional 1 elided amber warning line)
        plan_box = QFrame()
        self._plan_box = plan_box
        plan_box.setObjectName("planBox")
        plan_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        plan_box_layout = QVBoxLayout(plan_box)
        plan_box_layout.setContentsMargins(8, 5, 8, 5)
        plan_box_layout.setSpacing(2)
        self.plan_label = AutoElidedLabel("Open a video to begin.", elide_mode=Qt.TextElideMode.ElideRight)
        self.plan_label.setObjectName("planSummary")
        self.plan_label.setMinimumWidth(0)
        self.plan_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.plan_label.setFixedHeight(16)
        plan_box_layout.addWidget(self.plan_label)
        self.plan_warning_label = AutoElidedLabel("", elide_mode=Qt.TextElideMode.ElideRight)
        self.plan_warning_label.setObjectName("planWarning")
        self.plan_warning_label.setMinimumWidth(0)
        self.plan_warning_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.plan_warning_label.setFixedHeight(16)
        self.plan_warning_label.hide()
        plan_box_layout.addWidget(self.plan_warning_label)
        export_layout.addWidget(plan_box)

        # Primary Export CTA / Active Export Progress slot (same footprint — zero reflow jump)
        self.export_button = QPushButton("Export Video")
        self.export_button.setObjectName("primary")
        self.export_button.setFixedHeight(36)
        self.export_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.export_button.setToolTip("Export the edited video with the current cut list")
        self.export_button.clicked.connect(self.start_export)
        export_layout.addWidget(self.export_button)

        export_active_row = QHBoxLayout()
        export_active_row.setContentsMargins(0, 0, 0, 0)
        export_active_row.setSpacing(6)
        self.export_progress = QProgressBar()
        self.export_progress.setObjectName("exportProgressBar")
        self.export_progress.setRange(0, 1000)
        self.export_progress.setValue(0)
        self.export_progress.setFixedHeight(34)
        self.export_progress.hide()
        export_active_row.addWidget(self.export_progress, 1)
        self.cancel_export_button = QPushButton("Cancel")
        self.cancel_export_button.setObjectName("compactDanger")
        self.cancel_export_button.setFixedSize(70, 34)
        self.cancel_export_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cancel_export_button.setToolTip("Cancel the running export")
        self.cancel_export_button.clicked.connect(self.jobs.cancel_export)
        self.cancel_export_button.hide()
        export_active_row.addWidget(self.cancel_export_button)
        export_layout.addLayout(export_active_row)
        right_layout.addWidget(export_card, 0)

        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setSizes([1030, 350])

        status = QStatusBar()
        self.setStatusBar(status)
        self.status_label = QLabel("Ready")
        status.addWidget(self.status_label, 1)
        self.job_label = QLabel("")
        self.job_label.setObjectName("muted")
        status.addPermanentWidget(self.job_label)

        self.edit_lock_widgets = [
            self.open_button, self.load_project_button, self.save_project_button,
            self.keywords_button, self.cut_silence_button,
            self.seeker_back_button, self.seek_slider, self.seeker_forward_button,
            self.position_edit, self.in_edit, self.out_edit,
            self.set_in_button, self.set_out_button, self.frame_back_button,
            self.frame_forward_button, self.prev_scene_button, self.next_scene_button,
            self.jump_back_button, self.jump_forward_button,
            self.jump_10_back_button, self.jump_10_forward_button,
            self.jump_20_back_button, self.jump_20_forward_button,
            self.jump_minute_back_button, self.jump_minute_forward_button,
            self.add_range_button, self.remove_button, self.keep_button, self.range_table,
            self.undo_button, self.redo_button, self.delete_button, self.clear_button,
            self.analyze_button, self.export_mode_combo, self.encoder_combo, self.transition_combo,
            self.output_edit, self.output_browse_button, self.export_button,
        ]
        self._set_editor_enabled(False)

    def _connect_jobs(self) -> None:
        self.jobs.sourceLoaded.connect(self._source_loaded)
        self.jobs.sourceFailed.connect(self._source_failed)
        self.jobs.keyframesReady.connect(self._keyframes_ready)
        self.jobs.analysisFailed.connect(self._analysis_failed)
        self.jobs.timelineAssetsReady.connect(self._timeline_assets_ready)
        self.jobs.frameStepReady.connect(self._frame_step_ready)
        self.jobs.previewFrameReady.connect(self._preview_frame_ready)
        self.jobs.suggestionsReady.connect(self._suggestions_ready)
        self.jobs.exportProgress.connect(self._export_progress)
        self.jobs.exportFinished.connect(self._export_finished)
        self.jobs.exportFailed.connect(self._export_failed)
        self.jobs.exportStateChanged.connect(self._export_state_changed)
        self.jobs.keywordScanProgress.connect(self._keyword_scan_progress)
        self.jobs.keywordScanFinished.connect(self._keyword_scan_finished)
        self.jobs.keywordScanFailed.connect(self._keyword_scan_failed)
        self.jobs.batchItemProgress.connect(self._batch_item_progress)
        self.jobs.batchItemFinished.connect(self._batch_item_finished)
        self.jobs.batchFinished.connect(self._batch_finished)
        self.jobs.batchFailed.connect(self._batch_failed)
        self.jobs.batchStateChanged.connect(self._batch_state_changed)
        self.jobs.silenceCutProgress.connect(self._silence_cut_progress)
        self.jobs.silenceCutFinished.connect(self._silence_cut_finished)
        self.jobs.silenceCutFailed.connect(self._silence_cut_failed)
        self._silence_cut_token = 0
        self._last_preview_skip_wallclock = 0.0

    def _bind_shortcuts(self) -> None:
        self._shortcuts = []

        def bind(sequence: str, function, *, ignore_in_text: bool = False) -> None:
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            if ignore_in_text:
                def _guarded(fn=function) -> None:
                    if self._is_typing_in_text_field():
                        return
                    fn()
                shortcut.activated.connect(_guarded)
            else:
                shortcut.activated.connect(function)
            self._shortcuts.append(shortcut)

        bind("Space", self.toggle_playback, ignore_in_text=True)
        bind("K", self.toggle_playback, ignore_in_text=True)
        bind("J", self._shuttle_back, ignore_in_text=True)
        bind("L", self._shuttle_forward, ignore_in_text=True)
        bind("S", self.split_range_at_playhead, ignore_in_text=True)
        bind("[", lambda: self.jump_range_boundary(-1), ignore_in_text=True)
        bind("]", lambda: self.jump_range_boundary(1), ignore_in_text=True)
        bind("Shift+P", lambda: self.preview_edit_checkbox.toggle(), ignore_in_text=True)
        bind("I", self.set_in, ignore_in_text=True)
        bind("O", self.set_out, ignore_in_text=True)
        bind("A", self.add_range, ignore_in_text=True)
        bind("Delete", self.delete_selected_ranges, ignore_in_text=True)
        bind("Ctrl+Z", self.undo)
        bind("Ctrl+Y", self.redo)
        bind(",", lambda: self.frame_step(-1), ignore_in_text=True)
        bind(".", lambda: self.frame_step(1), ignore_in_text=True)
        bind("Ctrl+O", self.open_video)
        bind("Ctrl+S", self.save_project)
        bind("Ctrl+K", self.open_keyword_finder)
        bind("Ctrl+Shift+K", lambda: self.open_batch_processor())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self.video_surface.setFocus()

    def _is_typing_in_output_field(self) -> bool:
        focus = self.focusWidget()
        return focus is self.output_edit and self.output_edit.hasFocus() and self.output_edit.isEnabled()

    def _is_typing_in_text_field(self) -> bool:
        return isinstance(self.focusWidget(), QLineEdit)

    def _handle_arrow_key_seek(self, key: int, modifiers: Qt.KeyboardModifier) -> bool:
        if not self.media or self.jobs.export_active:
            return False
        sign = -1.0 if key == Qt.Key.Key_Left else 1.0
        mods = modifiers & ~Qt.KeyboardModifier.KeypadModifier
        if mods == (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            self.seek_relative(sign * 60.0, smooth=True)
            return True
        if mods == Qt.KeyboardModifier.ShiftModifier:
            self.seek_relative(sign * 20.0, smooth=True)
            return True
        if mods == Qt.KeyboardModifier.ControlModifier:
            self.seek_relative(sign * 10.0, smooth=True)
            return True
        if mods == Qt.KeyboardModifier.AltModifier:
            self.frame_step(-1 if sign < 0 else 1)
            return True
        if mods == Qt.KeyboardModifier.NoModifier:
            self.keyboard_seek(sign * SEEK_STEP_SECONDS)
            return True
        return False

    def eventFilter(self, watched, event) -> bool:
        active_win = QApplication.activeWindow()
        if active_win is not None and active_win is not self:
            return super().eventFilter(watched, event)
        etype = event.type()
        if etype == QEvent.Type.MouseButtonPress:
            if isinstance(watched, QWidget) and not isinstance(watched, QLineEdit):
                focus = self.focusWidget()
                if isinstance(focus, QLineEdit):
                    focus.clearFocus()
                    self.video_surface.setFocus()
        elif etype == QEvent.Type.ShortcutOverride and self.isVisible() and self.media:
            key = event.key()
            if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not self._is_typing_in_output_field():
                event.accept()
                return True
            if (
                key in (Qt.Key.Key_Up, Qt.Key.Key_Down)
                and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and not self._is_typing_in_text_field()
            ):
                self._last_qt_key_wallclock = time.monotonic()
                event.accept()
                return True
        elif etype == QEvent.Type.KeyPress and self.isVisible() and self.media:
            key = event.key()
            if key == Qt.Key.Key_Escape:
                focus = self.focusWidget()
                if isinstance(focus, QLineEdit):
                    focus.clearFocus()
                    self.video_surface.setFocus()
                    event.accept()
                    return True
            if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not self._is_typing_in_output_field():
                now = time.monotonic()
                self._last_qt_key_wallclock = now
                if now - self._last_key_event_wallclock >= 0.008:
                    self._last_key_event_wallclock = now
                    self._handle_arrow_key_seek(key, event.modifiers())
                event.accept()
                return True
            if (
                key in (Qt.Key.Key_Up, Qt.Key.Key_Down)
                and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and not self._is_typing_in_text_field()
            ):
                self._last_qt_key_wallclock = time.monotonic()
                if not event.isAutoRepeat():
                    (self.set_in if key == Qt.Key.Key_Up else self.set_out)()
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:
        if (
            self.media
            and event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down)
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
            and not self._is_typing_in_text_field()
        ):
            self._last_qt_key_wallclock = time.monotonic()
            if not event.isAutoRepeat():
                (self.set_in if event.key() == Qt.Key.Key_Up else self.set_out)()
            event.accept()
            return
        if self.media and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not self._is_typing_in_output_field():
            now = time.monotonic()
            self._last_qt_key_wallclock = now
            if now - self._last_key_event_wallclock >= 0.008:
                self._last_key_event_wallclock = now
                if self._handle_arrow_key_seek(event.key(), event.modifiers()):
                    event.accept()
                    return
        super().keyPressEvent(event)

    def _poll_windows_arrow_keys(self) -> None:
        """Win32 fallback for arrow keys while an embedded VLC child HWND has OS focus."""
        if os.name != "nt" or not self.isVisible() or not self.media or self.jobs.export_active:
            return
        active_win = QApplication.activeWindow()
        if active_win is not None and active_win is not self:
            return
        if self._is_typing_in_output_field():
            return
        try:
            user32 = ctypes.windll.user32
            fg = int(user32.GetForegroundWindow() or 0)
            my_hwnd = int(self.winId() or 0)
            if not fg or not my_hwnd:
                return
            if fg != my_hwnd and not user32.IsChild(ctypes.c_void_p(my_hwnd), ctypes.c_void_p(fg)):
                return
            now = time.monotonic()
            # Only act if Qt's normal eventFilter did not already handle this keystroke
            if now - self._last_qt_key_wallclock < 0.25:
                return
            actions = (
                (0x25, lambda: self.keyboard_seek(-SEEK_STEP_SECONDS), True),
                (0x27, lambda: self.keyboard_seek(SEEK_STEP_SECONDS), True),
                (0x26, self.set_in, False),
                (0x28, self.set_out, False),
            )
            for vk, action, repeat in actions:
                if vk in (0x26, 0x28) and self._is_typing_in_text_field():
                    self._win_key_down_since.pop(vk, None)
                    self._win_key_last_step.pop(vk, None)
                    continue
                state = user32.GetAsyncKeyState(vk)
                if state & 0x8000:
                    if vk not in self._win_key_down_since:
                        self._win_key_down_since[vk] = now
                        self._win_key_last_step[vk] = now
                        self._last_key_event_wallclock = now
                        self.video_surface.setFocus()
                        action()
                    elif repeat and (now - self._win_key_down_since[vk]) >= 0.30 and (now - self._win_key_last_step.get(vk, 0.0)) >= 0.06:
                        self._win_key_last_step[vk] = now
                        self._last_key_event_wallclock = now
                        action()
                else:
                    self._win_key_down_since.pop(vk, None)
                    self._win_key_last_step.pop(vk, None)
        except Exception:
            pass

    # -------------------------- source / project -------------------------

    def open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open video",
            "",
            "Video files (*.mp4 *.mkv *.ts *.m2ts *.mts *.mov *.avi *.mpg *.mpeg *.webm *.wmv *.vob);;All files (*.*)",
        )
        if path:
            self.open_source(path)

    def open_source(self, path: str, project: ProjectState | None = None) -> None:
        if self.jobs.export_active:
            return
        path = str(Path(path).resolve())
        if not Path(path).is_file():
            QMessageBox.warning(self, APP_NAME, "The selected source file does not exist.")
            return
        if self.media and self.project.source:
            current_key = os.path.normcase(os.path.abspath(self.project.source))
            next_key = os.path.normcase(os.path.abspath(path))
            if current_key != next_key:
                self.autosave_timer.stop()
                self._write_recovery()
        self.pending_project = project
        self.status_label.setText("Probing source…")
        self.job_label.setText(Path(path).name)
        self._loading_token = self.jobs.load_source(path)
        self.open_button.setEnabled(False)

    def _source_loaded(self, token: int, media: MediaInfo) -> None:
        if token != self._loading_token or self._closing:
            return
        self.media = media
        pending = self.pending_project
        self.pending_project = None
        self.jobs.cancel_keyword_scan()
        self._clip_preview_end = None
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.keyframes = []
        self.scene_markers = []
        self.black_ranges = []
        self.selected_range = -1
        self.mark_in_active = False
        self.in_point = 0.0
        self.out_point = media.duration
        self.current_position = 0.0
        self._visual_position = 0.0
        self._last_seek_wallclock = 0.0

        if pending and Path(pending.source).resolve() == Path(media.path).resolve():
            self.project = replace(
                pending,
                source=media.path,
                edl=pending.edl.normalized(media.duration),
                position=min(max(0.0, pending.position), media.duration),
            )
            self.current_position = self.project.position
            self._visual_position = self.current_position
            self.project_path = self.project_path
        else:
            source = Path(media.path)
            output = str(source.with_name(source.stem + "_edited" + source.suffix))
            self.project = ProjectState(source=media.path, output=output)
            self.project_path = None

        self.source_field.setText(media.path)
        self.output_edit.blockSignals(True)
        self.output_edit.setText(self.project.output)
        self.output_edit.blockSignals(False)
        self.remove_button.setChecked(self.project.edl.remove_marked)
        self.keep_button.setChecked(not self.project.edl.remove_marked)
        self.mode_summary_label.setText("Remove marked" if self.project.edl.remove_marked else "Keep marked")
        self._set_combo_data(self.export_mode_combo, self.project.export.mode)
        self._set_combo_data(self.encoder_combo, self.project.export.hardware_preference)
        self._set_combo_data(self.transition_combo, self.project.export.join_transition)
        self.deep_validation.setChecked(self.project.export.deep_validation)
        self._sync_export_options_toggle_label()

        vfr = "VFR" if media.is_vfr else f"{media.fps:.3f} fps"
        audio = media.audio_codec.upper() if media.has_audio else "silent"
        self._metadata_full_text = f"{media.video_codec.upper()} + {audio}   •   {media.width}×{media.height}   •   {vfr}   •   {format_time(media.duration)}"
        self._update_metadata_label()
        self.duration_label.setText(f"/ {format_time(media.duration)}")
        self.in_edit.setText(format_time(self.in_point))
        self.out_edit.setText(format_time(self.out_point))
        self.timeline.set_media_duration(media.duration, self.current_position)
        self.timeline.set_markers(self.in_point, self.out_point)
        self._set_editor_enabled(True)
        self._load_player_media(media.path)
        self.seek_to(self.current_position, smooth=False)
        self._refresh_ranges()
        self._refresh_streams()
        if self._keyword_dialog is not None:
            self._keyword_dialog.set_video_context(
                media.path,
                media_info=media,
                existing_range_count=len(self.project.edl.ranges),
                ffprobe_exe=self.tools.ffprobe,
            )
        self.video_surface.setFocus()
        self.status_label.setText("Source loaded — analyzing smart export")
        self.job_label.setText("")
        self._keyframe_token = self.jobs.analyze_keyframes(media)
        self.asset_timer.start()
        self._schedule_autosave()

    def _source_failed(self, token: int, message: str) -> None:
        if token != self._loading_token:
            return
        self.open_button.setEnabled(True)
        self.status_label.setText("Could not open source")
        self.job_label.setText("")
        QMessageBox.critical(self, APP_NAME, message)

    def _update_metadata_label(self) -> None:
        if not hasattr(self, "metadata_label"):
            return
        self.metadata_label.setFullText(self._metadata_full_text)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_metadata_label()

    def save_project(self) -> None:
        if not self.media:
            return
        path = self.project_path
        if path is None:
            value, _ = QFileDialog.getSaveFileName(
                self, "Save project", str(Path(self.media.path).with_suffix(".vcj.json")),
                "VideoCut project (*.vcj.json);;JSON (*.json)",
            )
            if not value:
                return
            path = Path(value)
        self.project = replace(self.project, position=self.current_position)
        try:
            self.project.save(path)
            self.project_path = path
            self._write_recovery()
            self.status_label.setText(f"Project saved — {path.name}")
        except OSError as exc:
            QMessageBox.critical(self, APP_NAME, str(exc))

    def load_project(self) -> None:
        value, _ = QFileDialog.getOpenFileName(
            self, "Load project", "", "VideoCut project (*.vcj.json *.json);;All files (*.*)"
        )
        if not value:
            return
        self._load_project_path(Path(value))

    def _load_project_path(self, path: Path) -> None:
        try:
            project = ProjectState.load(path)
            if not project.source:
                raise ValueError("Project does not contain a source video")
            self.project_path = path if path != RECOVERY_FILE else None
            self.open_source(project.source, project)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            QMessageBox.critical(self, APP_NAME, f"Could not load project:\n{exc}")

    # ----------------------------- playback ------------------------------

    def _initialize_player(self) -> None:
        if os.environ.get("VCJ_TEST_HEADLESS") == "1" or self._closing:
            return
        try:
            self.video_surface.winId()
            self.player = LibVLCPlayer(int(self.video_surface.winId()), APP_DIR)
            self.player_error = ""
        except (EmbeddedPlayerError, OSError) as exc:
            self.player = None
            self.player_error = str(exc)
            self.video_placeholder.setText("Playback engine unavailable\n\n" + str(exc))

    def _load_player_media(self, path: str) -> None:
        if not self.player:
            self.video_placeholder.setPixmap(QPixmap())
            self.video_placeholder.setText("Loading static frame preview…")
            self.video_placeholder.show()
            if self.media and os.environ.get("VCJ_TEST_HEADLESS") != "1":
                self._preview_token = self.jobs.request_preview_frame(
                    self.media,
                    self.current_position,
                    max(320, self.video_surface.width()),
                    max(180, self.video_surface.height()),
                )
            return
        try:
            self.video_placeholder.setPixmap(QPixmap())
            self.player.load(path)
            self.player.set_volume(0)
            if not self.player.play():
                raise EmbeddedPlayerError("VLC could not begin playback")
            self.player.disable_child_hwnd_input()
            self.video_placeholder.hide()
            self.play_button.setToolTip("Loading playback…")
            QTimer.singleShot(90, lambda: self._prime_player(0))
        except (EmbeddedPlayerError, OSError) as exc:
            self.player_error = str(exc)
            self.video_placeholder.setText("Embedded playback failed\nUsing static frame preview")
            self.video_placeholder.show()
            if self.media and os.environ.get("VCJ_TEST_HEADLESS") != "1":
                self._preview_token = self.jobs.request_preview_frame(
                    self.media,
                    self.current_position,
                    max(320, self.video_surface.width()),
                    max(180, self.video_surface.height()),
                )

    def _prime_player(self, attempt: int) -> None:
        if not self.player or not self.media:
            return
        current = self.player.get_time()
        state = self.player.state()
        if current < 0 and state in {0, 1, 2} and attempt < 35:
            QTimer.singleShot(70, lambda: self._prime_player(attempt + 1))
            return
        try:
            self.player.seek(self.current_position)
            self.player.pause(True)
            self.player.set_volume(self.volume_slider.value())
            self.player.set_rate(float(self.rate_combo.currentData()))
            self.player.disable_child_hwnd_input()
            self._set_play_button(False)
            self.video_surface.setFocus()
            self.status_label.setText("Playback ready — Left/Right seek 5s; Up/Down mark In/Out")
        except (EmbeddedPlayerError, OSError):
            pass

    def _preview_frame_ready(self, token: int, path: str) -> None:
        if token != self._preview_token or not path or not Path(path).exists():
            return
        if self.player and self.player.loaded:
            return
        pixmap = QPixmap(path)
        if not pixmap.isNull():
            self.video_placeholder.setText("")
            self.video_placeholder.setPixmap(
                pixmap.scaled(
                    self.video_surface.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self.video_placeholder.show()

    def _set_play_button(self, playing: bool) -> None:
        if self._play_button_playing is playing:
            return
        if not hasattr(self, "_play_icons"):
            self._play_icons = {
                False: self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay),
                True: self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPause),
            }
        self.play_button.setText("")
        self.play_button.setIcon(self._play_icons[playing])
        self.play_button.setAccessibleName("Pause" if playing else "Play")
        self._play_button_playing = playing

    def toggle_playback(self) -> None:
        self._clip_preview_end = None
        self.video_surface.setFocus()
        if not self.media:
            return
        if not self.player or not self.player.loaded:
            if self.player_error:
                self.status_label.setText(self.player_error)
            return
        try:
            if self.player.is_playing():
                self.player.pause(True)
                self.player.disable_child_hwnd_input()
                self._set_play_button(False)
                return
            if self.player.state() == 6:
                self.player.stop()
                self.player.play()
                target = 0.0 if self.current_position >= self.media.duration - 0.02 else self.current_position
                skip_to = self._preview_edit_skip_target(target)
                if skip_to is not None:
                    if skip_to < 0:
                        keep = self.project.edl.retained_ranges(self.media.duration)
                        target = keep[0].start if keep else 0.0
                    else:
                        target = skip_to
                QTimer.singleShot(50, lambda: self._resume_after_restart(target))
            else:
                if self.current_position >= self.media.duration - 0.02:
                    self.seek_to(0.0, smooth=False)
                skip_to = self._preview_edit_skip_target(self.current_position)
                if skip_to is not None:
                    if skip_to < 0:
                        keep = self.project.edl.retained_ranges(self.media.duration)
                        if keep:
                            self.seek_to(keep[0].start, smooth=False)
                    else:
                        self.seek_to(skip_to, smooth=False)
                self.player.play()
                self.player.disable_child_hwnd_input()
                QTimer.singleShot(35, lambda: self.player and self.player.seek(self.current_position))
            self._set_play_button(True)
        except (EmbeddedPlayerError, OSError) as exc:
            self.status_label.setText(str(exc))

    def _preview_edit_toggled(self, checked: bool) -> None:
        if checked:
            self.status_label.setText("Preview Edit ON — playback will automatically skip excluded sections.")
        else:
            self.status_label.setText("Preview Edit OFF — playing uncut source timeline.")

    def _preview_edit_skip_target(self, pos: float) -> float | None:
        """Return next kept timestamp to jump to when Preview Edit is ON, -1.0 to stop at end, or None."""
        if not self.media or not self.preview_edit_checkbox.isChecked() or self._clip_preview_end is not None:
            return None
        keep = self.project.edl.retained_ranges(self.media.duration)
        if not keep:
            return None
        for item in keep:
            if item.start - 0.06 <= pos < item.end - 0.05:
                return None
            if item.start >= pos - 0.02:
                return item.start
        return -1.0

    def _shuttle_back(self) -> None:
        if not self.media or self.jobs.export_active:
            return
        self.rate_combo.setCurrentIndex(1)  # reset to 1x
        self.keyboard_seek(-SEEK_STEP_SECONDS)

    def _shuttle_forward(self) -> None:
        if not self.media or self.jobs.export_active:
            return
        cur = self.rate_combo.currentIndex()
        if self.player and self.player.loaded and self.player.is_playing():
            nxt = min(self.rate_combo.count() - 1, max(1, cur + 1))
            self.rate_combo.setCurrentIndex(nxt)
            self.status_label.setText(f"Playback speed: {self.rate_combo.currentText()}")
        else:
            if cur < 1:
                self.rate_combo.setCurrentIndex(1)
            self.toggle_playback()

    def split_range_at_playhead(self) -> None:
        if not self.media or self.jobs.export_active:
            return
        pos = self.current_position
        ranges = list(self.project.edl.ranges)
        for idx, item in enumerate(ranges):
            if item.start + 0.15 < pos < item.end - 0.15:
                # Use a tiny sub-frame 4 ms seam (> 1 ms normalize merge tolerance) so both halves stay distinct
                left_r = TimeRange(item.start, round(pos - 0.002, 3))
                right_r = TimeRange(round(pos + 0.002, 3), item.end)
                new_ranges = ranges[:idx] + [left_r, right_r] + ranges[idx + 1 :]
                edl = self.project.edl.with_ranges(new_ranges, self.media.duration)
                self.selected_range = idx + 1
                self._apply_edl(edl, record_undo=True)
                self.status_label.setText(f"Split range #{idx + 1} at {format_time(pos)}")
                return
        self.status_label.setText("Place the playhead inside a marked range to split it (S).")

    def jump_range_boundary(self, direction: int) -> None:
        if not self.media or self.jobs.export_active:
            return
        points = sorted({round(v, 3) for r in self.project.edl.ranges for v in (r.start, r.end)})
        if not points:
            return
        tol = 0.05
        if direction < 0:
            cands = [p for p in points if p < self.current_position - tol]
            if cands:
                self.seek_to(cands[-1], smooth=True)
        else:
            cands = [p for p in points if p > self.current_position + tol]
            if cands:
                self.seek_to(cands[0], smooth=True)

    def run_cut_silence(self) -> None:
        if not self.media or self.jobs.export_active:
            return
        if not self.media.has_audio:
            QMessageBox.information(self, APP_NAME, "This video has no audio track to detect silence.")
            return
        self.cut_silence_button.setEnabled(False)
        self.status_label.setText("Detecting speech & silent dead air (offline Silero VAD)…")
        self._silence_cut_token = self.jobs.start_silence_cut(self.media)

    def _silence_cut_progress(self, token: int, frac: float, message: str) -> None:
        if token != self._silence_cut_token:
            return
        self.status_label.setText(f"Cut Silence ({int(round(frac * 100))}%): {message}")

    def _silence_cut_finished(self, token: int, payload: object) -> None:
        if token != self._silence_cut_token:
            return
        self.cut_silence_button.setEnabled(True)
        if not self.media:
            return
        try:
            _dur, raw_spans = payload  # type: ignore[misc]
        except Exception:
            return
        if not raw_spans:
            self.status_label.setText("Cut Silence: no speech sections were detected.")
            return
        ranges = [TimeRange(float(a), float(b)) for a, b in raw_spans]
        edl = EditDecisionList(remove_marked=False).with_ranges(ranges, self.media.duration)
        self.remove_button.setChecked(False)
        self.keep_button.setChecked(True)
        self.mode_summary_label.setText("Keep marked")
        self.selected_range = 0 if edl.ranges else -1
        self._apply_edl(edl, record_undo=True, range_meta={})
        kept = total_duration(edl.ranges)
        saved_pct = max(0, min(99, int(round((1.0 - kept / max(self.media.duration, 0.001)) * 100))))
        self.status_label.setText(
            f"Cut Silence kept {len(edl.ranges)} speech section(s) • {format_time(kept)} ({saved_pct}% shorter) — Ctrl+Z to undo."
        )

    def _silence_cut_failed(self, token: int, message: str) -> None:
        if token != self._silence_cut_token:
            return
        self.cut_silence_button.setEnabled(True)
        self.status_label.setText(f"Cut Silence failed: {message}")

    def _resume_after_restart(self, target: float) -> None:
        if self.player:
            self.player.seek(target)
            self.player.set_volume(self.volume_slider.value())
            self.player.disable_child_hwnd_input()

    def _poll_player(self) -> None:
        self._poll_windows_arrow_keys()
        if not self.player or not self.media or not self.player.loaded:
            return
        self.player.disable_child_hwnd_input()
        if self.seek_slider.is_dragging or (time.monotonic() - self._last_seek_wallclock) < 0.65:
            return
        try:
            value = self.player.get_time()
            if value >= 0 and self.player.is_playing():
                self._set_position(value, seek_player=False, smooth=False)
                self._set_play_button(True)
                if self._clip_preview_end is not None and value >= self._clip_preview_end:
                    stop_at = self._clip_preview_end
                    self._clip_preview_end = None
                    self.player.pause(True)
                    self._set_position(stop_at, seek_player=False, smooth=False)
                    self._set_play_button(False)
                elif (time.monotonic() - self._last_preview_skip_wallclock) >= 0.45:
                    skip_to = self._preview_edit_skip_target(value)
                    if skip_to is not None:
                        self._last_preview_skip_wallclock = time.monotonic()
                        if skip_to < 0:
                            self.player.pause(True)
                            self._set_play_button(False)
                            self.status_label.setText("Preview Edit reached the end of retained clips.")
                        else:
                            self._set_position(skip_to, seek_player=True, smooth=False)
            elif self.player.state() != 1:
                self._set_play_button(False)
                if self._clip_preview_end is not None and self.player.state() in {5, 6}:
                    self._clip_preview_end = None
        except (EmbeddedPlayerError, OSError):
            pass

    def preview_clip(self, start: float, end: float) -> None:
        """Seek to start, highlight [start..end] on timeline, and play until end."""
        if not self.media:
            return
        start_c = min(max(0.0, float(start)), self.media.duration)
        end_c = min(max(start_c, float(end)), self.media.duration)
        self.in_point = start_c
        self.out_point = end_c
        self.in_edit.setText(format_time(start_c))
        self.out_edit.setText(format_time(end_c))
        self.timeline.set_markers(start_c, end_c)
        self._sync_seeker_overlays()

        self._clip_preview_end = end_c if end_c > start_c + 0.05 else None
        self._last_seek_wallclock = time.monotonic()
        self._set_position(start_c, seek_player=True, smooth=False)

        if not self.player or not self.player.loaded:
            return
        try:
            if self.player.state() in {0, 5, 6, 7}:
                self.player.stop()
                self.player.play()
                QTimer.singleShot(50, lambda s=start_c: self._resume_after_restart(s))
            else:
                if not self.player.is_playing():
                    self.player.play()
                    self.player.disable_child_hwnd_input()
                QTimer.singleShot(35, lambda s=start_c: self.player and self.player.seek(s))
            self._set_play_button(True)
        except (EmbeddedPlayerError, OSError) as exc:
            self._clip_preview_end = None
            self.status_label.setText(str(exc))

    def stop_clip_preview(self) -> None:
        """Stop any active keyword-clip preview playback."""
        was_previewing = self._clip_preview_end is not None
        self._clip_preview_end = None
        if was_previewing and self.player and self.player.loaded and self.player.is_playing():
            try:
                self.player.pause(True)
                self._set_play_button(False)
            except (EmbeddedPlayerError, OSError):
                pass

    def _sync_position_from_player(self) -> None:
        """Only sync from the player clock while actively playing outside a seek burst."""
        if (time.monotonic() - self._last_seek_wallclock) < 0.65:
            return
        if self.player and self.player.loaded and self.player.is_playing():
            value = self.player.get_time()
            if value >= 0:
                self._set_position(value, seek_player=False, smooth=False)

    def _seeker_fraction_requested(self, fraction: float) -> None:
        self.video_surface.setFocus()
        if not self.media:
            return
        self._last_seek_wallclock = time.monotonic()
        target = min(max(0.0, float(fraction) * self.media.duration), self.media.duration)
        self._set_position(target, seek_player=True, smooth=True)

    def keyboard_seek(self, seconds: float = SEEK_STEP_SECONDS) -> None:
        """Rapidly move playback in 5-second steps with smooth visual and player transition."""
        if not self.media or self.jobs.export_active:
            return
        self.seek_relative(seconds, smooth=True)
        direction = "forward" if seconds >= 0 else "back"
        self.status_label.setText(
            f"Seeker {direction} {abs(seconds):.0f}s → {format_time(self.current_position)}"
        )

    def seek_to(self, position: float, smooth: bool = False) -> None:
        self._clip_preview_end = None
        self._last_seek_wallclock = time.monotonic()
        self._set_position(position, seek_player=True, smooth=smooth)

    def _set_position(self, position: float, seek_player: bool, smooth: bool = False) -> None:
        if not self.media:
            return
        previous_visual = self._visual_position if self._smooth_seek_timer.isActive() else self.current_position
        self.current_position = min(max(0.0, float(position)), self.media.duration)
        text = format_time(self.current_position)
        self.position_label.setText(text)
        if not self.position_edit.hasFocus():
            self.position_edit.setText(text)
        self.timeline.set_position(self.current_position, ensure_visible=seek_player)

        if smooth and abs(self.current_position - previous_visual) > 0.02 and os.environ.get("VCJ_TEST_HEADLESS") != "1":
            self._visual_position = previous_visual
            self._update_seeker_visuals(self._visual_position, animating=True, ensure_visible=True)
            if not self._smooth_seek_timer.isActive():
                self._smooth_seek_timer.start()
        else:
            self._smooth_seek_timer.stop()
            self._visual_position = self.current_position
            self._update_seeker_visuals(self.current_position, animating=False, ensure_visible=seek_player)

        if seek_player:
            now = time.monotonic()
            if now - self._last_player_seek_wallclock >= 0.055:
                self._commit_player_seek()
            else:
                self._player_seek_timer.start()
        self.project = replace(self.project, position=self.current_position)

    def _update_seeker_visuals(self, position: float, animating: bool, ensure_visible: bool = False) -> None:
        if not self.media or self.media.duration <= 0:
            self.seek_slider.blockSignals(True)
            self.seek_slider.setValue(0)
            self.seek_slider.blockSignals(False)
            return
        if not self.seek_slider.is_dragging:
            fraction = min(1.0, max(0.0, position / self.media.duration))
            self.seek_slider.blockSignals(True)
            self.seek_slider.setValue(int(round(fraction * self.seek_slider.maximum())))
            self.seek_slider.blockSignals(False)
        self.timeline.set_visual_position(position, animating=animating, ensure_visible=ensure_visible)

    def _tick_smooth_seek(self) -> None:
        if not self.media:
            self._smooth_seek_timer.stop()
            return
        diff = self.current_position - self._visual_position
        if abs(diff) <= 0.02:
            self._visual_position = self.current_position
            self._smooth_seek_timer.stop()
            self._update_seeker_visuals(self.current_position, animating=False, ensure_visible=True)
            return
        self._visual_position += diff * 0.38
        self._update_seeker_visuals(self._visual_position, animating=True, ensure_visible=True)

    def _commit_player_seek(self) -> None:
        self._player_seek_timer.stop()
        if not self.media:
            return
        self._last_player_seek_wallclock = time.monotonic()
        if self.player and self.player.loaded:
            try:
                state = self.player.state()
                if state in {0, 5, 6, 7}:
                    self.player.stop()
                    self.player.play()
                    QTimer.singleShot(45, lambda: self.player and self.player.seek(self.current_position))
                    QTimer.singleShot(85, lambda: self.player and self.player.pause(True))
                else:
                    self.player.seek(self.current_position)
                self.player.disable_child_hwnd_input()
            except (EmbeddedPlayerError, OSError):
                pass
        elif os.environ.get("VCJ_TEST_HEADLESS") != "1":
            self._preview_token = self.jobs.request_preview_frame(
                self.media,
                self.current_position,
                max(320, self.video_surface.width()),
                max(180, self.video_surface.height()),
            )

    def seek_relative(self, seconds: float, smooth: bool = True) -> None:
        if self.media:
            self._sync_position_from_player()
            self._last_seek_wallclock = time.monotonic()
            self._set_position(self.current_position + float(seconds), seek_player=True, smooth=smooth)
            self.video_surface.setFocus()

    def frame_step(self, direction: int) -> None:
        if not self.media or self.jobs.export_active:
            return
        if self.player and self.player.loaded and self.player.is_playing():
            self.player.pause(True)
        self._frame_token = self.jobs.request_frame_step(self.media, self.current_position, direction)
        self.status_label.setText("Finding exact frame timestamp…")

    def _frame_step_ready(self, token: int, value: float) -> None:
        if token != self._frame_token:
            return
        self.seek_to(value, smooth=False)
        self.status_label.setText("Frame stepped using source timestamps")

    def _position_entry_commit(self) -> None:
        if not self.media:
            return
        try:
            self.seek_to(parse_timecode(self.position_edit.text()), smooth=True)
            self.video_surface.setFocus()
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def _in_entry_commit(self) -> None:
        if not self.media:
            return
        try:
            value = min(max(0.0, parse_timecode(self.in_edit.text())), self.media.duration)
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        self.in_point = value
        if self.out_point < self.in_point:
            self.out_point = self.in_point
            self.out_edit.setText(format_time(self.out_point))
        self.in_edit.setText(format_time(self.in_point))
        self.timeline.set_markers(self.in_point, self.out_point)
        self._sync_seeker_overlays()
        self.video_surface.setFocus()

    def _out_entry_commit(self) -> None:
        if not self.media:
            return
        try:
            value = min(max(0.0, parse_timecode(self.out_edit.text())), self.media.duration)
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        self.out_point = value
        if self.in_point > self.out_point:
            self.in_point = self.out_point
            self.in_edit.setText(format_time(self.in_point))
        self.out_edit.setText(format_time(self.out_point))
        self.timeline.set_markers(self.in_point, self.out_point)
        self._sync_seeker_overlays()
        self.video_surface.setFocus()

    def _volume_changed(self, value: int) -> None:
        if hasattr(self, "volume_value_label"):
            self.volume_value_label.setText(f"{int(value)}%")
        if self.player:
            self.player.set_volume(value)

    def _rate_changed(self) -> None:
        if self.player:
            self.player.set_rate(float(self.rate_combo.currentData()))

    # ------------------------------- edits -------------------------------

    def _sync_seeker_overlays(self) -> None:
        duration = self.media.duration if self.media else 0.0
        self.seek_slider.set_overlay_state(
            duration,
            self.project.edl.ranges,
            self.project.edl.remove_marked,
            self.in_point,
            self.out_point,
        )

    def set_in(self) -> None:
        self.video_surface.setFocus()
        if not self.media:
            return
        self._sync_position_from_player()
        self.in_point = self.current_position
        self.mark_in_active = True
        if self.out_point < self.in_point:
            self.out_point = self.in_point
        self.in_edit.setText(format_time(self.in_point))
        self.out_edit.setText(format_time(self.out_point))
        self.timeline.set_markers(self.in_point, self.out_point)
        self._sync_seeker_overlays()
        self.status_label.setText("In point set")

    def set_out(self) -> None:
        self.video_surface.setFocus()
        if not self.media:
            return
        self._sync_position_from_player()
        self.out_point = self.current_position
        if self.in_point > self.out_point:
            self.in_point = self.out_point
        self.in_edit.setText(format_time(self.in_point))
        self.out_edit.setText(format_time(self.out_point))
        self.timeline.set_markers(self.in_point, self.out_point)
        self._sync_seeker_overlays()
        if self.mark_in_active and self.auto_add_checkbox.isChecked():
            self.add_range()

    def add_range(self) -> None:
        self.video_surface.setFocus()
        if not self.media:
            return
        try:
            item = TimeRange(parse_timecode(self.in_edit.text()), parse_timecode(self.out_edit.text())).clamped(self.media.duration)
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        if item.duration < max(self.media.frame_duration * 0.5, 0.005):
            self.status_label.setText("Marked range is too short")
            return
        new_edl = self.project.edl.add(item, self.media.duration)
        self.mark_in_active = False
        self._apply_edl(new_edl, record_undo=True)
        self.status_label.setText("Range added — Ctrl+Z to undo")

    def _apply_edl(
        self,
        edl: EditDecisionList,
        record_undo: bool,
        range_meta: dict | None = None,
    ) -> None:
        if not self.media:
            return
        if range_meta is None:
            from sentence_segmenter import merge_range_metadata

            next_meta = merge_range_metadata(edl.ranges, existing_meta=self.project.range_meta)
        else:
            next_meta = dict(range_meta)
        if edl == self.project.edl and next_meta == (self.project.range_meta or {}):
            return
        if record_undo:
            self.undo_stack.append((self.project.edl, dict(self.project.range_meta or {})))
            if len(self.undo_stack) > 200:
                del self.undo_stack[:40]
            self.redo_stack.clear()
        self.project = replace(self.project, edl=edl, range_meta=next_meta)
        self.selected_range = min(self.selected_range, len(edl.ranges) - 1)
        self._refresh_ranges()
        self._schedule_autosave()

    def _mode_changed(self, button_id: int) -> None:
        remove_marked = button_id == 0
        self.mode_summary_label.setText("Remove marked" if remove_marked else "Keep marked")
        self.video_surface.setFocus()
        if not self.media:
            return
        self._apply_edl(self.project.edl.with_mode(remove_marked), record_undo=True)

    def _range_selection_changed(self) -> None:
        rows = sorted({item.row() for item in self.range_table.selectedItems()})
        self.selected_range = rows[0] if rows else -1
        self.timeline.set_ranges(self.project.edl.ranges, self.project.edl.remove_marked, self.selected_range, self.project.range_meta)
        self._update_selection_hint(rows)
        self.delete_button.setEnabled(
            bool(self.media) and not self.jobs.export_active and (bool(rows) or 0 <= self.selected_range < len(self.project.edl.ranges))
        )

    def _update_selection_hint(self, rows: Sequence[int]) -> None:
        if not hasattr(self, "selection_hint_label"):
            return
        count = len(rows)
        if count <= 0:
            self.selection_hint_label.setText("")
        elif count == 1:
            self.selection_hint_label.setText(f"#{rows[0] + 1} selected")
        else:
            self.selection_hint_label.setText(f"{count} selected")

    def _timeline_range_selected(self, index: int) -> None:
        self.selected_range = index
        self.range_table.selectRow(index)

    def _timeline_boundary_changed(self, index: int, start: float, end: float) -> None:
        if not self.media:
            return
        old_ranges = self.project.edl.ranges
        updated_meta = dict(self.project.range_meta or {})
        if 0 <= index < len(old_ranges):
            old_item = old_ranges[index]
            old_key = f"{old_item.start:.3f}-{old_item.end:.3f}"
            if old_key in updated_meta:
                entry = updated_meta.pop(old_key)
                clamped = TimeRange(start, end).clamped(self.media.duration)
                updated_meta[f"{clamped.start:.3f}-{clamped.end:.3f}"] = entry
        new_edl = self.project.edl.replace_range(index, TimeRange(start, end), self.media.duration)
        from sentence_segmenter import merge_range_metadata

        final_meta = merge_range_metadata(new_edl.ranges, existing_meta=updated_meta)
        self._apply_edl(new_edl, record_undo=True, range_meta=final_meta)
        self.status_label.setText("Range boundary updated")

    def _timeline_range_created(self, start: float, end: float) -> None:
        if not self.media:
            return
        self._apply_edl(self.project.edl.add(TimeRange(start, end), self.media.duration), record_undo=True)
        self.in_point, self.out_point = start, end
        self.in_edit.setText(format_time(start))
        self.out_edit.setText(format_time(end))
        self.timeline.set_markers(start, end)
        self._sync_seeker_overlays()

    def _range_double_clicked(self, row: int, _column: int) -> None:
        if 0 <= row < len(self.project.edl.ranges):
            item = self.project.edl.ranges[row]
            self.in_point, self.out_point = item.start, item.end
            self.in_edit.setText(format_time(item.start))
            self.out_edit.setText(format_time(item.end))
            self.timeline.set_markers(item.start, item.end)
            self._sync_seeker_overlays()
            self.seek_to(item.start, smooth=True)
            self.video_surface.setFocus()

    def delete_selected_ranges(self) -> None:
        self.video_surface.setFocus()
        if not self.media:
            return
        rows = sorted({item.row() for item in self.range_table.selectedItems()})
        if not rows and 0 <= self.selected_range < len(self.project.edl.ranges):
            rows = [self.selected_range]
        if not rows:
            return
        self._apply_edl(self.project.edl.delete_indices(rows, self.media.duration), record_undo=True)

    def clear_ranges(self) -> None:
        self.video_surface.setFocus()
        if self.media and self.project.edl.ranges:
            self._apply_edl(self.project.edl.with_ranges((), self.media.duration), record_undo=True, range_meta={})

    def undo(self) -> None:
        self.video_surface.setFocus()
        if not self.media or not self.undo_stack:
            return
        self.redo_stack.append((self.project.edl, dict(self.project.range_meta or {})))
        prev_edl, prev_meta = self.undo_stack.pop()
        self.project = replace(self.project, edl=prev_edl, range_meta=dict(prev_meta))
        self.selected_range = min(self.selected_range, len(prev_edl.ranges) - 1)
        self._refresh_ranges()
        self._schedule_autosave()
        self.status_label.setText("Edit undone")

    def redo(self) -> None:
        self.video_surface.setFocus()
        if not self.media or not self.redo_stack:
            return
        self.undo_stack.append((self.project.edl, dict(self.project.range_meta or {})))
        next_edl, next_meta = self.redo_stack.pop()
        self.project = replace(self.project, edl=next_edl, range_meta=dict(next_meta))
        self.selected_range = min(self.selected_range, len(next_edl.ranges) - 1)
        self._refresh_ranges()
        self._schedule_autosave()
        self.status_label.setText("Edit restored")

    def _refresh_ranges(self) -> None:
        ranges = self.project.edl.ranges
        if not ranges:
            self.selected_range = -1
        elif self.selected_range >= len(ranges):
            self.selected_range = len(ranges) - 1
        self.range_table.blockSignals(True)
        self.range_table.setRowCount(len(ranges))
        range_meta = self.project.range_meta or {}
        idx_font = QFont("Segoe UI")
        idx_font.setPointSizeF(8.0)
        time_font = QFont("Consolas")
        time_font.setPointSizeF(8.5)
        idx_color = QColor("#6f839e")
        time_color = QColor("#e5eef9")
        len_color = QColor("#96abc6")
        for row, item in enumerate(ranges):
            values = (str(row + 1), format_time(item.start), format_time(item.end), format_time(item.duration))
            meta = range_meta.get(f"{item.start:.3f}-{item.end:.3f}")
            tooltip = ""
            if isinstance(meta, dict):
                kws = ", ".join(meta.get("keywords") or [])
                sent = str(meta.get("sentence") or "").strip()
                if kws and sent:
                    tooltip = f"[{kws}] {sent}"
                elif sent or kws:
                    tooltip = sent or kws
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if column == 0:
                    cell.setFont(idx_font)
                    cell.setForeground(idx_color)
                elif column == 3:
                    cell.setFont(time_font)
                    cell.setForeground(len_color)
                else:
                    cell.setFont(time_font)
                    cell.setForeground(time_color)
                if tooltip:
                    cell.setToolTip(tooltip)
                self.range_table.setItem(row, column, cell)
        if 0 <= self.selected_range < len(ranges):
            self.range_table.selectRow(self.selected_range)
            self._update_selection_hint([self.selected_range])
        else:
            self.range_table.clearSelection()
            self._update_selection_hint([])
        self.range_table.blockSignals(False)
        action = "removed" if self.project.edl.remove_marked else "kept"
        if ranges:
            self.range_summary.setText(f"{len(ranges)} ranges · {format_time(total_duration(ranges))} {action}")
        else:
            self.range_summary.setText("0 ranges")
        self.remove_button.setChecked(self.project.edl.remove_marked)
        self.keep_button.setChecked(not self.project.edl.remove_marked)
        self.mode_summary_label.setText("Remove marked" if self.project.edl.remove_marked else "Keep marked")
        self.timeline.set_ranges(ranges, self.project.edl.remove_marked, self.selected_range, self.project.range_meta)
        self._sync_seeker_overlays()
        can_edit = bool(self.media) and not self.jobs.export_active
        self.undo_button.setEnabled(bool(self.undo_stack) and can_edit)
        self.redo_button.setEnabled(bool(self.redo_stack) and can_edit)
        self.delete_button.setEnabled(can_edit and 0 <= self.selected_range < len(ranges))
        self.clear_button.setEnabled(can_edit and bool(ranges))
        if self._keyword_dialog is not None:
            self._keyword_dialog.set_existing_range_count(len(ranges))
        self._refresh_export_plan()

    # ------------------------------ timeline -----------------------------

    def _timeline_view_changed(self, _start: float, _end: float) -> None:
        if self.media:
            self.asset_timer.start()

    def _request_timeline_assets(self) -> None:
        if not self.media or self.jobs.export_active:
            return
        start, end = self.timeline.visible_range()
        self._asset_token = self.jobs.request_timeline_assets(self.media, start, end, self.timeline.width())

    def _timeline_assets_ready(self, token: int, payload: dict) -> None:
        if token != self._asset_token:
            return
        self.timeline.set_assets(
            str(payload.get("thumbnail") or ""),
            str(payload.get("waveform") or ""),
            float(payload.get("start") or 0.0),
            float(payload.get("end") or 0.0),
        )

    def timeline_zoom_fit(self) -> None:
        self.timeline.zoom_fit()
        self.video_surface.setFocus()

    def analyze_suggestions(self) -> None:
        self.video_surface.setFocus()
        if not self.media or self.jobs.export_active:
            return
        self.status_label.setText("Analyzing scene changes and black sections…")
        self.analyze_button.setEnabled(False)
        self._suggestion_token = self.jobs.analyze_suggestions(self.media)

    def _suggestions_ready(self, token: int, payload: dict) -> None:
        if token != self._suggestion_token:
            return
        self.scene_markers = list(payload.get("scenes") or [])
        self.black_ranges = list(payload.get("black_ranges") or [])
        self.timeline.set_suggestions(self.scene_markers, self.black_ranges)
        self.analyze_button.setEnabled(True)
        self.status_label.setText(f"Found {len(self.scene_markers)} scene cuts and {len(self.black_ranges)} black sections")

    def seek_scene(self, direction: int) -> None:
        self.video_surface.setFocus()
        if not self.scene_markers:
            return
        tolerance = 0.05
        if direction < 0:
            candidates = [value for value in self.scene_markers if value < self.current_position - tolerance]
            if candidates:
                self.seek_to(candidates[-1], smooth=True)
        else:
            candidates = [value for value in self.scene_markers if value > self.current_position + tolerance]
            if candidates:
                self.seek_to(candidates[0], smooth=True)

    # ------------------------------ analysis -----------------------------

    def _keyframes_ready(self, token: int, values: list[float]) -> None:
        if token != self._keyframe_token:
            return
        self.keyframes = list(values)
        self.status_label.setText(f"Smart export ready — {len(values)} keyframes indexed")
        self._refresh_export_plan()

    def _analysis_failed(self, _token: int, message: str) -> None:
        self.analyze_button.setEnabled(True)
        self.status_label.setText(message)

    def _relayout_sidebar(self) -> None:
        for widget in (
            getattr(self, "export_options_panel", None),
            getattr(self, "_plan_box", None),
            getattr(self, "_stream_card", None),
            getattr(self, "_export_card", None),
            getattr(self, "_right_panel", None),
        ):
            if widget is None:
                continue
            layout = widget.layout()
            if layout is not None:
                layout.invalidate()
                layout.activate()
            widget.updateGeometry()

    def _toggle_streams_drawer(self, expanded: bool) -> None:
        self.stream_table.setVisible(expanded)
        self._sync_streams_toggle_label()
        self._relayout_sidebar()

    def _sync_streams_toggle_label(self) -> None:
        if not hasattr(self, "streams_toggle_button"):
            return
        arrow = "▼" if self.streams_toggle_button.isChecked() else "►"
        count = self.stream_table.rowCount()
        suffix = f" ({count})" if count > 0 else ""
        self.streams_toggle_button.setText(f"{arrow} Streams{suffix}")

    def _toggle_export_options(self, expanded: bool) -> None:
        self.export_options_panel.setVisible(expanded)
        self._sync_export_options_toggle_label()
        self._relayout_sidebar()

    def _sync_export_options_toggle_label(self) -> None:
        if not hasattr(self, "export_options_toggle"):
            return
        arrow = "▼" if self.export_options_toggle.isChecked() else "►"
        marker = " •" if self.deep_validation.isChecked() else ""
        self.export_options_toggle.setText(f"Options{marker} {arrow}")

    def _refresh_streams(self, selected_mode: str | None = None, realigned_audio: bool = False) -> None:
        if not self.media:
            self.stream_table.setRowCount(0)
            self.stream_table.setFixedHeight(68)
            self.stream_note.setText("No source")
            self._sync_streams_toggle_label()
            return
        streams = self.media.streams
        self.stream_table.setRowCount(len(streams))
        visible_rows = min(max(len(streams), 1), 4)
        self.stream_table.setFixedHeight(24 + visible_rows * 22)
        rendered = selected_mode not in {None, "Fast Copy"}
        primary_video_seen = False
        dropped = 0
        muted_col = QColor("#8ea3bd")
        drop_col = QColor("#d48a94")
        reenc_col = QColor("#cfa667")
        for row, stream in enumerate(streams):
            keep = True
            if rendered:
                if stream.codec_type == "video":
                    keep = not primary_video_seen
                    primary_video_seen = True
                elif stream.codec_type == "audio":
                    keep = True
                else:
                    keep = False
            if not keep:
                dropped += 1
            language = stream.language or "—"
            if realigned_audio and stream.codec_type == "audio":
                action = "Re-encode"
            else:
                action = "Preserve" if not rendered else ("Render" if keep else "Drop")
            for column, value in enumerate((stream.codec_type.title(), stream.codec_name.upper(), language, action)):
                cell = QTableWidgetItem(value)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if column == 3:
                    if action == "Drop":
                        cell.setForeground(drop_col)
                    elif action == "Re-encode":
                        cell.setForeground(reenc_col)
                    else:
                        cell.setForeground(muted_col)
                self.stream_table.setItem(row, column, cell)
        if realigned_audio:
            self.stream_note.setText("Video copied; audio re-encoded for sync")
        elif rendered and dropped:
            self.stream_note.setText(f"{dropped} secondary stream(s) omitted")
        elif rendered:
            self.stream_note.setText("Primary streams rendered")
        else:
            self.stream_note.setText("All streams preserved")
        self._sync_streams_toggle_label()

    # ------------------------------- export ------------------------------

    def _export_settings_changed(self, *_args) -> None:
        self.project = replace(self.project, export=ExportSettings(
            mode=str(self.export_mode_combo.currentData()),
            hardware_preference=str(self.encoder_combo.currentData()),
            deep_validation=self.deep_validation.isChecked(),
            join_transition=str(self.transition_combo.currentData() or "clean"),
        ))
        self._sync_export_options_toggle_label()
        self._refresh_export_plan()
        self._schedule_autosave()

    def _output_changed(self, value: str) -> None:
        self.project = replace(self.project, output=value)
        self._refresh_export_plan()
        self._schedule_autosave()

    def choose_output(self) -> None:
        if not self.media:
            return
        source = Path(self.media.path)
        value, _ = QFileDialog.getSaveFileName(
            self,
            "Export edited video",
            self.output_edit.text() or str(source.with_name(source.stem + "_edited" + source.suffix)),
            f"Same container (*{source.suffix});;All files (*.*)",
        )
        if value:
            self.output_edit.setText(value)
        self.video_surface.setFocus()

    def _refresh_export_plan(self) -> None:
        if not self.media:
            self.plan_label.setText("Open a video to begin.")
            self.plan_warning_label.hide()
            self.export_detail_label.clear()
            self.export_detail_label.hide()
            self._relayout_sidebar()
            return
        keep = self.project.edl.retained_ranges(self.media.duration)
        if not keep:
            if not self.project.edl.remove_marked and not self.project.edl.ranges:
                self.plan_label.setText("Mark ranges to keep before exporting.")
            else:
                self.plan_label.setText("No video remains after current edits.")
            self.plan_warning_label.hide()
            self.export_detail_label.clear()
            self.export_detail_label.hide()
            self.export_button.setEnabled(False)
            self._relayout_sidebar()
            return
        self.export_button.setEnabled(not self.jobs.export_active)
        if not self.keyframes:
            self.plan_label.setText(f"Retained {format_time(total_duration(keep))} · analyzing keyframes…")
            self.plan_warning_label.hide()
            self.export_detail_label.clear()
            self.export_detail_label.hide()
            self._refresh_streams(None)
            self._relayout_sidebar()
            return
        output = self.output_edit.text().strip() or self.project.output or self.media.path
        transition = str(self.transition_combo.currentData() or "clean")
        try:
            plan = build_export_plan(
                self.media, keep, str(self.export_mode_combo.currentData()), self.keyframes, output,
                join_transition=transition,
            )
            realigned_audio = any("audio is re-encoded" in warning.lower() for warning in plan.warnings)
            detail = {
                "Fast Copy": "stream copy • no video generation",
                "GOP-Edge Smart Render": "only cut-edge GOPs re-encoded",
                "Accurate Same-Format": "frame accurate • source-matched bitrate",
            }.get(plan.selected_mode, plan.description)
            if realigned_audio:
                detail = "video copied • audio re-encoded for sync"
            eff_trans = transition if plan.selected_mode == "Accurate Same-Format" and len(plan.working_ranges) > 1 else "clean"
            trans_note = {
                "dip_black": " · dip to black",
                "cross_dissolve": " · cross-dissolve",
            }.get(eff_trans, "")
            hardware = available_hardware_encoders(self.tools, self.media)
            gpu_short = f" · GPU ({hardware[0]})" if hardware and plan.selected_mode == "Accurate Same-Format" else ""
            gpu_full = f" • GPU: {', '.join(hardware)}" if hardware and plan.selected_mode == "Accurate Same-Format" else ""
            out_dur = planned_output_duration(plan.working_ranges, eff_trans)
            size_short = ""
            size_full = ""
            if self.media.size > 0 and self.media.duration > 0 and out_dur > 0:
                ratio = min(1.0, max(0.0, out_dur / self.media.duration))
                est_mb = (self.media.size * ratio) / (1024.0 * 1024.0)
                est_str = f"~{est_mb / 1024.0:.2f} GB" if est_mb >= 1024.0 else (f"~{est_mb:.0f} MB" if est_mb >= 10.0 else f"~{est_mb:.1f} MB")
                saved_pct = max(0, min(99, int(round((1.0 - ratio) * 100))))
                size_short = f" · {est_str}"
                size_full = f" • Est. {est_str} ({saved_pct}% smaller)"
            compact_summary = f"{plan.selected_mode} · {format_time(out_dur)}{size_short}{trans_note}{gpu_short}"
            full_detail = f"{plan.selected_mode} • {detail}{trans_note.replace(' · ', ' • ')} • {format_time(out_dur)}{size_full}{gpu_full}"
            extra_lines = [detail]
            if size_full:
                extra_lines.append(size_full.lstrip(" • "))
            if hardware and plan.selected_mode == "Accurate Same-Format":
                extra_lines.append(f"GPU encoders: {', '.join(hardware)}")
            if plan.warnings:
                warning_text = plan.warnings[0]
                self.plan_warning_label.setText(f"Note: {warning_text}")
                self.plan_warning_label.setToolTip(warning_text)
                self.plan_warning_label.show()
                extra_lines.append(f"Note: {warning_text}")
                full_tooltip = f"{full_detail}\n\n{warning_text}"
            else:
                self.plan_warning_label.setText("")
                self.plan_warning_label.hide()
                full_tooltip = full_detail
            self.plan_label.setText(compact_summary)
            self.plan_label.setToolTip(full_tooltip)
            drawer_text = "\n".join(extra_lines)
            self.export_detail_label.setText(drawer_text)
            self.export_detail_label.setVisible(bool(drawer_text))
            self._refresh_streams(plan.selected_mode, realigned_audio)
            self._relayout_sidebar()
        except VideoEngineError as exc:
            self.plan_label.setText(str(exc))
            self.plan_warning_label.hide()
            self.export_detail_label.clear()
            self.export_detail_label.hide()
            self._relayout_sidebar()

    def start_export(self) -> None:
        self.video_surface.setFocus()
        if not self.media or self.jobs.export_active:
            return
        keep = self.project.edl.retained_ranges(self.media.duration)
        if not keep:
            return
        output = self.output_edit.text().strip()
        if not output:
            self.choose_output()
            output = self.output_edit.text().strip()
        if not output:
            return
        output_path = Path(output).resolve()
        if output_path == Path(self.media.path).resolve():
            QMessageBox.warning(self, APP_NAME, "Choose a different output filename; the source cannot be overwritten.")
            return
        if output_path.exists():
            answer = QMessageBox.question(self, APP_NAME, "The output file exists. Replace it?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        if not self.keyframes:
            self.status_label.setText("Smart analysis is still running. Export will be available when indexing finishes.")
            return
        chapter_titles: list[str] = []
        meta_map = self.project.range_meta if isinstance(self.project.range_meta, dict) else {}
        for idx_k, item in enumerate(keep, 1):
            key = f"{item.start:.3f}-{item.end:.3f}"
            entry = meta_map.get(key)
            title = ""
            if isinstance(entry, dict):
                kws = ", ".join(str(k) for k in (entry.get("keywords") or ()) if k)
                sent = str(entry.get("sentence") or "").strip()
                if kws and sent:
                    title = f"{kws}: {sent[:55]}"
                elif kws:
                    title = kws
                elif sent:
                    title = sent[:60]
            chapter_titles.append(title or f"Clip {idx_k} ({format_time(item.start, with_ms=False)})")
        snapshot = ExportJobSnapshot.create(
            self.media,
            keep,
            str(output_path),
            str(self.export_mode_combo.currentData()),
            self.keyframes,
            str(self.encoder_combo.currentData()),
            self.deep_validation.isChecked(),
            join_transition=str(self.transition_combo.currentData() or "clean"),
            chapter_titles=chapter_titles,
        )
        self.project = replace(self.project, output=str(output_path))
        self.output_edit.setText(str(output_path))
        if self.jobs.start_export(snapshot):
            self.status_label.setText("Preparing export…")
            self.export_progress.setValue(0)

    def _export_state_changed(self, active: bool) -> None:
        for widget in self.edit_lock_widgets:
            widget.setEnabled(not active)
        self.play_button.setEnabled(True)
        self.volume_slider.setEnabled(True)
        self.export_button.setVisible(not active)
        self.export_progress.setVisible(active)
        self.cancel_export_button.setVisible(active)
        self._relayout_sidebar()
        if self._keyword_dialog is not None:
            self._keyword_dialog.set_export_active(active)
        if self._batch_dialog is not None:
            self._batch_dialog.set_main_export_active(active)
        if not active:
            self._set_editor_enabled(self.media is not None)
            self._refresh_ranges()

    def _export_progress(self, value: float, message: str) -> None:
        if value < 0:
            self.export_progress.setRange(0, 0)
        else:
            if self.export_progress.maximum() == 0:
                self.export_progress.setRange(0, 1000)
            self.export_progress.setValue(int(max(0.0, min(1.0, value)) * 1000))
        self.status_label.setText(message)

    def _export_finished(self, result) -> None:
        self.export_progress.setRange(0, 1000)
        self.export_progress.setValue(1000)
        self.status_label.setText("Export complete")
        validation = "full decode" if result.validation_mode == "full" else "structural + cut-boundary"
        details = (
            f"Created: {result.output_path}\n\n"
            f"Duration: {format_time(result.actual_duration)}\n"
            f"Video: {result.video_codec.upper()}\n"
            f"Mode: {result.used_mode}\n"
            f"Encoder: {result.encoder_name or 'stream copy'}\n"
            f"Validation: {validation}"
        )
        QMessageBox.information(self, "Export complete", details)

    def _export_failed(self, message: str) -> None:
        self.export_progress.setRange(0, 1000)
        self.export_progress.setValue(0)
        if message == "Export cancelled":
            self.status_label.setText(message)
        else:
            self.status_label.setText("Export failed")
            QMessageBox.critical(self, APP_NAME, message)

    # --------------------------- autosave/recovery -----------------------

    def _schedule_autosave(self) -> None:
        if self.media and not self._closing:
            self.autosave_timer.start()

    def _write_recovery(self) -> None:
        if not self.media:
            return
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            current = replace(self.project, position=self.current_position)
            current_key = os.path.normcase(os.path.abspath(current.source))
            projects = [
                project for project in self._read_recovery_projects()
                if os.path.normcase(os.path.abspath(project.source)) != current_key
            ]
            projects.insert(0, current)
            payload = {
                "version": 1,
                "projects": [project.to_dict() for project in projects[:MAX_RECOVERY_PROJECTS]],
            }
            temporary = RECOVERY_HISTORY_FILE.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temporary.replace(RECOVERY_HISTORY_FILE)
        except OSError:
            pass

    def _read_recovery_projects(self) -> list[ProjectState]:
        projects: list[ProjectState] = []
        if RECOVERY_HISTORY_FILE.exists():
            try:
                payload = json.loads(RECOVERY_HISTORY_FILE.read_text(encoding="utf-8"))
                entries = payload.get("projects", []) if isinstance(payload, dict) else []
                if not isinstance(entries, list):
                    entries = []
                for entry in entries:
                    if isinstance(entry, dict):
                        try:
                            project = ProjectState.from_dict(entry)
                        except (KeyError, TypeError, ValueError):
                            continue
                        if project.source:
                            projects.append(project)
            except (OSError, json.JSONDecodeError):
                pass
        elif RECOVERY_FILE.exists():
            try:
                project = ProjectState.load(RECOVERY_FILE)
                if project.source:
                    projects.append(project)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass

        unique: list[ProjectState] = []
        seen: set[str] = set()
        for project in projects:
            key = os.path.normcase(os.path.abspath(project.source))
            if key not in seen:
                unique.append(project)
                seen.add(key)
            if len(unique) >= MAX_RECOVERY_PROJECTS:
                break
        return unique

    def _populate_recovery_menu(self) -> None:
        self.recovery_menu.clear()
        projects = self._read_recovery_projects()
        if not projects:
            self.recovery_menu.addAction("No saved edits available").setEnabled(False)
            return
        for index, project in enumerate(projects, start=1):
            source = Path(project.source)
            label = f"{index}. {source.name}"
            if not source.is_file():
                label += " (source missing)"
            action = self.recovery_menu.addAction(label)
            action.setToolTip(project.source)
            action.setEnabled(source.is_file())
            action.triggered.connect(
                lambda _checked=False, saved_project=project: self._restore_recovery(saved_project)
            )

    def _restore_recovery(self, project: ProjectState) -> None:
        if self.jobs.export_active:
            return
        if not project.source or not Path(project.source).is_file():
            QMessageBox.warning(self, APP_NAME, "The source video for this saved edit is no longer available.")
            return
        self.project_path = None
        self.open_source(project.source, project)

    # -------------------------- keyword auto-find ------------------------

    def open_keyword_finder(self) -> None:
        if not self.media or self.jobs.export_active:
            return
        from keyword_dialog import KeywordScanDialog

        if self._keyword_dialog is not None:
            self._keyword_dialog.set_existing_range_count(len(self.project.edl.ranges))
            self._keyword_dialog.set_export_active(self.jobs.export_active)
            if self._keyword_dialog.isMinimized():
                self._keyword_dialog.showNormal()
            else:
                self._keyword_dialog.show()
            self._keyword_dialog.fit_to_available_screen(use_preferred=False, center=False)
            self._keyword_dialog.raise_()
            self._keyword_dialog.activateWindow()
            self._keyword_dialog.keywords_edit.setFocus()
            return

        dlg = KeywordScanDialog(
            self.media.path,
            parent=self,
            media_info=self.media,
            existing_range_count=len(self.project.edl.ranges),
            ffprobe_exe=self.tools.ffprobe,
        )
        dlg.scanRequested.connect(self._keyword_scan_requested)
        dlg.cancelRequested.connect(self._keyword_scan_cancelled)
        dlg.seekRequested.connect(lambda sec: self.seek_to(sec, smooth=False))
        dlg.previewClipRequested.connect(self.preview_clip)
        dlg.stopPreviewRequested.connect(self.stop_clip_preview)
        dlg.applyClipsRequested.connect(self._apply_keyword_clips)
        dlg.finished.connect(self._keyword_dialog_closed)
        self._keyword_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        dlg.keywords_edit.setFocus()

    def _keyword_dialog_closed(self, _result: int = 0) -> None:
        self.stop_clip_preview()
        self.jobs.cancel_keyword_scan()
        dlg = self._keyword_dialog
        self._keyword_dialog = None
        if dlg is not None:
            dlg.deleteLater()
        if not self._closing:
            self.video_surface.setFocus()

    def _keyword_scan_requested(self, settings, force_rescan: bool = False) -> None:
        if not self.media or self.jobs.export_active:
            return
        self._keyword_token = self.jobs.start_keyword_scan(
            self.media.path,
            settings,
            force_rescan=bool(force_rescan),
            media_info=self.media,
        )
        self.status_label.setText("Scanning video for keywords...")

    def _keyword_scan_cancelled(self) -> None:
        self.jobs.cancel_keyword_scan()
        self.status_label.setText("Keyword scan cancelled")

    def _keyword_scan_progress(self, token: int, fraction: float, message: str) -> None:
        if token != self._keyword_token:
            return
        self.status_label.setText(message)
        if self._keyword_dialog is not None:
            self._keyword_dialog.on_scan_progress(fraction, message)

    def _keyword_scan_finished(self, token: int, result) -> None:
        if token != self._keyword_token:
            return
        self.status_label.setText(
            f"Keyword scan finished: {len(result.clips)} sentence clip(s) found ({result.words_count:,} words)"
        )
        if self._keyword_dialog is not None:
            self._keyword_dialog.on_scan_finished(result)

    def _keyword_scan_failed(self, token: int, message: str) -> None:
        if token != self._keyword_token:
            return
        self.status_label.setText(message)
        if self._keyword_dialog is not None:
            self._keyword_dialog.on_scan_failed(message)

    def _apply_keyword_clips(self, clips: list, auto_save_vcj: bool, append: bool = False) -> None:
        if not self.media or not clips or self.jobs.export_active:
            return
        from auto_vcj import default_keyword_project_path
        from sentence_segmenter import merge_range_metadata

        new_ranges = [clip.time_range for clip in clips]
        if append and self.project.edl.ranges:
            combined_ranges = (*self.project.edl.ranges, *new_ranges)
            existing_meta = self.project.range_meta
        else:
            combined_ranges = tuple(new_ranges)
            existing_meta = None

        new_edl = EditDecisionList(remove_marked=False).with_ranges(combined_ranges, self.media.duration)
        meta = merge_range_metadata(new_edl.ranges, existing_meta=existing_meta, new_clips=clips)
        self._apply_edl(new_edl, record_undo=True, range_meta=meta)

        if new_edl.ranges:
            target_start = clips[0].time_range.clamped(self.media.duration).start
            best_idx = 0
            for idx, r in enumerate(new_edl.ranges):
                if r.start <= target_start <= r.end + 0.02:
                    best_idx = idx
                    break
            self.selected_range = best_idx
            self._refresh_ranges()
            self.seek_to(new_edl.ranges[best_idx].start, smooth=False)

        saved_msg = ""
        if auto_save_vcj:
            try:
                proj_path = default_keyword_project_path(self.media.path)
                to_save = replace(self.project, position=self.current_position)
                to_save.save(proj_path)
                self.project_path = proj_path
                saved_msg = f" • Saved {proj_path.name}"
            except OSError as exc:
                saved_msg = f" • Project save warning: {exc}"

        verb = "Added" if append else "Loaded"
        self.status_label.setText(
            f"{verb} {len(clips)} keyword clip(s) ({len(new_edl.ranges)} total in Keep mode){saved_msg}"
        )
        if self._keyword_dialog is not None:
            self._keyword_dialog.on_clips_applied(len(clips), len(new_edl.ranges), append, saved_msg)

    # ------------------------ batch keyword export -----------------------

    def open_batch_processor(self, initial_paths: Sequence[str | Path] | None = None) -> None:
        from batch_keyword_dialog import BatchKeywordDialog

        if self._batch_dialog is not None:
            if initial_paths:
                self._batch_dialog.add_paths(initial_paths)
            self._batch_dialog.set_main_export_active(self.jobs.export_active)
            if self._batch_dialog.isMinimized():
                self._batch_dialog.showNormal()
            else:
                self._batch_dialog.show()
            self._batch_dialog.fit_to_available_screen(use_preferred=False, center=False)
            self._batch_dialog.raise_()
            self._batch_dialog.activateWindow()
            return

        default_mode = str(self.export_mode_combo.currentData() or "Smart Auto")
        default_hw = str(self.encoder_combo.currentData() or "auto")
        default_transition = str(self.transition_combo.currentData() or "clean")
        dlg = BatchKeywordDialog(
            parent=self,
            initial_paths=initial_paths or (),
            default_export_mode=default_mode,
            default_hardware_preference=default_hw,
            default_join_transition=default_transition,
        )
        dlg.set_main_export_active(self.jobs.export_active)
        dlg.startBatchRequested.connect(self._start_batch_keyword_export)
        dlg.cancelBatchRequested.connect(self.jobs.cancel_batch_keyword_export)
        dlg.openProjectRequested.connect(lambda p: self._load_project_path(Path(p)))
        dlg.finished.connect(self._batch_dialog_closed)
        self._batch_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _batch_dialog_closed(self, _result: int = 0) -> None:
        self.jobs.cancel_batch_keyword_export()
        dlg = self._batch_dialog
        self._batch_dialog = None
        if dlg is not None:
            dlg.deleteLater()
        if not self._closing:
            self.video_surface.setFocus()

    def _start_batch_keyword_export(
        self,
        video_paths: list[str],
        settings,
        output_dir: str,
        save_project: bool,
        export_trimmed_video: bool,
        export_mode: str,
        hardware_preference: str,
        force_rescan: bool,
    ) -> None:
        if self.jobs.export_active or self.jobs.batch_active:
            return
        self._batch_token = self.jobs.start_batch_keyword_export(
            video_paths,
            settings,
            output_dir=output_dir,
            save_project=save_project,
            export_trimmed_video=export_trimmed_video,
            export_mode=export_mode,
            hardware_preference=hardware_preference,
            deep_validation=self.deep_validation.isChecked(),
            force_rescan=force_rescan,
            join_transition=getattr(settings, "join_transition", "clean"),
        )

    def _batch_state_changed(self, active: bool) -> None:
        self.export_button.setEnabled((not active) and (not self.jobs.export_active) and (self.media is not None))
        if active:
            self.status_label.setText("Batch keyword processing running...")

    def _batch_item_progress(self, token: int, item_idx: int, total: int, frac: float, message: str) -> None:
        if token != self._batch_token:
            return
        if self._batch_dialog is not None:
            self._batch_dialog.on_item_progress(item_idx, total, frac, message)
            self.status_label.setText(f"Batch: {self._batch_dialog.status_label.text()}")
        else:
            self.status_label.setText(f"Batch [{item_idx + 1}/{total}] {message}")

    def _batch_item_finished(self, token: int, item_idx: int, result) -> None:
        if token != self._batch_token:
            return
        if self._batch_dialog is not None:
            self._batch_dialog.on_item_finished(item_idx, result)
            if self.jobs.batch_active:
                self.status_label.setText(f"Batch: {self._batch_dialog.status_label.text()}")

    def _batch_finished(self, token: int, summary) -> None:
        if token != self._batch_token:
            return
        self.status_label.setText(
            f"Batch finished: {summary.done_count} exported, "
            f"{summary.no_matches_count} no matches, {summary.failed_count} failed"
        )
        if self._batch_dialog is not None:
            self._batch_dialog.on_batch_finished(summary)

    def _batch_failed(self, token: int, message: str) -> None:
        if token != self._batch_token:
            return
        self.status_label.setText(message)
        if self._batch_dialog is not None:
            self._batch_dialog.on_batch_failed(message)

    # ----------------------------- utilities -----------------------------

    def _set_editor_enabled(self, enabled: bool) -> None:
        for widget in self.edit_lock_widgets:
            widget.setEnabled(enabled)
        self.open_button.setEnabled(not self.jobs.export_active)
        self.load_project_button.setEnabled(not self.jobs.export_active)
        self.save_project_button.setEnabled(enabled and not self.jobs.export_active)
        self.keywords_button.setEnabled(enabled and not self.jobs.export_active)
        self.play_button.setEnabled(enabled)
        self.volume_slider.setEnabled(enabled)
        self.rate_combo.setEnabled(enabled)
        if enabled:
            self.undo_button.setEnabled(bool(self.undo_stack))
            self.redo_button.setEnabled(bool(self.redo_stack))
            self.delete_button.setEnabled(0 <= self.selected_range < len(self.project.edl.ranges))
            self.clear_button.setEnabled(bool(self.project.edl.ranges))

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _restore_ui_settings(self) -> None:
        geometry = self.settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
            self._fit_window_to_available_screen()
            QTimer.singleShot(0, self._fit_window_to_available_screen)
        splitter = self.settings.value("splitter")
        layout_version = int(self.settings.value("ui_layout_version", 0) or 0)
        if splitter and layout_version >= UI_LAYOUT_VERSION:
            self.splitter.restoreState(splitter)
        volume = int(self.settings.value("volume", 80))
        self.volume_slider.setValue(volume)
        self.volume_value_label.setText(f"{volume}%")
        self.auto_add_checkbox.setChecked(str(self.settings.value("auto_add", "true")).lower() != "false")

    def _fit_window_to_available_screen(self) -> None:
        if self.isMaximized() or self.isFullScreen():
            return
        app = QApplication.instance()
        if app is None:
            return
        frame = self.frameGeometry()
        screen = QApplication.screenAt(frame.center()) or QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        frame_w = max(0, frame.width() - self.width())
        frame_h = max(0, frame.height() - self.height())
        max_client_w = max(self.minimumWidth(), available.width() - frame_w)
        max_client_h = max(self.minimumHeight(), available.height() - frame_h)
        width = min(max(self.width(), self.minimumWidth()), max_client_w)
        height = min(max(self.height(), self.minimumHeight()), max_client_h)
        total_w = width + frame_w
        total_h = height + frame_h
        x = min(max(frame.x(), available.left()), max(available.left(), available.right() - total_w + 1))
        y = min(max(frame.y(), available.top()), max(available.top(), available.bottom() - total_h + 1))
        self.resize(width, height)
        self.move(x, y)

    def _save_ui_settings(self) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("splitter", self.splitter.saveState())
        self.settings.setValue("ui_layout_version", UI_LAYOUT_VERSION)
        self.settings.setValue("volume", self.volume_slider.value())
        self.settings.setValue("auto_add", self.auto_add_checkbox.isChecked())

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        if self.jobs.export_active:
            return
        files = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if not files:
            return
        if len(files) > 1 or any(p.is_dir() for p in files):
            from auto_vcj import collect_video_paths

            videos = collect_video_paths(files)
            if len(videos) >= 2 or (len(videos) == 1 and any(p.is_dir() for p in files)):
                self.open_batch_processor(videos)
                event.acceptProposedAction()
                return
            if len(videos) == 1:
                self.open_source(str(videos[0]))
                event.acceptProposedAction()
                return
            self.status_label.setText("No supported video files were found in the dropped items.")
            event.acceptProposedAction()
            return
        path = files[0]
        if path.name.lower().endswith((".vcj.json", ".json")):
            self._load_project_path(path)
        else:
            self.open_source(str(path))
        event.acceptProposedAction()

    def closeEvent(self, event) -> None:
        self._closing = True
        self._clip_preview_end = None
        if self._keyword_dialog is not None:
            try:
                self._keyword_dialog.close()
            except Exception:
                pass
            self._keyword_dialog = None
        if self._batch_dialog is not None:
            try:
                self._batch_dialog.close()
            except Exception:
                pass
            self._batch_dialog = None
        self._smooth_seek_timer.stop()
        self._player_seek_timer.stop()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        if self.jobs.export_active:
            self.jobs.cancel_export()
        self.jobs.cancel_background()
        self._write_recovery()
        self._save_ui_settings()
        if self.player:
            self.player.close()
            self.player = None
        try:
            self.jobs.pool.waitForDone(1500)
        except Exception:
            pass
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyle("Fusion")
    window = PremiumMainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
