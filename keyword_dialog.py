from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLayout,
    QLayoutItem,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from auto_vcj import KeywordScanResult, _SHARED_PUNCTUATOR
from keyword_scanner import (
    ASR_MODELS,
    KeywordPresetSettings,
    SubtitleSource,
    WordItem,
    delete_named_preset,
    get_asr_model_spec,
    is_audio_non_english,
    list_subtitle_sources,
    load_named_presets,
    models_status,
    parse_queries,
    save_named_preset,
)
from sentence_segmenter import SentenceClip, build_sentence_clips
from video_engine import format_time


def _format_est_size(bytes_val: float) -> str:
    mb = max(0.0, float(bytes_val)) / (1024.0 * 1024.0)
    if mb >= 1024.0:
        return f"~{mb / 1024.0:.2f} GB"
    if mb >= 10.0:
        return f"~{mb:.0f} MB"
    return f"~{mb:.1f} MB"


class FlowLayout(QLayout):
    """Responsive horizontal layout that wraps controls onto new lines when narrowed."""

    def __init__(self, parent: Optional[QWidget] = None, margin: int = 0, h_spacing: int = 6, v_spacing: int = 5) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h_space = h_spacing
        self._v_space = v_spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def horizontalSpacing(self) -> int:
        if self._h_space >= 0:
            return self._h_space
        return self._smart_spacing(QStyle.PixelMetric.PM_LayoutHorizontalSpacing)

    def verticalSpacing(self) -> int:
        if self._v_space >= 0:
            return self._v_space
        return self._smart_spacing(QStyle.PixelMetric.PM_LayoutVerticalSpacing)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            w = item.widget()
            if w is not None and not w.isVisibleTo(self.parentWidget()):
                continue
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x = effective.x()
        y = effective.y()
        line_height = 0
        h_space = self.horizontalSpacing()
        v_space = self.verticalSpacing()

        for item in self._items:
            w = item.widget()
            if w is not None and not w.isVisibleTo(self.parentWidget()):
                continue
            hint = item.sizeHint()
            next_x = x + hint.width() + h_space
            if next_x - h_space > effective.right() + 1 and line_height > 0:
                x = effective.x()
                y = y + line_height + v_space
                next_x = x + hint.width() + h_space
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y() + margins.bottom()

    def _smart_spacing(self, pm: QStyle.PixelMetric) -> int:
        parent = self.parent()
        if parent is None:
            return 6
        if parent.isWidgetType():
            return parent.style().pixelMetric(pm, None, parent)
        return parent.spacing()


def configure_dialog_window_flags(dialog: QDialog) -> None:
    """Give modeless tool dialogs full Minimize / Maximize / Close controls and resize grip."""
    dialog.setWindowFlags(
        Qt.WindowType.Window
        | Qt.WindowType.WindowSystemMenuHint
        | Qt.WindowType.WindowMinimizeButtonHint
        | Qt.WindowType.WindowMaximizeButtonHint
        | Qt.WindowType.WindowCloseButtonHint
    )
    dialog.setSizeGripEnabled(True)


def fit_dialog_to_screen(
    dialog: QDialog,
    preferred_width: int,
    preferred_height: int,
    *,
    use_preferred: bool = True,
    center: bool = True,
) -> None:
    """Clamp a dialog's full window frame (including title bar) inside the usable screen area above the taskbar."""
    if dialog.isMaximized() or dialog.isFullScreen():
        return
    app = QApplication.instance()
    if app is None:
        return

    parent = dialog.parentWidget()
    screen = None
    if dialog.isVisible():
        screen = QApplication.screenAt(dialog.frameGeometry().center())
    if screen is None and parent is not None:
        screen = parent.screen() or QApplication.screenAt(parent.frameGeometry().center())
    if screen is None:
        screen = dialog.screen() or QApplication.primaryScreen()
    if screen is None:
        return

    available = screen.availableGeometry()
    frame = dialog.frameGeometry()
    geom = dialog.geometry()
    frame_w = max(0, frame.width() - geom.width())
    frame_h = max(0, frame.height() - geom.height())
    if frame_h == 0 and sys.platform == "win32" and QApplication.platformName().lower() == "windows":
        # Conservative title bar + border reserve before Windows DWM realizes the frame
        frame_h = 38
        frame_w = max(frame_w, 16)

    hard_max_w = max(320, available.width() - frame_w)
    hard_max_h = max(260, available.height() - frame_h)
    margin_x = 24 if available.width() >= 760 else 8
    margin_y = 20 if available.height() >= 560 else 8
    comfort_max_w = max(320, available.width() - frame_w - margin_x)
    comfort_max_h = max(260, available.height() - frame_h - margin_y)

    # Ensure minimumSize itself never exceeds the usable screen area
    cur_min_w = dialog.minimumWidth()
    cur_min_h = dialog.minimumHeight()
    clamped_min_w = min(cur_min_w, hard_max_w)
    clamped_min_h = min(cur_min_h, hard_max_h)
    if clamped_min_w != cur_min_w or clamped_min_h != cur_min_h:
        dialog.setMinimumSize(clamped_min_w, clamped_min_h)

    if use_preferred:
        target_w = max(clamped_min_w, min(preferred_width, comfort_max_w))
        target_h = max(clamped_min_h, min(preferred_height, comfort_max_h))
    else:
        target_w = max(clamped_min_w, min(dialog.width(), hard_max_w))
        target_h = max(clamped_min_h, min(dialog.height(), hard_max_h))

    if dialog.width() != target_w or dialog.height() != target_h:
        dialog.resize(target_w, target_h)

    total_w = target_w + frame_w
    total_h = target_h + frame_h

    if center:
        if parent is not None and parent.isVisible():
            anchor = parent.frameGeometry().center()
        else:
            anchor = available.center()
        x = anchor.x() - total_w // 2
        y = anchor.y() - total_h // 2
    else:
        x = frame.x()
        y = frame.y()

    min_x = available.left()
    max_x = max(min_x, available.right() - total_w + 1)
    min_y = available.top()
    max_y = max(min_y, available.bottom() - total_h + 1)
    x = min(max(x, min_x), max_x)
    y = min(max(y, min_y), max_y)
    dialog.move(x, y)


def _configure_compact_combo(combo: QComboBox, min_chars: int = 14) -> None:
    """Allow combo boxes to shrink smoothly without widening the parent dialog."""
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(min_chars)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)


class KeywordScanDialog(QDialog):
    """Non-blocking interactive dialog for offline keyword detection & section selection."""

    DEFAULT_WIDTH = 940
    DEFAULT_HEIGHT = 650

    scanRequested = Signal(object, bool)  # KeywordPresetSettings, force_rescan
    cancelRequested = Signal()
    seekRequested = Signal(float)
    previewClipRequested = Signal(float, float)  # start, end
    stopPreviewRequested = Signal()
    applyClipsRequested = Signal(list, bool, bool)  # list[SentenceClip], auto_save_vcj, append

    def __init__(
        self,
        video_path: str,
        parent=None,
        settings: Optional[KeywordPresetSettings] = None,
        media_info: object = None,
        existing_range_count: int = 0,
        ffprobe_exe: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.video_path = video_path
        self.media_info = media_info
        self.ffprobe_exe = ffprobe_exe
        self.settings = settings or KeywordPresetSettings.load()
        self._existing_range_count = max(0, int(existing_range_count))
        self._subtitle_sources: list[SubtitleSource] = []
        self._clips: list[SentenceClip] = []
        self._words: list[WordItem] = []
        self._rms_envelope: object = None
        self._clicked_word_idx: Optional[int] = None
        self._named_presets: dict[str, KeywordPresetSettings] = {}
        self._loading_ui = False
        self._scan_duration: float = float(getattr(media_info, "duration", 0.0) or 0.0) if media_info is not None else 0.0
        self._scanning = False
        self._export_active = False
        self._updating_table = False
        self._initial_fit_done = False

        self._live_recut_timer = QTimer(self)
        self._live_recut_timer.setSingleShot(True)
        self._live_recut_timer.setInterval(160)
        self._live_recut_timer.timeout.connect(self._recompute_clips_live)

        self.setModal(False)
        configure_dialog_window_flags(self)
        self.setWindowTitle("Auto-Find Keywords & Section Selection")
        self.setMinimumSize(620, 440)
        self._build_ui()
        self._reload_presets_combo()
        self._load_settings_into_ui()
        self._populate_source_options(preserve_mode=self.settings.source_mode)
        self._refresh_source_summary()
        self._refresh_model_badge()
        self._sync_controls_enabled()
        self._update_selection_summary()
        self.fit_to_available_screen(use_preferred=True, center=True)

    def fit_to_available_screen(self, *, use_preferred: bool = False, center: bool = False) -> None:
        fit_dialog_to_screen(
            self,
            self.DEFAULT_WIDTH,
            self.DEFAULT_HEIGHT,
            use_preferred=use_preferred,
            center=center,
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._initial_fit_done:
            self._initial_fit_done = True
            self.fit_to_available_screen(use_preferred=True, center=True)
            QTimer.singleShot(0, lambda: self.fit_to_available_screen(use_preferred=False, center=True))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(6)

        # ---- Pinned Header ----
        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel("Auto-Find Keywords & Cut Natural Sentences")
        title.setObjectName("sectionTitle")
        title.setToolTip(title.text())
        title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        header.addWidget(title, 1)
        self.model_badge = QLabel()
        self.model_badge.setObjectName("seekerBadge")
        header.addWidget(self.model_badge)
        root.addLayout(header)

        self.source_lbl = QLabel()
        self.source_lbl.setObjectName("muted")
        self.source_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        root.addWidget(self.source_lbl)

        # ---- Scrollable Workspace (keeps dialog freely resizable on any screen) ----
        self.body_scroll = QScrollArea()
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.body_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.body_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.body_scroll.setMinimumSize(0, 180)

        body = QWidget()
        body.setObjectName("dialogScrollBody")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 2, 0)
        body_layout.setSpacing(7)

        # ---- Keyword & Settings Card ----
        cfg_card = QFrame()
        cfg_card.setObjectName("card")
        cfg_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        cfg_layout = QVBoxLayout(cfg_card)
        cfg_layout.setContentsMargins(10, 8, 10, 8)
        cfg_layout.setSpacing(6)

        kw_label = QLabel("KEYWORDS (separate multiple words or phrases with commas; press Enter to scan)")
        kw_label.setObjectName("eyebrow")
        cfg_layout.addWidget(kw_label)

        kw_row = QHBoxLayout()
        kw_row.setSpacing(6)
        self.keywords_edit = QLineEdit()
        self.keywords_edit.setPlaceholderText("e.g., important, summary, takeaway, conclusion")
        self.keywords_edit.returnPressed.connect(self._on_keywords_return_pressed)
        kw_row.addWidget(self.keywords_edit, 1)

        self.clear_kw_btn = self._button("Clear", self._clear_keywords_clicked)
        self.clear_kw_btn.setToolTip("Clear keyword input to enter a new keyword")
        kw_row.addWidget(self.clear_kw_btn)

        self.save_preset_btn = self._button("Save Preset", self._save_preset_clicked)
        self.save_preset_btn.setToolTip("Save these keywords and options as your permanent default")
        kw_row.addWidget(self.save_preset_btn)
        cfg_layout.addLayout(kw_row)

        excl_preset_row = QHBoxLayout()
        excl_preset_row.setSpacing(6)
        excl_preset_row.addWidget(QLabel("Exclude:"))
        self.exclude_edit = QLineEdit()
        self.exclude_edit.setPlaceholderText("Optional words/phrases to skip (e.g., not important, sponsor)")
        self.exclude_edit.setToolTip("Skip keyword matches whose sentence contains any of these words/phrases")
        self.exclude_edit.textChanged.connect(self._schedule_live_recut)
        excl_preset_row.addWidget(self.exclude_edit, 2)

        excl_preset_row.addWidget(QLabel("Profile:"))
        self.preset_combo = QComboBox()
        _configure_compact_combo(self.preset_combo, min_chars=10)
        self.preset_combo.setToolTip("Load a saved named keyword profile")
        self.preset_combo.currentIndexChanged.connect(self._preset_combo_changed)
        excl_preset_row.addWidget(self.preset_combo, 1)

        self.save_named_preset_btn = self._button("Save As…", self._save_named_preset_clicked)
        self.save_named_preset_btn.setToolTip("Save current keywords, excludes, and timing options as a named profile")
        excl_preset_row.addWidget(self.save_named_preset_btn)

        self.del_named_preset_btn = self._button("Del", self._delete_named_preset_clicked)
        self.del_named_preset_btn.setToolTip("Delete the selected named profile")
        excl_preset_row.addWidget(self.del_named_preset_btn)
        cfg_layout.addLayout(excl_preset_row)

        src_model_row = QHBoxLayout()
        src_model_row.setSpacing(8)
        src_model_row.addWidget(QLabel("Source:"))
        self.source_combo = QComboBox()
        _configure_compact_combo(self.source_combo, min_chars=14)
        self.source_combo.setToolTip(
            "Auto uses Offline English Speech AI for English audio, or English subtitles automatically when audio is non-English"
        )
        self.source_combo.currentIndexChanged.connect(self._source_selection_changed)
        src_model_row.addWidget(self.source_combo, 1)

        src_model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        _configure_compact_combo(self.model_combo, min_chars=16)
        for tier_key in ("fast", "accurate", "hotwords"):
            spec = ASR_MODELS[tier_key]
            self.model_combo.addItem(spec.label, spec.tier)
        self.model_combo.setToolTip(
            "Fast: quick CPU Parakeet 110M CTC • Accurate: higher-accuracy Parakeet TDT 0.6B with native punctuation • Keyword-Boosted: Zipformer beam-search hotword biasing"
        )
        self.model_combo.currentIndexChanged.connect(self._refresh_model_badge)
        src_model_row.addWidget(self.model_combo, 1)
        cfg_layout.addLayout(src_model_row)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(12)
        self.smart_match_cb = QCheckBox("Smart Match")
        self.smart_match_cb.setToolTip("Match plurals, homophones, and accent variations")
        self.smart_match_cb.toggled.connect(self._schedule_live_recut)
        self.autosave_cb = QCheckBox("Auto-save .vcj.json")
        self.autosave_cb.setToolTip("Automatically save a .vcj.json project when applying clips")
        self.force_rescan_cb = QCheckBox("Force fresh scan")
        self.force_rescan_cb.setToolTip("Ignore cached word timestamps and re-transcribe audio from scratch")
        quick_row.addWidget(self.smart_match_cb)
        quick_row.addWidget(self.autosave_cb)
        quick_row.addWidget(self.force_rescan_cb)
        quick_row.addStretch(1)

        self.advanced_toggle_btn = QPushButton("Timing && Audio Options ▸")
        self.advanced_toggle_btn.setObjectName("subtleToggle")
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.setChecked(False)
        self.advanced_toggle_btn.setAutoDefault(False)
        self.advanced_toggle_btn.setDefault(False)
        self.advanced_toggle_btn.setToolTip("Show or hide speech normalization, punctuation, snap, and timing margins")
        self.advanced_toggle_btn.toggled.connect(self._toggle_advanced_options)
        quick_row.addWidget(self.advanced_toggle_btn)
        cfg_layout.addLayout(quick_row)

        # ---- Collapsible Advanced Timing & Audio Panel ----
        self.advanced_panel = QWidget()
        self.advanced_panel.setObjectName("transparentPanel")
        adv_layout = QVBoxLayout(self.advanced_panel)
        adv_layout.setContentsMargins(0, 4, 0, 0)
        adv_layout.setSpacing(6)

        adv_sep = QFrame()
        adv_sep.setFrameShape(QFrame.Shape.HLine)
        adv_sep.setObjectName("subtleDivider")
        adv_layout.addWidget(adv_sep)

        adv_checks = QHBoxLayout()
        adv_checks.setSpacing(14)
        self.punct_cb = QCheckBox("Sentence punctuation")
        self.punct_cb.toggled.connect(self._refresh_model_badge)
        self.punct_cb.toggled.connect(self._schedule_live_recut)
        self.snap_cb = QCheckBox("Silence-trough snap")
        self.snap_cb.toggled.connect(self._sync_controls_enabled)
        self.snap_cb.toggled.connect(self._schedule_live_recut)
        self.preprocess_cb = QCheckBox("Normalize speech audio")
        self.preprocess_cb.setToolTip(
            "Apply high-pass + dynamic loudness normalization before VAD/ASR to improve quiet or noisy dialogue"
        )
        adv_checks.addWidget(self.punct_cb)
        adv_checks.addWidget(self.snap_cb)
        adv_checks.addWidget(self.preprocess_cb)
        adv_checks.addStretch(1)
        adv_layout.addLayout(adv_checks)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)

        self.buffer_spin = QDoubleSpinBox()
        self.buffer_spin.setRange(0.0, 15.0)
        self.buffer_spin.setSingleStep(0.25)
        self.buffer_spin.setSuffix(" s")
        self.buffer_spin.setToolTip(
            "Buffer added before/after a cut when no adjacent sentence is available within this gap (default 3.5 s)"
        )

        self.pad_spin = QDoubleSpinBox()
        self.pad_spin.setRange(0.0, 2.0)
        self.pad_spin.setSingleStep(0.05)
        self.pad_spin.setDecimals(2)
        self.pad_spin.setSuffix(" s")
        self.pad_spin.setToolTip("Breathing margin around outer captured sentence boundaries")

        self.pause_spin = QDoubleSpinBox()
        self.pause_spin.setRange(0.2, 3.0)
        self.pause_spin.setSingleStep(0.1)
        self.pause_spin.setDecimals(2)
        self.pause_spin.setSuffix(" s")
        self.pause_spin.setToolTip("Silence gap treated as a natural sentence boundary")

        self.merge_spin = QDoubleSpinBox()
        self.merge_spin.setRange(0.0, 15.0)
        self.merge_spin.setSingleStep(0.5)
        self.merge_spin.setDecimals(1)
        self.merge_spin.setSuffix(" s")
        self.merge_spin.setToolTip(
            "Keep nearby active-speech clips as one continuous stream when separated by up to this gap (never bridges dead silence)"
        )

        self.snap_spin = QSpinBox()
        self.snap_spin.setRange(25, 400)
        self.snap_spin.setSingleStep(25)
        self.snap_spin.setSuffix(" ms")
        self.snap_spin.setToolTip("Audio search window for snapping edges to the quietest frame")

        self.context_spin = QSpinBox()
        self.context_spin.setRange(0, 3)
        self.context_spin.setPrefix("±")
        self.context_spin.setSuffix(" sent")
        self.context_spin.setToolTip(
            "Full sentences captured before and after each keyword sentence (0 = keyword sentence only; ±1 = previous + current + next)"
        )

        self.after_effect_spin = QDoubleSpinBox()
        self.after_effect_spin.setRange(0.0, 4.0)
        self.after_effect_spin.setSingleStep(0.2)
        self.after_effect_spin.setDecimals(1)
        self.after_effect_spin.setSuffix(" s")
        self.after_effect_spin.setToolTip(
            "Hold clip end up to this long when post-speech laughter/applause/reaction audio is active (adds 0 s when quiet or flat music)"
        )

        self.min_clip_spin = QDoubleSpinBox()
        self.min_clip_spin.setRange(0.0, 12.0)
        self.min_clip_spin.setSingleStep(0.5)
        self.min_clip_spin.setDecimals(1)
        self.min_clip_spin.setSuffix(" s")
        self.min_clip_spin.setToolTip(
            "Minimum clip floor to prevent tiny 1–2 s blip cuts (no effect on normal clips already above this length)"
        )

        for spin in (
            self.buffer_spin,
            self.pad_spin,
            self.pause_spin,
            self.merge_spin,
            self.snap_spin,
            self.context_spin,
            self.after_effect_spin,
            self.min_clip_spin,
        ):
            spin.setMinimumHeight(26)
            spin.setMaximumWidth(96)
            spin.valueChanged.connect(self._schedule_live_recut)

        grid.addWidget(QLabel("Fallback buffer:"), 0, 0)
        grid.addWidget(self.buffer_spin, 0, 1)
        grid.addWidget(QLabel("Sentence pad:"), 0, 2)
        grid.addWidget(self.pad_spin, 0, 3)
        grid.addWidget(QLabel("Pause break:"), 0, 4)
        grid.addWidget(self.pause_spin, 0, 5)
        grid.addWidget(QLabel("Bridge gap:"), 1, 0)
        grid.addWidget(self.merge_spin, 1, 1)
        grid.addWidget(QLabel("Audio snap:"), 1, 2)
        grid.addWidget(self.snap_spin, 1, 3)
        grid.addWidget(QLabel("Context:"), 1, 4)
        grid.addWidget(self.context_spin, 1, 5)
        grid.addWidget(QLabel("After-effect:"), 2, 0)
        grid.addWidget(self.after_effect_spin, 2, 1)
        grid.addWidget(QLabel("Min clip:"), 2, 2)
        grid.addWidget(self.min_clip_spin, 2, 3)
        grid.setColumnStretch(6, 1)
        adv_layout.addLayout(grid)

        self.advanced_panel.setVisible(False)
        cfg_layout.addWidget(self.advanced_panel)
        body_layout.addWidget(cfg_card)

        # ---- Progress & Scan Controls ----
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(6)
        self.scan_btn = self._button("Scan Video for Keywords", self._start_scan_clicked)
        self.scan_btn.setObjectName("primary")
        ctrl_row.addWidget(self.scan_btn)

        self.cancel_btn = self._button("Cancel Scan", self._cancel_clicked)
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.setEnabled(False)
        ctrl_row.addWidget(self.cancel_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        ctrl_row.addWidget(self.progress_bar, 1)
        body_layout.addLayout(ctrl_row)

        self.status_label = QLabel(
            "Ready. Enter keywords and click Scan — subsequent scans on the same video reuse cached speech timestamps."
        )
        self.status_label.setObjectName("muted")
        self.status_label.setWordWrap(True)
        body_layout.addWidget(self.status_label)

        # ---- Section Selection & Preview Toolbar (wraps cleanly on narrow windows) ----
        toolbar_row = QHBoxLayout()
        toolbar_row.setSpacing(8)
        sel_container = QWidget()
        sel_container.setObjectName("dialogScrollBody")
        sel_flow = FlowLayout(sel_container, margin=0, h_spacing=5, v_spacing=4)

        self.select_all_btn = self._button("Select All", lambda: self._set_all_checked(True))
        self.select_none_btn = self._button("Select None", lambda: self._set_all_checked(False))
        self.invert_sel_btn = self._button("Invert", self._invert_checked)
        self.preview_btn = self._button("Preview Clip", self._preview_selected_row)
        self.preview_btn.setToolTip("Seek and play the highlighted clip from start to end in the video player")
        self.stop_preview_btn = self._button("Stop", self._stop_preview_clicked)
        self.stop_preview_btn.setToolTip("Pause clip preview playback")
        self.nudge_start_minus_btn = self._button("Start -0.25s", lambda: self._nudge_selected_clip(start_delta=-0.25))
        self.nudge_start_plus_btn = self._button("Start +0.25s", lambda: self._nudge_selected_clip(start_delta=0.25))
        self.nudge_end_minus_btn = self._button("End -0.25s", lambda: self._nudge_selected_clip(end_delta=-0.25))
        self.nudge_end_plus_btn = self._button("End +0.25s", lambda: self._nudge_selected_clip(end_delta=0.25))

        for btn in (
            self.select_all_btn,
            self.select_none_btn,
            self.invert_sel_btn,
            self.preview_btn,
            self.stop_preview_btn,
            self.nudge_start_minus_btn,
            self.nudge_start_plus_btn,
            self.nudge_end_minus_btn,
            self.nudge_end_plus_btn,
        ):
            sel_flow.addWidget(btn)
        for btn in (
            self.nudge_start_minus_btn,
            self.nudge_start_plus_btn,
            self.nudge_end_minus_btn,
            self.nudge_end_plus_btn,
        ):
            btn.setToolTip("Fine-tune the selected clip boundary by 0.25 seconds")

        toolbar_row.addWidget(sel_container, 1)

        self.selection_summary_label = QLabel("No clips detected yet")
        self.selection_summary_label.setObjectName("muted")
        self.selection_summary_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        toolbar_row.addWidget(self.selection_summary_label, 0, Qt.AlignmentFlag.AlignTop)
        body_layout.addLayout(toolbar_row)

        # ---- Resizable Results Table + Transcript Inspector Splitter ----
        self.results_splitter = QSplitter(Qt.Orientation.Vertical)
        self.results_splitter.setChildrenCollapsible(False)
        self.results_splitter.setMinimumHeight(164)
        self.results_splitter.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)

        self.results_table = QTableWidget(0, 7)
        self.results_table.setMinimumHeight(84)
        self.results_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.results_table.setHorizontalHeaderLabels(
            ["Keep", "#", "Start", "End", "Len", "Keyword", "Detected Sentence"]
        )
        hdr = self.results_table.horizontalHeader()
        for col in range(6):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.verticalHeader().setDefaultSectionSize(26)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.cellDoubleClicked.connect(self._row_double_clicked)
        self.results_table.itemChanged.connect(self._table_item_changed)
        self.results_table.itemSelectionChanged.connect(self._on_selection_changed)
        self.results_splitter.addWidget(self.results_table)

        inspector_card = QFrame()
        inspector_card.setObjectName("card")
        inspector_card.setMinimumHeight(74)
        inspector_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        inspector_layout = QVBoxLayout(inspector_card)
        inspector_layout.setContentsMargins(8, 6, 8, 6)
        inspector_layout.setSpacing(5)

        insp_hdr = QHBoxLayout()
        insp_hdr.setSpacing(6)
        insp_title = QLabel("TRANSCRIPT EDITOR")
        insp_title.setObjectName("eyebrow")
        insp_title.setToolTip("Click any word to seek; use Set Start / Set End or + Add Clip to edit from text")
        insp_hdr.addWidget(insp_title)

        self.word_set_start_btn = self._button("Set Start", lambda: self._apply_clicked_word_edge(is_start=True))
        self.word_set_start_btn.setToolTip("Set selected clip start to the clicked transcript word")
        self.word_set_end_btn = self._button("Set End", lambda: self._apply_clicked_word_edge(is_start=False))
        self.word_set_end_btn.setToolTip("Set selected clip end to the clicked transcript word")
        self.word_add_clip_btn = self._button("+ Add Clip", self._add_clip_from_transcript)
        self.word_add_clip_btn.setToolTip("Add a new clip from the selected transcript text (or clicked word's sentence)")
        for b in (self.word_set_start_btn, self.word_set_end_btn, self.word_add_clip_btn):
            insp_hdr.addWidget(b)

        insp_hdr.addStretch(1)
        self.transcript_search_edit = QLineEdit()
        self.transcript_search_edit.setPlaceholderText("Search transcript...")
        self.transcript_search_edit.setMinimumWidth(140)
        self.transcript_search_edit.setMaximumWidth(230)
        self.transcript_search_edit.textChanged.connect(self._refresh_transcript_inspector)
        insp_hdr.addWidget(self.transcript_search_edit)
        inspector_layout.addLayout(insp_hdr)

        self.transcript_view = QTextBrowser()
        self.transcript_view.setMinimumHeight(38)
        self.transcript_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.transcript_view.setOpenExternalLinks(False)
        self.transcript_view.setOpenLinks(False)
        self.transcript_view.anchorClicked.connect(self._on_transcript_word_clicked)
        self.transcript_view.setPlaceholderText(
            "Run a scan to click words, seek playback, trim clip edges, or add clips directly from the transcript."
        )
        inspector_layout.addWidget(self.transcript_view, 1)
        self.results_splitter.addWidget(inspector_card)

        self.results_splitter.setStretchFactor(0, 3)
        self.results_splitter.setStretchFactor(1, 1)
        self.results_splitter.setSizes([210, 96])
        body_layout.addWidget(self.results_splitter, 1)

        self.body_scroll.setWidget(body)
        root.addWidget(self.body_scroll, 1)

        # ---- Pinned Footer Guidance & Actions (always visible above taskbar) ----
        self.summary_label = QLabel(
            "Double-click a row (or click Preview Clip) to watch it, uncheck unwanted clips, then Add or Replace on the timeline."
        )
        self.summary_label.setObjectName("muted")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        footer.addStretch(1)

        self.add_timeline_btn = self._button("Add to Timeline", lambda: self._apply_clicked(append=True))
        self.add_timeline_btn.setObjectName("primary")
        self.add_timeline_btn.setToolTip(
            "Merge selected clips into the current timeline without removing existing sections"
        )
        footer.addWidget(self.add_timeline_btn)

        self.apply_btn = self._button("Apply to Timeline (Keep Mode)", lambda: self._apply_clicked(append=False))
        self.apply_btn.setObjectName("primary")
        self.apply_btn.setToolTip("Replace timeline sections with the selected clips in Keep mode")
        footer.addWidget(self.apply_btn)

        self.close_btn = self._button("Close", self.close)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

    def _toggle_advanced_options(self, expanded: bool) -> None:
        self.advanced_panel.setVisible(bool(expanded))
        self.advanced_toggle_btn.setText("Timing && Audio Options ▾" if expanded else "Timing && Audio Options ▸")

    @staticmethod
    def _button(label: str, slot) -> QPushButton:
        btn = QPushButton(label)
        btn.setAutoDefault(False)
        btn.setDefault(False)
        btn.clicked.connect(slot)
        return btn

    def set_video_context(
        self,
        video_path: str,
        media_info: object = None,
        existing_range_count: int = 0,
        ffprobe_exe: Optional[str] = None,
    ) -> None:
        """Reset dialog state cleanly when the main window opens a different video."""
        self.video_path = video_path
        self.media_info = media_info
        self.ffprobe_exe = ffprobe_exe
        self._existing_range_count = max(0, int(existing_range_count))
        self._scanning = False
        self._clear_results()
        self.progress_bar.setValue(0)
        self._populate_source_options(preserve_mode=self.settings.source_mode)
        self._refresh_source_summary()
        self._refresh_model_badge()
        self.status_label.setText(
            "Video switched. Enter keywords and click Scan Video for Keywords."
        )
        self._sync_controls_enabled()
        self._update_selection_summary()

    def set_existing_range_count(self, count: int) -> None:
        self._existing_range_count = max(0, int(count))
        self._update_selection_summary()

    def set_export_active(self, active: bool) -> None:
        self._export_active = bool(active)
        self._sync_controls_enabled()

    def _populate_source_options(self, preserve_mode: str = "auto") -> None:
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        self._subtitle_sources = list_subtitle_sources(
            Path(self.video_path),
            media_info=self.media_info,
            ffprobe_exe=self.ffprobe_exe,
        )
        non_eng_audio = is_audio_non_english(self.media_info) if self.media_info is not None else False
        eng_sub = next((s for s in self._subtitle_sources if s.is_english), None)

        if non_eng_audio and eng_sub is not None:
            auto_label = "Auto (English Subtitles — instant)"
        else:
            auto_label = "Auto (Offline English Speech AI)"
        self.source_combo.addItem(auto_label, "auto")
        self.source_combo.addItem("Speech (Offline English AI)", "speech")
        for sub in self._subtitle_sources:
            self.source_combo.addItem(f"{sub.label} [Instant]", sub.spec)

        idx = self.source_combo.findData(preserve_mode)
        if idx < 0:
            # If saved preset referenced a subtitle stream from another video, fall back to Auto
            idx = 0
        self.source_combo.setCurrentIndex(idx)
        self.source_combo.blockSignals(False)

    def _refresh_source_summary(self) -> None:
        name = Path(self.video_path).name
        notes: list[str] = [f"Video: {name}"]
        if self.media_info is not None:
            if not getattr(self.media_info, "has_audio", True):
                notes.append("No audio track")
            elif is_audio_non_english(self.media_info):
                audio_langs = sorted({
                    str(getattr(s, "language", "") or "").upper()
                    for s in getattr(self.media_info, "streams", ())
                    if getattr(s, "codec_type", "") == "audio" and getattr(s, "language", "")
                })
                lang_str = "/".join(audio_langs) or "Non-English"
                if any(s.is_english for s in self._subtitle_sources):
                    notes.append(f"Audio: {lang_str} • English subtitles available (instant)")
                else:
                    notes.append(f"Audio: {lang_str} (Speech AI is English-only)")
            elif self._subtitle_sources:
                notes.append(f"{len(self._subtitle_sources)} subtitle track(s) also available")
        summary_text = "   •   ".join(notes)
        self.source_lbl.setText(summary_text)
        self.source_lbl.setToolTip(summary_text)

    def _load_settings_into_ui(self) -> None:
        self._loading_ui = True
        try:
            self.keywords_edit.setText(", ".join(self.settings.keywords))
            self.exclude_edit.setText(", ".join(getattr(self.settings, "exclude_keywords", ()) or ()))
            self.smart_match_cb.setChecked(self.settings.smart_match)
            self.punct_cb.setChecked(self.settings.use_punctuation)
            self.snap_cb.setChecked(self.settings.silence_snap_ms > 0)
            self.autosave_cb.setChecked(self.settings.auto_save_project)
            self.preprocess_cb.setChecked(self.settings.preprocess_audio)
            tier_idx = self.model_combo.findData(self.settings.asr_model_tier)
            self.model_combo.setCurrentIndex(tier_idx if tier_idx >= 0 else 0)
            self.buffer_spin.setValue(self.settings.fallback_buffer_sec)
            self.pad_spin.setValue(self.settings.edge_padding_sec)
            self.pause_spin.setValue(self.settings.pause_boundary_sec)
            self.merge_spin.setValue(self.settings.merge_gap_sec)
            self.snap_spin.setValue(self.settings.silence_snap_ms if self.settings.silence_snap_ms > 0 else 150)
            self.context_spin.setValue(max(0, min(3, int(self.settings.context_sentences))))
            self.after_effect_spin.setValue(self.settings.after_effect_hold_sec)
            self.min_clip_spin.setValue(self.settings.min_clip_sec)
        finally:
            self._loading_ui = False

    def current_settings(self) -> KeywordPresetSettings:
        source_mode = str(self.source_combo.currentData() or "auto")
        asr_tier = str(self.model_combo.currentData() or "fast")
        return KeywordPresetSettings(
            keywords=parse_queries(self.keywords_edit.text()),
            exclude_keywords=parse_queries(self.exclude_edit.text()),
            smart_match=self.smart_match_cb.isChecked(),
            use_punctuation=self.punct_cb.isChecked(),
            context_sentences=int(self.context_spin.value()),
            fallback_buffer_sec=round(float(self.buffer_spin.value()), 2),
            edge_padding_sec=round(float(self.pad_spin.value()), 2),
            pause_boundary_sec=round(float(self.pause_spin.value()), 2),
            max_sentence_side_sec=self.settings.max_sentence_side_sec,
            merge_gap_sec=round(float(self.merge_spin.value()), 2),
            after_effect_hold_sec=round(float(self.after_effect_spin.value()), 2),
            min_clip_sec=round(float(self.min_clip_spin.value()), 2),
            silence_snap_ms=int(self.snap_spin.value()) if self.snap_cb.isChecked() else 0,
            auto_save_project=self.autosave_cb.isChecked(),
            source_mode=source_mode,
            asr_model_tier=asr_tier,
            hotword_boost=self.settings.hotword_boost,
            preprocess_audio=self.preprocess_cb.isChecked(),
            join_transition=self.settings.join_transition,
        )

    def _uses_subtitles_now(self) -> bool:
        mode = str(self.source_combo.currentData() or "auto")
        if mode.startswith(("sub:", "subfile:")) or mode == "subtitles":
            return True
        if mode == "auto":
            has_audio = getattr(self.media_info, "has_audio", True) if self.media_info is not None else True
            if not has_audio and self._subtitle_sources:
                return True
            if self.media_info is not None and is_audio_non_english(self.media_info):
                return any(s.is_english for s in self._subtitle_sources)
        return False

    def _source_selection_changed(self) -> None:
        self._refresh_model_badge()
        self._sync_controls_enabled()

    def _refresh_model_badge(self) -> None:
        if self._uses_subtitles_now():
            self.model_badge.setText("Subtitle Source (Instant)")
            return
        tier = str(self.model_combo.currentData() or "fast")
        spec = get_asr_model_spec(tier)
        st = models_status(include_punctuation=self.punct_cb.isChecked(), asr_tier=spec.tier)
        if st["ready"]:
            self.model_badge.setText(f"Offline Models Ready ({spec.tier})")
        else:
            punct_mb = 7 if (self.punct_cb.isChecked() and not spec.native_punctuation) else 0
            total_mb = spec.size_mb + punct_mb + 1
            self.model_badge.setText(f"Auto-Download (~{total_mb} MB)")

    def _clear_keywords_clicked(self) -> None:
        self.keywords_edit.clear()
        self.keywords_edit.setFocus()

    def _save_preset_clicked(self) -> None:
        cfg = self.current_settings()
        # Persist generic source modes ("auto"/"speech"/"subtitles") rather than video-specific stream specs
        if cfg.source_mode.startswith(("sub:", "subfile:")):
            cfg.source_mode = "auto"
        cfg.save()
        self.settings = cfg
        self.status_label.setText(f"Saved default preset ({len(cfg.keywords)} keyword(s)).")

    def _on_keywords_return_pressed(self) -> None:
        if not self._scanning and not self._export_active:
            self._start_scan_clicked()

    def _clear_results(self) -> None:
        self._clips = []
        self._words = []
        self._rms_envelope = None
        self._clicked_word_idx = None
        self._updating_table = True
        self.results_table.setRowCount(0)
        self._updating_table = False
        self.transcript_view.clear()

    def _reload_presets_combo(self, select_name: str = "") -> None:
        self._named_presets = load_named_presets()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("Default", "")
        for name in sorted(self._named_presets.keys(), key=str.lower):
            self.preset_combo.addItem(name, name)
        if select_name:
            idx = self.preset_combo.findData(select_name)
            self.preset_combo.setCurrentIndex(idx if idx >= 0 else 0)
        else:
            self.preset_combo.setCurrentIndex(0)
        self.preset_combo.blockSignals(False)

    def _preset_combo_changed(self) -> None:
        name = str(self.preset_combo.currentData() or "")
        if not name:
            return
        preset = self._named_presets.get(name)
        if preset is None:
            return
        self.settings = KeywordPresetSettings.from_dict(preset.to_dict())
        self._load_settings_into_ui()
        self._refresh_model_badge()
        self._sync_controls_enabled()
        self.status_label.setText(f"Loaded profile '{name}' ({len(preset.keywords)} keyword(s)).")
        self._schedule_live_recut()

    def _save_named_preset_clicked(self) -> None:
        cur_name = str(self.preset_combo.currentData() or "")
        name, ok = QInputDialog.getText(
            self,
            "Save Keyword Profile",
            "Profile name (e.g., Lectures, Highlights, Meetings):",
            text=cur_name,
        )
        if not ok or not name.strip():
            return
        cfg = self.current_settings()
        if cfg.source_mode.startswith(("sub:", "subfile:")):
            cfg.source_mode = "auto"
        saved_name = save_named_preset(name, cfg)
        self._reload_presets_combo(select_name=saved_name)
        self._sync_controls_enabled()
        self.status_label.setText(f"Saved profile '{saved_name}' ({len(cfg.keywords)} keyword(s)).")

    def _delete_named_preset_clicked(self) -> None:
        name = str(self.preset_combo.currentData() or "")
        if not name:
            return
        if delete_named_preset(name):
            self._reload_presets_combo()
            self._sync_controls_enabled()
            self.status_label.setText(f"Deleted profile '{name}'.")

    def _schedule_live_recut(self, *_args) -> None:
        if self._loading_ui or self._scanning or not self._words or self._scan_duration <= 0:
            return
        self._live_recut_timer.start()

    def _recompute_clips_live(self) -> None:
        if self._scanning or not self._words or self._scan_duration <= 0:
            return
        cfg = self.current_settings()
        if not cfg.keywords:
            return
        punct_fn = None
        if cfg.use_punctuation and getattr(_SHARED_PUNCTUATOR, "_punct", None) is not None:
            punct_fn = _SHARED_PUNCTUATOR.restore
        try:
            new_clips = build_sentence_clips(
                words=self._words,
                duration=self._scan_duration,
                settings=cfg,
                punctuate_fn=punct_fn,
                rms_envelope=self._rms_envelope,
            )
        except Exception:
            return
        self.settings = cfg
        self._clips = list(new_clips)
        self._populate_table()
        if self.results_table.rowCount() > 0:
            self.results_table.selectRow(0)
        self._refresh_transcript_inspector()
        self.status_label.setText(f"Updated {len(self._clips)} clip(s) live from transcript (no rescan needed).")

    def _start_scan_clicked(self) -> None:
        if self._scanning or self._export_active:
            return
        cfg = self.current_settings()
        if not cfg.keywords:
            QMessageBox.information(self, "Auto-Find Keywords", "Enter at least one keyword first.")
            self.keywords_edit.setFocus()
            return
        # Save preset with portable source_mode
        saved_cfg = KeywordPresetSettings.from_dict(cfg.to_dict())
        if saved_cfg.source_mode.startswith(("sub:", "subfile:")):
            saved_cfg.source_mode = "auto"
        saved_cfg.save()
        self.settings = cfg

        force_rescan = self.force_rescan_cb.isChecked() and not self._uses_subtitles_now()
        self.stopPreviewRequested.emit()
        self._clear_results()
        self._set_scanning(True)
        self.progress_bar.setValue(2)
        kw_preview = ", ".join(cfg.keywords)
        self.status_label.setText(f"Starting keyword scan for: {kw_preview}...")
        self._update_selection_summary()
        self.scanRequested.emit(cfg, force_rescan)

    def _cancel_clicked(self) -> None:
        if not self._scanning:
            return
        self.cancelRequested.emit()
        self._set_scanning(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("Scan cancelled — enter keywords and click Scan anytime.")
        self._update_selection_summary()

    def _set_scanning(self, active: bool) -> None:
        self._scanning = bool(active)
        self._sync_controls_enabled()

    def _sync_controls_enabled(self) -> None:
        locked = self._scanning or self._export_active
        using_subs = self._uses_subtitles_now()
        has_clips = bool(self._clips)
        selected_row = self.results_table.currentRow()
        has_row_focus = has_clips and 0 <= selected_row < len(self._clips)
        checked_count = len(self.selected_clips())

        self.scan_btn.setEnabled(not locked)
        self.cancel_btn.setEnabled(self._scanning)
        self.keywords_edit.setEnabled(not locked)
        self.exclude_edit.setEnabled(not locked)
        self.preset_combo.setEnabled(not locked)
        self.save_named_preset_btn.setEnabled(not locked)
        self.del_named_preset_btn.setEnabled(not locked and bool(self.preset_combo.currentData()))
        self.clear_kw_btn.setEnabled(not locked)
        self.save_preset_btn.setEnabled(not locked)
        self.source_combo.setEnabled(not locked)
        self.force_rescan_cb.setEnabled(not locked and not using_subs)
        self.model_combo.setEnabled(not locked and not using_subs)
        self.preprocess_cb.setEnabled(not locked and not using_subs)
        self.smart_match_cb.setEnabled(not locked)
        self.punct_cb.setEnabled(not locked)
        self.snap_cb.setEnabled(not locked)
        self.autosave_cb.setEnabled(not locked)
        self.buffer_spin.setEnabled(not locked)
        self.pad_spin.setEnabled(not locked)
        self.pause_spin.setEnabled(not locked)
        self.merge_spin.setEnabled(not locked)
        self.snap_spin.setEnabled(not locked and self.snap_cb.isChecked())
        self.context_spin.setEnabled(not locked)
        self.after_effect_spin.setEnabled(not locked)
        self.min_clip_spin.setEnabled(not locked)

        self.results_table.setEnabled(not self._scanning)
        self.select_all_btn.setEnabled(not self._scanning and has_clips)
        self.select_none_btn.setEnabled(not self._scanning and has_clips)
        self.invert_sel_btn.setEnabled(not self._scanning and has_clips)
        self.preview_btn.setEnabled(not self._scanning and has_row_focus)
        self.stop_preview_btn.setEnabled(not self._scanning and has_clips)
        for btn in (
            self.nudge_start_minus_btn,
            self.nudge_start_plus_btn,
            self.nudge_end_minus_btn,
            self.nudge_end_plus_btn,
        ):
            btn.setEnabled(not self._scanning and has_row_focus)
        has_clicked_word = (
            self._clicked_word_idx is not None and 0 <= self._clicked_word_idx < len(self._words)
        )
        self.word_set_start_btn.setEnabled(not self._scanning and has_row_focus and has_clicked_word)
        self.word_set_end_btn.setEnabled(not self._scanning and has_row_focus and has_clicked_word)
        self.word_add_clip_btn.setEnabled(not self._scanning and bool(self._words))

        can_apply = (not locked) and checked_count > 0
        self.apply_btn.setEnabled(can_apply)
        self.add_timeline_btn.setEnabled(can_apply)

    def on_scan_progress(self, fraction: float, message: str) -> None:
        if not self._scanning:
            return
        self.progress_bar.setValue(max(0, min(100, int(round(fraction * 100)))))
        self.status_label.setText(message)

    def on_scan_finished(self, result: KeywordScanResult) -> None:
        self._clips = list(result.clips)
        self._words = list(getattr(result, "words", ()) or ())
        self._rms_envelope = getattr(result, "rms_envelope", None)
        self._clicked_word_idx = None
        if result.duration > 0:
            self._scan_duration = float(result.duration)
        self.force_rescan_cb.setChecked(False)
        self._set_scanning(False)
        self._refresh_model_badge()
        self.progress_bar.setValue(100)
        self._populate_table()
        self._refresh_transcript_inspector()

        kw_str = ", ".join(result.keywords_searched or self.settings.keywords)
        source_note = result.source_label or ("Subtitles" if result.source_used == "subtitles" else "Offline Speech AI")
        cache_note = " (cached)" if result.from_cache else ""

        if not self._clips:
            self.status_label.setText(
                f"Scan complete via {source_note}{cache_note}: {result.words_count:,} words indexed — "
                f"no matches found for [{kw_str}]."
            )
            if result.words_count == 0 and result.source_used == "speech":
                self.summary_label.setText(
                    "No speech words were recognized. If this video has subtitles, switch Scan source to Subtitles above."
                )
            else:
                self.summary_label.setText(
                    "Try enabling Smart Match, checking spelling, switching Scan source, or entering another keyword."
                )
            self._update_selection_summary()
            return

        self.status_label.setText(
            f"Found {len(self._clips)} section clip(s) from {result.raw_matches_count} match(es) for [{kw_str}] "
            f"via {source_note}{cache_note} ({result.words_count:,} words indexed)"
        )
        self.summary_label.setText(
            "Double-click a row (or click Preview Clip) to watch it, uncheck unwanted clips, then Add or Replace on the timeline."
        )
        if self.results_table.rowCount() > 0:
            self.results_table.selectRow(0)
        self._update_selection_summary()

    def on_scan_failed(self, message: str) -> None:
        self._set_scanning(False)
        self._refresh_model_badge()
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Scan stopped: {message}")
        self._update_selection_summary()
        if "cancel" not in message.lower():
            QMessageBox.warning(self, "Auto-Find Keywords", message)

    def on_clips_applied(self, applied_count: int, total_ranges: int, appended: bool, saved_note: str = "") -> None:
        self._existing_range_count = max(0, int(total_ranges))
        verb = "Added" if appended else "Applied"
        self.status_label.setText(
            f"{verb} {applied_count} clip(s) to timeline ({total_ranges} total range(s) in Keep mode){saved_note}"
        )
        self.summary_label.setText(
            "Timeline updated! Enter another keyword above to scan again and add more sections, or click Close."
        )
        self._update_selection_summary()

    def _populate_table(self) -> None:
        self._updating_table = True
        self.results_table.setRowCount(len(self._clips))
        for row, clip in enumerate(self._clips):
            keep_item = QTableWidgetItem()
            keep_item.setFlags(
                Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            )
            keep_item.setCheckState(Qt.CheckState.Checked)
            self.results_table.setItem(row, 0, keep_item)

            idx_item = QTableWidgetItem(str(row + 1))
            idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.results_table.setItem(row, 1, idx_item)

            start_item = QTableWidgetItem(format_time(clip.start, with_ms=False))
            start_item.setToolTip(format_time(clip.start))
            start_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.results_table.setItem(row, 2, start_item)

            end_item = QTableWidgetItem(format_time(clip.end, with_ms=False))
            end_item.setToolTip(format_time(clip.end))
            end_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.results_table.setItem(row, 3, end_item)

            dur_s = clip.duration
            dur_str = f"{dur_s:.1f}s" if dur_s < 60.0 else f"{int(dur_s // 60)}m {int(round(dur_s % 60)):02d}s"
            dur_item = QTableWidgetItem(dur_str)
            dur_item.setToolTip(format_time(dur_s))
            dur_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.results_table.setItem(row, 4, dur_item)

            kw_item = QTableWidgetItem(", ".join(clip.keywords))
            self.results_table.setItem(row, 5, kw_item)

            note_suffix = ""
            if clip.used_left_fallback or clip.used_right_fallback:
                sides = []
                if clip.used_left_fallback:
                    sides.append("L")
                if clip.used_right_fallback:
                    sides.append("R")
                note_suffix = f"  [+buffer {'+'.join(sides)}]"
            sent_item = QTableWidgetItem(f"{clip.sentence_text}{note_suffix}")
            sent_item.setToolTip(clip.sentence_text)
            self.results_table.setItem(row, 6, sent_item)
        self._updating_table = False
        self._update_selection_summary()

    def selected_clips(self) -> list[SentenceClip]:
        selected: list[SentenceClip] = []
        for row, clip in enumerate(self._clips):
            item = self.results_table.item(row, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                selected.append(clip)
        return selected

    def _table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_table or item.column() != 0:
            return
        self._update_selection_summary()

    def _set_all_checked(self, checked: bool) -> None:
        if not self._clips:
            return
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self._updating_table = True
        for row in range(self.results_table.rowCount()):
            item = self.results_table.item(row, 0)
            if item is not None:
                item.setCheckState(state)
        self._updating_table = False
        self._update_selection_summary()

    def _invert_checked(self) -> None:
        if not self._clips:
            return
        self._updating_table = True
        for row in range(self.results_table.rowCount()):
            item = self.results_table.item(row, 0)
            if item is not None:
                new_state = (
                    Qt.CheckState.Unchecked
                    if item.checkState() == Qt.CheckState.Checked
                    else Qt.CheckState.Checked
                )
                item.setCheckState(new_state)
        self._updating_table = False
        self._update_selection_summary()

    def _update_selection_summary(self) -> None:
        total = len(self._clips)
        selected = self.selected_clips()
        count = len(selected)
        total_dur = sum(c.duration for c in selected)

        if total == 0:
            self.selection_summary_label.setText("No clips detected")
        else:
            est_note = ""
            src_size = int(getattr(self.media_info, "size", 0) or 0) if self.media_info is not None else 0
            src_dur = self._scan_duration or (float(getattr(self.media_info, "duration", 0.0) or 0.0) if self.media_info is not None else 0.0)
            if src_size > 0 and src_dur > 0 and total_dur > 0:
                ratio = min(1.0, max(0.0, total_dur / src_dur))
                est_bytes = src_size * ratio
                pct_saved = max(0, min(99, int(round((1.0 - ratio) * 100))))
                est_note = f" • {_format_est_size(est_bytes)} ({pct_saved}% smaller)"
            self.selection_summary_label.setText(
                f"{count} / {total} selected • {format_time(total_dur)}{est_note}"
            )

        has_existing = self._existing_range_count > 0
        self.add_timeline_btn.setVisible(has_existing)
        if has_existing:
            self.add_timeline_btn.setObjectName("primary")
            self.apply_btn.setObjectName("")
            self.add_timeline_btn.setText(
                f"Add {count} Clip(s) to Timeline" if count else "Add to Timeline"
            )
            self.apply_btn.setText(
                f"Replace Timeline ({count})" if count else "Replace Timeline"
            )
        else:
            self.apply_btn.setObjectName("primary")
            self.apply_btn.setText(
                f"Apply {count} Clip(s) (Keep Mode)" if count else "Apply to Timeline (Keep Mode)"
            )
        for btn in (self.add_timeline_btn, self.apply_btn):
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        self._sync_controls_enabled()

    def _preview_row(self, row: int) -> None:
        if 0 <= row < len(self._clips):
            clip = self._clips[row]
            self.previewClipRequested.emit(clip.start, clip.end)
            self.status_label.setText(
                f"Previewing clip #{row + 1}: {format_time(clip.start)} → {format_time(clip.end)}  [{', '.join(clip.keywords)}]"
            )

    def _row_double_clicked(self, row: int, col: int) -> None:
        if col == 0:
            return
        self._preview_row(row)

    def _preview_selected_row(self) -> None:
        row = self.results_table.currentRow()
        if row < 0 and self._clips:
            row = 0
            self.results_table.selectRow(0)
        self._preview_row(row)

    def _stop_preview_clicked(self) -> None:
        self.stopPreviewRequested.emit()

    def _on_selection_changed(self) -> None:
        self._sync_controls_enabled()
        self._refresh_transcript_inspector()

    def _nudge_selected_clip(self, start_delta: float = 0.0, end_delta: float = 0.0) -> None:
        row = self.results_table.currentRow()
        if not (0 <= row < len(self._clips)):
            return
        clip = self._clips[row]
        max_dur = self._scan_duration if self._scan_duration > 0 else max(clip.end + 10.0, 1.0)
        new_start = max(0.0, min(max_dur, round(clip.start + start_delta, 3)))
        new_end = max(0.0, min(max_dur, round(clip.end + end_delta, 3)))
        if new_end - new_start < 0.10:
            if start_delta != 0.0:
                new_start = max(0.0, round(new_end - 0.10, 3))
            else:
                new_end = min(max_dur, round(new_start + 0.10, 3))
        updated = SentenceClip(
            start=new_start,
            end=new_end,
            keywords=clip.keywords,
            matched_texts=clip.matched_texts,
            sentence_text=clip.sentence_text,
            used_left_fallback=clip.used_left_fallback,
            used_right_fallback=clip.used_right_fallback,
        )
        self._clips[row] = updated
        self._updating_table = True
        self.results_table.item(row, 2).setText(format_time(updated.start, with_ms=False))
        self.results_table.item(row, 2).setToolTip(format_time(updated.start))
        self.results_table.item(row, 3).setText(format_time(updated.end, with_ms=False))
        self.results_table.item(row, 3).setToolTip(format_time(updated.end))
        dur_s = updated.duration
        dur_str = f"{dur_s:.1f}s" if dur_s < 60.0 else f"{int(dur_s // 60)}m {int(round(dur_s % 60)):02d}s"
        self.results_table.item(row, 4).setText(dur_str)
        self.results_table.item(row, 4).setToolTip(format_time(dur_s))
        self._updating_table = False
        self._update_selection_summary()
        self._refresh_transcript_inspector()
        self.status_label.setText(
            f"Adjusted clip #{row + 1}: {format_time(updated.start)} -> {format_time(updated.end)} ({dur_str})"
        )

    def _on_transcript_word_clicked(self, url: QUrl) -> None:
        raw = url.toString()
        if not raw.startswith("word:"):
            return
        try:
            idx = int(raw.split(":", 1)[1])
        except ValueError:
            return
        if not (0 <= idx < len(self._words)):
            return
        self._clicked_word_idx = idx
        w = self._words[idx]
        self.seekRequested.emit(w.start)
        self.status_label.setText(
            f"Jumped to '{w.display}' at {format_time(w.start)} — click Set Start, Set End, or + Add Clip."
        )
        self._sync_controls_enabled()
        self._refresh_transcript_inspector()

    def _apply_clicked_word_edge(self, is_start: bool) -> None:
        row = self.results_table.currentRow()
        idx = self._clicked_word_idx
        if not (0 <= row < len(self._clips)) or idx is None or not (0 <= idx < len(self._words)):
            return
        clip = self._clips[row]
        w = self._words[idx]
        pad = float(self.pad_spin.value())
        max_dur = self._scan_duration if self._scan_duration > 0 else max(clip.end + 10.0, 1.0)
        if is_start:
            new_start = max(0.0, min(clip.end - 0.10, round(w.start - pad, 3)))
            new_end = clip.end
        else:
            new_start = clip.start
            new_end = min(max_dur, max(clip.start + 0.10, round(w.end + pad, 3)))
        span_words = [wd.display for wd in self._words if wd.end >= new_start - 0.05 and wd.start <= new_end + 0.05]
        new_text = " ".join(span_words).strip() or clip.sentence_text
        updated = SentenceClip(
            start=new_start,
            end=new_end,
            keywords=clip.keywords,
            matched_texts=clip.matched_texts,
            sentence_text=new_text,
            used_left_fallback=clip.used_left_fallback,
            used_right_fallback=clip.used_right_fallback,
        )
        self._clips[row] = updated
        self._updating_table = True
        self.results_table.item(row, 2).setText(format_time(updated.start, with_ms=False))
        self.results_table.item(row, 2).setToolTip(format_time(updated.start))
        self.results_table.item(row, 3).setText(format_time(updated.end, with_ms=False))
        self.results_table.item(row, 3).setToolTip(format_time(updated.end))
        dur_s = updated.duration
        dur_str = f"{dur_s:.1f}s" if dur_s < 60.0 else f"{int(dur_s // 60)}m {int(round(dur_s % 60)):02d}s"
        self.results_table.item(row, 4).setText(dur_str)
        self.results_table.item(row, 6).setText(new_text)
        self.results_table.item(row, 6).setToolTip(new_text)
        self._updating_table = False
        self._update_selection_summary()
        self._refresh_transcript_inspector()
        self.status_label.setText(
            f"Updated clip #{row + 1} {'start' if is_start else 'end'} from transcript: {format_time(updated.start)} -> {format_time(updated.end)}"
        )

    def _add_clip_from_transcript(self) -> None:
        if not self._words:
            return
        sel_text = self.transcript_view.textCursor().selectedText().strip()
        lo_idx: Optional[int] = None
        hi_idx: Optional[int] = None
        if sel_text:
            sel_toks = [t for t in parse_queries(sel_text.replace(" ", ",")) if t]
            # Match contiguous sequence of words in self._words closest to current view
            sel_norms = ["".join(ch for ch in tok.lower() if ch.isalnum()) for tok in sel_text.split()]
            sel_norms = [t for t in sel_norms if t]
            if sel_norms:
                m_len = len(sel_norms)
                for i in range(0, len(self._words) - m_len + 1):
                    if all(self._words[i + k].norm == sel_norms[k] for k in range(m_len)):
                        lo_idx = i
                        hi_idx = i + m_len - 1
                        break
        if lo_idx is None:
            anchor = self._clicked_word_idx
            if anchor is None or not (0 <= anchor < len(self._words)):
                QMessageBox.information(
                    self,
                    "Add Clip from Transcript",
                    "Click a word or highlight a phrase in the transcript first.",
                )
                return
            # Expand to surrounding sentence around clicked word
            lo_idx = anchor
            hi_idx = anchor
            while lo_idx > 0 and (self._words[lo_idx].start - self._words[lo_idx - 1].end) < 0.70 and not self._words[lo_idx - 1].display.rstrip("\"'").endswith((".", "!", "?")):
                lo_idx -= 1
            while hi_idx + 1 < len(self._words) and (self._words[hi_idx + 1].start - self._words[hi_idx].end) < 0.70 and not self._words[hi_idx].display.rstrip("\"'").endswith((".", "!", "?")):
                hi_idx += 1

        pad = float(self.pad_spin.value())
        max_dur = self._scan_duration if self._scan_duration > 0 else self._words[-1].end + 1.0
        c_start = max(0.0, round(self._words[lo_idx].start - pad, 3))
        c_end = min(max_dur, round(self._words[hi_idx].end + pad + 0.22, 3))
        text = " ".join(w.display for w in self._words[lo_idx : hi_idx + 1]).strip()
        new_clip = SentenceClip(
            start=c_start,
            end=c_end,
            keywords=("transcript",),
            matched_texts=(self._words[lo_idx].display,),
            sentence_text=text,
        )
        self._clips.append(new_clip)
        self._clips.sort(key=lambda c: (c.start, c.end))
        new_row = self._clips.index(new_clip)
        self._populate_table()
        self.results_table.selectRow(new_row)
        self._refresh_transcript_inspector()
        self.status_label.setText(
            f"Added clip from transcript: {format_time(c_start)} -> {format_time(c_end)}"
        )

    def _word_link_html(self, idx: int, style: str, bold: bool = False) -> str:
        esc = html.escape(self._words[idx].display)
        if self._clicked_word_idx == idx:
            style = style + ";background:#334155;border-radius:3px;padding:0 2px"
        inner = f"<b>{esc}</b>" if bold else esc
        return f"<a href='word:{idx}' style='text-decoration:none;{style}'>{inner}</a>"

    def _refresh_transcript_inspector(self) -> None:
        query = self.transcript_search_edit.text().strip().lower()
        row = self.results_table.currentRow()
        if query and self._words:
            snippets: list[str] = []
            for idx, w in enumerate(self._words):
                if query in w.display.lower() or query in w.norm:
                    lo = max(0, idx - 8)
                    hi = min(len(self._words), idx + 9)
                    parts = []
                    for k in range(lo, hi):
                        if k == idx:
                            parts.append(self._word_link_html(k, "color:#f59e0b", bold=True))
                        else:
                            parts.append(self._word_link_html(k, "color:#cbd5e1", bold=False))
                    snippets.append(f"<code>{format_time(w.start, with_ms=False)}</code> " + " ".join(parts))
                    if len(snippets) >= 10:
                        break
            if snippets:
                self.transcript_view.setHtml("<br>".join(snippets))
            else:
                self.transcript_view.setPlainText(f"No recognized words contain '{query}'.")
            return

        if 0 <= row < len(self._clips):
            clip = self._clips[row]
            if self._words:
                ctx_lo = max(0.0, clip.start - 6.0)
                ctx_hi = clip.end + 6.0
                matched_norms = {
                    tok
                    for mt in clip.matched_texts
                    for tok in mt.lower().split()
                }
                parts = []
                for idx, w in enumerate(self._words):
                    if w.end < ctx_lo or w.start > ctx_hi:
                        continue
                    in_clip = w.end >= clip.start - 0.05 and w.start <= clip.end + 0.05
                    is_kw = in_clip and (w.norm in matched_norms or w.display.strip(".,!?;:").lower() in matched_norms)
                    if is_kw:
                        parts.append(self._word_link_html(idx, "color:#f59e0b", bold=True))
                    elif in_clip:
                        parts.append(self._word_link_html(idx, "color:#f8fafc", bold=True))
                    else:
                        parts.append(self._word_link_html(idx, "color:#8892a6", bold=False))
                if parts:
                    header = f"<code>{format_time(clip.start)} → {format_time(clip.end)}</code> &nbsp; "
                    self.transcript_view.setHtml(header + " ".join(parts))
                    return
            self.transcript_view.setPlainText(
                f"{format_time(clip.start)} -> {format_time(clip.end)}  |  {clip.sentence_text}"
            )
            return

        if self._words:
            parts = [self._word_link_html(i, "color:#cbd5e1", bold=False) for i in range(min(80, len(self._words)))]
            suffix = " …" if len(self._words) > 80 else ""
            self.transcript_view.setHtml(
                f"<span style='color:#94a3b8'>Transcript ({len(self._words):,} words):</span> " + " ".join(parts) + suffix
            )
        else:
            self.transcript_view.clear()

    def _apply_clicked(self, append: bool = False) -> None:
        if self._scanning or self._export_active:
            return
        selected = self.selected_clips()
        if not selected:
            QMessageBox.information(self, "Auto-Find Keywords", "Select at least one clip to apply.")
            return
        self.stopPreviewRequested.emit()
        self.applyClipsRequested.emit(selected, self.autosave_cb.isChecked(), bool(append))

    def closeEvent(self, event) -> None:
        self._live_recut_timer.stop()
        self.stopPreviewRequested.emit()
        if self._scanning:
            self.cancelRequested.emit()
            self._scanning = False
        super().closeEvent(event)
