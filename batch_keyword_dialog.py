from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from auto_vcj import BatchJobSummary, BatchVideoResult, VIDEO_EXTENSIONS, collect_video_paths
from keyword_dialog import (
    FlowLayout,
    _configure_compact_combo,
    configure_dialog_window_flags,
    fit_dialog_to_screen,
)
from keyword_scanner import (
    ASR_MODELS,
    KeywordPresetSettings,
    delete_named_preset,
    get_asr_model_spec,
    load_named_presets,
    models_status,
    parse_queries,
    save_named_preset,
)
from video_engine import format_time


class BatchKeywordDialog(QDialog):
    """Non-blocking batch keyword scan -> .vcj.json timestamp project + trimmed video export dialog."""

    DEFAULT_WIDTH = 980
    DEFAULT_HEIGHT = 660

    # list[str] video_paths, KeywordPresetSettings, output_dir, save_project, export_video, export_mode, hardware_pref, force_rescan
    startBatchRequested = Signal(list, object, str, bool, bool, str, str, bool)
    cancelBatchRequested = Signal()
    openProjectRequested = Signal(str)

    def __init__(
        self,
        parent=None,
        initial_paths: Sequence[str | Path] = (),
        settings: Optional[KeywordPresetSettings] = None,
        default_export_mode: str = "Smart Auto",
        default_hardware_preference: str = "auto",
        default_join_transition: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings or KeywordPresetSettings.load()
        self._default_export_mode = default_export_mode or "Smart Auto"
        self._default_hw_pref = default_hardware_preference or "auto"
        self._default_transition = default_join_transition or self.settings.join_transition or "clean"
        self._queue: list[Path] = []
        self._results: dict[int, BatchVideoResult] = {}
        self._item_progress: dict[int, float] = {}
        self._active_scan: Optional[tuple[int, str]] = None
        self._active_export: Optional[tuple[int, str]] = None
        self._running = False
        self._cancelling = False
        self._running_export_video = True
        self._main_export_active = False
        self._initial_fit_done = False
        self._named_presets: dict[str, KeywordPresetSettings] = {}

        self.setModal(False)
        self.setAcceptDrops(True)
        configure_dialog_window_flags(self)
        self.setWindowTitle("Batch Keyword Cut & Export Queue")
        self.setMinimumSize(640, 440)

        self._build_ui()
        self._reload_presets_combo()
        self._load_settings_into_ui()
        if initial_paths:
            self.add_paths(initial_paths)
        self._refresh_model_badge()
        self._sync_controls_enabled()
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
        title = QLabel("Batch Keyword Detection, Project & Video Export")
        title.setObjectName("sectionTitle")
        title.setToolTip(title.text())
        title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        header.addWidget(title, 1)
        self.model_badge = QLabel()
        self.model_badge.setObjectName("seekerBadge")
        header.addWidget(self.model_badge)
        root.addLayout(header)

        subtitle = QLabel(
            "Drop multiple videos or folders anywhere here (or onto the main window). "
            "Each matched video gets its own .vcj.json timestamp project and/or trimmed exported video."
        )
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        # ---- Scrollable Workspace ----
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

        # ---- Settings Card ----
        cfg_card = QFrame()
        cfg_card.setObjectName("card")
        cfg_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        cfg_layout = QVBoxLayout(cfg_card)
        cfg_layout.setContentsMargins(10, 8, 10, 8)
        cfg_layout.setSpacing(6)

        kw_label = QLabel("KEYWORDS (separate multiple words or phrases with commas)")
        kw_label.setObjectName("eyebrow")
        cfg_layout.addWidget(kw_label)

        kw_row = QHBoxLayout()
        kw_row.setSpacing(6)
        self.keywords_edit = QLineEdit()
        self.keywords_edit.setPlaceholderText("e.g., important, summary, takeaway, conclusion")
        kw_row.addWidget(self.keywords_edit, 1)

        self.clear_kw_btn = self._button("Clear", self._clear_keywords_clicked)
        kw_row.addWidget(self.clear_kw_btn)

        self.save_preset_btn = self._button("Save Preset", self._save_preset_clicked)
        self.save_preset_btn.setToolTip("Save these keywords and options as your default preset")
        kw_row.addWidget(self.save_preset_btn)
        cfg_layout.addLayout(kw_row)

        excl_preset_row = QHBoxLayout()
        excl_preset_row.setSpacing(6)
        excl_preset_row.addWidget(QLabel("Exclude:"))
        self.exclude_edit = QLineEdit()
        self.exclude_edit.setPlaceholderText("Optional words/phrases to skip (e.g., not important, sponsor)")
        self.exclude_edit.setToolTip("Skip keyword matches whose sentence contains any of these words/phrases")
        excl_preset_row.addWidget(self.exclude_edit, 2)

        excl_preset_row.addWidget(QLabel("Profile:"))
        self.preset_combo = QComboBox()
        _configure_compact_combo(self.preset_combo, min_chars=10)
        self.preset_combo.setToolTip("Load a saved named keyword profile")
        self.preset_combo.currentIndexChanged.connect(self._preset_combo_changed)
        excl_preset_row.addWidget(self.preset_combo, 1)

        self.save_named_preset_btn = self._button("Save As…", self._save_named_preset_clicked)
        excl_preset_row.addWidget(self.save_named_preset_btn)

        self.del_named_preset_btn = self._button("Del", self._delete_named_preset_clicked)
        excl_preset_row.addWidget(self.del_named_preset_btn)
        cfg_layout.addLayout(excl_preset_row)

        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        _configure_compact_combo(self.model_combo, min_chars=16)
        for tier_key in ("fast", "accurate", "hotwords"):
            spec = ASR_MODELS[tier_key]
            self.model_combo.addItem(spec.label, spec.tier)
        self.model_combo.currentIndexChanged.connect(self._refresh_model_badge)
        model_row.addWidget(self.model_combo, 1)

        model_row.addWidget(QLabel("Source:"))
        self.source_combo = QComboBox()
        _configure_compact_combo(self.source_combo, min_chars=12)
        self.source_combo.addItem("Auto (Speech / Eng Subs)", "auto")
        self.source_combo.addItem("Speech AI Only", "speech")
        self.source_combo.addItem("Subtitles Only", "subtitles")
        self.source_combo.currentIndexChanged.connect(self._refresh_model_badge)
        model_row.addWidget(self.source_combo, 1)
        cfg_layout.addLayout(model_row)

        outputs_row = QHBoxLayout()
        outputs_row.setSpacing(10)
        outputs_row.addWidget(QLabel("Outputs:"))
        self.save_project_cb = QCheckBox("Project (.vcj.json)")
        self.save_project_cb.setChecked(True)
        self.save_project_cb.setToolTip("Create a .vcj.json timestamp cut project for each matched video")
        self.save_project_cb.toggled.connect(self._sync_controls_enabled)
        self.export_video_cb = QCheckBox("Trimmed video")
        self.export_video_cb.setChecked(True)
        self.export_video_cb.setToolTip("Export a trimmed completed video for each matched video")
        self.export_video_cb.toggled.connect(self._sync_controls_enabled)
        self.smart_match_cb = QCheckBox("Smart Match")
        self.smart_match_cb.setToolTip("Match plurals, homophones, and accent variations")
        outputs_row.addWidget(self.save_project_cb)
        outputs_row.addWidget(self.export_video_cb)
        outputs_row.addWidget(self.smart_match_cb)
        outputs_row.addStretch(1)

        self.advanced_toggle_btn = QPushButton("Timing && Export Options ▸")
        self.advanced_toggle_btn.setObjectName("subtleToggle")
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.setChecked(False)
        self.advanced_toggle_btn.setAutoDefault(False)
        self.advanced_toggle_btn.setDefault(False)
        self.advanced_toggle_btn.setToolTip("Show or hide export mode, encoder, audio options, and timing margins")
        self.advanced_toggle_btn.toggled.connect(self._toggle_advanced_options)
        outputs_row.addWidget(self.advanced_toggle_btn)
        cfg_layout.addLayout(outputs_row)

        out_row = QHBoxLayout()
        out_row.setSpacing(6)
        out_row.addWidget(QLabel("Output folder:"))
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText("Default: save .vcj.json and trimmed video beside each source video")
        out_row.addWidget(self.output_dir_edit, 1)
        self.browse_out_btn = self._button("Browse...", self._browse_output_dir)
        self.reset_out_btn = self._button("Source Folder", lambda: self.output_dir_edit.clear())
        self.reset_out_btn.setToolTip("Save outputs beside each source video")
        out_row.addWidget(self.browse_out_btn)
        out_row.addWidget(self.reset_out_btn)
        cfg_layout.addLayout(out_row)

        # ---- Collapsible Advanced Options ----
        self.advanced_panel = QWidget()
        self.advanced_panel.setObjectName("transparentPanel")
        adv_layout = QVBoxLayout(self.advanced_panel)
        adv_layout.setContentsMargins(0, 4, 0, 0)
        adv_layout.setSpacing(6)

        adv_sep = QFrame()
        adv_sep.setFrameShape(QFrame.Shape.HLine)
        adv_sep.setObjectName("subtleDivider")
        adv_layout.addWidget(adv_sep)

        export_row = QHBoxLayout()
        export_row.setSpacing(8)
        export_row.addWidget(QLabel("Export mode:"))
        self.export_mode_combo = QComboBox()
        _configure_compact_combo(self.export_mode_combo, min_chars=14)
        self.export_mode_combo.addItem("Smart Auto", "Smart Auto")
        self.export_mode_combo.addItem("Fast Copy (keyframes)", "Fast Copy (keyframes)")
        self.export_mode_combo.addItem("Accurate Same-Format", "Accurate Same-Format")
        export_row.addWidget(self.export_mode_combo, 1)

        export_row.addWidget(QLabel("Encoder:"))
        self.encoder_combo = QComboBox()
        _configure_compact_combo(self.encoder_combo, min_chars=10)
        self.encoder_combo.addItem("Auto GPU", "auto")
        self.encoder_combo.addItem("Software CPU", "software")
        export_row.addWidget(self.encoder_combo)

        export_row.addWidget(QLabel("Transition:"))
        self.transition_combo = QComboBox()
        _configure_compact_combo(self.transition_combo, min_chars=12)
        self.transition_combo.addItem("Clean cut (audio fade)", "clean")
        self.transition_combo.addItem("Soft dip to black", "dip_black")
        self.transition_combo.addItem("Cross-dissolve", "cross_dissolve")
        self.transition_combo.setToolTip(
            "Join transition between cut clips (Clean cut is smallest & fastest)"
        )
        export_row.addWidget(self.transition_combo, 1)
        adv_layout.addLayout(export_row)

        toggles_holder = QWidget()
        toggles_holder.setObjectName("dialogScrollBody")
        toggles_flow = FlowLayout(toggles_holder, margin=0, h_spacing=12, v_spacing=4)
        self.punct_cb = QCheckBox("Sentence punctuation")
        self.punct_cb.toggled.connect(self._refresh_model_badge)
        self.snap_cb = QCheckBox("Silence-trough snap")
        self.snap_cb.toggled.connect(self._sync_controls_enabled)
        self.preprocess_cb = QCheckBox("Normalize speech")
        self.force_rescan_cb = QCheckBox("Force fresh scan")
        for cb in (self.punct_cb, self.snap_cb, self.preprocess_cb, self.force_rescan_cb):
            toggles_flow.addWidget(cb)
        adv_layout.addWidget(toggles_holder)

        params_grid = QGridLayout()
        params_grid.setHorizontalSpacing(10)
        params_grid.setVerticalSpacing(5)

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

        params_grid.addWidget(QLabel("Fallback buffer:"), 0, 0)
        params_grid.addWidget(self.buffer_spin, 0, 1)
        params_grid.addWidget(QLabel("Sentence pad:"), 0, 2)
        params_grid.addWidget(self.pad_spin, 0, 3)
        params_grid.addWidget(QLabel("Pause break:"), 0, 4)
        params_grid.addWidget(self.pause_spin, 0, 5)
        params_grid.addWidget(QLabel("Bridge gap:"), 1, 0)
        params_grid.addWidget(self.merge_spin, 1, 1)
        params_grid.addWidget(QLabel("Audio snap:"), 1, 2)
        params_grid.addWidget(self.snap_spin, 1, 3)
        params_grid.addWidget(QLabel("Context:"), 1, 4)
        params_grid.addWidget(self.context_spin, 1, 5)
        params_grid.addWidget(QLabel("After-effect:"), 2, 0)
        params_grid.addWidget(self.after_effect_spin, 2, 1)
        params_grid.addWidget(QLabel("Min clip:"), 2, 2)
        params_grid.addWidget(self.min_clip_spin, 2, 3)
        params_grid.setColumnStretch(6, 1)
        adv_layout.addLayout(params_grid)

        self.advanced_panel.setVisible(False)
        cfg_layout.addWidget(self.advanced_panel)
        body_layout.addWidget(cfg_card)

        # ---- Queue Controls Toolbar ----
        queue_row = QHBoxLayout()
        queue_row.setSpacing(8)
        queue_btns = QWidget()
        queue_btns.setObjectName("dialogScrollBody")
        queue_flow = FlowLayout(queue_btns, margin=0, h_spacing=5, v_spacing=4)
        self.add_files_btn = self._button("Add Videos...", self._add_files_clicked)
        self.add_folder_btn = self._button("Add Folder...", self._add_folder_clicked)
        self.remove_btn = self._button("Remove Selected", self._remove_selected_clicked)
        self.clear_queue_btn = self._button("Clear Queue", self._clear_queue_clicked)
        for btn in (self.add_files_btn, self.add_folder_btn, self.remove_btn, self.clear_queue_btn):
            queue_flow.addWidget(btn)
        queue_row.addWidget(queue_btns, 1)

        self.queue_count_label = QLabel("0 videos queued")
        self.queue_count_label.setObjectName("muted")
        self.queue_count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        queue_row.addWidget(self.queue_count_label, 0, Qt.AlignmentFlag.AlignTop)
        body_layout.addLayout(queue_row)

        # ---- Batch Queue Table ----
        self.queue_table = QTableWidget(0, 7)
        self.queue_table.setMinimumHeight(104)
        self.queue_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.queue_table.setHorizontalHeaderLabels(
            ["#", "Video", "Status", "Clips", "Kept", "Project (.vcj.json)", "Exported Video"]
        )
        hdr = self.queue_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Interactive)
        self.queue_table.setColumnWidth(5, 170)
        self.queue_table.setColumnWidth(6, 170)
        self.queue_table.verticalHeader().setVisible(False)
        self.queue_table.verticalHeader().setDefaultSectionSize(26)
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.itemSelectionChanged.connect(self._sync_controls_enabled)
        self.queue_table.cellDoubleClicked.connect(self._row_double_clicked)
        body_layout.addWidget(self.queue_table, 1)

        self.body_scroll.setWidget(body)
        root.addWidget(self.body_scroll, 1)

        # ---- Pinned Progress Row & Footer (always visible above taskbar) ----
        prog_row = QHBoxLayout()
        prog_row.setSpacing(6)
        self.start_btn = self._button("Start Batch Processing", self._start_batch_clicked)
        self.start_btn.setObjectName("primary")
        prog_row.addWidget(self.start_btn)

        self.cancel_btn = self._button("Cancel Batch", self._cancel_clicked)
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.setEnabled(False)
        prog_row.addWidget(self.cancel_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        prog_row.addWidget(self.progress_bar, 1)
        root.addLayout(prog_row)

        self.status_label = QLabel(
            "Ready. Review your queue and keywords, then click Start Batch Processing."
        )
        self.status_label.setObjectName("muted")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.open_project_btn = self._button("Open Project", self._open_selected_project)
        self.open_project_btn.setToolTip("Load the generated .vcj.json file into the main VideoCut Joiner editor")
        self.open_folder_btn = self._button("Output Folder", self._open_selected_output_folder)
        self.open_folder_btn.setToolTip("Open the folder containing the generated project and exported video")
        footer.addWidget(self.open_project_btn)
        footer.addWidget(self.open_folder_btn)
        footer.addStretch(1)
        self.close_btn = self._button("Close", self.close)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

    def _toggle_advanced_options(self, expanded: bool) -> None:
        self.advanced_panel.setVisible(bool(expanded))
        self.advanced_toggle_btn.setText("Timing && Export Options ▾" if expanded else "Timing && Export Options ▸")

    @staticmethod
    def _button(label: str, slot) -> QPushButton:
        btn = QPushButton(label)
        btn.setAutoDefault(False)
        btn.setDefault(False)
        btn.clicked.connect(slot)
        return btn

    def _load_settings_into_ui(self) -> None:
        self.keywords_edit.setText(", ".join(self.settings.keywords))
        self.exclude_edit.setText(", ".join(getattr(self.settings, "exclude_keywords", ()) or ()))
        self.smart_match_cb.setChecked(self.settings.smart_match)
        self.punct_cb.setChecked(self.settings.use_punctuation)
        self.snap_cb.setChecked(self.settings.silence_snap_ms > 0)
        self.preprocess_cb.setChecked(self.settings.preprocess_audio)
        tier_idx = self.model_combo.findData(self.settings.asr_model_tier)
        self.model_combo.setCurrentIndex(tier_idx if tier_idx >= 0 else 0)
        src_mode = self.settings.source_mode if self.settings.source_mode in ("auto", "speech", "subtitles") else "auto"
        src_idx = self.source_combo.findData(src_mode)
        self.source_combo.setCurrentIndex(src_idx if src_idx >= 0 else 0)
        self.buffer_spin.setValue(self.settings.fallback_buffer_sec)
        self.pad_spin.setValue(self.settings.edge_padding_sec)
        self.pause_spin.setValue(self.settings.pause_boundary_sec)
        self.merge_spin.setValue(self.settings.merge_gap_sec)
        self.snap_spin.setValue(self.settings.silence_snap_ms if self.settings.silence_snap_ms > 0 else 150)
        self.context_spin.setValue(max(0, min(3, int(self.settings.context_sentences))))
        self.after_effect_spin.setValue(self.settings.after_effect_hold_sec)
        self.min_clip_spin.setValue(self.settings.min_clip_sec)
        em_idx = self.export_mode_combo.findData(self._default_export_mode)
        self.export_mode_combo.setCurrentIndex(em_idx if em_idx >= 0 else 0)
        hw_idx = self.encoder_combo.findData(self._default_hw_pref)
        self.encoder_combo.setCurrentIndex(hw_idx if hw_idx >= 0 else 0)
        tr_idx = self.transition_combo.findData(self._default_transition)
        self.transition_combo.setCurrentIndex(tr_idx if tr_idx >= 0 else 0)

    def current_settings(self) -> KeywordPresetSettings:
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
            auto_save_project=True,
            source_mode=str(self.source_combo.currentData() or "auto"),
            asr_model_tier=str(self.model_combo.currentData() or "fast"),
            hotword_boost=self.settings.hotword_boost,
            preprocess_audio=self.preprocess_cb.isChecked(),
            join_transition=str(self.transition_combo.currentData() or "clean"),
        )

    def queued_paths(self) -> list[str]:
        return [str(p) for p in self._queue]

    def add_paths(self, paths: Sequence[str | Path]) -> int:
        if self._running:
            return 0
        videos = collect_video_paths(paths)
        existing = {str(p).casefold() for p in self._queue}
        added = 0
        for vp in videos:
            key = str(vp).casefold()
            if key not in existing:
                existing.add(key)
                self._queue.append(vp)
                added += 1
        if added:
            self._results.clear()
            self._item_progress.clear()
            self._active_scan = None
            self._active_export = None
            self._rebuild_table()
            self.status_label.setText(f"Added {added} video(s) to batch queue ({len(self._queue)} total).")
        self._sync_controls_enabled()
        return added

    def _rebuild_table(self) -> None:
        self.queue_table.setRowCount(len(self._queue))
        for row, vp in enumerate(self._queue):
            idx_item = QTableWidgetItem(str(row + 1))
            idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.queue_table.setItem(row, 0, idx_item)

            vid_item = QTableWidgetItem(vp.name)
            vid_item.setToolTip(str(vp))
            self.queue_table.setItem(row, 1, vid_item)

            res = self._results.get(row)
            status_txt = "Queued"
            clips_txt = "-"
            kept_txt = "-"
            proj_txt = "-"
            proj_tip = ""
            out_txt = "-"
            out_tip = ""
            if res is not None:
                label_map = {
                    "done": "Done",
                    "no_matches": "No matches",
                    "failed": "Failed",
                    "cancelled": "Cancelled",
                }
                status_txt = label_map.get(res.status, res.status)
                if res.clips_count:
                    clips_txt = str(res.clips_count)
                    kept_txt = format_time(res.kept_duration, with_ms=False)
                if res.project_path:
                    proj_txt = Path(res.project_path).name
                    proj_tip = res.project_path
                if res.output_video_path:
                    out_txt = Path(res.output_video_path).name
                    out_tip = res.output_video_path

            status_item = QTableWidgetItem(status_txt)
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if res and res.message:
                status_item.setToolTip(res.message)
            self.queue_table.setItem(row, 2, status_item)

            clips_item = QTableWidgetItem(clips_txt)
            clips_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.queue_table.setItem(row, 3, clips_item)

            kept_item = QTableWidgetItem(kept_txt)
            kept_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.queue_table.setItem(row, 4, kept_item)

            proj_item = QTableWidgetItem(proj_txt)
            if proj_tip:
                proj_item.setToolTip(proj_tip)
            self.queue_table.setItem(row, 5, proj_item)

            out_item = QTableWidgetItem(out_txt)
            if out_tip:
                out_item.setToolTip(out_tip)
            self.queue_table.setItem(row, 6, out_item)

        self.queue_count_label.setText(f"{len(self._queue)} video(s) queued")

    def _refresh_model_badge(self) -> None:
        if str(self.source_combo.currentData() or "auto") == "subtitles":
            self.model_badge.setText("Subtitle Source (Instant)")
            return
        tier = str(self.model_combo.currentData() or "fast")
        spec = get_asr_model_spec(tier)
        st = models_status(include_punctuation=self.punct_cb.isChecked(), asr_tier=spec.tier)
        if st["ready"]:
            self.model_badge.setText(f"Offline Models Ready ({spec.tier})")
        else:
            punct_mb = 7 if (self.punct_cb.isChecked() and not spec.native_punctuation) else 0
            self.model_badge.setText(f"Auto-Download (~{spec.size_mb + punct_mb + 1} MB)")

    def set_main_export_active(self, active: bool) -> None:
        self._main_export_active = bool(active)
        self._sync_controls_enabled()

    def _sync_controls_enabled(self) -> None:
        locked = self._running or self._main_export_active
        has_queue = bool(self._queue)
        selected_rows = sorted({idx.row() for idx in self.queue_table.selectedIndexes()})
        has_selection = bool(selected_rows)
        cur_row = self.queue_table.currentRow()
        cur_res = self._results.get(cur_row) if 0 <= cur_row < len(self._queue) else None
        has_project = bool(cur_res and cur_res.project_path and Path(cur_res.project_path).exists())
        has_output_folder = bool(
            (cur_res and (cur_res.output_video_path or cur_res.project_path))
            or self.output_dir_edit.text().strip()
        )

        for w in (
            self.keywords_edit,
            self.exclude_edit,
            self.preset_combo,
            self.save_named_preset_btn,
            self.clear_kw_btn,
            self.save_preset_btn,
            self.model_combo,
            self.source_combo,
            self.preprocess_cb,
            self.force_rescan_cb,
            self.smart_match_cb,
            self.punct_cb,
            self.snap_cb,
            self.buffer_spin,
            self.pad_spin,
            self.pause_spin,
            self.merge_spin,
            self.context_spin,
            self.after_effect_spin,
            self.min_clip_spin,
            self.save_project_cb,
            self.export_video_cb,
            self.output_dir_edit,
            self.browse_out_btn,
            self.reset_out_btn,
            self.add_files_btn,
            self.add_folder_btn,
        ):
            w.setEnabled(not locked)

        want_project = self.save_project_cb.isChecked()
        want_video = self.export_video_cb.isChecked()
        has_output_choice = want_project or want_video
        self.export_mode_combo.setEnabled(not locked and want_video)
        self.encoder_combo.setEnabled(not locked and want_video)
        self.transition_combo.setEnabled(not locked and want_video)
        self.del_named_preset_btn.setEnabled(not locked and bool(self.preset_combo.currentData()))
        self.snap_spin.setEnabled(not locked and self.snap_cb.isChecked())
        self.remove_btn.setEnabled(not locked and has_selection)
        self.clear_queue_btn.setEnabled(not locked and has_queue)
        self.start_btn.setEnabled(not locked and has_queue and has_output_choice)
        self.cancel_btn.setEnabled(self._running)
        self.open_project_btn.setEnabled(not self._running and has_project)
        self.open_folder_btn.setEnabled(not self._running and has_output_folder)

    def _clear_keywords_clicked(self) -> None:
        self.keywords_edit.clear()
        self.keywords_edit.setFocus()

    def _save_preset_clicked(self) -> None:
        cfg = self.current_settings()
        cfg.save()
        self.settings = cfg
        self.status_label.setText(f"Saved default preset ({len(cfg.keywords)} keyword(s)).")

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
        self._default_transition = self.settings.join_transition
        self._load_settings_into_ui()
        self._refresh_model_badge()
        self._sync_controls_enabled()
        self.status_label.setText(f"Loaded profile '{name}' ({len(preset.keywords)} keyword(s)).")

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

    def _browse_output_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Choose Output Folder for Batch Projects & Videos",
            self.output_dir_edit.text().strip() or (str(self._queue[0].parent) if self._queue else str(Path.home())),
        )
        if chosen:
            self.output_dir_edit.setText(chosen)
            self._sync_controls_enabled()

    def _add_files_clicked(self) -> None:
        if self._running:
            return
        ext_globs = " ".join(f"*{ext}" for ext in sorted(VIDEO_EXTENSIONS))
        start_dir = str(self._queue[-1].parent) if self._queue else str(Path.home())
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Videos to Batch Queue",
            start_dir,
            f"Video Files ({ext_globs});;All Files (*)",
        )
        if files:
            self.add_paths(files)

    def _add_folder_clicked(self) -> None:
        if self._running:
            return
        start_dir = str(self._queue[-1].parent) if self._queue else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Add Folder of Videos to Batch Queue", start_dir)
        if folder:
            added = self.add_paths([folder])
            if added == 0:
                QMessageBox.information(self, "Batch Queue", "No new supported video files were found in that folder.")

    def _remove_selected_clicked(self) -> None:
        if self._running:
            return
        rows = sorted({idx.row() for idx in self.queue_table.selectedIndexes()}, reverse=True)
        for row in rows:
            if 0 <= row < len(self._queue):
                self._queue.pop(row)
        self._results.clear()
        self._item_progress.clear()
        self._active_scan = None
        self._active_export = None
        self._rebuild_table()
        self._sync_controls_enabled()

    def _clear_queue_clicked(self) -> None:
        if self._running:
            return
        self._queue.clear()
        self._results.clear()
        self._item_progress.clear()
        self._active_scan = None
        self._active_export = None
        self._rebuild_table()
        self.progress_bar.setValue(0)
        self.status_label.setText("Batch queue cleared. Drop multiple videos or click Add Videos...")
        self._sync_controls_enabled()

    def _start_batch_clicked(self) -> None:
        if self._running or self._main_export_active:
            return
        if not self._queue:
            QMessageBox.information(self, "Batch Processing", "Add at least one video to the queue first.")
            return
        cfg = self.current_settings()
        if not cfg.keywords:
            QMessageBox.information(self, "Batch Processing", "Enter at least one keyword first.")
            self.keywords_edit.setFocus()
            return
        want_project = self.save_project_cb.isChecked()
        want_video = self.export_video_cb.isChecked()
        if not want_project and not want_video:
            QMessageBox.information(
                self,
                "Batch Processing",
                "Select at least one output: Timestamp project (.vcj.json) or Trimmed video export.",
            )
            return
        cfg.save()
        self.settings = cfg

        self._results.clear()
        self._item_progress.clear()
        self._active_scan = None
        self._active_export = None
        self._rebuild_table()
        self._running = True
        self._cancelling = False
        self._running_export_video = want_video
        self.progress_bar.setValue(1)
        self.status_label.setText(f"Starting batch processing for {len(self._queue)} video(s)...")
        self._sync_controls_enabled()

        self.startBatchRequested.emit(
            self.queued_paths(),
            cfg,
            self.output_dir_edit.text().strip(),
            want_project,
            want_video,
            str(self.export_mode_combo.currentData() or "Smart Auto"),
            str(self.encoder_combo.currentData() or "auto"),
            self.force_rescan_cb.isChecked(),
        )

    def _cancel_clicked(self) -> None:
        if not self._running:
            return
        self._cancelling = True
        self.cancel_btn.setEnabled(False)
        self.status_label.setText("Cancelling active scan and export...")
        self.cancelBatchRequested.emit()

    def _classify_item_phase(self, item_fraction: float, message: str) -> str:
        low_msg = (message or "").lower()
        if "queued for export" in low_msg:
            return "Queued for export"
        if low_msg.startswith("no matches"):
            return "No matches"
        if low_msg.startswith("done:"):
            return "Done"
        if self._running_export_video:
            if item_fraction >= 0.60:
                return "Exporting..."
            if item_fraction >= 0.57:
                return "Saving project..."
            return "Scanning..."
        return "Saving project..." if item_fraction >= 0.90 else "Scanning..."

    def _refresh_overall_progress(self, total_items: int) -> None:
        total = max(1, int(total_items))
        overall = sum(self._item_progress.values()) / float(total)
        self.progress_bar.setValue(max(0, min(100, int(round(overall * 100)))))

    def _refresh_running_status(
        self,
        total_items: int,
        *,
        fallback_index: Optional[int] = None,
        fallback_message: str = "",
    ) -> None:
        if not self._running or self._cancelling:
            return
        total = max(1, int(total_items))
        if self._active_export is not None and self._active_scan is not None:
            exp_idx, exp_msg = self._active_export
            scan_idx, scan_msg = self._active_scan
            self.status_label.setText(
                f"Exporting [{exp_idx + 1}/{total}]: {exp_msg}  •  "
                f"Scanning next [{scan_idx + 1}/{total}]: {scan_msg}"
            )
        elif self._active_export is not None:
            exp_idx, exp_msg = self._active_export
            self.status_label.setText(f"[{exp_idx + 1}/{total}] {exp_msg}")
        elif self._active_scan is not None:
            scan_idx, scan_msg = self._active_scan
            self.status_label.setText(f"[{scan_idx + 1}/{total}] {scan_msg}")
        elif fallback_index is not None and fallback_message:
            self.status_label.setText(f"[{fallback_index + 1}/{total}] {fallback_message}")

    def on_item_progress(self, item_index: int, total_items: int, item_fraction: float, message: str) -> None:
        if not self._running:
            return
        total = max(1, int(total_items))
        clamped = max(0.0, min(1.0, float(item_fraction)))
        if item_index not in self._results:
            prev = self._item_progress.get(item_index, 0.0)
            self._item_progress[item_index] = max(prev, clamped)
        self._refresh_overall_progress(total)

        phase = self._classify_item_phase(clamped, message)
        if 0 <= item_index < self.queue_table.rowCount() and item_index not in self._results:
            status_item = self.queue_table.item(item_index, 2)
            if status_item is not None:
                if phase in ("Queued for export", "No matches", "Done"):
                    status_item.setText(phase)
                else:
                    status_item.setText(f"{phase} ({int(round(clamped * 100))}%)")
                status_item.setToolTip(message)

        if item_index not in self._results:
            if phase == "Scanning...":
                self._active_scan = (item_index, message)
            elif phase in ("Queued for export", "No matches"):
                if self._active_scan is not None and self._active_scan[0] == item_index:
                    self._active_scan = None
            elif phase == "Done":
                if self._active_scan is not None and self._active_scan[0] == item_index:
                    self._active_scan = None
                if self._active_export is not None and self._active_export[0] == item_index:
                    self._active_export = None
            else:
                if self._active_scan is not None and self._active_scan[0] == item_index:
                    self._active_scan = None
                self._active_export = (item_index, message)

        self._refresh_running_status(total, fallback_index=item_index, fallback_message=message)

    def on_item_finished(self, item_index: int, result: BatchVideoResult) -> None:
        self._results[item_index] = result
        if result.status != "cancelled":
            self._item_progress[item_index] = 1.0
            if self._running:
                self._refresh_overall_progress(max(1, len(self._queue)))
        if self._active_scan is not None and self._active_scan[0] == item_index:
            self._active_scan = None
        if self._active_export is not None and self._active_export[0] == item_index:
            self._active_export = None
        if 0 <= item_index < self.queue_table.rowCount():
            label_map = {
                "done": "Done",
                "no_matches": "No matches",
                "failed": "Failed",
                "cancelled": "Cancelled",
            }
            self.queue_table.item(item_index, 2).setText(label_map.get(result.status, result.status))
            self.queue_table.item(item_index, 2).setToolTip(result.message or "")
            self.queue_table.item(item_index, 3).setText(str(result.clips_count) if result.clips_count else "-")
            self.queue_table.item(item_index, 4).setText(
                format_time(result.kept_duration, with_ms=False) if result.clips_count else "-"
            )
            if result.project_path:
                self.queue_table.item(item_index, 5).setText(Path(result.project_path).name)
                self.queue_table.item(item_index, 5).setToolTip(result.project_path)
            else:
                self.queue_table.item(item_index, 5).setText("-")
            if result.output_video_path:
                self.queue_table.item(item_index, 6).setText(Path(result.output_video_path).name)
                self.queue_table.item(item_index, 6).setToolTip(result.output_video_path)
            else:
                self.queue_table.item(item_index, 6).setText("-")
        self._refresh_running_status(max(1, len(self._queue)))
        self._sync_controls_enabled()

    def on_batch_finished(self, summary: BatchJobSummary) -> None:
        self._running = False
        self._cancelling = False
        self._active_scan = None
        self._active_export = None
        self.force_rescan_cb.setChecked(False)
        self._refresh_model_badge()
        self.progress_bar.setValue(100 if not summary.cancelled else self.progress_bar.value())
        state_word = "Batch cancelled" if summary.cancelled else "Batch complete"
        self.status_label.setText(
            f"{state_word}: {summary.done_count} completed • "
            f"{summary.no_matches_count} no matches • {summary.failed_count} failed"
        )
        self._sync_controls_enabled()

    def on_batch_failed(self, message: str) -> None:
        self._running = False
        self._cancelling = False
        self._active_scan = None
        self._active_export = None
        self._refresh_model_badge()
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Batch stopped: {message}")
        self._sync_controls_enabled()
        if "cancel" not in message.lower():
            QMessageBox.warning(self, "Batch Processing", message)

    def _row_double_clicked(self, row: int, _col: int) -> None:
        if self._running:
            return
        res = self._results.get(row)
        if res and res.project_path and Path(res.project_path).exists():
            self.openProjectRequested.emit(res.project_path)

    def _open_selected_project(self) -> None:
        row = self.queue_table.currentRow()
        res = self._results.get(row)
        if res and res.project_path and Path(res.project_path).exists():
            self.openProjectRequested.emit(res.project_path)

    def _open_selected_output_folder(self) -> None:
        row = self.queue_table.currentRow()
        res = self._results.get(row)
        folder: Optional[Path] = None
        if res and res.output_video_path:
            folder = Path(res.output_video_path).parent
        elif res and res.project_path:
            folder = Path(res.project_path).parent
        elif self.output_dir_edit.text().strip():
            folder = Path(self.output_dir_edit.text().strip())
        if not folder or not folder.exists():
            return
        try:
            if os.name == "nt":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception:
            pass

    def dragEnterEvent(self, event) -> None:
        if not self._running and event.mimeData().hasUrls() and any(
            url.isLocalFile() for url in event.mimeData().urls()
        ):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        if self._running:
            return
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.add_paths(paths)
            event.acceptProposedAction()

    def closeEvent(self, event) -> None:
        if self._running:
            self.cancelBatchRequested.emit()
            self._running = False
        super().closeEvent(event)
