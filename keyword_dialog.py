from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from auto_vcj import KeywordScanResult, default_keyword_project_path
from keyword_scanner import KeywordPresetSettings, models_status, parse_queries
from sentence_segmenter import SentenceClip
from video_engine import format_time


class KeywordScanDialog(QDialog):
    """Interactive dialog for offline English keyword detection & natural sentence cutting."""

    scanRequested = Signal(object)  # KeywordPresetSettings
    cancelRequested = Signal()
    seekRequested = Signal(float)
    applyClipsRequested = Signal(list, bool)  # list[SentenceClip], auto_save_vcj

    def __init__(
        self,
        video_path: str,
        parent=None,
        settings: Optional[KeywordPresetSettings] = None,
    ) -> None:
        super().__init__(parent)
        self.video_path = video_path
        self.settings = settings or KeywordPresetSettings.load()
        self._clips: list[SentenceClip] = []
        self._scanning = False

        self.setWindowTitle("Auto-Find Keywords (Offline English)")
        self.resize(860, 620)
        self.setMinimumSize(720, 520)
        self._build_ui()
        self._load_settings_into_ui()
        self._refresh_model_badge()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("Auto-Find Keywords & Cut Natural Sentences")
        title.setObjectName("sectionTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.model_badge = QLabel()
        self.model_badge.setObjectName("seekerBadge")
        header.addWidget(self.model_badge)
        root.addLayout(header)

        source_lbl = QLabel(f"Video: {Path(self.video_path).name}")
        source_lbl.setObjectName("muted")
        root.addWidget(source_lbl)

        # ---- Keyword & Settings Card ----
        cfg_card = QFrame()
        cfg_card.setObjectName("card")
        cfg_layout = QVBoxLayout(cfg_card)
        cfg_layout.setContentsMargins(12, 10, 12, 10)
        cfg_layout.setSpacing(8)

        kw_label = QLabel("Fixed keywords (separate 3–4 words or phrases with commas)")
        kw_label.setObjectName("eyebrow")
        cfg_layout.addWidget(kw_label)

        kw_row = QHBoxLayout()
        kw_row.setSpacing(8)
        self.keywords_edit = QLineEdit()
        self.keywords_edit.setPlaceholderText("e.g., important, summary, takeaway, conclusion")
        kw_row.addWidget(self.keywords_edit, 1)
        self.save_preset_btn = QPushButton("Save Preset")
        self.save_preset_btn.setToolTip("Save these keywords and options as your permanent default")
        self.save_preset_btn.clicked.connect(self._save_preset_clicked)
        kw_row.addWidget(self.save_preset_btn)
        cfg_layout.addLayout(kw_row)

        toggles_row = QHBoxLayout()
        toggles_row.setSpacing(14)
        self.smart_match_cb = QCheckBox("Smart Match (plurals, homophones, accents)")
        self.punct_cb = QCheckBox("Offline punctuation sentence detection")
        self.snap_cb = QCheckBox("Silence-trough audio snap")
        self.autosave_cb = QCheckBox("Auto-save .vcj.json")
        toggles_row.addWidget(self.smart_match_cb)
        toggles_row.addWidget(self.punct_cb)
        toggles_row.addWidget(self.snap_cb)
        toggles_row.addWidget(self.autosave_cb)
        toggles_row.addStretch(1)
        cfg_layout.addLayout(toggles_row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)

        self.buffer_spin = QDoubleSpinBox()
        self.buffer_spin.setRange(0.0, 10.0)
        self.buffer_spin.setSingleStep(0.5)
        self.buffer_spin.setSuffix(" s")
        self.buffer_spin.setToolTip("Added before/after a keyword if no surrounding words exist")

        self.pad_spin = QDoubleSpinBox()
        self.pad_spin.setRange(0.0, 2.0)
        self.pad_spin.setSingleStep(0.05)
        self.pad_spin.setDecimals(2)
        self.pad_spin.setSuffix(" s")
        self.pad_spin.setToolTip("Small breathing margin around detected sentence boundaries")

        self.pause_spin = QDoubleSpinBox()
        self.pause_spin.setRange(0.2, 3.0)
        self.pause_spin.setSingleStep(0.1)
        self.pause_spin.setDecimals(2)
        self.pause_spin.setSuffix(" s")
        self.pause_spin.setToolTip("Silence gap treated as a natural sentence boundary")

        self.merge_spin = QDoubleSpinBox()
        self.merge_spin.setRange(0.0, 5.0)
        self.merge_spin.setSingleStep(0.1)
        self.merge_spin.setDecimals(2)
        self.merge_spin.setSuffix(" s")
        self.merge_spin.setToolTip("Merge clips closer than this gap into one continuous clip")

        self.snap_spin = QSpinBox()
        self.snap_spin.setRange(0, 400)
        self.snap_spin.setSingleStep(25)
        self.snap_spin.setSuffix(" ms")
        self.snap_spin.setToolTip("Audio search window for snapping edges to quietest frame")

        grid.addWidget(QLabel("Isolated buffer:"), 0, 0)
        grid.addWidget(self.buffer_spin, 0, 1)
        grid.addWidget(QLabel("Sentence pad:"), 0, 2)
        grid.addWidget(self.pad_spin, 0, 3)
        grid.addWidget(QLabel("Pause break:"), 0, 4)
        grid.addWidget(self.pause_spin, 0, 5)
        grid.addWidget(QLabel("Merge gap:"), 1, 0)
        grid.addWidget(self.merge_spin, 1, 1)
        grid.addWidget(QLabel("Audio snap:"), 1, 2)
        grid.addWidget(self.snap_spin, 1, 3)
        cfg_layout.addLayout(grid)

        root.addWidget(cfg_card)

        # ---- Progress & Scan Controls ----
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        self.scan_btn = QPushButton("Scan Video for Keywords")
        self.scan_btn.setObjectName("primary")
        self.scan_btn.clicked.connect(self._start_scan_clicked)
        ctrl_row.addWidget(self.scan_btn)

        self.cancel_btn = QPushButton("Cancel Scan")
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_clicked)
        ctrl_row.addWidget(self.cancel_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        ctrl_row.addWidget(self.progress_bar, 1)
        root.addLayout(ctrl_row)

        self.status_label = QLabel(
            "Ready. First scan downloads ~118 MB of offline English models once; future runs are 100% offline."
        )
        self.status_label.setObjectName("muted")
        root.addWidget(self.status_label)

        # ---- Detected Sentence Clips Table ----
        self.results_table = QTableWidget(0, 6)
        self.results_table.setHorizontalHeaderLabels(["Keep", "#", "Start", "End", "Keyword", "Detected Sentence"])
        hdr = self.results_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.cellDoubleClicked.connect(self._row_double_clicked)
        root.addWidget(self.results_table, 1)

        # ---- Footer Actions ----
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.summary_label = QLabel("Double-click any detected row to jump the video player to that sentence.")
        self.summary_label.setObjectName("muted")
        footer.addWidget(self.summary_label, 1)

        self.apply_btn = QPushButton("Apply to Timeline (Keep Mode)")
        self.apply_btn.setObjectName("primary")
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self._apply_clicked)
        footer.addWidget(self.apply_btn)

        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

    def _load_settings_into_ui(self) -> None:
        self.keywords_edit.setText(", ".join(self.settings.keywords))
        self.smart_match_cb.setChecked(self.settings.smart_match)
        self.punct_cb.setChecked(self.settings.use_punctuation)
        self.snap_cb.setChecked(self.settings.silence_snap_ms > 0)
        self.autosave_cb.setChecked(self.settings.auto_save_project)
        self.buffer_spin.setValue(self.settings.fallback_buffer_sec)
        self.pad_spin.setValue(self.settings.edge_padding_sec)
        self.pause_spin.setValue(self.settings.pause_boundary_sec)
        self.merge_spin.setValue(self.settings.merge_gap_sec)
        self.snap_spin.setValue(self.settings.silence_snap_ms if self.settings.silence_snap_ms > 0 else 150)

    def current_settings(self) -> KeywordPresetSettings:
        return KeywordPresetSettings(
            keywords=parse_queries(self.keywords_edit.text()),
            smart_match=self.smart_match_cb.isChecked(),
            use_punctuation=self.punct_cb.isChecked(),
            fallback_buffer_sec=round(float(self.buffer_spin.value()), 2),
            edge_padding_sec=round(float(self.pad_spin.value()), 2),
            pause_boundary_sec=round(float(self.pause_spin.value()), 2),
            max_sentence_side_sec=self.settings.max_sentence_side_sec,
            merge_gap_sec=round(float(self.merge_spin.value()), 2),
            silence_snap_ms=int(self.snap_spin.value()) if self.snap_cb.isChecked() else 0,
            auto_save_project=self.autosave_cb.isChecked(),
        )

    def _refresh_model_badge(self) -> None:
        st = models_status(include_punctuation=self.punct_cb.isChecked())
        if st["ready"]:
            self.model_badge.setText("Offline Models Ready")
        else:
            self.model_badge.setText("Models Auto-Download (~118 MB)")

    def _save_preset_clicked(self) -> None:
        cfg = self.current_settings()
        cfg.save()
        self.settings = cfg
        self.status_label.setText(f"Saved default preset ({len(cfg.keywords)} keyword(s)).")

    def _start_scan_clicked(self) -> None:
        cfg = self.current_settings()
        if not cfg.keywords:
            QMessageBox.information(self, "Auto-Find Keywords", "Enter at least one keyword first.")
            self.keywords_edit.setFocus()
            return
        cfg.save()
        self.settings = cfg
        self._set_scanning(True)
        self.progress_bar.setValue(2)
        self.status_label.setText("Starting offline keyword scan...")
        self.scanRequested.emit(cfg)

    def _cancel_clicked(self) -> None:
        self.cancel_btn.setEnabled(False)
        self.status_label.setText("Cancelling scan...")
        self.cancelRequested.emit()

    def _set_scanning(self, active: bool) -> None:
        self._scanning = active
        self.scan_btn.setEnabled(not active)
        self.cancel_btn.setEnabled(active)
        self.keywords_edit.setEnabled(not active)
        self.save_preset_btn.setEnabled(not active)
        self.apply_btn.setEnabled(not active and bool(self._clips))

    def on_scan_progress(self, fraction: float, message: str) -> None:
        self.progress_bar.setValue(max(0, min(100, int(round(fraction * 100)))))
        self.status_label.setText(message)

    def on_scan_finished(self, result: KeywordScanResult) -> None:
        self._clips = list(result.clips)
        self._set_scanning(False)
        self._refresh_model_badge()
        self.progress_bar.setValue(100)
        self._populate_table()
        if not self._clips:
            self.status_label.setText(
                f"Scan complete ({result.words_count} words indexed) — no matches found for your keywords."
            )
            self.summary_label.setText("Try enabling Smart Match or adjusting your keyword list.")
            return

        cache_note = " (from cache)" if result.from_cache else ""
        proj_note = f" • Saved {Path(result.project_path).name}" if result.project_path else ""
        self.status_label.setText(
            f"Found {len(self._clips)} sentence clip(s) from {result.raw_matches_count} match(es){cache_note}{proj_note}"
        )
        self.summary_label.setText(
            "Uncheck any unwanted rows, double-click to preview in player, or click Apply to Timeline."
        )

    def on_scan_failed(self, message: str) -> None:
        self._set_scanning(False)
        self._refresh_model_badge()
        self.status_label.setText(f"Scan stopped: {message}")
        if "cancel" not in message.lower():
            QMessageBox.warning(self, "Auto-Find Keywords", message)

    def _populate_table(self) -> None:
        self.results_table.setRowCount(len(self._clips))
        for row, clip in enumerate(self._clips):
            keep_item = QTableWidgetItem()
            keep_item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            keep_item.setCheckState(Qt.CheckState.Checked)
            self.results_table.setItem(row, 0, keep_item)

            idx_item = QTableWidgetItem(str(row + 1))
            idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.results_table.setItem(row, 1, idx_item)

            start_item = QTableWidgetItem(format_time(clip.start))
            start_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.results_table.setItem(row, 2, start_item)

            end_item = QTableWidgetItem(format_time(clip.end))
            end_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.results_table.setItem(row, 3, end_item)

            kw_item = QTableWidgetItem(", ".join(clip.keywords))
            self.results_table.setItem(row, 4, kw_item)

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
            self.results_table.setItem(row, 5, sent_item)

        self.apply_btn.setEnabled(bool(self._clips))

    def _row_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._clips):
            self.seekRequested.emit(self._clips[row].start)

    def _apply_clicked(self) -> None:
        selected: list[SentenceClip] = []
        for row, clip in enumerate(self._clips):
            item = self.results_table.item(row, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                selected.append(clip)
        if not selected:
            QMessageBox.information(self, "Auto-Find Keywords", "Select at least one clip to apply.")
            return
        self.applyClipsRequested.emit(selected, self.autosave_cb.isChecked())
        self.accept()
