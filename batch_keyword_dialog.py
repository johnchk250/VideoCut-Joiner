from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from PySide6.QtCore import Qt, Signal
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
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from auto_vcj import BatchJobSummary, BatchVideoResult, VIDEO_EXTENSIONS, collect_video_paths
from keyword_scanner import (
    ASR_MODELS,
    KeywordPresetSettings,
    get_asr_model_spec,
    models_status,
    parse_queries,
)
from video_engine import format_time


class BatchKeywordDialog(QDialog):
    """Non-blocking batch keyword scan -> .vcj.json timestamp project + trimmed video export dialog."""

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
    ) -> None:
        super().__init__(parent)
        self.settings = settings or KeywordPresetSettings.load()
        self._default_export_mode = default_export_mode or "Smart Auto"
        self._default_hw_pref = default_hardware_preference or "auto"
        self._queue: list[Path] = []
        self._results: dict[int, BatchVideoResult] = {}
        self._running = False
        self._main_export_active = False

        self.setModal(False)
        self.setAcceptDrops(True)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowTitle("Batch Keyword Cut & Export Queue")
        self.resize(1040, 740)
        self.setMinimumSize(820, 620)

        self._build_ui()
        self._load_settings_into_ui()
        if initial_paths:
            self.add_paths(initial_paths)
        self._refresh_model_badge()
        self._sync_controls_enabled()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # ---- Header ----
        header = QHBoxLayout()
        title = QLabel("Batch Keyword Detection, Project & Video Export")
        title.setObjectName("sectionTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.model_badge = QLabel()
        self.model_badge.setObjectName("seekerBadge")
        header.addWidget(self.model_badge)
        root.addLayout(header)

        subtitle = QLabel(
            "Drop multiple videos or folders anywhere here (or onto the main window). "
            "Each matched video gets its own .vcj.json timestamp project and a trimmed exported video."
        )
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        # ---- Settings Card ----
        cfg_card = QFrame()
        cfg_card.setObjectName("card")
        cfg_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        cfg_layout = QVBoxLayout(cfg_card)
        cfg_layout.setContentsMargins(12, 10, 12, 10)
        cfg_layout.setSpacing(8)

        kw_label = QLabel("KEYWORDS (separate multiple words or phrases with commas)")
        kw_label.setObjectName("eyebrow")
        cfg_layout.addWidget(kw_label)

        kw_row = QHBoxLayout()
        kw_row.setSpacing(8)
        self.keywords_edit = QLineEdit()
        self.keywords_edit.setPlaceholderText("e.g., important, summary, takeaway, conclusion")
        kw_row.addWidget(self.keywords_edit, 1)

        self.clear_kw_btn = self._button("Clear", self._clear_keywords_clicked)
        kw_row.addWidget(self.clear_kw_btn)

        self.save_preset_btn = self._button("Save Preset", self._save_preset_clicked)
        self.save_preset_btn.setToolTip("Save these keywords and options as your default preset")
        kw_row.addWidget(self.save_preset_btn)
        cfg_layout.addLayout(kw_row)

        model_row = QHBoxLayout()
        model_row.setSpacing(10)
        model_row.addWidget(QLabel("Speech model:"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(240)
        for tier_key in ("fast", "accurate", "hotwords"):
            spec = ASR_MODELS[tier_key]
            self.model_combo.addItem(spec.label, spec.tier)
        self.model_combo.currentIndexChanged.connect(self._refresh_model_badge)
        model_row.addWidget(self.model_combo, 1)

        model_row.addWidget(QLabel("Source:"))
        self.source_combo = QComboBox()
        self.source_combo.addItem("Auto (Speech / Eng Subs)", "auto")
        self.source_combo.addItem("Speech AI Only", "speech")
        self.source_combo.addItem("Subtitles Only", "subtitles")
        self.source_combo.currentIndexChanged.connect(self._refresh_model_badge)
        model_row.addWidget(self.source_combo)

        self.preprocess_cb = QCheckBox("Normalize speech")
        self.force_rescan_cb = QCheckBox("Force fresh scan")
        model_row.addWidget(self.preprocess_cb)
        model_row.addWidget(self.force_rescan_cb)
        cfg_layout.addLayout(model_row)

        toggles_row = QHBoxLayout()
        toggles_row.setSpacing(16)
        self.smart_match_cb = QCheckBox("Smart Match")
        self.punct_cb = QCheckBox("Sentence punctuation")
        self.punct_cb.toggled.connect(self._refresh_model_badge)
        self.snap_cb = QCheckBox("Silence-trough snap")
        self.snap_cb.toggled.connect(self._sync_controls_enabled)
        toggles_row.addWidget(self.smart_match_cb)
        toggles_row.addWidget(self.punct_cb)
        toggles_row.addWidget(self.snap_cb)
        toggles_row.addStretch(1)
        cfg_layout.addLayout(toggles_row)

        params_grid = QGridLayout()
        params_grid.setHorizontalSpacing(10)
        params_grid.setVerticalSpacing(6)

        self.buffer_spin = QDoubleSpinBox()
        self.buffer_spin.setRange(0.0, 10.0)
        self.buffer_spin.setSingleStep(0.5)
        self.buffer_spin.setSuffix(" s")

        self.pad_spin = QDoubleSpinBox()
        self.pad_spin.setRange(0.0, 2.0)
        self.pad_spin.setSingleStep(0.05)
        self.pad_spin.setDecimals(2)
        self.pad_spin.setSuffix(" s")

        self.pause_spin = QDoubleSpinBox()
        self.pause_spin.setRange(0.2, 3.0)
        self.pause_spin.setSingleStep(0.1)
        self.pause_spin.setDecimals(2)
        self.pause_spin.setSuffix(" s")

        self.merge_spin = QDoubleSpinBox()
        self.merge_spin.setRange(0.0, 5.0)
        self.merge_spin.setSingleStep(0.1)
        self.merge_spin.setDecimals(2)
        self.merge_spin.setSuffix(" s")

        self.snap_spin = QSpinBox()
        self.snap_spin.setRange(25, 400)
        self.snap_spin.setSingleStep(25)
        self.snap_spin.setSuffix(" ms")

        self.export_mode_combo = QComboBox()
        self.export_mode_combo.addItem("Smart Auto", "Smart Auto")
        self.export_mode_combo.addItem("Fast Copy (keyframes)", "Fast Copy (keyframes)")
        self.export_mode_combo.addItem("Accurate Same-Format", "Accurate Same-Format")

        self.encoder_combo = QComboBox()
        self.encoder_combo.addItem("Auto GPU", "auto")
        self.encoder_combo.addItem("Software CPU", "software")

        params_grid.addWidget(QLabel("Isolated buffer:"), 0, 0)
        params_grid.addWidget(self.buffer_spin, 0, 1)
        params_grid.addWidget(QLabel("Sentence pad:"), 0, 2)
        params_grid.addWidget(self.pad_spin, 0, 3)
        params_grid.addWidget(QLabel("Pause break:"), 0, 4)
        params_grid.addWidget(self.pause_spin, 0, 5)
        params_grid.addWidget(QLabel("Merge gap:"), 1, 0)
        params_grid.addWidget(self.merge_spin, 1, 1)
        params_grid.addWidget(QLabel("Audio snap:"), 1, 2)
        params_grid.addWidget(self.snap_spin, 1, 3)
        params_grid.addWidget(QLabel("Export mode:"), 1, 4)
        params_grid.addWidget(self.export_mode_combo, 1, 5)
        params_grid.addWidget(QLabel("Encoder:"), 1, 6)
        params_grid.addWidget(self.encoder_combo, 1, 7)
        cfg_layout.addLayout(params_grid)

        outputs_row = QHBoxLayout()
        outputs_row.setSpacing(16)
        outputs_row.addWidget(QLabel("Outputs per video:"))
        self.save_project_cb = QCheckBox("Timestamp project (.vcj.json)")
        self.save_project_cb.setChecked(True)
        self.save_project_cb.setToolTip("Create a .vcj.json timestamp cut project for each matched video")
        self.save_project_cb.toggled.connect(self._sync_controls_enabled)
        self.export_video_cb = QCheckBox("Trimmed video export")
        self.export_video_cb.setChecked(True)
        self.export_video_cb.setToolTip("Export a trimmed completed video for each matched video")
        self.export_video_cb.toggled.connect(self._sync_controls_enabled)
        outputs_row.addWidget(self.save_project_cb)
        outputs_row.addWidget(self.export_video_cb)
        outputs_row.addStretch(1)
        cfg_layout.addLayout(outputs_row)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        out_row.addWidget(QLabel("Output folder:"))
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText("Default: save .vcj.json and trimmed video beside each source video")
        out_row.addWidget(self.output_dir_edit, 1)
        self.browse_out_btn = self._button("Browse...", self._browse_output_dir)
        self.reset_out_btn = self._button("Use Source Folder", lambda: self.output_dir_edit.clear())
        out_row.addWidget(self.browse_out_btn)
        out_row.addWidget(self.reset_out_btn)
        cfg_layout.addLayout(out_row)

        root.addWidget(cfg_card)

        # ---- Queue Controls Toolbar ----
        queue_row = QHBoxLayout()
        queue_row.setSpacing(6)
        self.add_files_btn = self._button("Add Videos...", self._add_files_clicked)
        self.add_folder_btn = self._button("Add Folder...", self._add_folder_clicked)
        self.remove_btn = self._button("Remove Selected", self._remove_selected_clicked)
        self.clear_queue_btn = self._button("Clear Queue", self._clear_queue_clicked)
        queue_row.addWidget(self.add_files_btn)
        queue_row.addWidget(self.add_folder_btn)
        queue_row.addWidget(self.remove_btn)
        queue_row.addWidget(self.clear_queue_btn)
        queue_row.addStretch(1)
        self.queue_count_label = QLabel("0 videos queued")
        self.queue_count_label.setObjectName("muted")
        queue_row.addWidget(self.queue_count_label)
        root.addLayout(queue_row)

        # ---- Batch Queue Table ----
        self.queue_table = QTableWidget(0, 7)
        self.queue_table.setMinimumHeight(180)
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
        self.queue_table.setColumnWidth(5, 190)
        self.queue_table.setColumnWidth(6, 190)
        self.queue_table.verticalHeader().setVisible(False)
        self.queue_table.verticalHeader().setDefaultSectionSize(28)
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.itemSelectionChanged.connect(self._sync_controls_enabled)
        self.queue_table.cellDoubleClicked.connect(self._row_double_clicked)
        root.addWidget(self.queue_table, 1)

        # ---- Progress Row ----
        prog_row = QHBoxLayout()
        prog_row.setSpacing(8)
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

        # ---- Footer ----
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.open_project_btn = self._button("Open Selected Project in Editor", self._open_selected_project)
        self.open_project_btn.setToolTip("Load the generated .vcj.json file into the main VideoCut Joiner editor")
        self.open_folder_btn = self._button("Open Output Folder", self._open_selected_output_folder)
        footer.addWidget(self.open_project_btn)
        footer.addWidget(self.open_folder_btn)
        footer.addStretch(1)
        self.close_btn = self._button("Close", self.close)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

    @staticmethod
    def _button(label: str, slot) -> QPushButton:
        btn = QPushButton(label)
        btn.setAutoDefault(False)
        btn.setDefault(False)
        btn.clicked.connect(slot)
        return btn

    def _load_settings_into_ui(self) -> None:
        self.keywords_edit.setText(", ".join(self.settings.keywords))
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
        em_idx = self.export_mode_combo.findData(self._default_export_mode)
        self.export_mode_combo.setCurrentIndex(em_idx if em_idx >= 0 else 0)
        hw_idx = self.encoder_combo.findData(self._default_hw_pref)
        self.encoder_combo.setCurrentIndex(hw_idx if hw_idx >= 0 else 0)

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
            auto_save_project=True,
            source_mode=str(self.source_combo.currentData() or "auto"),
            asr_model_tier=str(self.model_combo.currentData() or "fast"),
            hotword_boost=self.settings.hotword_boost,
            preprocess_audio=self.preprocess_cb.isChecked(),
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
        self._rebuild_table()
        self._sync_controls_enabled()

    def _clear_queue_clicked(self) -> None:
        if self._running:
            return
        self._queue.clear()
        self._results.clear()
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
        self._rebuild_table()
        self._running = True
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
        self.cancel_btn.setEnabled(False)
        self.status_label.setText("Cancelling batch after current step...")
        self.cancelBatchRequested.emit()

    def on_item_progress(self, item_index: int, total_items: int, item_fraction: float, message: str) -> None:
        if not self._running:
            return
        total = max(1, int(total_items))
        overall = (max(0, item_index) + max(0.0, min(1.0, item_fraction))) / float(total)
        self.progress_bar.setValue(max(0, min(100, int(round(overall * 100)))))
        if 0 <= item_index < self.queue_table.rowCount():
            if self.export_video_cb.isChecked():
                phase = "Exporting..." if item_fraction >= 0.57 else "Scanning..."
            else:
                phase = "Saving project..." if item_fraction >= 0.90 else "Scanning..."
            status_item = self.queue_table.item(item_index, 2)
            if status_item is not None:
                status_item.setText(f"{phase} ({int(round(item_fraction * 100))}%)")
                status_item.setToolTip(message)
        self.status_label.setText(f"[{item_index + 1}/{total}] {message}")

    def on_item_finished(self, item_index: int, result: BatchVideoResult) -> None:
        self._results[item_index] = result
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
        self._sync_controls_enabled()

    def on_batch_finished(self, summary: BatchJobSummary) -> None:
        self._running = False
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
