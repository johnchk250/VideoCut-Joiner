from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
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
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
)

from auto_vcj import KeywordScanResult
from keyword_scanner import (
    ASR_MODELS,
    KeywordPresetSettings,
    SubtitleSource,
    WordItem,
    get_asr_model_spec,
    is_audio_non_english,
    list_subtitle_sources,
    models_status,
    parse_queries,
)
from sentence_segmenter import SentenceClip
from video_engine import format_time


class KeywordScanDialog(QDialog):
    """Non-blocking interactive dialog for offline keyword detection & section selection."""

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
        self._scan_duration: float = float(getattr(media_info, "duration", 0.0) or 0.0) if media_info is not None else 0.0
        self._scanning = False
        self._export_active = False
        self._updating_table = False

        self.setModal(False)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowTitle("Auto-Find Keywords & Section Selection")
        self.resize(960, 700)
        self.setMinimumSize(780, 650)
        self._build_ui()
        self._load_settings_into_ui()
        self._populate_source_options(preserve_mode=self.settings.source_mode)
        self._refresh_source_summary()
        self._refresh_model_badge()
        self._sync_controls_enabled()
        self._update_selection_summary()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # ---- Header ----
        header = QHBoxLayout()
        title = QLabel("Auto-Find Keywords & Cut Natural Sentences")
        title.setObjectName("sectionTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.model_badge = QLabel()
        self.model_badge.setObjectName("seekerBadge")
        header.addWidget(self.model_badge)
        root.addLayout(header)

        self.source_lbl = QLabel()
        self.source_lbl.setObjectName("muted")
        self.source_lbl.setWordWrap(True)
        root.addWidget(self.source_lbl)

        # ---- Keyword & Settings Card ----
        cfg_card = QFrame()
        cfg_card.setObjectName("card")
        cfg_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        cfg_layout = QVBoxLayout(cfg_card)
        cfg_layout.setContentsMargins(12, 10, 12, 10)
        cfg_layout.setSpacing(8)

        kw_label = QLabel("KEYWORDS (separate multiple words or phrases with commas; press Enter to scan)")
        kw_label.setObjectName("eyebrow")
        cfg_layout.addWidget(kw_label)

        kw_row = QHBoxLayout()
        kw_row.setSpacing(8)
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

        source_row = QHBoxLayout()
        source_row.setSpacing(10)
        source_title = QLabel("Scan source:")
        source_row.addWidget(source_title)
        self.source_combo = QComboBox()
        self.source_combo.setMinimumWidth(260)
        self.source_combo.setToolTip(
            "Auto uses Offline English Speech AI for English audio, or English subtitles automatically when audio is non-English"
        )
        self.source_combo.currentIndexChanged.connect(self._source_selection_changed)
        source_row.addWidget(self.source_combo, 1)

        self.force_rescan_cb = QCheckBox("Force fresh speech scan")
        self.force_rescan_cb.setToolTip("Ignore cached word timestamps and re-transcribe audio from scratch")
        source_row.addWidget(self.force_rescan_cb)
        cfg_layout.addLayout(source_row)

        model_row = QHBoxLayout()
        model_row.setSpacing(10)
        model_row.addWidget(QLabel("Speech model:"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(260)
        for tier_key in ("fast", "accurate", "hotwords"):
            spec = ASR_MODELS[tier_key]
            self.model_combo.addItem(spec.label, spec.tier)
        self.model_combo.setToolTip(
            "Fast: quick CPU Parakeet 110M CTC • Accurate: higher-accuracy Parakeet TDT 0.6B with native punctuation • Keyword-Boosted: Zipformer beam-search hotword biasing"
        )
        self.model_combo.currentIndexChanged.connect(self._refresh_model_badge)
        model_row.addWidget(self.model_combo, 1)

        self.preprocess_cb = QCheckBox("Normalize speech audio")
        self.preprocess_cb.setToolTip("Apply high-pass + dynamic loudness normalization before VAD/ASR to improve quiet or noisy dialogue")
        model_row.addWidget(self.preprocess_cb)
        cfg_layout.addLayout(model_row)

        toggles_grid = QGridLayout()
        toggles_grid.setHorizontalSpacing(18)
        toggles_grid.setVerticalSpacing(4)
        self.smart_match_cb = QCheckBox("Smart Match (plurals, homophones, accents)")
        self.punct_cb = QCheckBox("Sentence punctuation")
        self.punct_cb.toggled.connect(self._refresh_model_badge)
        self.snap_cb = QCheckBox("Silence-trough snap")
        self.snap_cb.toggled.connect(self._sync_controls_enabled)
        self.autosave_cb = QCheckBox("Auto-save .vcj.json on Apply")
        toggles_grid.addWidget(self.smart_match_cb, 0, 0)
        toggles_grid.addWidget(self.punct_cb, 0, 1)
        toggles_grid.addWidget(self.snap_cb, 1, 0)
        toggles_grid.addWidget(self.autosave_cb, 1, 1)
        toggles_grid.setColumnStretch(2, 1)
        cfg_layout.addLayout(toggles_grid)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)

        self.buffer_spin = QDoubleSpinBox()
        self.buffer_spin.setRange(0.0, 10.0)
        self.buffer_spin.setSingleStep(0.5)
        self.buffer_spin.setSuffix(" s")
        self.buffer_spin.setToolTip("Added before/after an isolated keyword when no surrounding words exist")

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
        self.snap_spin.setRange(25, 400)
        self.snap_spin.setSingleStep(25)
        self.snap_spin.setSuffix(" ms")
        self.snap_spin.setToolTip("Audio search window for snapping edges to the quietest frame")

        for spin in (self.buffer_spin, self.pad_spin, self.pause_spin, self.merge_spin, self.snap_spin):
            spin.setMinimumHeight(28)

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
        root.addLayout(ctrl_row)

        self.status_label = QLabel(
            "Ready. Enter keywords and click Scan — subsequent scans on the same video reuse cached speech timestamps."
        )
        self.status_label.setObjectName("muted")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        # ---- Section Selection & Preview Toolbar ----
        sel_row = QHBoxLayout()
        sel_row.setSpacing(6)
        self.select_all_btn = self._button("Select All", lambda: self._set_all_checked(True))
        self.select_none_btn = self._button("Select None", lambda: self._set_all_checked(False))
        self.invert_sel_btn = self._button("Invert", self._invert_checked)
        self.preview_btn = self._button("Preview Clip", self._preview_selected_row)
        self.preview_btn.setToolTip("Seek and play the highlighted clip from start to end in the video player")
        self.stop_preview_btn = self._button("Stop", self._stop_preview_clicked)
        self.stop_preview_btn.setToolTip("Pause clip preview playback")
        sel_row.addWidget(self.select_all_btn)
        sel_row.addWidget(self.select_none_btn)
        sel_row.addWidget(self.invert_sel_btn)
        sel_row.addSpacing(10)
        sel_row.addWidget(self.preview_btn)
        sel_row.addWidget(self.stop_preview_btn)
        sel_row.addSpacing(10)

        self.nudge_start_minus_btn = self._button("Start -0.25s", lambda: self._nudge_selected_clip(start_delta=-0.25))
        self.nudge_start_plus_btn = self._button("Start +0.25s", lambda: self._nudge_selected_clip(start_delta=0.25))
        self.nudge_end_minus_btn = self._button("End -0.25s", lambda: self._nudge_selected_clip(end_delta=-0.25))
        self.nudge_end_plus_btn = self._button("End +0.25s", lambda: self._nudge_selected_clip(end_delta=0.25))
        for btn in (
            self.nudge_start_minus_btn,
            self.nudge_start_plus_btn,
            self.nudge_end_minus_btn,
            self.nudge_end_plus_btn,
        ):
            btn.setToolTip("Fine-tune the selected clip boundary by 0.25 seconds")
            sel_row.addWidget(btn)

        sel_row.addStretch(1)

        self.selection_summary_label = QLabel("No clips detected yet")
        self.selection_summary_label.setObjectName("muted")
        sel_row.addWidget(self.selection_summary_label)
        root.addLayout(sel_row)

        # ---- Detected Sentence Clips Table ----
        self.results_table = QTableWidget(0, 7)
        self.results_table.setMinimumHeight(130)
        self.results_table.setHorizontalHeaderLabels(
            ["Keep", "#", "Start", "End", "Len", "Keyword", "Detected Sentence"]
        )
        hdr = self.results_table.horizontalHeader()
        for col in range(6):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.verticalHeader().setDefaultSectionSize(28)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.cellDoubleClicked.connect(self._row_double_clicked)
        self.results_table.itemChanged.connect(self._table_item_changed)
        self.results_table.itemSelectionChanged.connect(self._on_selection_changed)
        root.addWidget(self.results_table, 1)

        # ---- Transcript Context Inspector ----
        inspector_card = QFrame()
        inspector_card.setObjectName("card")
        inspector_layout = QVBoxLayout(inspector_card)
        inspector_layout.setContentsMargins(10, 8, 10, 8)
        inspector_layout.setSpacing(6)

        insp_hdr = QHBoxLayout()
        insp_hdr.setSpacing(8)
        insp_title = QLabel("TRANSCRIPT INSPECTOR (what speech AI heard around the selected clip)")
        insp_title.setObjectName("eyebrow")
        insp_hdr.addWidget(insp_title)
        insp_hdr.addStretch(1)
        self.transcript_search_edit = QLineEdit()
        self.transcript_search_edit.setPlaceholderText("Search recognized transcript...")
        self.transcript_search_edit.setMaximumWidth(260)
        self.transcript_search_edit.textChanged.connect(self._refresh_transcript_inspector)
        insp_hdr.addWidget(self.transcript_search_edit)
        inspector_layout.addLayout(insp_hdr)

        self.transcript_view = QTextBrowser()
        self.transcript_view.setMaximumHeight(92)
        self.transcript_view.setOpenExternalLinks(False)
        self.transcript_view.setPlaceholderText(
            "Run a scan to inspect recognized words and surrounding context here."
        )
        inspector_layout.addWidget(self.transcript_view)
        root.addWidget(inspector_card)

        # ---- Footer Guidance & Actions ----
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
        self.source_lbl.setText("   •   ".join(notes))

    def _load_settings_into_ui(self) -> None:
        self.keywords_edit.setText(", ".join(self.settings.keywords))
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

    def current_settings(self) -> KeywordPresetSettings:
        source_mode = str(self.source_combo.currentData() or "auto")
        asr_tier = str(self.model_combo.currentData() or "fast")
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
            source_mode=source_mode,
            asr_model_tier=asr_tier,
            hotword_boost=self.settings.hotword_boost,
            preprocess_audio=self.preprocess_cb.isChecked(),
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
        self._updating_table = True
        self.results_table.setRowCount(0)
        self._updating_table = False
        self.transcript_view.clear()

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
            self.selection_summary_label.setText(
                f"{count} / {total} selected • {format_time(total_dur)}"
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
                        tok = html.escape(self._words[k].display)
                        if k == idx:
                            parts.append(f"<b style='color:#f59e0b'>{tok}</b>")
                        else:
                            parts.append(tok)
                    snippets.append(f"<code>{format_time(w.start, with_ms=False)}</code> " + " ".join(parts))
                    if len(snippets) >= 8:
                        break
            if snippets:
                self.transcript_view.setHtml("<br>".join(snippets))
            else:
                self.transcript_view.setPlainText(f"No recognized words contain '{query}'.")
            return

        if 0 <= row < len(self._clips):
            clip = self._clips[row]
            if self._words:
                ctx_lo = max(0.0, clip.start - 5.0)
                ctx_hi = clip.end + 5.0
                matched_norms = {
                    tok
                    for mt in clip.matched_texts
                    for tok in mt.lower().split()
                }
                parts = []
                for w in self._words:
                    if w.end < ctx_lo or w.start > ctx_hi:
                        continue
                    esc = html.escape(w.display)
                    in_clip = w.end >= clip.start - 0.05 and w.start <= clip.end + 0.05
                    is_kw = in_clip and (w.norm in matched_norms or w.display.strip(".,!?;:").lower() in matched_norms)
                    if is_kw:
                        parts.append(f"<b style='color:#f59e0b'>{esc}</b>")
                    elif in_clip:
                        parts.append(f"<b>{esc}</b>")
                    else:
                        parts.append(f"<span style='color:#888'>{esc}</span>")
                if parts:
                    header = f"<code>{format_time(clip.start)} → {format_time(clip.end)}</code> &nbsp; "
                    self.transcript_view.setHtml(header + " ".join(parts))
                    return
            self.transcript_view.setPlainText(
                f"{format_time(clip.start)} -> {format_time(clip.end)}  |  {clip.sentence_text}"
            )
            return

        if self._words:
            preview = " ".join(w.display for w in self._words[:60])
            suffix = " ..." if len(self._words) > 60 else ""
            self.transcript_view.setPlainText(f"Recognized transcript ({len(self._words):,} words): {preview}{suffix}")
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
        self.stopPreviewRequested.emit()
        if self._scanning:
            self.cancelRequested.emit()
            self._scanning = False
        super().closeEvent(event)
