# Changelog

## 2.2 (Keyword Finder & Section Selection Reliability Fix)

- **Critical Speech Scanner Fix**: Fixed `sherpa-onnx` Silero VAD queue lifecycle (`vad.front` was popped before reading `seg.samples`), which previously caused every speech scan to decode 0 words and poison the speech cache with empty transcripts.
- **Cache Reliability & Fast Re-Scans**: Bumped speech cache to `v5`, prevented empty transcripts from being cached or trusted, added a **Force fresh speech scan** toggle, and replaced full-video WAV re-extraction on cached 2nd scans with fast targeted FFmpeg edge-snapping.
- **Improved Speech Timing & Punctuation**: Preserved native Parakeet sentence punctuation and accurate inter-word silence pauses in `tokens_to_words`, made `OfflinePunctuator` thread-safe and recoverable, and clamped isolated fallback buffers so clips never cut into adjacent unrelated sentences.
- **Embedded & Sidecar Subtitle Scanning**: Added instant subtitle-track keyword scanning (embedded SRT/ASS/WebVTT streams and sidecar `.srt`/`.vtt` files) with automatic selection when non-English audio has an English subtitle track.
- **Modeless Keyword Dialog & Section Selection Overhaul**:
  - Made the Keyword Finder dialog non-blocking so users can watch and control the video player while reviewing clips, with built-in **Preview Clip** (auto-pauses at clip end) and **Stop** controls.
  - Added **Select All / Select None / Invert** buttons, live selected clip count & duration summary, **Add to Timeline** vs **Replace Timeline** actions (so scanning a 2nd time with another keyword appends cleanly without wiping prior clips), Enter-to-scan, immediate Cancel unlock, and clean clearing of previous results on new scans.
  - Prevented GUI scans from prematurely overwriting `.vcj.json` on disk before clicking Apply.
- **Main Editor & Timeline Fixes**:
  - Scoped main-window keyboard shortcuts to `WindowShortcut` and guarded Win32 arrow-key polling so keys never leak into the Keyword dialog or text fields.
  - Fixed `Marked ranges` table selection sync on refresh/undo/redo, preserved keyword/sentence metadata across Undo/Redo/normalization/edge-trimming, locked the `Keywords` button during export, and improved narrow-range visibility & click handling on the timeline.

## 2.1 (Offline Keyword Finder & Batch Auto-Cut)

- Added an offline English keyword finder with exact and smart matching, optional punctuation restoration, and saved keyword presets.
- Added sentence-level clip detection around keyword matches, with configurable padding, pause boundaries, silence snapping, and merging for nearby matches.
- Added a results dialog for previewing, selecting, and applying detected clips as Keep ranges, with optional `.vcj.json` project saving.
- Added `auto_vcj.py` batch scanning for folders of videos, with optional Smart Auto exports.
- Added speech timestamp caching and automatic setup of the local English recognition and punctuation models on first scan.

## 2.0 (UI Refinement & Smooth Video Seeker Update)

- Added a dedicated interactive **Video Seeker Bar** (`SmoothSeekSlider`) below the video preview with click-to-seek, drag scrubbing, cut-range highlights, hover timecode preview, and flanking `‹ 5s` / `5s ›` step controls.
- Bound the keyboard **Left / Right** (reverse / forward) arrow buttons to rapidly move playback in **5-second steps** with a 60fps smooth visual playhead transition and coalesced LibVLC seeking so rapid key presses accumulate cleanly without fighting the player clock.
- Refined the multi-second and minute navigation buttons (`−10s`, `−5s`, `+5s`, `+10s`, `−1m`, `−20s`, `+20s`, `+1m`) into a symmetric, zero-gap **2×4 grid** aligned with the primary `IN [I]` / `Play` / `OUT [O]` controls and added full shortcut tooltips to every button.
- Fixed UI layout and typography inconsistencies across the transport deck, timeline toolbar, and sidebar:
  - Expanded left transport controls (`180px`) so the `VOL` column, vertical volume slider, and live percentage readout (`80%`) never clip or crowd `POSITION` and `RATE`.
  - Standardized uppercase eyebrow labels (`POSITION`, `RATE`, `VOL`, `IN`, `OUT`, `ZOOM`).
  - Aligned `Add Range [A]` width (`132px`) flush with the `IN` and `OUT` timecode inputs above it, and connected `Enter` on `IN`/`OUT` fields to update timeline markers immediately.
  - Made timeline frame and scene navigation button pairs symmetric (`‹ Frame` / `Frame ›` and `‹ Scene` / `Scene ›`) and added a `ZOOM` label before the `10s | 30s | 2m | Fit` presets.
  - Replaced the collapsed 6px empty timeline state with a structured empty-state track and ruler.
  - Unified right-sidebar card headers so `Cut mode`, `Marked ranges`, `Streams`, and `Export` share consistent section titles and status summaries.
- Added ready-made `build_script.bat` (and `build.bat`) for one-click local Windows application packaging.

## 1.3

- Rebuilt the editor deck around three large, separated Set In, Play/Pause and Set Out targets.
- Refined the primary target proportions: Set In/Out stay prominent while Play/Pause is intentionally smaller.
- Replaced the Play/Pause label with standard ▶ / Ⅱ transport icons and narrowed it to bring Set In and Set Out closer together.
- Replaced frame and one-second navigation with forgiving 5-second jumps.
- Made the 20-second controls tall outer rails around the two-row 5/10-second controls, with full-width 1-minute navigation below.
- Moved position/volume and In/Out time fields into vertical side panels, including a vertical volume slider.
- Added responsive density scaling for the timeline, buttons, fields, table rows, panel padding and typography as the window changes size.
- Reduced the supported minimum window size to 900x580 while preserving access to every editing and export control.
- Added a taller direct-edit timeline with selected-range highlighting, semantic keep/remove labels and draggable range boundaries.
- Added range Undo/Redo with Ctrl+Z and Ctrl+Y.
- Added optional automatic range completion when Set Out is pressed after Set In.
- Added automatic background keyframe analysis and persistent source-aware keyframe caching.
- Added live export-plan summaries as the edit decision list changes.
- Made editor shortcuts ignore focused text inputs and restored visible keyboard focus styling.
- Cached FFmpeg encoder inventory checks for faster multi-piece encoding setup.
- Simplified the primary conversion action to Export Video.
- Remembered the last normal window size and screen position across launches, including maximized-state restoration and off-screen recovery.
