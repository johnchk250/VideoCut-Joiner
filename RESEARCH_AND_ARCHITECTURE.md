# Research and implementation architecture

## Target behavior

The required experience is not a general non-linear editor. It is a purpose-built cut-list editor:

- load one recording;
- play it with synchronized audio inside the editor;
- mark many sections from the live playback position;
- interpret marks as either removal ranges or keep ranges;
- join the retained sections automatically;
- preserve the source container and codec by default;
- avoid full video encoding whenever the compressed stream permits it.

This is much closer to the valuable core of VideoReDo than a conventional multi-track timeline.

## Two independent engines

The application intentionally separates preview playback from export processing.

### Embedded review engine — LibVLC

LibVLC renders the source video directly into the native handle of the Tk preview frame. The editor polls the audio-synchronized player clock every 50 ms and updates the position readout, slider and timeline cursor. In and Out markers read this live clock, so boundaries can be captured without opening another program or player window.

The wrapper is implemented directly with `ctypes` and the documented LibVLC media-player API. On Windows it uses the preview frame's HWND. It supports play, pause, stop, seek, duration, state and volume. The app first checks a portable `vlc` folder and then normal installed-VLC locations.

A static FFmpeg frame extractor remains as a fallback when LibVLC is unavailable, but it is not the preferred editing workflow.

### Export engine — FFmpeg/FFprobe

FFmpeg and FFprobe remain isolated from the player. They perform probing, keyframe scanning, range cutting, GOP-edge encoding, stream copying, concatenation, remuxing and final validation. Playback state never changes the export decision list; only the saved In/Out ranges do.

This separation prevents player-specific timing or decoding behavior from silently determining how the final file is encoded.

## Drag-and-drop architecture

The editor accepts a video or `.vcj.json` project dropped onto the application.

- Drag/drop uses `tkinterdnd2`/TkDND. The native callback only parses the dropped paths and schedules the actual open operation with `after_idle`, preventing media probing or LibVLC loading from re-entering Tk during the OLE drop callback. The earlier ctypes `WM_DROPFILES` window-procedure replacement was removed because it could crash on some Windows/Tk/VLC combinations.
- File paths with spaces are preserved as complete paths.
- Replacing a source that already has marked ranges requires confirmation.

## Why ordinary “lossless cutters” miss the target

Inter-frame codecs organize pictures into GOPs. A P/B picture usually depends on pictures before or after it. Stream-copy can start reliably only at an independently decodable boundary. Therefore:

- keyframe-only cutters are fast and lossless but not reliably frame-accurate;
- full editors are frame-accurate but encode the whole retained program;
- a smart-render editor parses GOP boundaries, re-encodes only partial GOPs touched by a cut, and copies complete interior GOPs.

## VideoReDo evidence used for the design

Public release notes show that VideoReDo had distinct smart-editing/intelligent-recode paths and codec-specific handling for H.264, HEVC and MPEG-2. Its history also records issues involving GOP duration, cut-point pixelation, RASL frames, non-standard frame rates, audio fades, parameter parsing and PTS underflow. Those are the classes of problem a replacement must treat as validation and eligibility concerns rather than as one universal FFmpeg command.

The proprietary implementation is unavailable, so this app uses the established smart-render principle rather than copied code.

## Export decision ladder

### 1. Strict direct copy

Allowed when every retained range starts and ends at a keyframe within a frame-based tolerance. The concat demuxer receives repeated references to the source with `inpoint` and `outpoint`, then streams are mapped with `-c copy`.

Benefits:

- no video generation loss;
- very fast;
- subtitles and secondary streams can remain intact when the container supports them.

Risk control:

- Smart Auto does not use this path for arbitrary non-keyframe cuts;
- output is decoded and duration-checked;
- a failure automatically falls back.

### 2. GOP-edge smart render

Strict current eligibility:

- H.264 8-bit 4:2:0 progressive, or progressive MPEG-2;
- no audio stream;
- MP4/MOV/MKV/TS-family output.

For off-keyframe cuts with audio, Smart Auto uses Accurate Same-Format. GOP-edge video splices and separately joined audio can acquire different segment timestamps, so this path protects synchronization. Keyframe-aligned Smart Auto cuts use direct video copy; B-frame sources with later cut starts use the audio realignment path below, while other aligned cuts preserve all streams through direct stream copy.

For each retained source range:

1. Find the next keyframe after a non-aligned start.
2. Find the previous keyframe before a non-aligned end.
3. Encode the short head partial-GOP.
4. Copy complete source GOPs in the middle.
5. Encode the short tail partial-GOP.
6. Join MPEG-TS video intermediates and remux the result.

Every generated edge starts as an independently decodable closed GOP. TS is used internally because it can carry in-band parameter headers at each splice more naturally than a final MP4 track.

### 3. Copy with B-frame video and audio

The concat demuxer can shift copied B-frame video timestamps at nonzero segment starts. Copying audio packets alongside those video packets may therefore move audio progressively out of sync after repeated cuts. For Copy mode, and keyframe-aligned Smart Auto, the engine now keeps video and auxiliary streams copied while decoding, trimming, and encoding each audio track once when the source has B-frames and a retained range starts after zero. Audio cuts are moved one video frame earlier at later ranges to compensate for the measured copied-video timestamp shift; the source's initial audio/video start offset is retained. Segment audio is padded and capped to the edit durations without asynchronous resampling at joins.

The B-frame Copy regression generates a 32-second H.264/AAC fixture with two audio tracks delayed by different amounts, makes five retained ranges, then checks all ten pulse offsets and the waveforms around all four joins. A second export starts from a nonzero source time and checks eight more track pulses. The video remains stream-copied; the export plan warns that audio is re-encoded for sync.

### 4. Accurate same-codec fallback

Each retained range is independently sought and encoded once using the source codec, resolution, supported pixel format and source-like audio. All pieces use matching deterministic encoder settings and are joined/remuxed without another video generation.

This is slower than true smart rendering but avoids a separate edit-then-reencode workflow.

## Validation

The engine validates:

- output file existence and nontrivial size;
- full video decode;
- final video codec equals the source video codec;
- duration against the edit decision list;
- short decode windows around every joined boundary.

Smart Auto catches a smart-path failure, removes the unsafe output, performs Accurate Same-Format and validates again.

## Why HEVC smart-edge remains disabled

A keyframe flag alone is not enough to prove a safe HEVC splice. CRA pictures may be associated with RASL pictures, open GOPs can carry cross-boundary dependencies, and changing VPS/SPS/PPS/extradata across copied and newly encoded fragments can produce player-specific failure. VideoReDo's release history contains multiple HEVC intelligent-recode and RASL-related fixes. The current build therefore prioritizes correctness over a misleading lossless claim.

## Current limitations and next engineering milestones

- Validate native embedded playback and Explorer-to-TkDND dropping against a wider Windows hardware/GPU matrix.
- Parse H.264 NAL unit types to distinguish IDR from non-IDR keyframes.
- Parse HEVC IRAP/RASL structure and parameter-set compatibility before enabling HEVC smart edges.
- Preserve multiple audio and subtitle tracks through accurate edits.
- Add thumbnail strips, waveforms, scene suggestions and black-frame detection.
- Add VFR timestamp-map stepping rather than nominal-frame-rate stepping.
- Add optional hardware-accelerated preview controls while retaining software encoding as the compatibility baseline for smart edges.

## Background process isolation

Every FFmpeg and FFprobe process is started through one helper. On Windows it supplies `STARTF_USESHOWWINDOW`, `SW_HIDE` and `CREATE_NO_WINDOW`. Standard output is still piped back to the worker thread for progress parsing and validation, but no console window should be created or flashed.

The main Tk thread never performs the export. It receives progress values through `after(...)`, updates one integrated progress bar, and displays an export summary only after validation succeeds.
