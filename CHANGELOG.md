# Changelog

All notable changes to FunAutoScripter are recorded here, newest first. Versions correspond to git tags (`vX.Y.Z`).

## [Unreleased]

- Live Processing now draws the same region/candidate/periodicity/axis overlays offline playback does (the `ly_roi`/`ly_cand`/`ly_heat`/`ly_mag`/`ly_per`/`ly_axis` checkboxes), not just a plain green region box. `App.overlay()`/`rect()` were generalized to accept the result/debug/magnitude/grid data explicitly instead of only reading offline-only state, and `SlidingWindowEngine` now produces the same per-window debug data (`src.roi.choose_rois()`'s own `dbg`, reused unmodified) the offline pipeline already did.
- Fixed: Live Processing's magenta position-arrow overlay jumped erratically (confirmed up to ~70 points on a 0-100 scale, tick to tick) because it used `derive()`'s keyframe-interpolated `fs` reconstruction, which in live mode gets recomputed from scratch every tick over a constantly shifting trailing buffer -- unstable near "now" in a way the actual signal isn't. Now uses the same continuous `pos`/`pos2` value `engine.latest_pos`/`latest_pos2` (and Live Playback's actual T-Code output) are drawn from, so this debugging view shows exactly what's being sent.
- When Live Playback's predictive latency compensation is on, the Signals window's "Script" plot now shows the prediction directly: a short "predicted" line from the latest raw sample to the predicted point, using the exact same extrapolation actually being sent (not a separately-computed one). Cleared when prediction is off or Live Processing stops.
- Added a "Signals view width (s)" slider to Live Processing (0.05-30s, default 2s): the Signals window's "Script"/"Integral" plots now continuously follow the newest sample at a precisely settable width, instead of always showing the full buffer -- needed to actually see a short predicted segment (at most "max lead (ms)" wide) against a multi-second buffer, which mouse drag/scroll zoom (disabled/impractical on this plot) couldn't dial in. The view's right edge also extends past "now" by the prediction's own reach when predicting -- without this, the predicted point (being in the future) was clipped off the edge regardless of how narrow the view was set.
- Added `tests/test_predict_live.py`: validates predictive latency compensation against the real pipeline (not an idealized sine) -- a synthetic video's full-information offline run is used as ground truth for the real future, compared against both the predicted and raw-unpredicted live values at each sliding-buffer tick. Measured: mean error vs. the true future value dropped from 22.7 to 5.9 (0-100 scale) at an 80ms lead, and 28.4 to 3.5 at 150ms.
- Fixed: `draw_compass()`'s arrow flipped 180° with `--invert` instead of staying fixed and only swapping which end is labelled "100" vs "0" -- the one place in the Video window's overlay that didn't follow the pattern the velocity/position vectors already use correctly (arrow = real physical direction, always; only the 0/100 labels move with invert).
- Fixed a real, more consequential version of the same kind of bug: `SlidingWindowEngine` took a one-time `copy.copy()` of the GUI's settings object when Live Processing started, so toggling *any* Settings slider afterwards -- including "invert" -- changed the GUI's own overlay (which reads the live object directly) but silently left the actual computed signal (and therefore Live Playback's T-Code output) using whatever the setting was at Start. Now takes a fresh copy every processed frame, so every slider keeps applying live while running, matching offline. Added `tests/test_live_settings_sync.py` to catch a regression here.

- Added predictive latency compensation to Live Playback (`src/realtime/predict.py`, "predict position" group): extrapolates the live-tracking position forward by the measured capture lag instead of sending it as-is, blending a linear (velocity) estimate with a sinusoidal-fit estimate anchored to the motion's own detected dominant period -- so it curves through peaks/valleys instead of overshooting them the way linear extrapolation alone does -- weighted by periodicity confidence (`src.roi.periodicity_score`, reused unmodified) raised to a tunable power. Every constant this introduces (max lead cap, confidence exponent, both fit-window sizes) is a GUI slider, off by default.

- Added "Select capture region (drag on video)" to Live Processing: drag a rectangle directly on the live preview in the Video window instead of typing x/y/width/height, by reusing the offline pipeline's own drag-rectangle selection machinery on the live frame. Maps the dragged fraction back to absolute screen pixels using the geometry the running capture was actually started with, then restarts capture with the refined area.

- Moved explanatory paragraphs out of several GUI windows (Online, 3D Conversion, Live Processing, Live Playback, Pre-downscale) and into tooltips on their header or the most relevant control, so the grey text left in each window is only state/status/log output, not help copy.

- Added a "time offset (s)" slider to Live Playback: shifts the pre-processed funscript curve's sample time relative to video playback (positive plays it later, to compensate for a device that reacts slowly; negative plays it earlier) -- `_lp_current_pos()`. Only affects the pre-processed source, not Live Processing's live tracking (there's no "funscript timeline" there to shift).

- Added per-axis device-safety settings to Live Playback's T-Code output (`TCodeOutput.configure()`, issue #14), independent of the funscript's own `--max-speed`/`--invert` and all defaulting to a no-op: two "axis N limits" groups in the GUI for min/max position -- a linear **rescale** of the full 0-100 range onto `[min_pos, max_pos]`, not a clamp, so the full motion range is preserved rather than clipped -- invert, max speed (0-100 units/sec, slews from the last value actually sent, not the last requested one), and minimum update interval (silently drops a too-soon push). Settings apply live while connected and take effect immediately on connect.

- Added a connection-level "output delay (ms)" slider to Live Playback (`TCodeOutput.configure_delay()`, issue #14): buffers each axis's recent samples and dispatches whichever is now old enough, to compensate for a device's own mechanical/communication latency -- distinct from the existing "time offset (s)" slider, which shifts which point of the funscript timeline is sampled, not when the result is sent over serial.

- Reduced Live Processing's end-to-end latency, measured not assumed: the dominant term turned out to be the capture interval itself (`1/fps` -- confirmed ~33ms at 30fps vs. ~17ms at 60fps vs. ~11ms at a requested 120fps, `sig.compute()` staying cheap, 3-6ms, across that whole range). Default capture rate raised from 30 to 60fps. `ScreenSource` now downscales inside `wf-recorder`'s own ffmpeg pipeline (`-F scale=...`, default cap 960px wide) before piping the frame to this process at all, instead of piping the full native capture resolution (often the whole monitor) only to downscale it again for the ~192px analysis width -- same "cap before the expensive step" idea as `--projection-prescale`. Tightened `SlidingWindowEngine`'s idle-poll sleep from 2ms to 0.5ms. The GUI's Live Processing status line now shows measured capture lag (`engine.latest_frame_ts`), not a guess. Running inside the full GUI still adds real latency/variance beyond the isolated engine (GIL contention between the capture/processing thread and the main render thread sharing one process) -- not eliminated here, would need moving capture+flow+compute to a separate process.

- Added two hidden-by-default GUI windows, see `CLAUDE.md`'s "Live Processing and Live Playback windows" section. Neither modifies, or is imported by, the offline engine. **Live Playback**: streams the already-computed funscript (or loaded `.funscript`) live as T-Code over a COM/serial port (`src/realtime/tcode_output.py`, `pyserial`) as the video plays in the GUI, Makima-smoothed (`scipy.interpolate.Akima1DInterpolator(method="makima")`) -- fits one spline over the known keyframes once, samples it at the GUI's own playback clock every frame. **Live Processing**: captures the screen live (`src/realtime/screen_source.py::ScreenSource`, via `wf-recorder` -- not ffmpeg `x11grab`, which only ever sees XWayland surfaces on Hyprland/wlroots, confirmed empirically) and generates a position curve from scratch by re-running `src.signal.compute()` **completely unmodified** on a trailing sliding buffer of the last `buffer_s` seconds (`src/realtime/pipeline.py::SlidingWindowEngine`) every captured frame -- no custom causal filters, no reimplemented region/axis selection, using the exact same `self.a` object (and therefore the exact same sliders) the offline Settings window already mutates. Displays into the existing Video window (`self.buf`, region box overlay) and the existing Signals window's plot series (`s_p`/`s_pos`/`s_raw`/`s_kf`) rather than separate preview widgets, restoring the offline curves on Stop. Has no COM port or device dependency at all -- that's Live Playback's job; Live Processing is capture+analysis/preview only, so it starts with nothing plugged in. Measured (`tests/test_sliding_pipeline.py`): ~3ms average per `compute()` call against a 12s buffer (33ms/30fps budget), 0.988 correlation with a one-shot offline run on the same clip. New dependencies, scoped to these two windows only: `pyserial` (Live Playback only) and `wf-recorder` (Live Processing only, system binary, `shell.nix`).
- Live Processing no longer has any COM port/device dependency at all (previously it duplicated Live Playback's serial output) -- it's capture+analysis/preview only now, so it starts with nothing plugged in. Displays its live feed in the existing Video window (`self.buf`, region box overlay) and the existing Signals window's plot series (`s_p`/`s_pos`/`s_raw`/`s_kf`, `_render_live_frame()`/`_update_live_timeline()`) instead of separate preview widgets, restoring the offline curves on Stop.
- Live Playback is now Connect/Disconnect rather than Start/Stop, decoupled from whether a funscript is loaded: connecting just opens the serial port, and once connected it streams whatever position is currently available -- Live Processing's live tracking if that engine is running, otherwise the computed/loaded funscript sampled at playback time (`_lp_current_pos()`). Added a second axis dropdown for dual-axis output (`TCodeOutput.push()` now tracks each axis's own previous timestamp, so interleaving two axes over one connection doesn't corrupt either's T-Code interval) -- `SlidingWindowEngine` also now passes `a2=build_a2(a)` to `sig.compute()`, which it had been omitting, so Live Processing's own dual-axis tracking was silently missing even when `--dual-axis` was on.
- Fixed: Live Playback's T-Code interval was computed from video/content time (`self.t`) instead of real wall-clock time, which drifted the device out of sync at any playback speed other than 1x (at 2x speed, `self.t` advances twice as fast as real time, telling the device to take longer than is actually elapsing).
- Fixed: `TCodeOutput.push()` could crash the whole app on a mid-session serial write failure (device unplugged, OS invalidates the fd, ...) -- confirmed via an unhandled `SerialException` during normal Live Playback. It now records the failure in `self.error` instead of raising; `tick_liveplay()` disconnects cleanly and reports "device disconnected: ...".
- Fixed: an earlier attempt at catching a stale/unplugged serial port before connecting (checking `serial.tools.list_ports.comports()` first) rejected legitimate connections instead -- that call doesn't enumerate every valid device (confirmed: a test pty pair, and real-world Bluetooth RFCOMM ports). It's now only consulted after a failed connection attempt, to report what's actually visible, not as a precondition.
- Fixed: Live Processing's automatic region picked a fresh candidate from scratch every single tick (re-running the unmodified `choose_rois()` on a brand-new buffer slice each time has no memory of the previous tick's pick), flickering between similarly-scored regions constantly. Now locks the auto-picked region in place for `roi_window` seconds at a time (reusing the offline `a.region`/`roi_window` mechanism itself, not a new algorithm) before releasing it for one tick to re-evaluate.
- Added `--flow-method {farneback,dis}` (default `farneback`, unchanged). `dis` uses OpenCV's `DISOpticalFlow` (Dense Inverse Search) instead of Farneback: dense, classical/non-AI, ships in standard `opencv-python`, and typically several times faster on CPU, at some cost to tested accuracy (not yet validated against real video the way Farneback has been). It's a stage-1/flow-cache parameter like `--width`/`--cell`/`--fps`: changing it recalculates the flow. Exposed in the GUI under Settings > Performance > Flow (needs recalculation), next to width/cell/fps. `--accel-test` now also benchmarks DIS (CPU and OpenCL) alongside Farneback, and flags when the faster method differs between the two backends (measured: DIS wins on CPU, but Farneback's OpenCL path still beats DIS's on a tested NVIDIA GPU — DIS does not get the same GPU speedup).
- Added per-method tuning: `--flow-winsize` (Farneback's averaging window size, default 15) and `--flow-dis-preset {ultrafast,fast,medium}` (DIS's built-in speed/quality preset, default `fast`). Both also appear in the GUI's Flow (needs recalculation) settings group and are part of the flow cache key.
- `extract_flow`'s single-chunk path (short videos, not split by `pick_jobs`) now pins `cv2.setNumThreads(1)` while running `--flow-method dis`, mirroring how `_extract_parallel` already divides threads per chunk: DIS was measured to run dramatically slower under OpenCV's default multi-threading (3218 fps at 1 thread vs 86 fps at 8, on an 8-core machine) rather than benefiting from it like Farneback does.
- Fixed: the GUI's "Match settings to cached flow" button did nothing when the only mismatch was `flow_method`/`flow_winsize`/`flow_dis_preset` (e.g. switching flow method after a cache was made with the other one) — it reappeared immediately after being clicked, since `read_cache_flow_params()` didn't read those three fields back out of the cache key at all, so `match_settings_to_cache()` had nothing to restore them from. Both now round-trip through the cache key like the rest of the stage-1 parameters.
- GUI: moved "Pre-downscale" out of the Settings window (it was a sidebar category there) into its own dockable window, hidden by default like Folder/Online/3D Conversion (Windows menu to show). It's a one-off action on the currently open video, not a tunable processing parameter, so it didn't fit alongside the rest of Settings. No change to its controls or behavior, only where it lives.
- GUI: added a "Pre-downscale" settings panel with a "Downscale copy for processing" button, for sources whose hardware decoder runs out of GPU memory at full resolution (confirmed: 8K VR HEVC against NVDEC/cuvid, `CUDA_ERROR_OUT_OF_MEMORY`). Makes a plain-CPU-decoded (never OOMs), GPU- or CPU-encoded proxy copy (`<name>.pretranscode.mp4`, resolution and encoder configurable, "auto" encoder falls back to CPU if no NVIDIA GPU is found) next to the original (`src/gui/pretranscode.py`). Opening the proxy works like any other video (own flow cache, own funscript); after a save/process, the funscript is also copied back to pair with the original (`copy_funscripts_to_source()`) via a small sidecar JSON rather than by renaming the engine's own output path, since that path also keys the flow cache (`cache_path()` in `src/flow.py`) and redirecting it risked colliding with the original video's own cache. A "Delete temp file" button, shown when the open video is a proxy, removes the proxy and everything generated for it (sidecar, funscript, flow cache, chapters) without touching the original. Also added "Downscale selected" to the Folder window, processing marked videos one at a time with the same settings.
- GUI pre-downscale: if the GPU encoder fails at runtime (confirmed to happen even when `nvidia-smi`/`h264_nvenc` both report available -- e.g. a consumer card's concurrent-NVENC-session limit), `run_downscale()` now retries once with the CPU encoder automatically instead of failing the whole operation. Also switched the CPU path to `-preset ultrafast` (from `veryfast`) and the scale filter to `flags=fast_bilinear`, since this proxy is a throwaway intermediate for analysis, not a deliverable -- encode speed matters far more than its quality or file size.

## v2.3.4 - 2026-12-05

- GUI: added an "Install dependencies" button to the 3D Conversion window, shown when Docker is present but the `nunif` image isn't. Builds it with `docker build` from a Dockerfile that clones [nagadomi/nunif](https://github.com/nagadomi/nunif) and follows its own install steps (`iw3.install_nunif_image()`, `src/gui/iw3.py`) — the same command a user would otherwise have to find and type by hand. Streams build output to a log window and is cancellable. This is a deliberate, documented exception to the no-AI rule (see `CLAUDE.md`): it only runs on an explicit click, builds exactly what the user would have built themselves, and this project's own code still never imports torch or any model.

## v2.3.3 - 2026-12-05

- Fixed: `--hwaccel` could silently decode entirely on CPU with the GPU idle, for some codecs. Root cause: it requested `-hwaccel auto`, which only accelerates whichever decoder ffmpeg happens to pick for the codec -- for AV1, ffmpeg's default pick is `libdav1d`, a CPU-only decoder with no hardware path, so `auto` never got a chance to accelerate anything (confirmed via ffmpeg's own decoder-selection log). `decode_cmd()` (`src/flow.py`) now requests `-hwaccel cuda` explicitly when `nvidia-smi` is found, which makes ffmpeg pick a hardware-capable decoder for the codec up front; other systems still get `-hwaccel auto`. Measured on a 4320x2160 AV1 clip: ~5x less CPU time (18.7s vs 92.3s for 2000 frames) and faster overall (31.7s vs 47.8s real time).

## v2.3.2 - 2026-12-05

- Fixed: any subprocess call to a system binary we don't bundle (yt-dlp, docker, clinfo, nvidia-smi) could crash with an OpenSSL symbol-version error on import (e.g. yt-dlp's `from yt_dlp import main` failing with a `libcrypto.so.3`/OpenSSL mismatch). Root cause: the released GitHub PyInstaller `--onefile` binaries set `LD_LIBRARY_PATH` to their extraction temp dir at startup so their own bundled shared libraries resolve (including a bundled libcrypto/libssl pulled in by Python's `ssl` module, built against whatever OpenSSL the CI image had) -- that variable is inherited by every child process, and a system binary's dynamic linker searches it *before* its own RPATH/RUNPATH, so it can load our bundled libcrypto instead of its own and crash. The dev nix-shell has the same hazard for an unrelated reason (`LD_LIBRARY_PATH` exported for DearPyGui's OpenGL/X11 needs, see `shell.nix`). Added `external_env()` (`src/flow.py`) and now pass it to every subprocess spawning ffmpeg/ffprobe/clinfo/nvidia-smi (`src/flow.py`, `src/debug.py`) and yt-dlp/docker (`src/gui/online.py`, `src/gui/iw3.py`) -- none of these external tools need `LD_LIBRARY_PATH`, so it's simply not passed down to them.

## v2.3.1 - 2026-12-05

- Removed GUI audio playback (added in v2.3.0, below): even after grounding sync in ffplay's own reported position and fixing a restart-thrashing bug, real-world drift turned out larger than the correction threshold could absorb, so playback looped roughly a second of audio over and over. Pulling the feature out rather than leave it shipping broken; revisit later with a sturdier design (the headless harness used to develop it couldn't reproduce the real-world drift magnitude, so this needs testing against real playback to get right).

## v2.3.0 - 2026-12-05

- GUI: video playback now plays the video's own audio in sync (background `ffplay -nodisp -vn`), starting on play, stopping on pause, and restarting at the right position on a seek/scrub or a playback-speed change. No new dependency: reuses `ffplay`, already bundled with the required `ffmpeg`. Silently does nothing if the video has no audio track.
- Removed `--axis-ref audio` (added in v2.2.0, below): in practice audio loudness turned out not to be a reliable teller of stroke direction, so the feature (`src/audio.py`, the `audio` axis-ref mode, `--audio-margin`/`--audio-min-segments`, the GUI's "audio" combo entries and Signals-tab Audio debug row) is removed rather than kept around unreliable. The unrelated fix alongside it -- `detect_chapters` no longer freezing a chapter's `axis_ref` to a baked angle -- is kept, since it was a real bug independent of audio.

## v2.2.0 - 2026-12-05

- Added `--axis-ref audio`: resolves which end of the motion axis is funscript 100 from audio loudness instead of a fixed screen convention. Splits the chapter into half-strokes at the zero-crossings of its velocity (projected onto the chapter's own axis), compares mean audio energy between the two alternating halves, and flips the chapter direction toward the louder one (the "plap") when the two are confidently different (`--audio-margin`, `--audio-min-segments`); otherwise falls back to the `chapter` convention. Opt-in and independently cached (`<output>.audiocache.npz`, `src/audio.py`) from the flow cache — videos not using it are unaffected. See issue #9. GUI: new "audio" choice in the 100-points-to combo (and per-chapter direction mode), and a new "Audio" row in the Signals timeline showing the loudness envelope, which half-strokes were judged louder/quieter, and the trusted/fallback decision, for debugging.
- Changed: automatic chapter detection (`detect_chapters`) no longer bakes a fixed angle into each new chapter's `axis_ref`. It only ever duplicated what `axis-ref chapter` (the default) already recomputes dynamically per chapter at compute time via the same `chapter_axis()`, while silently overriding the global/GUI "100 points to" setting for every detected chapter (a chapter's own `axis_ref`, when set, always wins) -- in effect making that setting dead for any video that went through detection, which is the default for a video opened without an existing `.chapters.json`. New chapters now default to inheriting it (`axis_ref: None`), same as a manually added chapter already did; existing `.chapters.json` files with a baked angle are unaffected (manual edits are never overwritten by detection).
- Fixed: the Online window's download (`online.download_video`) failed on videos whose title produced a filename longer than the filesystem's limit (common with long YouTube titles) -- added `--trim-filenames 150` to the yt-dlp invocation.
- Fixed: the new Audio timeline row (see below) was invisible — several `for i in range(2)` loops that sync the playhead and the visible time window across timeline rows predated the row being added and never touched the third (`tx2`/`ph2`), so its x-axis stayed at its initial view regardless of where the cursor or follow-window was. Also fixed the debug text going blank instead of showing why (e.g. "no audio track") when there was nothing to plot.
- GUI: 3D conversion is now a single shared queue instead of one-video-at-a-time -- the 3D Conversion window's "Convert to 3D" became "Add to Queue" (non-blocking), the Folder window gained a "Queue selected for 3D" button (queues every checked video that already has a `.funscript`), and the Online window's "convert to 3D after processing" hands finished downloads to this same queue. All three share one output-folder/format/GPU setting (read from the 3D Conversion tab) and one GPU/Docker-bound worker. Fixes #10.
- GUI: the Online and 3D Conversion queues are now displayed as one row per item (coloured status text + its own progress bar), replacing the single wrapped-text blob each window used before, which became unreadable once a queue had more than a couple of entries. Fixes #10.
- Fixed: typing in any of the newer text fields (video/output-folder URLs and paths in the Online and 3D Conversion windows) no longer triggers keyboard shortcuts (space, arrows, etc.) -- `typing()` only checked two hardcoded fields and was never updated when these were added.
- GUI: the Online queue list now shows each video's own live progress (download percentage, processing frame count, or error) on its own row, instead of a single shared scrolling log where multiple videos downloading/processing at once interleaved into an unreadable jumble.

- Fixed: the Online and 3D Conversion windows' log/queue boxes now auto-scroll to the latest line. They were plain multiline text inputs, which don't support programmatic scrolling in DPG at all -- switched to scrollable child windows so new output doesn't just disappear below the visible area.

- GUI: the Online window is now a full queue pipeline — a video **or playlist** URL (`yt-dlp --flat-playlist` expands it into one queue entry per video) can be downloaded, then optionally processed into a `.funscript`, then optionally converted to 3D, all through one "Add to Queue" button. Download+process run several videos at once (configurable "parallel downloads" slider); 3D conversion always runs one at a time regardless, since it's GPU/Docker-bound. Cancel stops everything in flight and clears the rest of the queue.

- GUI: new "Online" window — paste a video URL and "Download and queue" fetches it with `yt-dlp` into the open folder (or the current video's folder), then reopens it so the new file appears in the list like any local video. `yt-dlp` is an optional system dependency, only needed for this window (added to `shell.nix`). Download-only: no title/metadata inference, no posting anywhere.
- Fixed: the Online window now shows yt-dlp's live progress (percentage/speed/ETA) in a scrolling log. yt-dlp suppresses its progress bar entirely when stdout isn't a TTY (as it is when piped from Python) unless `--progress` is passed explicitly — without it, no progress output was captured at all.
- GUI: new "3D Conversion" window — converts an already-scripted 2D video to 3D/stereo with [iw3](https://github.com/nagadomi/nunif) via Docker, then copies its `.funscript` into the chosen output folder renamed to match the converted file, so the pair can be dropped straight into a player. Requires Docker and a pre-built `nunif` image (both optional, like `yt-dlp`); refuses to convert a video with no `.funscript` yet, since the intended order is to script the 2D original first.
- Fixed: 3D Conversion's GPU mode now uses `--device nvidia.com/gpu=all` instead of `--gpus all`, which fails with "AMD CDI spec not found" on Docker 29.9.2 even on an NVIDIA-only machine with GPU container passthrough correctly configured (a Docker-side bug, not a config issue). Also added a Cancel button (stops the running `docker` container).
- Added CLAUDE.md rules: document hierarchically with a README per folder/module, keep all docs in sync with the project's actual state, and provide a way to test whenever developing something new.
- Fixed README.md: removed references to a `tests/` test suite that was documented but never existed in the repo, and corrected the "VR180 fisheye distortion — not corrected" limitation (fixed by `--projection`, see above).
- Added `--projection {fisheye,equirect,hequirect}` with `--in-fov`/`--out-fov`/`--yaw`/`--pitch`: real VR lens/map distortion correction via ffmpeg's `v360` filter, independent of `--sbs`/`--tb`/`--crop`. Fixes #7.
- Corrected `--vr-zoom`'s help text, which incorrectly claimed to remove fisheye distortion (it is a simple edge trim).
- GUI: added "VR projection" controls (combo + lens FOV / output FOV / yaw / pitch / pre-remap resolution sliders) in the VR / 3D category, separate from the 3D stereo crop combo, with a live-preview `cv2.remap` approximation so yaw/pitch/FOV changes are visible immediately in the video preview.
- Added `--projection-prescale` (default 1280px): `v360` remaps every pixel, so it's much slower on high-resolution VR sources; this bounds the resolution fed into it before the remap (~3.7x faster at the default on a 3840x1920 test source, more on larger sources). `--projection` runs are still slower than videos that don't use it — it's real geometric correction, not free.
- Fixed a cache-invalidation bug from the first draft of this feature: the cache key briefly always included an extra field regardless of whether any VR option was used, which would have forced every existing flow cache (VR or not) to recompute once. Fixed so the key is byte-identical to before this feature for anyone not using `--vr-zoom`/`--projection` — no unnecessary recompute.
- GUI: up/down arrows now jump to the next/previous funscript keyframe, using the computed result or a loaded `.funscript`'s keyframes (Ctrl+up/down still nudges the last-touched slider).
- GUI: `FrameSource` now requests hardware decode when available (helps playback/scrubbing on large 4K/8K sources), and the VR projection live preview downscales to `--projection-prescale` before the remap, same as the real analysis, so the slider's effect on quality/speed is directly visible in the preview rather than only in the final result.

## v2.1.2 - 2026-11-24

- Fixed VR edge crop (`--vr-zoom`) resetting after processing.
- Added a sync-to-cache button.

## v2.1.1 - 2026-11-24

- Fixed the release binary requiring a too-new glibc.

## v2.1.0 - 2026-11-24

- Reworked the GUI into a cleaner docking layout.
- Added the Chapters window.
- Various bug fixes.

## v2.0.8 - 2026-11-04

- Save guard now applies only in folder mode.

## v2.0.7 - 2026-11-04

- Added a save guard against overwriting existing funscripts.
- `tune.py --preset` as a starting point for optimisation.

## v2.0.6 - 2026-11-04

- Added region stability scoring.
- Added background subtraction (`--bg-subtract`).
- Added autocorrelation bandpass (`--bp-q`).
- Added `tune.py` for automatic parameter tuning against reference funscripts.

## v2.0.5 - 2026-10-26

- Fixed layout reset: delete `layout.ini` after `destroy_context`, not before.

## v2.0.4 - 2026-10-26

- Fixed layout reset: delete the ini and close the app immediately.

## v2.0.3 - 2026-10-26

- Fixed `default_layout.ini` missing from the CI build.
- Fixed `reset_layout`.

## v2.0.2 - 2026-10-26

- Debugged layout copy; moved `create_context` after ini copy.
- Added a `_MEIPASS` fallback (frozen/PyInstaller builds).
- Fixed folder-path duplication bug in the file picker (confirmed as a DPG bug on all platforms, not just Windows).

## v2.0.1 - 2026-10-26

- Fixed folder open: DPG duplicates the last path component on Windows.

## v2.0.0 - 2026-10-26

- Added axis lock (`--axis-lock`).
- Removed the "y axis" mode.
- Fixed direction resolution.

## v1.9.1 - 2026-10-25

- Restored default layout on first run and on reset.
- Removed stale `default_layout.ini`; always use `apply_default_layout` on first run.

## v1.9.0 - 2026-10-25

- Chapters can now be excluded from Save.

## v1.8.0 - 2026-10-25

- Added per-chapter axis mode.
- Added the overview axis selector.
- Added reset buttons and Ctrl+arrow precision nudge.
- Added independent Axis 2 signal settings, with header visibility restored on startup.
- Fixed the file picker (`.*` filter) and timeline axis switch/reset bugs.

## v1.7.0 - 2026-10-25

- Added dual axis support.
- Added pan/zoom on the signal plots.
- Added batch chapter detection.
- Added a cheat sheet and a "Process" button.

## v1.6.0 - 2026-10-15

- Separated the video controls into their own window; letterboxed aspect ratio; scripts can be loaded without flow.
- Fixed video aspect ratio (removed locked axes, added `no_inputs`).
- Made the video window scalable; the plot fills available space.
- Fixed cache invalidation: `vr_zoom` is only included in the cache key when nonzero.
- Added colour coding for script/cache status in the folder list (prefixes and legend).
- Fixed an `IndexError` in `draw_overview` when the chapters list is replaced by a background thread.
- Allowed video playback and scrubbing before flow is computed.
- Added the VR edge crop slider (`--vr-zoom`).

## v1.5.5 - 2026-10-14

- Lowered the default `--switch` from 1.3 to 0.6 across all presets.

## v1.5.4 - 2026-10-13

- Bundled ffmpeg/ffprobe in the Windows and Linux release binaries.

## v1.5.3 - 2026-10-13

- Reverted to the stable OpenCV `FrameSource` after the ffmpeg pipe rewrite caused crashes.
- Fixed the ffmpeg pipe `FrameSource` hanging on load and showing a black screen.
- Fixed a stale `_seek_result` reference in `tick`.

## v1.5.2 - 2026-10-13

- Rewrote `FrameSource` as an ffmpeg pipe with a producer thread.

## v1.5.1 - 2026-10-13

- Downscaled preview frames to a max width of 1280px.

## v1.5.0 - 2026-10-13

- Replaced OpenCV seeking with ffmpeg fast seek.
- Fixed ffmpeg seek on systems with no GPU; handled rotation metadata.
- Allowed hardware decoding during ffmpeg seek.
- Added a pause + "Loading" indicator during seeks, then fixed it (reverted to OpenCV seek, fixed the stuck flag, used the DPG label, fixed the flag clearing too early).

## v1.4.3 - 2026-10-13

- Put all three chapter buttons back on one row.

## v1.4.2 - 2026-10-13

- Fixed the "Remove all" button being hidden by `width=-1` in a horizontal group.

## v1.4.1 - 2026-10-13

- Updated the README.
- Fixed the "Remove all chapters" button not being visible.

## v1.4.0 - 2026-10-13

- Added the MIT license.
- Added a "Remove all chapters" button.

## v1.3.0 - 2026-10-12

- Improved batch ETA and fixed a Portuguese legend label.
- Formatted ETA as h/m/s instead of raw seconds.

## v1.2.1 - 2026-10-12

- Fixed "untested" wording in the README.

## v1.2.0 - 2026-10-12

- Shipped a default layout for first-run users.

## v1.1.0 - 2026-10-12

- Fixed the release workflow: added a checkout step to the release job.

## v1.0.0 - 2026-10-12

- Initial commit: FunAutoScripter, an optical-flow funscript generator.
