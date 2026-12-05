# FunAutoScripter

Automatic funscript generator from video using classical optical flow (OpenCV Farneback).

Entry points: `funautoscripter.py` (CLI) and `funautoscripter_gui.py` (GUI). Both are thin wrappers — engine is in `src/`, GUI is in `src/gui/`.

```
src/
  __init__.py      # re-exports full public API (import funautoscripter as fl still works)
  flow.py          # step 1: ffmpeg decode, Farneback, cache
  roi.py           # step 3: region selection, axis
  signal.py        # steps 4-7: velocity, integration, normalisation, keyframes
  output.py        # write_funscript, plot
  debug.py         # --debug DIR videos
  chapters.py      # chapter management, auto-detection, folder helpers
  pipeline.py      # process(), build_parser(), main()
  gui/
    __init__.py
    app.py         # App class and main()
    config.py      # constants, PARAMS, THEMES, presets
    utils.py       # colour helpers, make_theme, paths, load_config
    frame_source.py  # FrameSource (cv2.VideoCapture wrapper)
```

## Project rules

- No AI. No neural networks, YOLO, PyTorch, ONNX or downloaded models. This is a hard requirement, not a preference.
- CPU only. Must run well without a GPU.
- Minimal dependencies: numpy, scipy, opencv, matplotlib (only for `--plot`) and system ffmpeg. GUI adds DearPyGui. The GUI's Online window optionally also uses system `yt-dlp` (see below) — optional, nothing else depends on it.
- The system is NixOS. Use `nix-shell` (see `shell.nix`), never global `pip install`.
- User-facing text (logs, help, new comments) must be in English.
- Document everything, hierarchically, so a person can understand the app and any change to it without reading the code:
  - `CHANGELOG.md` (root) — one line per change, what/why, newest first.
  - `README.md` (root) — what the project is and how to use it, for end users.
  - `README.md` in every folder/module (`src/README.md`, `src/gui/README.md`, etc.) — what that folder contains and what each file in it does, for contributors. A new folder gets a README when it gets its second file.
  - This file (`CLAUDE.md`) — detailed behaviour, parameters, pipeline internals and known limitations.
  - Inline code comments — only the non-obvious "why" (see the top-level style rules).
  - The order is CHANGELOG → root README → folder READMEs → CLAUDE.md → code comments, from least to most detail — someone should be able to stop reading at any level and still have an accurate picture, and never need to open source files just to find out what a folder or module does.
- Documentation must always reflect the current state of the project. When a change makes any of the above stale (a flag renamed or removed, a file moved, a behaviour changed, a limitation fixed), update every affected doc in the same commit — a doc describing something that no longer exists, or missing something that now does, is a bug.
- Always update `CHANGELOG.md` in the same commit as the change it describes, under `## [Unreleased]` (or a new version section if the commit bumps the version). Never batch changelog updates into a separate later commit.
- Commit in small, focused units: one logical change per commit, each with its own changelog entry. Prefer several small commits over one large one, so the history (and the changelog) stays easy to review.
- When developing something, make a way to test it whenever possible, even without a test framework (none is set up — see Testing below): a small script under `tests/` that exercises the change end-to-end (e.g. a synthetic clip + expected result), or at minimum the exact manual command(s) to run and what output to check. Don't ship a change with no way for the next person (or future you) to verify it still works.

## How to run

```
nix-shell
python funautoscripter.py video.mp4 --plot debug.png
```

`--plot debug.png` generates two files:
- `debug.png`: three signal graphs (velocity, filtered position, final funscript with keyframes), with scene cuts as red dashed lines. Used to evaluate result quality and verify cut detection.
- `debug.roi.png`: average motion map with the used regions highlighted in cyan. Used to choose `--region`.

## Deep debug (`--debug DIR`)

```
python funautoscripter.py video.mp4 --debug dbg
```

Writes to `dbg/` six videos (real image with overlays on top, sliding graphs below, current frame in the centre), plus two data files:
- `1_roi_decisao.mp4`: region candidates with score, previous region, switch threshold (`--switch`) and decision (switched or kept). Red line on graphs = switch.
- `2_magnitude.mp4`: magnitude per frame and the cell-by-cell window average (this is where candidates come from).
- `3_periodicidade.mp4`: periodicity of each candidate (colour) and autocorrelation curves with the chosen peak.
- `4_script.mp4`: the final funscript (bar and graph) over the normalised signal, with keyframes.
- `5_velocidade.mp4`: axis velocity (arrow on region) and funscript velocity against `--max-speed`.
- `6_integral.mp4`: raw, filtered and normalised integral, plus the raw spectrum with the bandpass response.
- `sinais.csv` (all signals per frame) and `decisoes.json` (each window, candidates, scores and decision).

Uses the flow cache, only decodes the video in colour again. Takes about 15 frames per second at 1280x630. Options: `--debug-height`, `--debug-window` and `--debug-videos`. With `--debug-videos roi,script` (or `1,4`) only those videos are generated and the others are not drawn at all: on a 24 s test video it took 48 s with all, 7.6 s with `roi` only, 9 s with `script` only and 1 s with `none` (only `sinais.csv` and `decisoes.json`). Accepted names: `roi`, `magnitude`, `periodicidade`, `script`, `velocidade`, `integral`. Text in the videos has no accents because the OpenCV font cannot render them.

The score of each window uses the magnitude normalised by the window's own maximum, so it is only comparable within the window. Hysteresis compares against the score saved when the current region was chosen, not the current score. Video 1 shows both.

## Folder and 3D/VR

```
python funautoscripter.py folder/                    # one funscript next to each video that doesn't have one yet
python funautoscripter.py folder/ --recursive --overwrite
python funautoscripter.py vr.mp4 --sbs              # side by side, left half only
python funautoscripter.py vr.mp4 --tb --eye right   # top and bottom, bottom half only
```

With a folder, a video that already has `<name>.funscript` next to it is skipped (`--overwrite` regenerates it). A video that fails, or produces no keyframes (static), does not stop the others or leave an empty script, and appears in the final summary. `-o` is not used with folders. With `--plot PNG` and `--debug DIR` each video gets its own name (`PNG_name.png`, `DIR/name/`).

`--sbs` and `--tb` are shortcuts for `--crop left|right|top|bottom` (`--eye` chooses the half), so the cache uses the same crop. Test: a side-by-side video where each half has a different motion. With `--sbs` the script matches the left eye (correlation 1.00), with `--sbs --eye right` the right (0.98), and without the flag it follows the other eye (0.00).

## VR lens/map projection (`--projection`)

```
python funautoscripter.py vr180.mp4 --projection fisheye --in-fov 180 --out-fov 130
python funautoscripter.py vr360.mp4 --projection equirect --out-fov 110 --yaw 45
```

`--projection {fisheye,equirect,hequirect}` corrects real VR lens/map distortion before analysis, using ffmpeg's `v360` filter. It is independent of `--sbs`/`--tb`/`--crop`, which only pick a stereo half: a VR180 clip can be mono-fisheye (projection only, no crop) or SBS-fisheye (both). Applied after `--crop`/`--sbs`/`--tb`, before `--vr-zoom` and `--zoom` (so both operate on the corrected/flattened image). `--in-fov` is the input fisheye lens field of view in degrees (typical VR180 lenses: 180-200; ignored for `equirect`/`hequirect`). `--out-fov` is the output flat field of view in degrees (must stay well under 180 — a rectilinear/gnomonic projection cannot represent a full hemisphere, edges stretch toward infinity near 180; 100-150 is typical). `--yaw`/`--pitch` pick which part of the 360/180 sphere to look at (left/right, up/down, in degrees), independent of `--zoom` (which still crops the already-reprojected flat image further). Default `none` keeps the ffmpeg filter chain and cache key unchanged from before this option existed, so videos that don't use it are completely unaffected (same speed, same cache).

`--vr-zoom` is unrelated: a simple linear edge trim, not a real lens correction (its old help text claiming to "remove fisheye distortion" was wrong and has been corrected).

**Performance:** `v360` remaps every pixel, so its cost scales with the input resolution, not with `--width` (the final analysis size) — on a 4K/8K VR source this is noticeably slower than normal analysis. `--projection-prescale PIXELS` (default 1280) downscales to at most this many pixels, widest side, before the remap, since most of that resolution would be thrown away by the final downscale anyway; lowering it trades correction detail for speed, raising it (or setting a very large value) does the opposite. Measured on a synthetic 3840x1920 source: ~3.7x faster at the default 1280 cap than with the cap disabled, and this gap grows with source resolution (an 8K source has 4x the pixels of 4K). Even with the cap, expect `--projection` runs to be slower than videos that don't use it — it is real geometric correction, not free.

The GUI's "VR / 3D" category exposes `--projection`/`--in-fov`/`--out-fov`/`--yaw`/`--pitch` as their own controls, separate from the 3D crop combo, and the live video preview applies an approximate `cv2.remap` undistortion (see `projection_maps` in `src/gui/utils.py`) so dragging yaw/pitch visibly re-aims the preview — it is a geometric approximation of ffmpeg's `v360` math, not pixel-identical, since it only needs to look right for placing the zoom rectangle.

## Subtle motion (`--zoom`)

The analysis uses 192 px width. In a 1280 px video, a 1 px movement becomes 0.15 px in the analysis, close to Farneback noise. `--zoom X0:Y0:X1:Y1` (fractions of the frame, after `--crop`/`--sbs`/`--tb`) crops that zone in the original video before downscaling, so the 192 px now only cover the motion zone. `--region` becomes relative to the zone. The cache includes zoom, and old caches were recalculated once when `zoom` was added to the key.

Measured with a textured square oscillating vertically at 1.2 Hz in a 1280x720 video, low contrast (30 out of 255), noise and heavy compression (`crf 28`). Script correlation with real motion:

| Motion in video | 192 px | `--noise 0.01` | `--width 384` | `--width 768` | `--zoom` | `--zoom` + `--noise 0.01` |
|---|---|---|---|---|---|---|
| 2 px (0.3 px in analysis) | 0.86 | 0.91 | 0.92 | 0.89 | 0.92 | 0.92 |
| 1 px (0.15 px) | 0.29 | 0.46 | 0.55 | 0.61 | 0.73 | 0.77 |
| 0.5 px (0.075 px) | 0.07 | 0.10 | 0.00 | 0.04 | 0.13 | 0.17 |

Zoom (3.7x, zone chosen manually) beats increasing the width and costs the same as normal analysis, while `--width 768` costs about 16x more. Lowering `--noise` helps a little in all cases, but the default was not changed because reference results from the test videos have not been reviewed. Below about 0.1 px in analysis nothing worked. With strong texture and little noise (full contrast, `crf 10`) even 1 px gave 0.99 with just 192 px, so the limit depends heavily on video quality.

Limitation: the zone must be provided manually. Automatic region detection uses magnitude, which at 192 px is already noise for subtle motion, so it cannot be used to choose the zoom zone on its own.

## Audio direction (`--axis-ref audio`)

Issue #9 tracks several purely-visual attempts to auto-detect which end of the motion axis is position 100 (instead of the fixed screen-convention default): two-half magnitude/periodicity comparison, spatial border-scan, occlusion signature, background-color discrimination, blob-shape filtering and temporal dwell-time — all shelved or reverted because every visual correlate had a real counterexample. `--axis-ref audio` tries a different modality: the "plap" sound is usually louder at the true contact extreme than at the other end of the stroke.

It is `chapter` (same dominant-axis line from `chapter_axis`) plus a sign correction (`audio_axis` in `src/roi.py`): the chapter's raw motion is projected onto that fixed axis (not each window's own flipped PCA axis, so sign changes are genuine turning points, not cross-window disagreement), split into alternating half-stroke segments at the zero-crossings, and the mean audio energy of each segment is compared between the two alternating groups. If one group is louder by at least `--audio-margin` (default 1.15x) and both groups have at least `--audio-min-segments` (default 3) segments, the chapter direction flips toward the louder group; otherwise it falls back to the plain `chapter` convention and logs why (`axis-ref audio: not confident (...)`). The audio energy envelope (`src/audio.py`, one ffmpeg `-vn` pass, mono, RMS-binned to one value per analysis frame) is cached independently of the flow cache (`<output>.audiocache.npz`) and only ever extracted when `--axis-ref audio` is actually used — videos not using it are unaffected. A video with no audio track, or too short/quiet to tell, falls back the same way. In the GUI, the Signals window's "Audio" row plots the energy envelope and marks which half-strokes were judged louder/quieter, with a one-line trusted/fallback summary, for debugging.

## Graphical interface (`funautoscripter_gui.py`)

```
nix-shell
python funautoscripter_gui.py [video or folder]
```

Separate optional file, using DearPyGui. `funautoscripter.py` has no new dependencies. The GUI imports the engine (`import funautoscripter as fl`) and uses `fl.compute(a, dx, dy, mag)`, which returns `{v,p,pos,pts,windows,rois,grid}`, and `fl.build_parser()`. `extract_flow` and `load_or_extract` accept `progress(n, total)`.

The flow (step 1) runs once and is cached. Everything else recalculates in milliseconds, so parameters for steps 2 to 7 are sliders with immediate effect. Step 1 parameters (crop, `--zoom`, width, cell, fps) do not recalculate on their own: there is a single "Process Chapter" button at the top, which turns orange with a warning below saying what changed, when the flow is stale. Crop and zoom immediately show a video preview (no overlays), to choose the zone before recalculating. While stale, signals continue using the old flow parameters (`worker_sig`). At the bottom there are linked timeline rows (Integral, Script, Audio — see "Audio direction" below) with a draggable cursor. At the top, the video with overlays (region, candidates, heatmap, magnitude, periodicity, axis).

Video selection: in "region" mode, draw a rectangle and "Apply selection" fixes `--region`. In "zoom" mode, `--zoom` is applied and flow is recalculated. "Clear" returns to automatic. The rectangle is drawn over the image and handled manually (drag to create, inside to move, edges to resize), because DearPyGui's `drag_rect` did not appear on this plot. Shortcuts: space (play/pause), arrows (one frame). With a folder the video list appears (`[ok]` already has a script): clicking the name opens the video and the checkbox marks it for batch. "All", "None" and "No script" select in bulk, and "Process selected" generates scripts in queue with current parameters, using each video's cache if available. By default skips videos that already have a script ("redo" changes this) and does not use the open video's zoom or region ("apply current zoom and region to all" changes this). A video that fails or produces no keyframes does not stop the others and appears in the summary. "Queue selected for 3D" (`queue_selected_for_3d`) adds every checked video that already has a `.funscript` to the shared 3D conversion queue (see the 3D Conversion window below), using that window's output folder/format/GPU setting; checked videos without a script yet are skipped and counted in the status message.

Chapters (optional, collapsed section in the parameters panel): for scenes that need different zooms in the same video. "New chapter at cursor" splits the chapter where the cursor is (at least 1 s on each side) and the new one inherits the zoom. Choosing zoom or region applies to the chapter where the cursor is, and the selection activates it. Each chapter has its own flow, region, cache (`<video>.funscript.chN.flowcache.npz`) and its own timeline result, and the cursor outside the active chapter shows the video with that chapter's zoom, without overlays. "Calculate flow for all chapters" generates missing ones in queue (cancellable) and "Save" merges all keyframes in time, with the speed limit applied at the joins too. The chapter list, with each one's zoom and region, is stored in `<video>.chapters.json` and is restored when reopening the video. In the engine, `--chapters auto|FILE|TEXT` uses the same file (`auto`) or a text `T@ZOOM[@REGION];...` with `-` for nothing, e.g. `--chapters "0@-;42.5@0.2:0.3:0.7:0.9"`, also in folders, and the GUI batch uses each video's `.chapters.json` if it exists. With chapters, `--plot` and `--debug` are not generated. Each chapter is analysed independently (like separate scenes), so normalisation restarts in each one and amplitude is not comparable across chapters.

Nothing is calculated automatically: opening a video only reads the cache if it exists and matches current settings, otherwise a warning appears and the "Process Chapter" button turns orange. The "Cancel" button (or Esc) stops flow or batch mid-way, kills ffmpeg and leaves everything as it was (flow is only cached when complete, so a cancellation loses that video's work). In the engine, `fl.Cancelled` raised by `progress()` interrupts `extract_flow`.

Settings (parameters, crop, overlays, speed, last video or folder) are stored in `~/.config/funautoscripter/gui.json` and restored on open (without an argument the GUI reopens the last path). Region and zoom do not persist, they are per-video. `FUNAUTOSCRIPTER_CONFIG` changes the file, used in tests to avoid touching the real one.

0 and 100 indicators: in the video, velocity vectors (yellow) and funscript position vectors (magenta) have both ends marked, 100 as a filled circle and 0 as an empty circle, with text "vel: towards 100" or "vel: towards 0". The velocity arrow always points in the real direction of motion, and 100 is on the axis side, or the opposite when `--invert` is on. In the timelines, the "Velocity" and "Integral" axes state which end positive signal points to.

Presets (parameters panel, above chapters): selecting one from the menu loads it, "Save" stores current values with the typed name and "Delete" removes one of yours. Stored in `presets.json` next to `gui.json` (so `FUNAUTOSCRIPTER_CONFIG` also changes them). Only parameters that already recalculate are included (nothing from flow) and never "invert". On load, starts from defaults and applies the differences. Built-in presets in `BUILTIN_PRESETS`: Default, Light (smooth, fewer strokes, smaller amplitude and speed), Heavy (full stroke, open light strokes, more speed), Precise (stable region, low noise, fine detail) and Enhanced (high-frequency boost and renormalisation). Values are estimates, not tuned on real video or validated against synthetic tests.

Headless testing: `xvfb-run -a -s "-screen 0 1700x1050x24" python funautoscripter_gui.py video.mp4 --captura out.png --tempo 3`. DearPyGui requires a DISPLAY, without one it segfaults.

Limitations: never tested on a real screen or GPU, only under Xvfb. Long videos take time to compute flow and OpenCV seek is slow with long GOPs. Does not compare against a reference script.

Enhancement sliders (group "Enhancement", none recalculate flow, neutral defaults): `--smooth` (smooth the signal before scaling, in seconds), `--boost` (opens light strokes without touching extremes, exponent 1/boost around centre), `--gain` (amplitude around centre) and `--offset` (shifts the centre). Applied after step 6 (`enhance`) and before `--invert`. With default values the output is byte-for-byte identical to before.

High-frequency enhancement (its own group in the GUI, also no flow recalculation, all 0 by default): for small fast strokes hidden inside a larger slow oscillation. A second pass after normalisation (`post_enhance`): `--hp2` (Hz) cuts low frequencies from the already-scaled funscript, `--hfboost` boosts what is above `--hf-freq` and `--renorm` (seconds, from 0.5) renormalises and amplifies with a short window, with floor `--renorm-floor` (lower amplifies weak segments more). Synthetic test, slow oscillation of 40 plus 2 Hz strokes with amplitude 4 between 20 and 40 s: correlation of the script with the strokes went from 0.09 to 0.99 with `--hp2 0.8 --renorm 3 --renorm-floor 0.1`, and with the slow oscillation from 1.0 to 0.0. Warning: also amplifies noise in weak segments, so raise `--renorm-floor` if false strokes appear.

Interface notes from the last revision:

- Direction per chapter: each chapter has the `invert` flag (checkbox "invert this chapter", field in `.chapters.json`, fourth field `i` in `--chapters` text). Effective = global invert XOR chapter invert. Flow is automatic and consistent within the chapter; human review at the end is just whether to invert or not.
- Integral: axes use `range_fit`, so scale follows the visible window. The raw integral (no bandpass) has its own axis on the right, toggled by "show raw integral".
- Themes: Dark, Light, Night blue, High contrast and Amber, derived from background/text/highlight in `THEMES`. The choice is saved in `gui.json`.
- Dockable windows: each module is a DearPyGui window with docking (Windows menu to show/hide, "reset layout" clears the layout). Layout is stored in `layout.ini` next to `gui.json` (changes with `FUNAUTOSCRIPTER_CONFIG`). The ini is indexed by window label (`use_internal_label=False`). With `init_file` DPG ignores position and size given at creation, so on first run `apply_default_layout` positions windows after 4 frames.
- Timeline overview: strip with coloured velocity (blue slow to red fast), position envelope, chapter bands and red lines where direction inverts. Click or drag to navigate, click a band to activate that chapter. Other chapters use their flow caches and are only recalculated when the GUI has been idle for 0.8 s.
- Online window (`src/gui/online.py`, hidden by default, Windows menu to show): a queue pipeline — paste a video or **playlist** URL, pick which steps to run (process into a `.funscript`, then optionally convert to 3D with iw3), click "Add to Queue". `online.list_entries(url)` (`yt-dlp --flat-playlist --print webpage_url`, metadata-only, no download) expands the URL into one or more individual video URLs — a plain video URL just comes back as a 1-element list, so playlists need no special-casing anywhere downstream; every entry becomes its own queue item going through the same pipeline. `yt-dlp` and Docker/`nunif` are both optional system dependencies, exactly as in the standalone Online download and 3D Conversion window before this; same `*_available()` checks.
  - Download/process (stage 1) runs with a configurable pool (`p_online_parallel` slider, 1-4, default 2) — concurrent `fl.process()` calls bracket `cv2.setNumThreads`/`FIXED_THREADS` for the pool's whole active lifetime (first worker in sets `cv2.setNumThreads(cpu_count() // parallel)` and `FIXED_THREADS["on"] = True`, last worker out restores both), the same safety mechanism `process_many()` uses for fixed-batch folder processing, just adapted to a pool that drains a list that keeps growing instead of a static batch. If "convert to 3D after processing" is checked, a finished item is handed off to the shared 3D conversion queue (below) rather than converted inline — the Online window itself has no conversion logic or GPU concurrency of its own; its "convert to 3D" controls just read the output folder/format/GPU setting from the 3D Conversion tab's `p_iw3_outdir`/`p_iw3_format`/`p_iw3_gpu` (DPG widgets keep their value even while their window is hidden, so this works regardless of which tab is open) rather than keeping a second duplicate copy of those controls.
  - Item dicts (`self.online_items`, append-only, mutated in place as they move through stages) double as both the work queue's contents and the display data. Each item keeps its own live progress line (`detail`, set by `_online_log()`) rather than everything going into one shared scrolling log — with several videos downloading/processing at once, an interleaved shared log is unreadable; a persistent per-row status isn't. When an item is handed to the 3D conversion queue, its own dict gets an `iw3_ref` pointer to the new entry created there; the 3D worker mirrors `stage`/`detail`/`error` back onto `iw3_ref["online_ref"]` (`_sync_online_from_iw3`) on every update, so the Online row shows live conversion status without any nested-rendering special case.
  - `_render_item_queue()` (shared with the 3D Conversion window, see below) renders `self.online_items`/`self.iw3_items` as one row per item inside a `child_window` — a coloured status line (green=done, red=failed/cancelled, blue=active, muted=queued) plus an `add_progress_bar` (literal fraction for the "processing" stage, via `item["frac"]` set from `fl.process`'s own `progress(n, total)` callback; an indicative ~50% fill for stages with no literal percentage, like downloading/converting). Rows are built once per item (as the backing list grows) and updated in place every tick — this replaced an earlier single wrapped `add_text` blob per window, which became an unreadable run-on paragraph past a couple of queued items.
  - The row container is `child_window`, not `add_input_text(multiline=True)` — DPG's input text doesn't support `get_y_scroll`/`set_y_scroll` at all (only window/child_window/table do), so a plain multiline input box just fills up with new lines scrolling out of view below with no way to pin it to the bottom. `_scroll_log_to_bottom()` sets the child_window's scroll to a huge sentinel value (DPG/ImGui clamps it to the real max) rather than querying `get_y_scroll_max()` first, since that can read one frame stale immediately after `set_value()`. This only runs when the item count grows (a new item was queued), not on every per-item status update, otherwise the view would keep yanking back to the bottom while the user is reading an earlier item's status.
  - `typing()` (used by `key()` to ignore keyboard shortcuts while editing a field) checks a fixed list, `App.TEXT_FIELDS` — every non-readonly `add_input_text` tag in the app. Update it when adding a new text field, otherwise typing into it (e.g. a pasted URL containing spaces) triggers shortcuts (space = play/pause, arrows = frame/keyframe step, etc.) instead of entering the character.
  - Folder refresh (`_refresh_folder_dir`, shared with the 3D conversion queue's own output-folder refresh) distinguishes "first file discovered this session" (full `open_path()`, switches into folder mode) from "folder already open" (lightweight `fill_folder()` rescan, no forced video reload) — a queue can finish many items in a row and shouldn't keep yanking focus to whichever video happens to be first alphabetically.
  - Cancel (`cancel_online_queue`) stops stage-1 work in flight (per-item `Popen.terminate()`) and clears the stage-1 pending list; it does not reach into the 3D conversion queue — once an item has been handed off there, the 3D Conversion tab's own "Cancel Queue" is what stops it (clean stage boundary, same as the hand-off itself).
  - Still no title/performer/tag inference (no-AI rule) and no posting anywhere — the queue only mechanizes download → process → convert, using the exact same functions (`online.download_video`, `fl.process`, `iw3.convert_to_3d`) the single-item Online download and standalone 3D Conversion window already used, which are untouched.
- 3D Conversion window (`src/gui/iw3.py`, hidden by default): converts an already-scripted 2D video to a 3D/stereo format with [iw3](https://github.com/nagadomi/nunif) (nagadomi/nunif's depth-based 2D→3D converter), run via a pre-built local Docker image (`nunif`, see `/home/raulc/Programs/iw3/` for the Dockerfile and `HowToUse.md` this project doesn't vendor or build — it's an external, user-provided tool, kept well outside the no-AI engine). Both Docker and the `nunif` image are optional, checked with `docker_available()`/`nunif_image_available()` the same way as `yt_dlp_available()`. Has a single shared queue (`self.iw3_items`/`self.iw3_pending`, one dedicated worker thread, concurrency always 1 — GPU/Docker-bound, deliberately not parallelized) fed from three places: this window's own "Add to Queue" button (video/output folder/stereo format/GPU toggle picker, same as before but now non-blocking — it queues instead of converting inline and waiting), the Folder window's "Queue selected for 3D" button (queues every checked video that already has a `.funscript`, using this window's output folder/format/GPU setting), and the Online window's "convert to 3D after processing" option (see above). `add_videos_to_iw3_queue()` is the single entry point all three call; it skips (and counts) any video without a `.funscript` next to it yet, since conversion pairs the two and scripting always has to come first. Format choices: Full/Half SBS, Full/Half TB, VR180 (iw3 flags); GPU toggle (iw3's own `--gpu` defaults to CPU; Docker's GPU flag alone is not enough) passes `--device nvidia.com/gpu=all`, not `--gpus all` — on Docker 29.9.2, `--gpus all` fails with "AMD CDI spec not found" even on an NVIDIA-only machine with the CDI spec correctly generated (confirmed: this is a Docker-side multi-vendor CDI resolution bug, not a configuration problem; addressing the NVIDIA CDI device directly avoids it). "Cancel Queue" clears the pending list and, if a conversion is in flight, `docker kill`s its container (`--name funautoscripter_iw3_<timestamp>`, tracked per queue entry; `--rm` still cleans it up, the output folder may hold a partial file). On success, copies (not moves) the source video's `.funscript` (and any dual-axis `.<axis>.funscript`) into the output folder renamed to match the converted file's basename, so the paired 3D video + script can be dropped straight into a player. Uses the same `_render_item_queue()` row-per-item display as the Online window (see above), fed by `self.iw3_items`. iw3's own parameter surface (depth model, divergence, inpainting, etc.) is not exposed — fixed to a recipe documented in `HowToUse.md`; only format and GPU use are user-facing. `--rm` removes the container after every run, so a model not already baked into the image at build time (the recipe's `VDA_S` isn't) would otherwise re-download on every single conversion; `~/.cache/funautoscripter/iw3` is mounted onto the container's `/root/.cache` so weights persist across runs. The output file is not simply `<out_dir>/<input_name>` — iw3 renames it (e.g. `test.mp4` → `test_LRF_Full_SBS.mp4`, suffix depends on method/format) — so `convert_to_3d()` locates it by matching the input's filename stem in `out_dir` instead (confirmed empirically; don't assume the name is preserved).

Automatic chapters (`detect_chapters`, on by default):

- `--chapters auto` (default) uses `<video>.chapters.json` if it exists, otherwise detects chapters from the whole video flow without recalculating it. `detect` always detects and rewrites the file (only if it was saved by a detection, marked with `"auto": true`, to never overwrite manual work), `none` disables. Works equally for the command line, folder (`run_folder`) and GUI batch, all of which call `process()`.
- Splits on hard cuts (spike of average motion against local median: `--cut-ratio`, `--cut-min`), soft transitions (`find_soft`: fades, dissolves, slowly changing scenes; compares the map of where motion occurs in the `--chap-soft-span` seconds before and after each instant, requires motion and stability on both sides, and `--chap-soft` 0 to 1 is the sensitivity), motion axis change (`--chap-angle`) and zone change (`--chap-shift`). `--chap-sens` (0 to 1, 0.5 = current settings) is the overall sensitivity: multiplies axis, zone, persistence, minimum size and cut thresholds by 2^(1-2s), and adds to soft transition sensitivity. Zone only catches large changes (more than 0.3 of the frame); soft transitions also catch small ones as long as the motion map changes. A change only counts if it lasts `--chap-persist` (8 s by default, so a pause with a distractor does not split the chapter) and chapters shorter than `--chap-min` are merged. A hard cut always counts (minimum 2 s). `--chap-by cuts,angle,zone` selects what is used.
- A detected chapter's `axis_ref` is left `None` (inherits the global/GUI `--axis-ref` setting, `chapter` by default, same as a manually added chapter) rather than baking in a fixed angle: `chapter` mode already recomputes each chapter's own axis dynamically at compute time via `chapter_axis` (each window votes by periodicity so a passing distractor has little weight), so freezing it at detection time only duplicated that while silently overriding the global setting (a chapter's own `axis_ref`, whenever set, always wins over it — including blocking `audio` mode). `--axis-ref` and the chapter's `axis_ref` field also accept a fixed angle, screen degrees (0 = right, 90 = down), set manually via the GUI's "Chapter direction" or `--chapters` text's 5th field: `T@ZOOM@REGION@i@ANGLE`.
- Chapters inherit zoom and region from the video, so they do not need their own flow: `flow_for` slices the whole-video cache (`flow_available` reports whether it exists). Only a chapter with a different zoom calculates its own (`.chN.flowcache.npz`). The first frame of each slice is set to zero (cut flow is meaningless).
- `--roi-aspect` (width/height) gives the automatic region a different aspect ratio from the video, with the same area as `--roi` (`roi_size`). 0 inherits the video's aspect ratio.
- Limitation: a false detection resets the automatic region and hysteresis in the next chapter. In videos with periodic distractors, raise `--chap-persist` or use `--chapters none`.

GUI: "Suggest chapters" button (and automatic detection when opening a video without `.chapters.json`), "Automatic chapters" section with settings, "Chapter direction" (combo, angle and "Draw direction on video", drag the arrow), compass in the video corner showing the active axis-ref, and the overview with colour modes velocity, position, motion, periodicity, confidence, amplitude, rhythm and direction. Left and right arrows move one frame (`frame_step`; the main loop is called `step`, do not reuse the name). Up and down arrows jump to the next/previous funscript keyframe (`keyframe_step`), using the computed result if available or a loaded `.funscript`'s keyframes otherwise (no flow needed).

GUI performance (do not regress): `FrameSource` (`src/gui/frame_source.py`) requests OpenCV hardware decode (`cv2.VIDEO_ACCELERATION_ANY`) when opening the video, falling back to software transparently if unsupported — helps playback/scrubbing on large (4K/8K VR) sources. Frames are downscaled to `MAX_PREVIEW_W` (1280px) on read regardless. When `--projection` is active, the preview additionally downscales to `--projection-prescale` before the `cv2.remap` undistortion (mirroring `decode_cmd()`'s own pre-v360 downscale), so the preview visibly shows the same resolution/detail tradeoff the slider produces in the real analysis, not just a faster approximation of it. `probe` and `cache_valid` cache their result in memory (each ffprobe call took tens of ms and a chapter change called them per chapter on the main thread: 3 s with 30 chapters, now 2 to 9 ms). The overview of other chapters runs in a thread, one chapter at a time, only redoes what changed (`ov_memo`) and quits as soon as the user interacts, without counting as "busy" (`working`). When leaving a chapter, its series appears immediately in the overview. The axis-ref and angle sliders do not calculate on drag: there is an "Apply direction" button, and a "recalculate on drag" checkbox (off; sliders only mark pending changes and the "Apply changes" button calculates).

Flow calculation speed: `--jobs N` (0 = auto, up to 6) splits the video into chunks of at least 20 s, calculated in threads (OpenCV releases the GIL, so no processes or `spawn`). Each chunk except the first starts one frame early and discards that frame, and the result is identical to sequential processing (difference 0.0 in a 120 s test). With 2 cores, 172 fps became 300 fps. Cancelling stops all chunks and kills the ffmpeg processes. `--hwaccel` uses `-hwaccel auto` during decoding (falls back to CPU if unavailable) and `--opencl` uses `cv2.UMat` when OpenCV has a usable OpenCL GPU (falls back to CPU and says why if not); the OpenCL path was only tested on a CPU device (pocl), never on a real GPU, and produces flow differing by up to 0.4 px from the CPU. With OpenCL enabled, parallel chunks are disabled (there is only one GPU). `python funautoscripter.py --accel-test` (in the GUI, Help, Test acceleration) reports what OpenCV finds, what device it is and how each path performs; `fl.BACKEND` and the GUI status show what is being calculated and at how many fps. On NixOS, `nixpkgs.opencv4` already ships with OpenCL (loads `ocl-icd` at runtime), so `shell.nix` only adds `ocl-icd`, `clinfo` and `OCL_ICD_VENDORS`; GPU drivers come from `hardware.graphics.extraPackages` in the system config, not the shell. To go faster: `--fps 15` and `--width 128` (less detail).

Parallel batch: `--folder-jobs N` (in the GUI, "parallel videos in batch") processes N videos simultaneously with `process_many` (threads; returns `(status, detail)` per video and accepts cancellation). Cores are divided across videos (`cpu // N` chunks each, `FIXED_THREADS` prevents `_extract_parallel` from touching `cv2.setNumThreads`, which is global) and the `_FULL` memo is per-thread. Scripts come out byte-for-byte identical to queue mode. With all cores already busy (one video with `--jobs` auto) total time barely changes (2 cores: 24 s vs 22.6 s for 4 videos of 40 s each); the expected gain is for short videos and with OpenCL (2 or 3 videos on the same GPU), not yet measured on a real GPU. Resume: each video saves its flow cache when it finishes and videos that already have a script are skipped, so an interrupted batch restarts from where it left off (only losing the video that was in progress).

Apply settings without recalculating flow (button in the batch panel): `bulk_run(..., cache_only=True)` sets `b.cache_only` and `extract_flow` raises `fl.NoFlow` instead of calculating, so only marked videos that have a valid cache for the current width, cell and fps (and their chapters with their own zoom) are reprocessed. Also reprocesses those that already have a script; those without a cache are left untouched and appear in the summary ("no flow cache"). Test: 4 videos, 2 without cache, with `gain` and `smooth` changed: 2 scripts reprocessed in 0.1 s, the other 2 unchanged.

Interface: the parameter list marks in orange (and with `*`) what differs from the reference preset (`preset_ref`, the last one loaded or saved, Default by default) and lists which ones; "Reset to preset" returns to it. Each element has a tooltip (`TIPS` for parameters, `TIPS_UI` for the rest, applied in `apply_tips`). Shortcuts in `SHORTCUTS`/`key()` (ignored while typing in a text field), listed in Help, Keyboard shortcuts. When adding a parameter or button, add a tooltip.

## Pipeline (in order)

1. `extract_flow`: ffmpeg decodes to small greyscale (192 px, 30 fps), Farneback between consecutive frames, average per cell (12 px) for dx, dy and magnitude. Also stores the average frame difference (`diff`).
2. `detect_cuts`: a cut is a spike in average difference above `--cut-thresh` (absolute), or above `--cut-min` and `--cut-ratio` times the recent normal level. The relative test catches subtle cuts with similar brightness before and after, which the absolute test misses. Each scene is processed independently in everything that follows.
3. `choose_rois`: within each scene, every `--roi-window` seconds selects the cell block with the most motion, with hysteresis (`--switch`). Windows never cross a cut, the first window of a scene starts at the cut and hysteresis resets to zero. The region is decided using the motion of the entire window (processing is offline), not just what has passed. With `--region` the region is fixed. Candidate scoring has several optional multipliers (all default 0/off): `--period-weight` balances magnitude vs periodicity; `--roi-dist-weight` penalises candidates far from the previously selected region (applied to the effective score used for the switch comparison, not baked into the stored score, so debug output shows undistorted quality values); `--roi-chapter-weight` pulls every candidate toward the chapter's highest-magnitude cell, computed once from the full chapter flow — acts at chapter start when there is no previous region; `--roi-calm` scales all candidate scores by the ratio of window motion to chapter average, reducing the chance of switching during pauses; `--roi-period-floor` scales each candidate's score by a soft ramp that reaches 0 for aperiodic motion; `--roi-sine-weight` scales by R² of the best-fit sine at the dominant frequency (penalises square waves and irregular oscillations); `--roi-score-min` is a hard floor on the winning effective score — no switch occurs if the best candidate scores below it, regardless of hysteresis. The GUI's region overlay (video window, "candidates" layer) shows the effective score per candidate (including all active multipliers) and marks candidates below `--roi-score-min` with a thin bar.
4. `velocity`: in the region, projects motion onto the principal axis (PCA, or vertical with `--axis y`), weighted by magnitude squared. Before projection, `--bg-subtract` subtracts the per-frame spatial median of dx/dy (robust to subjects occupying < 50 % of grid cells) to remove camera pan/tilt/shake. PCA only gives the axis line; the direction (which end is 100) is chosen with `--axis-ref` (default `chapter`: the reference direction is the dominant axis of the entire chapter, calculated by `chapter_axis`, oriented upward or, if horizontal, to the left; also available: `down`, `up`, `left`, `right`, `audio` — see "Audio direction" below): each window makes positive the direction closest to that screen direction, so an error does not propagate. Only when the axis is nearly perpendicular (`--axis-margin`, 0.35) does the direction follow the previous window. `--axis-ref auto` is the old behaviour, continuity only, which on a synthetic test with the axis rotating window by window got 75.5% of windows correct vs 100% with `down`. The GUI marks on the velocity timeline windows where direction inverted relative to the previous one (`axis_flip` in `dbg`), and `axis_ref` is not included in presets. For horizontal motion use `--axis-ref left` or `right`. Velocity on cut frames is set to zero.
5. `to_position`: per scene, integrates velocity and applies bandpass (`--highpass`, `--lowpass`). Uses `padtype="constant"` in the filter, which keeps scene edges clean (the default padding left visible drift in the first and last seconds). Scenes shorter than 0.5 s are left flat. `--bp-q` (default 0 = off) applies a second bandpass centred on the dominant frequency of the velocity signal (first non-zero-lag peak of the autocorrelation, in the 0.2–4 s range), with bandwidth = centre / Q. Useful for isolating the main stroke frequency when the signal has mixed frequencies.
6. `normalise`: per scene, scales to 0 to 100 using percentiles in a rolling window (`--norm-window`) that stops at scene boundaries, with a floor (`--floor`) to avoid amplifying noise during pauses.
7. `keyframes`: peaks and valleys with `find_peaks` (`--min-amp`, `--min-interval`), alternating, plus one keyframe on each side of each cut, with speed limit (`--max-speed`).

## Parameter tuning (`tune.py`)

```
python tune.py folder/ -n MyPreset
python tune.py folder/ --sbs -n VRPreset
python tune.py folder/ --params highpass,lowpass,min_amp,min_interval --starts 5
python tune.py --list-params
```

`tune.py` optimises signal parameters against a folder of videos that already have reference funscripts (same base name: `video.mp4` + `video.funscript`). It loads flow once per video (using the existing cache or extracting it), then runs `scipy.optimize.least_squares` with Trust Region Reflective and a numerical Jacobian (Gauss-Newton / Levenberg-Marquardt). Residuals are `(1 − corr_i)` per video, so minimising their sum of squares maximises average Pearson correlation. Any extra flags after tune.py's own arguments (`--params`, `--starts`, `--seed`, `--name`, `--dry-run`) are forwarded transparently to the pipeline parser, so `--sbs`, `--zoom`, `--width`, `--fps` etc. work as expected and are used for flow extraction.

The result is saved directly into the GUI presets file (`~/.config/funautoscripter/presets.json`) under the given name and appears in the Presets menu on next open. Only signal parameters (steps 2–7, no flow recalculation) are tunable; flow parameters (`--fps`, `--width`, `--crop`, `--zoom`) are fixed by the forwarded flags. `tune.py` never calls `write_funscript` and never modifies any funscript in the folder — it only writes the flow cache (`.flowcache.npz`) and the preset file.

Most impactful parameters to tune: `highpass`, `lowpass`, `min_amp`, `min_interval`, `max_speed`, `norm_window`, `floor`. Add `switch`, `period_weight` when region stability is a concern. `boost`, `gain`, `offset` have little effect on correlation and are not worth including.

## Cache

Step 1 is the slow one. The result is stored in `<output>.flowcache.npz`. Changing parameters for steps 2 to 7, including cut detection, does not recalculate it. If you add a parameter that affects step 1, add it to `cache_key()`. If you change what is stored in the cache, increment `CACHE_VERSION`. Otherwise the cache silently becomes stale.

## Testing

There are no automated tests. To verify the algorithm manually, run the pipeline on a real video and inspect the `--plot` output and the `--debug DIR` videos. Reference correlations when the algorithm is working correctly:

- No cuts: 0.99 on large strokes, 0.96–0.97 on small fast ones.
- With cuts: per-scene correlations of 0.989, 0.982, 0.978 and 0.979. Must detect 3 cuts (at 9.3 s, 21.7 s and 30.4 s).

Any change to the algorithm should be verified against real video to ensure quality does not regress.

## Known limitations

- Never tested on real video, only synthetic. Default values, especially for cut detection (`--cut-min 8`), may need adjustment. The log reports how many cuts were found and where, and `debug.png` shows them.
- Gradual transitions (fades, dissolves) are not detected, only hard cuts. During a transition flow is poor, but it is brief.
- Cuts between very similar and dark scenes may fall below `--cut-min`. A false cut in a fast scene only resets the region and normalisation; the damage is small.
- Because normalisation is per scene, amplitude is not comparable across scenes (camera may be at different distances). Each scene uses its full range.
- When action stops within a scene, the automatic region follows whatever moves next.
- The manual region is one for the whole video. For different zones over time, run in segments with `--start` and `--duration` and merge.
- Within a scene, a sudden amplitude change takes a few seconds to be reflected in normalisation.
- Does not handle video rotation (metadata). For 3D use `--sbs` or `--tb`; for VR lens/map distortion use `--projection` (see above) — ffmpeg still decodes the full frame before cropping/correcting.

## Ideas for later

- Time-ranged regions, e.g. `--region 0-120@x0:y0:x1:y1`.
- Manual cut list (`--cuts 12.5,48.0`) for gradual transitions.
- Generate a video preview with region and position overlaid.
