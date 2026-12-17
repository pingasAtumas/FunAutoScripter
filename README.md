# FunAutoScripter

Fast funscript generator for interactive experiences. Runs fully unattended, supports bulk processing, and requires no manual work per video. (At least that's the objective)

Built on classical optical flow (OpenCV Farneback by default, DIS optionally for speed). No AI, no neural networks, no GPU required.

> Proudly 100% vibe coded.

## Requirements

- Python 3 with numpy, scipy, opencv-python-headless, matplotlib (only for `--plot`)
- ffmpeg (system)
- `yt-dlp` (system, optional) — only needed for the GUI's "Online" window (download a video from a URL)
- Docker with a `nunif` image built from [nagadomi/nunif](https://github.com/nagadomi/nunif) (optional) — only needed for the GUI's "3D Conversion" window
- NixOS: use `nix-shell` (see `shell.nix`)

## Usage

Command line prompt using source

```bash
nix-shell
python funautoscripter.py video.mp4
python funautoscripter.py video.mp4 --plot debug.png
python funautoscripter.py folder/
python funautoscripter.py folder/ --recursive --overwrite
```

If you just want to run the app download the funautoscripter-gui.exe for windows or the funautoscripter-gui binary for linux in the release page

## Features

- **No AI or neural networks** — pure classical computer vision, runs on any CPU
- **Optical flow analysis** — detects motion direction, speed and position using dense optical flow; `--flow-method farneback` (default) or `dis` (faster, less tested)
- **Automatic ROI selection** — finds the region with the most relevant motion, switches with hysteresis; tunable scoring factors (proximity penalty, chapter gravity, periodicity floor, sinusoidality, calm threshold, score minimum) control stability
- **Background subtraction** — `--bg-subtract` removes per-frame camera pan/tilt/shake via spatial median of optical flow
- **Scene cut detection** — handles scene changes; each scene is normalised independently
- **3D/VR support** — `--sbs` and `--tb` for side-by-side and top-bottom formats
- **Subtle motion** — `--zoom` crops a small region before downscaling to capture low-amplitude movements
- **Flow cache** — the slow step (optical flow extraction) is cached; parameter tuning reruns in milliseconds
- **Debug output** — `--plot` generates signal graphs with scene cuts; `--debug DIR` generates 6 annotated videos
- **Batch processing** — pass a folder to process multiple videos; skips existing scripts by default
- **Parallel processing** — `--jobs N` splits long videos into chunks processed in parallel threads
- **Chapter system** — split a video into chapters with different zoom/region settings via `--chapters`
- **GUI** — `funautoscripter_gui.py` (DearPyGui) with live parameter sliders, timeline, video preview and batch mode
- **Online pipeline queue** — the GUI's Online window downloads a video or playlist URL with `yt-dlp` (several at once), optionally scripts each one and/or converts it to 3D afterward, all through one queue
- **2D→3D conversion queue** — the GUI's 3D Conversion window runs [iw3](https://github.com/nagadomi/nunif) via Docker to convert already-scripted 2D video(s) to 3D, pairing each output with a renamed copy of its `.funscript`; one shared queue fed from that window, from the Folder window ("Queue selected for 3D") or from the Online window's "convert to 3D after processing". If Docker is installed but the required `nunif` image isn't built yet, an "Install dependencies" button builds it
- **Pre-downscale** — the GUI's "Pre-downscale" window makes a smaller, faster-to-decode proxy copy of the open video, for sources whose hardware decoder runs out of GPU memory at full resolution (e.g. 8K VR); open the proxy to work on it, and funscripts saved there are also copied back to pair with the original video
- **Parameter tuning** — `tune.py` optimises signal parameters against a folder of reference funscripts using Gauss-Newton / Levenberg-Marquardt; outputs a GUI preset directly
- **Live Playback & Live Processing (experimental)** — two hidden-by-default GUI windows stream position as T-Code over a COM/serial port, Makima-smoothed: Live Playback replays the already-computed funscript live as the video plays; Live Processing captures the screen live (via `wf-recorder`, wlroots/Hyprland) and re-runs the *exact same, unmodified* signal pipeline on a trailing sliding buffer. See "Live Processing and Live Playback windows" in `CLAUDE.md`.
  **⚠ Disclaimer: Live Processing has real, measured end-to-end latency** — roughly one capture frame interval (e.g. ~17ms at 60fps, ~33ms at 30fps) plus Python/GIL overhead from sharing one process with the GUI's own render loop (occasional spikes to 60-90ms observed). This is noticeable on fast motion and is not fully eliminated — see "Latency budget" in `CLAUDE.md` for the measurements and what was/wasn't done about it. Also currently **Linux + wlroots/Hyprland only** (via `wf-recorder`); Windows and X11-only (non-Wayland) desktops are not yet supported — tracked as open issues.

## Key Parameters

| Parameter | Description |
|---|---|
| `--region X0:Y0:X1:Y1` | Fix the analysis region (fractions 0–1) |
| `--zoom X0:Y0:X1:Y1` | Crop before downscaling, for subtle motion |
| `--sbs` / `--tb` | Side-by-side or top-bottom VR input |
| `--plot FILE` | Save signal debug graphs |
| `--debug DIR` | Save 6 annotated debug videos |
| `--max-speed N` | Limit keyframe velocity (default 400 units/s) |
| `--bg-subtract F` | Subtract camera motion (0–1, 0 = off) |
| `--bp-q Q` | Bandpass at dominant frequency with quality factor Q (0 = off) |
| `--roi-dist-weight W` | Penalise region candidates far from the current region (0–2) |
| `--roi-chapter-weight W` | Pull candidates toward the chapter's most active cell (0–2) |
| `--roi-score-min T` | Hard minimum effective score required to switch region |
| `--jobs N` | Parallel flow extraction threads (0 = auto) |
| `--flow-method farneback\|dis` | Optical flow algorithm (default farneback; dis is faster, less tested) |
| `--flow-winsize N` | Farneback averaging window in pixels (default 15; only with `--flow-method farneback`) |
| `--flow-dis-preset ultrafast\|fast\|medium` | DIS speed/quality preset (default fast; only with `--flow-method dis`) |
| `--chapters auto\|FILE` | Chapter definitions for mixed-scene videos |

## Limitations

- **No fade/dissolve detection** — only hard cuts are detected; gradual transitions produce bad flow briefly
- **Single region per video** — the automatic ROI follows whatever moves when action stops; use `--region` or chapters to fix this
- **Amplitude not comparable across scenes** — each scene is normalised to its own range
- **Subtle motion has a hard floor** — below ~0.1 px at analysis resolution, nothing works regardless of settings
- **VR 360 fisheye distortion** — `--projection` corrects it before analysis, but the output FOV must stay under 180° (a flat/rectilinear image can't represent a full hemisphere)
- **Video rotation metadata** — not handled

## Testing

There is no automated test suite. Verify changes manually by running the pipeline on a real (or ffmpeg-synthesised) video and inspecting `--plot`/`--debug DIR` output. See "Testing" in `CLAUDE.md` for the reference correlation numbers a healthy pipeline should reproduce.

## Installation

### From a release binary (Linux / Windows)

Download the latest binary from the [Releases](../../releases) page:

- `funautoscripter` — CLI tool (Linux)
- `funautoscripter-gui` — GUI (Linux)
- `funautoscripter.exe` / `funautoscripter-gui.exe` — Windows equivalents

On Linux, make the binary executable and run it:

```bash
chmod +x funautoscripter
./funautoscripter video.mp4
```

The binary includes all Python dependencies. You still need **ffmpeg** installed on your system (e.g. `apt install ffmpeg` or `nix-env -iA nixpkgs.ffmpeg`).

### From source (NixOS / nix-shell)

```bash
git clone <repo-url>
cd customFunscriptGen
nix-shell
python funautoscripter.py video.mp4
python funautoscripter_gui.py
```

`shell.nix` provides all dependencies (Python, numpy, scipy, opencv, matplotlib, DearPyGui, ffmpeg) in an isolated environment.

### From source (other Linux / macOS)

```bash
pip install numpy scipy opencv-python-headless matplotlib dearpygui
# install ffmpeg via your system package manager
python funautoscripter.py video.mp4
```

## Building

Self-contained binaries are built with [PyInstaller](https://pyinstaller.org). Run from the project root:

```bash
pip install pyinstaller numpy scipy opencv-python-headless matplotlib dearpygui

# CLI binary
pyinstaller --onefile --name funautoscripter funautoscripter.py

# GUI binary
pyinstaller --onefile --name funautoscripter-gui funautoscripter_gui.py
```

Output binaries appear in `dist/`. The `build/` directory and `*.spec` files are generated automatically and are excluded from version control.

Release builds for Linux and Windows are produced automatically by the GitHub Actions workflow (`.github/workflows/release.yml`) on every `v*` tag push.
