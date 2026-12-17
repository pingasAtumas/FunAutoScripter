"""Pre-downscale: makes a smaller, faster-to-decode proxy copy of a video next to the original,
for sources whose hardware decoder runs out of GPU memory at the original resolution (confirmed:
8K VR HEVC against NVDEC/cuvid). Deliberately plain CPU decode -- that is what is OOMing -- with
optional GPU encode (NVENC) for speed, falling back to CPU encode automatically when no NVIDIA
GPU is found.

The proxy is opened and processed exactly like any other video (its own flow cache, its own
<proxy>.funscript when saved) -- the GUI deliberately does NOT redirect fl.process()'s output
path to the original video, because the engine keys its flow cache off that same output path
(see cache_path() in src/flow.py); redirecting it would make the proxy's cache collide with
whatever cache the original video might have under its own name. Instead, after a save/process
completes, copy_funscripts_to_source() copies the written funscript(s) to the original video's
path -- the same "rename/copy the result to pair with the right name" approach already used by
iw3.convert_to_3d() for its own output. See "Pre-downscale" in CLAUDE.md for the full mechanism."""
import glob
import json
import os
import shutil
import subprocess
import sys

import funautoscripter as fl

SUFFIX = ".pretranscode"


def _external_env():
    """Environment for spawning ffmpeg, with LD_LIBRARY_PATH removed -- see external_env() in
    src/flow.py (duplicated here rather than imported: this module is kept self-contained, like
    src/gui/iw3.py)."""
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    return env


def _ff_bin():
    """Path to ffmpeg: bundled binary when frozen by PyInstaller, else system PATH -- see
    _ff_bin() in src/flow.py (duplicated here for the same self-contained-module reason as
    _external_env() above)."""
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, "ffmpeg")
    return "ffmpeg"


def gpu_encoder_available():
    """Same cheap gate fl._hwaccel_mode() uses for decode: just checks nvidia-smi is on PATH, no
    deeper NVENC capability probe."""
    return shutil.which("nvidia-smi") is not None


def resolve_encoder(mode):
    """mode is "auto", "cpu" or "gpu". Returns the ffmpeg -c:v value to use, falling back to
    CPU whenever GPU was requested (or auto-selected) but no NVIDIA GPU is available."""
    if mode in ("gpu", "auto") and gpu_encoder_available():
        return "h264_nvenc"
    return "libx264"


def proxy_path(video):
    return os.path.splitext(video)[0] + SUFFIX + ".mp4"


def sidecar_path(proxy):
    return os.path.splitext(proxy)[0] + ".json"


def build_cmd(video, out, width, encoder):
    """`encoder` is a resolved ffmpeg -c:v value ("h264_nvenc" or "libx264"), not a mode -- see
    resolve_encoder(). ultrafast/no-B-frames-tuning on the CPU path: this proxy is a throwaway
    intermediate for analysis, not a deliverable, so encode speed matters far more than its
    quality or file size."""
    cmd = [_ff_bin(), "-y", "-i", video,
           "-vf", f"scale={int(width)}:-2:flags=fast_bilinear", "-an"]
    if encoder == "h264_nvenc":
        cmd += ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "28"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "28"]
    cmd += ["-progress", "pipe:1", "-nostats", out]
    return cmd


def _run_ffmpeg(cmd, progress, proc_holder, duration):
    """Runs one ffmpeg command, streaming its -progress output through progress(frac, line).
    Returns (returncode, last-20-lines) -- does not raise, so callers can decide whether to
    retry with a different command before giving up."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1, env=_external_env())
    if proc_holder is not None:
        proc_holder["proc"] = proc
    lines = []
    for line in proc.stdout:
        line = line.rstrip("\n")
        lines.append(line)
        frac = None
        if duration and line.startswith("out_time_ms="):
            try:
                frac = min(max(float(line.split("=", 1)[1]) / 1e6 / duration, 0.0), 1.0)
            except ValueError:
                frac = None
        if progress:
            progress(frac, line)
    proc.wait()
    return proc.returncode, lines[-20:]


def run_downscale(video, width, encoder_mode, progress=None, proc_holder=None):
    """Downscales `video` to `width` (widest side, aspect preserved) into a proxy file next to
    it, with plain software decode (never OOMs on huge sources) and GPU/CPU encode per
    encoder_mode. Returns the proxy's path. Raises RuntimeError on failure or cancellation.

    If the GPU encoder was selected (explicitly or via "auto") but ffmpeg fails to use it --
    confirmed to happen even when nvidia-smi and h264_nvenc both report available, e.g. a
    consumer GPU's concurrent-NVENC-session limit, a driver/library mismatch, or any other
    runtime-only failure -- this automatically retries once with the CPU encoder before giving
    up, the same "fall back to CPU automatically" behavior resolve_encoder() already applies at
    selection time, just also covering failures that only show up once ffmpeg actually runs.

    progress(fraction, line), if given, is called as output arrives: fraction is 0..1 (from
    ffmpeg's own -progress stream against fl.probe()'s cached duration) or None if duration is
    unknown; line is the raw -progress key=value line, for status display.

    On success, writes a sidecar JSON (sidecar_path(out)) with {"source": video} next to the
    proxy, so the GUI can redirect the output funscript back to the original video when this
    proxy is opened (see load_video() in app.py).
    """
    video = os.path.abspath(video)
    out = proxy_path(video)
    _, _, duration = fl.probe(video)
    encoder = resolve_encoder(encoder_mode)
    rc, tail = _run_ffmpeg(build_cmd(video, out, width, encoder), progress, proc_holder, duration)
    if rc != 0 and encoder == "h264_nvenc" and not (proc_holder or {}).get("cancelled"):
        if progress:
            progress(None, "GPU encode failed, retrying with CPU encoder...")
        rc, tail = _run_ffmpeg(build_cmd(video, out, width, "libx264"), progress, proc_holder, duration)
    if rc != 0:
        if (proc_holder or {}).get("cancelled"):
            raise RuntimeError("cancelled")
        raise RuntimeError("ffmpeg failed:\n" + "\n".join(tail))
    with open(sidecar_path(out), "w", encoding="utf-8") as f:
        json.dump({"source": video}, f)
    return out


def cancel_downscale(proc_holder):
    """Stops a downscale started with run_downscale(proc_holder=this dict). Marks it cancelled
    so run_downscale doesn't mistake the resulting non-zero exit for an NVENC failure and retry
    with the CPU encoder instead of actually stopping."""
    if proc_holder is None:
        return
    proc_holder["cancelled"] = True
    proc = proc_holder.get("proc")
    if proc and proc.poll() is None:
        proc.terminate()


def source_for(video):
    """If `video` is itself a proxy (has a sidecar next to it), returns the original video path
    it was made from; otherwise returns `video` unchanged."""
    sidecar = sidecar_path(video)
    if not os.path.exists(sidecar):
        return video
    try:
        with open(sidecar, encoding="utf-8") as f:
            return json.load(f).get("source") or video
    except (OSError, ValueError):
        return video


def copy_funscripts_to_source(proxy):
    """Copies <proxy_stem>.funscript and any <proxy_stem>.<axis>.funscript (dual-axis) companion
    to the equivalent path next to the proxy's original source video, so the funscript(s)
    produced while the proxy was open end up paired with the original. Leaves the proxy-named
    copies in place too (so re-opening the proxy still shows its own keyframes/cache normally;
    delete_proxy() below cleans those up). Returns the list of destination paths written, or []
    if `proxy` isn't actually a proxy or has no funscript yet."""
    source = source_for(proxy)
    if source == proxy:
        return []
    proxy_stem = os.path.splitext(proxy)[0]
    source_stem = os.path.splitext(source)[0]
    written = []
    for f in glob.glob(proxy_stem + ".funscript") + glob.glob(proxy_stem + ".*.funscript"):
        suffix = f[len(proxy_stem):]   # ".funscript" or ".<axis>.funscript"
        dest = source_stem + suffix
        try:
            shutil.copy2(f, dest)
            written.append(dest)
        except OSError:
            pass
    return written


def delete_proxy(proxy):
    """Removes a proxy video, its sidecar, its own funscript(s), and any flow-cache/chapter
    files generated for it (all keyed off the proxy's own path, so these would otherwise be
    orphaned). Does not touch the original video or anything keyed off its path -- funscripts
    already copied there by copy_funscripts_to_source() are untouched."""
    stem = os.path.splitext(proxy)[0]
    paths = [proxy, sidecar_path(proxy), fl.chapters_file(proxy), stem + ".flowcache.npz"]
    paths += glob.glob(stem + ".ch*.flowcache.npz")
    paths += glob.glob(stem + ".funscript") + glob.glob(stem + ".*.funscript")
    for path in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
