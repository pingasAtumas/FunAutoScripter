"""Live screen capture via wf-recorder (wlroots screencopy protocol).

Hyprland (and other wlroots-based compositors) expose no X11 display for ffmpeg's x11grab to
capture natively, and ffmpeg itself has no generic Wayland-screencopy demuxer -- confirmed by
direct testing on a real Hyprland session that x11grab only ever sees XWayland surfaces, never
native Wayland windows or the compositor's own output. wf-recorder is the standard tool for
this (uses wlr-screencopy directly, no xdg-desktop-portal permission dialog on wlroots
compositors). It is built around writing/encoding video rather than handing back raw frames,
but `-m rawvideo -c rawvideo` disables encoding entirely and gives back a plain raw-frame pipe,
the same shape as src.flow's decode loop reads. This is a new system dependency (not ffmpeg) --
see shell.nix and CLAUDE.md's "Real-time mode" section.
"""
import re
import subprocess
import threading
import time
from collections import deque

import numpy as np

_DIMS_RE = re.compile(r"Video: rawvideo.*?(\d+)x(\d+) \[SAR")


class ScreenSource:
    """Captures a screen region via `wf-recorder ... -m rawvideo -c rawvideo`, non-blocking: a
    background thread reads raw frames from the pipe and fills a shared "latest frame" slot. If
    the caller falls behind, frames are dropped (never queued), protecting the real-time
    latency budget. x and y are compositor output coordinates (see `wf-recorder -L` / `hyprctl
    monitors`), not necessarily (0, 0)-relative on a multi-monitor setup."""

    def __init__(self, x=0, y=0, width=1280, height=720, fps=30, gray=True, prescale_width=960):
        self.width, self.height, self.fps = width, height, fps
        self.bpp = 1 if gray else 4
        self.pix = "gray" if gray else "bgr0"
        self.fsz = width * height * self.bpp
        cmd = ["wf-recorder", "-g", f"{x},{y} {width}x{height}", "-r", str(fps),
               "-x", self.pix, "-m", "rawvideo", "-c", "rawvideo"]
        if prescale_width and prescale_width > 0:
            # Downscales inside wf-recorder's own ffmpeg pipeline, before the frame is ever
            # piped to us -- the final analysis width is only ~192px (CausalFlow/FlowStep
            # downscales again anyway), so piping the full native capture resolution (often the
            # whole monitor, e.g. 1920x1080+) moves and copies far more data per frame than
            # ever gets used, which was a real contributor to visible end-to-end latency,
            # confirmed empirically. Same "cap before the expensive step" idea as the offline
            # engine's --projection-prescale. min(...) never upscales a capture smaller than
            # this already.
            cmd += ["-F", f"scale='min({int(prescale_width)},iw)':-2"]
        cmd += ["-D", "-y", "-f", "/dev/stdout"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._lock = threading.Lock()
        self._latest = None          # (frame, timestamp_s)
        self._last_ts_returned = None
        self._stderr_tail = deque(maxlen=20)  # continuously drained, never blocks wf-recorder
        self._got_frame = False
        self._stop = threading.Event()
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        # an invalid geometry (x/y outside every compositor output, or a size exceeding it)
        # does not make wf-recorder fail -- it logs a warning and silently falls back to
        # capturing the whole output at its native resolution instead. Reading frames sized for
        # the originally *requested* width/height against that differently-sized stream just
        # misaligns every read to the wrong byte offset, producing scrambled frames with no
        # error at all -- confirmed empirically. wf-recorder's own startup log always states the
        # stream's actual dimensions, so adopt those instead of trusting the request blindly.
        actual = self._wait_for_actual_dims(timeout=1.5)
        if actual and actual != (self.width, self.height):
            self.width, self.height = actual
            self.fsz = self.width * self.height * self.bpp
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _drain_stderr(self):
        for line in iter(self.proc.stderr.readline, b""):
            self._stderr_tail.append(line.decode(errors="replace").rstrip())

    def _wait_for_actual_dims(self, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            for line in list(self._stderr_tail):
                m = _DIMS_RE.search(line)
                if m:
                    return int(m.group(1)), int(m.group(2))
            if self.proc.poll() is not None:
                return None
            time.sleep(0.02)
        return None

    @property
    def error(self):
        """Last wf-recorder stderr output, if capture never produced a single frame -- e.g. an
        invalid geometry (x/y outside every compositor output) or a missing binary. None once
        at least one frame has arrived, or while startup is still in progress."""
        if self._got_frame or not self._stderr_tail:
            return None
        return "\n".join(self._stderr_tail)

    def _run(self):
        shape = (self.height, self.width) if self.bpp == 1 else (self.height, self.width, self.bpp)
        while not self._stop.is_set():
            buf = self.proc.stdout.read(self.fsz)
            if len(buf) < self.fsz:
                break
            self._got_frame = True
            frame = np.frombuffer(buf, np.uint8).reshape(shape)
            with self._lock:
                self._latest = (frame, time.time())

    def read(self):
        """Non-blocking: (frame, timestamp_s) for the latest captured frame, or None if nothing
        new has arrived since the last call (or capture hasn't produced a frame yet)."""
        with self._lock:
            latest = self._latest
        if latest is None:
            return None
        frame, ts = latest
        if ts == self._last_ts_returned:
            return None
        self._last_ts_returned = ts
        return frame, ts

    def close(self):
        self._stop.set()
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self._thread.join(timeout=2.0)
        self._stderr_thread.join(timeout=2.0)
