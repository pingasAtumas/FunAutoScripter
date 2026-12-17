"""Owns the live engine loop: capture -> per-frame flow -> sliding buffer -> unmodified
sig.compute() -> Makima -> T-Code output.

The only way to run the finite-video offline algorithm (src.signal.compute(), unmodified) on a
live, indefinite stream without either inventing a causal rewrite or waiting for a forward
chunk to close: re-run it, every new frame, on a trailing (strictly past) sliding buffer of the
last `buffer_s` seconds, and take the buffer's own newest sample as "now". See CLAUDE.md's
"Real-time mode" section for the full rationale and the inherited edge-behavior this implies --
the trailing sample's filtfilt/percentile estimate has no true future to look at, exactly as if
it were the last sample of a short real video. It refines over the next buffer_s seconds as
more data arrives, by construction, not by any added filtering here.
"""
import threading
import time
from collections import deque

import cv2
import numpy as np

from .. import signal as sig
from .flow_step import FlowStep
from .makima import TrailingMakimaSmoother


class SlidingWindowEngine:
    """source: anything with read() -> (frame, ts) | None and close() (e.g. ScreenSource).
    output: anything with push(t_ms, pos) and close() (e.g. tcode_output.TCodeOutput).
    a: the real argparse.Namespace from src.pipeline.build_parser() -- typically the main GUI's
    own self.a, passed in directly and used completely unmodified by sig.compute(). Every
    signal-parameter slider the user already has (highpass, lowpass, norm_window, floor, roi,
    switch, period_weight, axis_ref, min_amp, min_interval, max_speed, invert, region, ...)
    applies here exactly as it does offline, since it is the exact same object. buffer_s:
    seconds of trailing history kept (should comfortably exceed a.norm_window)."""

    def __init__(self, source, a, output=None, buffer_s=12.0, makima_window=8):
        self.source = source
        self.a = a
        self.output = output
        self.flow = FlowStep(cell=a.cell)
        # Region stability: choose_rois()'s own hysteresis (cur/cur_score) is local to one
        # compute() call and starts fresh every single tick here, since each call treats its
        # buffer as a brand-new tiny video with no memory of the previous tick's pick -- that's
        # an inherent consequence of reusing compute() completely unmodified, not a bug in it,
        # but left alone it means the region can flicker between similarly-scored candidates
        # every frame (confirmed in practice). Fixed by driving the *exact same* fixed-region
        # mechanism choose_rois() already has offline (a.region = "X0:Y0:X1:Y1"): once an
        # auto-pick happens, lock it in as a fixed region for a.roi_window seconds (reusing that
        # setting's existing offline meaning, "seconds between region updates"), then release it
        # for exactly one tick to let auto-selection run again, and relock to whatever it picks.
        # Only engages when the region was already auto (a.region unset) -- a region the user
        # deliberately fixed is left untouched, exactly as offline.
        self._region_auto = not bool(getattr(a, "region", None))
        self._region_lock_until = 0.0
        maxlen = max(1, int(buffer_s * a.fps))
        self.dx_buf = deque(maxlen=maxlen)
        self.dy_buf = deque(maxlen=maxlen)
        self.mag_buf = deque(maxlen=maxlen)
        self.smoother = TrailingMakimaSmoother(window_knots=makima_window, tick_ms=1000.0 / a.fps)
        self.latest_pos = 50.0
        self.latest_pos2 = None   # secondary/dual-axis position, only set when a.dual_axis is on
        self.latest_overlay = None   # {"region": (y0,x0,rh,rw), "frame_size": (W,H), "cell": cell}
        self.latest_frame = None     # last captured frame, for a GUI preview texture
        self.latest_frame_ts = None  # that frame's own real-world capture time.time(), so a GUI
                                      # can show actual end-to-end latency instead of a guess
        self.latest_result = None    # the full dict sig.compute() just returned for the current
                                      # buffer (v, p, pos, pts, ...) -- lets a GUI feed the same
                                      # plot widgets the offline Signals window already uses,
                                      # instead of a separate one-sample-at-a-time scope
        self.pos_history = deque(maxlen=int(a.fps * 8))  # ~8s of position, for a GUI scope
        self.last_compute_ms = 0.0   # sig.compute()'s own wall time, for the performance budget
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self.output:
            self.output.close()

    def _run(self):
        while not self._stop.is_set():
            got = self.source.read()
            if got is None:
                # at higher capture fps this poll gap is a real slice of the frame budget (e.g.
                # ~12% of a 60fps/16.7ms period at the old 2ms) -- shorter trades a bit more CPU
                # for less worst-case added latency
                time.sleep(0.0005)
                continue
            frame, ts = got
            self.latest_frame = frame
            self.latest_frame_ts = ts
            self._process(frame, ts)

    def _process(self, frame, capture_ts):
        gray = frame if frame.ndim == 2 else frame.mean(axis=2).astype(np.uint8)
        cell = self.a.cell
        h, w = gray.shape
        # downscale to the analysis width, same name/default (192) as the offline engine's
        # --width -- skipping this ran Farneback on the full captured resolution the first time
        # this was built, which was both far slower than the frame budget allows and noisier
        # than analysing at a small fixed width.
        width = getattr(self.a, "width", 192)
        W = max(cell, (width // cell) * cell)
        H = max(cell, int(round(W * h / w / cell)) * cell)
        if (W, H) != (w, h):
            gray = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
        step = self.flow.push(gray)
        if step is None:
            return
        dx, dy, mag = step
        self.dx_buf.append(dx)
        self.dy_buf.append(dy)
        self.mag_buf.append(mag)
        if len(self.mag_buf) < max(16, int(0.5 * self.a.fps)):
            return   # not enough history yet for to_position()'s own minimum-length guard

        if self._region_auto:
            now = time.time()
            if self.a.region and now >= self._region_lock_until:
                self.a.region = None   # release for exactly this tick, let auto-selection run again

        t0 = time.perf_counter()
        dx_arr, dy_arr, mag_arr = np.array(self.dx_buf), np.array(self.dy_buf), np.array(self.mag_buf)
        # a2=build_a2(a) is what makes compute() produce pos2/pts2 (the secondary/dual-axis
        # curve) when a.dual_axis is set, exactly like the offline pipeline (src.pipeline.process)
        # already does -- omitting it here would silently drop dual-axis support live even when
        # the user's own settings ask for it.
        r = sig.compute(self.a, dx_arr, dy_arr, mag_arr, a2=sig.build_a2(self.a))
        self.last_compute_ms = (time.perf_counter() - t0) * 1000.0
        self.latest_result = r

        pos_arr = r["pos"]
        pos = float(pos_arr[-1]) if len(pos_arr) else 50.0
        self.latest_pos = pos
        pos2_arr = r.get("pos2")
        self.latest_pos2 = float(pos2_arr[-1]) if pos2_arr is not None and len(pos2_arr) else None
        rois = r["rois"]
        rh, rw = r["grid"]
        self.latest_overlay = {"region": (rois[-1][0], rois[-1][1], rh, rw) if rois else None,
                                "frame_size": (W, H), "cell": cell}
        self.pos_history.append((capture_ts, pos))

        if self._region_auto and not self.a.region and rois:
            gy, gx = mag_arr.shape[1], mag_arr.shape[2]
            y0, x0 = rois[-1]
            self.a.region = f"{x0 / gx:.4f}:{y0 / gy:.4f}:{(x0 + rw) / gx:.4f}:{(y0 + rh) / gy:.4f}"
            self._region_lock_until = time.time() + max(0.5, getattr(self.a, "roi_window", 3.0))

        t_ms = capture_ts * 1000.0
        if self.output:
            for pt in self.smoother.push_knot(t_ms, pos):
                self.output.push(*pt)

    def reset(self):
        """Drop all buffered history and flow state -- e.g. when the user changes the capture
        region/size, since the buffer's arrays would otherwise mix old and new geometry."""
        self.flow.reset()
        self.dx_buf.clear()
        self.dy_buf.clear()
        self.mag_buf.clear()
        if self._region_auto:
            self.a.region = None
            self._region_lock_until = 0.0
