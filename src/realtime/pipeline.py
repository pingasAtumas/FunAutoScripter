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
import copy
import threading
import time
from collections import deque

import cv2
import numpy as np

from .. import roi
from .. import signal as sig
from . import predict
from .flow_step import FlowStep
from .makima import TrailingMakimaSmoother


class SlidingWindowEngine:
    """source: anything with read() -> (frame, ts) | None and close() (e.g. ScreenSource).
    output: anything with push(t_ms, pos) and close() (e.g. tcode_output.TCodeOutput).
    a: the real argparse.Namespace from src.pipeline.build_parser() -- typically the main GUI's
    own self.a, passed in *by reference*, never a copy: _process() takes a fresh copy.copy() of
    it every processed frame (self.gui_a, read-only from here), so every signal-parameter slider
    the user already has (highpass, lowpass, norm_window, floor, roi, switch, period_weight,
    axis_ref, min_amp, min_interval, max_speed, invert, dual_axis, ...) keeps applying live while
    running -- confirmed broken before this: an earlier version copied gui_a *once* at
    construction, so e.g. toggling "invert" after clicking Start changed the GUI's own overlay
    (which reads self.a.invert directly, live) but never touched the actual computed signal,
    which kept using whatever invert was set to at Start -- display and output silently
    disagreeing. fps: the capture rate, passed separately and never taken from gui_a.fps, since
    an offline video might be open at the same time with its own different fps. buffer_s:
    seconds of trailing history kept (should comfortably exceed a.norm_window)."""

    def __init__(self, source, a, output=None, buffer_s=12.0, makima_window=8, fps=None):
        self.source = source
        self.gui_a = a               # live reference, read-only -- never mutated from here
        self.fps = fps if fps is not None else a.fps
        self.a = copy.copy(a)        # working copy _process() refreshes every frame; also what
        self.a.fps = self.fps        # predict_pos() and callers read .fps/etc. from meanwhile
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
        # deliberately fixed is left untouched, exactly as offline. Stored in self._locked_region,
        # a dedicated attribute -- not gui_a.region (would corrupt the GUI's own offline-video
        # region setting while this runs) and not self.a.region either (self.a is now a fresh
        # copy every frame, so anything stored only there wouldn't survive to the next tick).
        self._region_auto = not bool(getattr(a, "region", None))
        self._locked_region = None
        self._region_lock_until = 0.0
        maxlen = max(1, int(buffer_s * self.fps))
        self.dx_buf = deque(maxlen=maxlen)
        self.dy_buf = deque(maxlen=maxlen)
        self.mag_buf = deque(maxlen=maxlen)
        self.smoother = TrailingMakimaSmoother(window_knots=makima_window, tick_ms=1000.0 / self.fps)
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
        self.latest_dbg = None        # per-window debug dicts (roi.choose_rois' own dbg output,
                                       # one entry per window in the current buffer) -- lets a GUI
                                       # draw the exact same region/candidate/periodicity/axis
                                       # overlays offline playback already does, via App.overlay()
        self.latest_mag_arr = None    # the trailing buffer's raw magnitude array (T, gy, gx) --
                                       # App.derive()'s mag_max percentile and the "frame magnitude"
                                       # overlay layer both need the full buffer, not just latest_pos
        self.predict_enabled = False  # Live Playback's predictive latency compensation --
                                       # off by default, toggled live by the GUI without a
                                       # restart (see predict_pos() and _process() below)
        self.latest_periodicity = None  # {"confidence", "sine_r2", "freq_hz"} from
                                         # roi.periodicity_score, or None (not computed when
                                         # predict_enabled is False, or no region yet)
        self.pos_history = deque(maxlen=int(self.fps * 8))  # ~8s of position, for a GUI scope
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
        if len(self.mag_buf) < max(16, int(0.5 * self.fps)):
            return   # not enough history yet for to_position()'s own minimum-length guard

        # Fresh snapshot of the live GUI object every single processed frame -- not once at
        # construction -- so every signal-parameter slider (including invert) keeps applying
        # immediately while this runs. self.fps/region are engine-owned state, not gui_a's own,
        # so they're reapplied on top rather than coming from the snapshot.
        self.a = copy.copy(self.gui_a)
        self.a.fps = self.fps
        if self._region_auto:
            self.a.region = self._locked_region

        if self._region_auto:
            now = time.time()
            if self.a.region and now >= self._region_lock_until:
                self.a.region = None   # release for exactly this tick, let auto-selection run again
                self._locked_region = None

        t0 = time.perf_counter()
        dx_arr, dy_arr, mag_arr = np.array(self.dx_buf), np.array(self.dy_buf), np.array(self.mag_buf)
        # a2=build_a2(a) is what makes compute() produce pos2/pts2 (the secondary/dual-axis
        # curve) when a.dual_axis is set, exactly like the offline pipeline (src.pipeline.process)
        # already does -- omitting it here would silently drop dual-axis support live even when
        # the user's own settings ask for it.
        # dbg (fresh list every call -- choose_rois()/velocity() only ever append to it, so
        # reusing one across calls would grow it unbounded) populates it with the same per-window
        # debug data (candidates, scores, chosen region, axis) offline playback's overlay()
        # already draws from, for parity in the GUI's Video window.
        dbg = []
        r = sig.compute(self.a, dx_arr, dy_arr, mag_arr, dbg, a2=sig.build_a2(self.a))
        self.last_compute_ms = (time.perf_counter() - t0) * 1000.0
        self.latest_result = r
        self.latest_dbg = dbg
        self.latest_mag_arr = mag_arr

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

        if self.predict_enabled and rois:
            # One autocorrelation pass gives everything predict_pos() needs, all mutually
            # consistent (same signal, same lag search) -- confidence (the function's own
            # return value), sinusoidality (_sine_out) and the detected period (ac_out's
            # "lag"), reusing roi.periodicity_score() exactly as chapter_axis()/choose_rois()
            # already do, not a new/duplicated autocorrelation. Gated on predict_enabled so
            # this extra pass costs nothing when the feature is off.
            y0, x0 = rois[-1]
            ac_out, sine_out = [], []
            confidence = roi.periodicity_score(dx_arr, dy_arr, mag_arr, y0, x0, rh, rw,
                                               self.a.fps, self.a, ac_out, sine_out)
            lag = ac_out[0]["lag"] if ac_out else None
            freq_hz = (self.a.fps / lag) if lag else 0.0
            self.latest_periodicity = {"confidence": confidence,
                                        "sine_r2": sine_out[0] if sine_out else 0.0,
                                        "freq_hz": freq_hz}
        else:
            self.latest_periodicity = None

        if self._region_auto and not self.a.region and rois:
            gy, gx = mag_arr.shape[1], mag_arr.shape[2]
            y0, x0 = rois[-1]
            self._locked_region = f"{x0 / gx:.4f}:{y0 / gy:.4f}:{(x0 + rw) / gx:.4f}:{(y0 + rh) / gy:.4f}"
            self._region_lock_until = time.time() + max(0.5, getattr(self.a, "roi_window", 3.0))

        t_ms = capture_ts * 1000.0
        if self.output:
            for pt in self.smoother.push_knot(t_ms, pos):
                self.output.push(*pt)

    def predict_pos(self, lead_s, axis=1, max_lead_s=0.2, conf_power=2.0,
                     lin_window_s=0.3, sine_cycles=3.0):
        """Position `lead_s` seconds ahead of the latest sample (see predict.blend_predict),
        for Live Playback to send instead of the raw, already-stale latest_pos/latest_pos2.
        Falls back to the raw value if there's no result yet. The secondary axis reuses the
        primary axis's own detected frequency/confidence rather than computing its own
        (simplification -- a genuinely independent secondary rhythm, e.g. a different-period
        twist axis, isn't modelled)."""
        r = self.latest_result
        if r is None:
            return self.latest_pos if axis == 1 else self.latest_pos2
        pos_arr = r["pos"] if axis == 1 else r.get("pos2")
        if pos_arr is None or len(pos_arr) == 0:
            return self.latest_pos if axis == 1 else self.latest_pos2
        info = self.latest_periodicity
        freq_hz = info["freq_hz"] if info else 0.0
        confidence = info["confidence"] if info else 0.0
        return predict.blend_predict(pos_arr, self.a.fps, freq_hz, confidence, lead_s,
                                      max_lead_s=max_lead_s, conf_power=conf_power,
                                      lin_window_s=lin_window_s, sine_cycles=sine_cycles)

    def reset(self):
        """Drop all buffered history and flow state -- e.g. when the user changes the capture
        region/size, since the buffer's arrays would otherwise mix old and new geometry."""
        self.flow.reset()
        self.dx_buf.clear()
        self.dy_buf.clear()
        self.mag_buf.clear()
        if self._region_auto:
            self._locked_region = None
            self._region_lock_until = 0.0
