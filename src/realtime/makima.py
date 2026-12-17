"""Output smoothing: Makima over a trailing window of recent position samples, fed every tick.

scipy.interpolate.Akima1DInterpolator(method="makima") is a batch interpolator over a fixed set
of knots; TrailingMakimaSmoother adapts it to a live stream by re-fitting over a small trailing
window every time a new sample arrives and resampling only the newly-closed segment, so the
output always ends exactly at "now" (interpolation within already-seen samples, never
extrapolation) -- no added latency beyond whatever produced the sample itself. This is the one
deliberate, explicitly-requested addition on top of the reused offline algorithm (T-Code with
Makima over UART), not a substitute for any part of it.
"""
from collections import deque

import numpy as np
from scipy.interpolate import Akima1DInterpolator


class TrailingMakimaSmoother:
    def __init__(self, window_knots=8, tick_ms=1000.0 / 30.0):
        self.window_knots = max(3, window_knots)
        self.tick_ms = tick_ms
        self.times = deque(maxlen=self.window_knots)
        self.positions = deque(maxlen=self.window_knots)

    def push_knot(self, t_ms, pos):
        """Add a new sample; returns [(t, pos), ...] resampled over the segment that just
        closed, or a single-point list when there are not yet enough knots to fit a spline."""
        prev_t = self.times[-1] if self.times else None
        self.times.append(t_ms)
        self.positions.append(pos)
        if prev_t is None or len(self.times) < 3:
            return [(t_ms, pos)]
        spline = Akima1DInterpolator(np.asarray(self.times, dtype=float),
                                      np.asarray(self.positions, dtype=float), method="makima")
        ts = np.arange(prev_t + self.tick_ms, t_ms, self.tick_ms)
        ts = np.append(ts, t_ms)
        vals = np.clip(spline(ts), 0.0, 100.0)
        return list(zip(ts.tolist(), vals.tolist()))
