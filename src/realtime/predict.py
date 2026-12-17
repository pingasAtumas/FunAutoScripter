"""Predictive latency compensation for Live Playback's live-tracking source.

Live Playback streams whatever position is "current" every GUI tick (see
tick_liveplay()/_lp_current_pos() in src/gui/app.py) -- when driven by Live Processing,
that position is always slightly stale by the measured capture+compute+GUI lag
(engine.latest_frame_ts). blend_predict() extrapolates the position forward by that lag,
blending a linear (velocity) estimate with a sinusoidal-fit estimate anchored to the
motion's own detected dominant period, weighted by a periodicity confidence score
(SlidingWindowEngine.latest_periodicity, from src.roi.periodicity_score, imported and
called unmodified -- this module never modifies the offline engine, only extrapolates
arrays it already produced). A linear extrapolation overshoots at peaks/valleys (it
keeps going in the same direction right as the real motion turns around); a sinusoid
anchored to the right period curves through them instead -- but only when the motion
is actually rhythmic, hence the confidence weighting.

Pure numpy functions, no engine/GUI coupling -- see tests/test_predict.py.
"""
import numpy as np


def fit_linear_slope(pos_tail, fps, window_s=0.3):
    """Least-squares slope (position-units/sec) over the most recent window_s seconds
    of pos_tail (a local trend, not a fit over the whole buffer). 0.0 if too little data."""
    pos_tail = np.asarray(pos_tail, dtype=float)
    n_win = max(2, int(round(window_s * fps)))
    tail = pos_tail[-n_win:]
    n = len(tail)
    if n < 2:
        return 0.0
    t = np.arange(n) / fps
    A = np.vstack([t, np.ones(n)]).T
    slope, _ = np.linalg.lstsq(A, tail, rcond=None)[0]
    return float(slope)


def fit_sine(pos_tail, fps, freq_hz, cycles=3.0, min_window_s=1.0):
    """Least-squares fit of A*sin(wt) + B*cos(wt) + C to the most recent window of
    pos_tail, sized for `cycles` oscillation periods at freq_hz (at least min_window_s).
    Returns (A, B, C, t0) where t0 is the time (seconds, matching pos_tail's own index/fps
    convention) of the tail's last sample -- needed by the caller to evaluate the fit at
    an absolute future time. None if freq_hz <= 0 or there isn't enough data."""
    if freq_hz <= 0:
        return None
    pos_tail = np.asarray(pos_tail, dtype=float)
    n_win = max(4, int(round(max(cycles / freq_hz, min_window_s) * fps)))
    tail = pos_tail[-n_win:]
    n = len(tail)
    if n < 4:
        return None
    t = np.arange(n) / fps
    w = 2.0 * np.pi * freq_hz
    M = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones(n)])
    coef, *_ = np.linalg.lstsq(M, tail, rcond=None)
    t0 = float(t[-1])
    return float(coef[0]), float(coef[1]), float(coef[2]), t0


def blend_predict(pos_tail, fps, freq_hz, confidence, lead_s, max_lead_s=0.2,
                   conf_power=2.0, lin_window_s=0.3, sine_cycles=3.0):
    """Predicted position (0-100) `lead_s` seconds ahead of pos_tail's last sample, or the
    last raw sample itself if there isn't enough data to extrapolate at all. `lead_s` is
    clipped to `max_lead_s` -- a hard safety cap so an occasional latency spike can't make
    the prediction wildly overshoot. `confidence` (0-1, src.roi.periodicity_score's
    autocorrelation peak height) is raised to `conf_power` to get the sinusoidal term's
    blend weight -- a higher power makes the riskier linear term dominate except at high
    confidence, a lower power blends the sinusoid in more readily."""
    pos_tail = np.asarray(pos_tail, dtype=float)
    if len(pos_tail) == 0:
        return 0.0
    last = float(pos_tail[-1])
    lead_s = max(0.0, min(lead_s, max_lead_s))
    if lead_s <= 0:
        return last
    slope = fit_linear_slope(pos_tail, fps, lin_window_s)
    pos_linear = last + slope * lead_s
    sine = fit_sine(pos_tail, fps, freq_hz, sine_cycles) if freq_hz > 0 else None
    if sine is None:
        return float(np.clip(pos_linear, 0.0, 100.0))
    A, B, C, t0 = sine
    t_future = t0 + lead_s
    w = 2.0 * np.pi * freq_hz
    pos_sine = A * np.sin(w * t_future) + B * np.cos(w * t_future) + C
    weight = float(np.clip(confidence, 0.0, 1.0)) ** conf_power
    pos_pred = weight * pos_sine + (1.0 - weight) * pos_linear
    return float(np.clip(pos_pred, 0.0, 100.0))
