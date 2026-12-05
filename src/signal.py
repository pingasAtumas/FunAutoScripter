"""Stages 2b-6: velocity, position, normalisation, enhancement, keyframes, and compute()."""
import copy

import numpy as np

_A2_ATTRS = ("hp2", "hfboost", "hf_freq", "renorm", "renorm_floor",
             "smooth", "boost", "gain", "offset",
             "highpass", "lowpass", "norm_window", "floor",
             "min_amp", "min_interval", "max_speed", "bp_q")


def build_a2(a):
    """Return axis-2 args with independent signal settings, or None when linked to axis 1."""
    if not getattr(a, "dual_axis", False) or getattr(a, "a2_link", True):
        return None
    b = copy.copy(a)
    for attr in _A2_ATTRS:
        setattr(b, attr, getattr(a, f"a2_{attr}", getattr(a, attr)))
    return b
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt, find_peaks, correlate

from .flow import log
from .roi import choose_rois, chapter_axis, axis_vec, global_axis, audio_axis


def main_frequency(v, fps):
    """Return the dominant frequency (Hz) from the autocorrelation of v, or 0.0 if none found.

    Finds the first peak of the normalised autocorrelation between 0.2 s and 4 s period,
    which is the second overall maximum (after lag = 0).
    """
    u = np.asarray(v, dtype=float)
    u = u - u.mean()
    std = u.std()
    if std < 1e-9:
        return 0.0
    u = u / std
    ac = correlate(u, u, mode="full")[len(u) - 1:]
    if ac[0] < 1e-9:
        return 0.0
    ac = ac / ac[0]
    lo = max(1, int(0.2 * fps))
    hi = min(len(ac) - 1, int(4.0 * fps))
    if hi <= lo:
        return 0.0
    peaks, props = find_peaks(ac[lo:hi + 1], height=0.0)
    if not len(peaks):
        return 0.0
    lag = lo + int(peaks[int(np.argmax(props["peak_heights"]))])
    return float(fps) / lag


def _bp_q_filter(p, fps, f0, q):
    """Bandpass centred at f0 Hz with quality factor q = f0 / bandwidth."""
    bw = f0 / max(q, 1e-3)
    lo = max(0.01, f0 - bw / 2.0)
    hi = min(fps * 0.49, f0 + bw / 2.0)
    if lo >= hi:
        return p
    sos = butter(2, [lo, hi], btype="band", fs=fps, output="sos")
    return sosfiltfilt(sos, p, padtype="constant")


def velocity(dx, dy, mag, bounds, fps, a, dbg=None, energy=None):
    T = len(mag)
    axis_lock = getattr(a, "axis_lock", 0.0)
    chap_ax = global_axis(dx, dy, mag) if axis_lock > 0.1 else None
    windows, rois, rh, rw = choose_rois(dx, dy, mag, bounds, fps, a, dbg, chap_axis=chap_ax)
    v = np.zeros(T)
    v2 = np.zeros(T) if getattr(a, "dual_axis", False) else None
    eps = (a.noise ** 2) * rh * rw
    prev_axis = None
    mode = getattr(a, "axis_ref", "chapter")
    cref = chapter_axis(dx, dy, mag, windows, rois, rh, rw, fps, a) if mode in ("chapter", "audio") else None
    audio_dbg = None
    if mode == "audio":
        sign, audio_dbg = audio_axis(dx, dy, mag, windows, rois, rh, rw, cref, energy, fps, a)
        if cref is not None:
            cref = (sign * cref[0], sign * cref[1])
        if audio_dbg.get("ok"):
            log(f"axis-ref audio: ratio {audio_dbg['ratio']:.2f} ({audio_dbg['n_pos']} vs {audio_dbg['n_neg']} "
                f"segments) -> {'flipped' if sign < 0 else 'kept'} chapter direction")
        else:
            log(f"axis-ref audio: not confident ({audio_dbg.get('reason')}), using chapter convention")
    for wi, ((s, e, _), (y0, x0)) in enumerate(zip(windows, rois)):
        sl = (slice(s, e), slice(y0, y0 + rh), slice(x0, x0 + rw))
        mx = dx[sl].astype(np.float64)
        my = dy[sl].astype(np.float64)
        mg = mag[sl].astype(np.float64)
        w = mg ** 2
        axis_mode = getattr(a, "axis", "auto")
        # ref is the chapter/audio/global direction reference — computed first so axis_lock can use it
        ref = cref if mode in ("chapter", "audio") else axis_vec(mode)
        if axis_mode == "auto":
            sxx = (w * mx * mx).sum()
            syy = (w * my * my).sum()
            sxy = (w * mx * my).sum()
            _, vecs = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]))
            ux, uy = vecs[:, 1]
            # axis lock: if PCA axis deviates more than allowed from the chapter reference,
            # use the reference directly. axis_lock=0 → no locking; axis_lock=90 → always locked.
            if axis_lock > 0.1 and ref is not None:
                if abs(ux * ref[0] + uy * ref[1]) < np.sin(np.radians(axis_lock)):
                    ux, uy = float(ref[0]), float(ref[1])
        else:
            # numeric degrees: 0 = right, 90 = down. "y" (legacy) falls through to except → 0,1
            try:
                r = np.radians(float(axis_mode))
                ux, uy = float(np.cos(r)), float(np.sin(r))
            except (TypeError, ValueError):
                ux, uy = 0.0, 1.0
        # direction resolution: applies to both PCA and forced angle.
        # With --axis-ref the positive end (towards 100) is the one closest to the reference,
        # window by window — an error does not propagate. Only when nearly perpendicular to the
        # reference (|cos| < --axis-margin) does it fall back to continuity.
        d = ux * ref[0] + uy * ref[1] if ref else 0.0
        if ref and abs(d) >= getattr(a, "axis_margin", 0.35):
            if d < 0:
                ux, uy = -ux, -uy
        elif prev_axis is None:
            if (d < 0) if ref else (uy < 0 or (abs(uy) < 1e-6 and ux < 0)):
                ux, uy = -ux, -uy
        elif ux * prev_axis[0] + uy * prev_axis[1] < 0:
            ux, uy = -ux, -uy
        flipped = prev_axis is not None and ux * prev_axis[0] + uy * prev_axis[1] < 0
        prev_axis = (ux, uy)
        if dbg is not None:
            dbg[wi]["axis_flip"] = bool(flipped)
            dbg[wi]["axis_ref"] = None if ref is None else (float(ref[0]), float(ref[1]))
            dbg[wi]["audio_dbg"] = audio_dbg
        if dbg is not None:
            dbg[wi]["axis"] = (float(ux), float(uy))
        u = mx * ux + my * uy
        v[s:e] = (w * u).sum(axis=(1, 2)) / (w.sum(axis=(1, 2)) + eps)
        if v2 is not None:
            u_perp = mx * (-uy) + my * ux   # 90° CCW from primary
            v2[s:e] = (w * u_perp).sum(axis=(1, 2)) / (w.sum(axis=(1, 2)) + eps)
    return v, windows, rois, (rh, rw), v2


def to_position(v, fps, a):
    """Integrates velocity and applies a band-pass filter."""
    nyq = fps / 2.0
    lp = min(a.lowpass, nyq * 0.9)
    sos = butter(2, [a.highpass, lp], btype="band", fs=fps, output="sos")
    if len(v) < max(16, int(0.5 * fps)):
        return np.zeros(len(v))
    return sosfiltfilt(sos, np.cumsum(v), padtype="constant")


def normalise(p, fps, a):
    """Scales to 0..100 with a rolling percentile window."""
    T = len(p)
    hop = max(1, int(fps * 0.5))
    half = max(1, int(a.norm_window * fps / 2))
    centers = np.arange(0, T, hop)
    lo = np.empty(len(centers))
    hi = np.empty(len(centers))
    for i, c in enumerate(centers):
        seg = p[max(0, c - half): min(T, c + half + 1)]
        lo[i], hi[i] = np.percentile(seg, [a.low_pct, a.high_pct])
    r = hi - lo
    r = r[r > 1e-9]
    floor = a.floor * (np.median(r) if len(r) else 0.0)
    ctr = (hi + lo) / 2
    rng = np.maximum(hi - lo, floor)
    idx = np.arange(T)
    lo_f = np.interp(idx, centers, ctr - rng / 2)
    hi_f = np.interp(idx, centers, ctr + rng / 2)
    return np.clip((p - lo_f) / np.maximum(hi_f - lo_f, 1e-9), 0, 1) * 100.0


def post_enhance(pos, fps, a):
    """High-frequency enhancement after scaling: cuts low frequencies, boosts high, re-normalises.

    Useful for small fast strokes hidden inside a larger slow oscillation. With the default
    values (all 0) it is a no-op.
    """
    use_hp, use_hf, use_rn = a.hp2 > 0, a.hfboost > 0, a.renorm >= 0.5
    if not (use_hp or use_hf or use_rn) or len(pos) < max(16, int(0.5 * fps)):
        return pos
    nyq = fps / 2.0
    x = np.asarray(pos, dtype=float) - 50.0
    if use_hp:
        sos = butter(2, min(a.hp2, nyq * 0.9), btype="highpass", fs=fps, output="sos")
        x = sosfiltfilt(sos, x, padtype="constant")
    if use_hf:
        sos = butter(2, min(a.hf_freq, nyq * 0.9), btype="lowpass", fs=fps, output="sos")
        low = sosfiltfilt(sos, x, padtype="constant")
        x = low + (1.0 + a.hfboost) * (x - low)
    if use_rn:
        b = copy.copy(a)
        b.norm_window, b.floor = a.renorm, a.renorm_floor
        return normalise(x, fps, b)
    return np.clip(x + 50.0, 0.0, 100.0)


def enhance(pos, a):
    """Enhancement after scaling to 0..100. With default values it is a no-op."""
    if a.boost == 1.0 and a.gain == 1.0 and a.offset == 0.0:
        return pos
    x = (pos - 50.0) / 50.0
    if a.boost != 1.0:
        x = np.sign(x) * np.abs(x) ** (1.0 / max(a.boost, 1e-3))
    return np.clip(50.0 + a.offset + x * 50.0 * a.gain, 0.0, 100.0)


def keyframes(pos, fps, a):
    dist = max(1, int(a.min_interval * fps))
    pk, _ = find_peaks(pos, prominence=a.min_amp, distance=dist)
    vl, _ = find_peaks(-pos, prominence=a.min_amp, distance=dist)
    ext = sorted([(int(i), 1) for i in pk] + [(int(i), -1) for i in vl])
    alt = []
    for i, t in ext:
        if alt and alt[-1][1] == t:
            j = alt[-1][0]
            if (t == 1 and pos[i] > pos[j]) or (t == -1 and pos[i] < pos[j]):
                alt[-1] = (i, t)
        else:
            alt.append((i, t))
    idx = [i for i, _ in alt]
    pts = [(a.start * 1000.0 + i / fps * 1000.0, float(pos[i])) for i in idx]
    if not pts:
        return []
    res = [pts[0]]
    for t, p in pts[1:]:
        t0, p0 = res[-1]
        maxd = a.max_speed * (t - t0) / 1000.0
        if abs(p - p0) > maxd:
            p = p0 + np.sign(p - p0) * maxd
        res.append((t, p))
    return res


def compute(a, dx, dy, mag, dbg=None, a2=None, energy=None):
    """Steps 2 to 7 (fast): from the computed flow to keyframes.

    Writes nothing, so it works for both the CLI and the GUI.
    When a.dual_axis is True, also returns v2/p2/pos2/pts2 for the perpendicular axis.
    a2: optional separate args for the secondary axis (signal/enhancement/keyframe params only).
        None means use the same settings as a.
    energy: audio energy envelope (one value per frame, same indexing as dx/dy/mag), only used
        when a.axis_ref == "audio" (src/audio.py:energy_for). None otherwise.
    """
    fps = a.fps
    bg = getattr(a, "bg_subtract", 0.0)
    if bg > 0.0:
        # Subtract the per-frame spatial median of dx/dy to remove camera motion.
        # The median is robust: if the subject occupies < 50% of grid cells it is
        # dominated by the background and estimates camera pan/tilt/shake correctly.
        gx = np.median(dx.astype(np.float32), axis=(1, 2), keepdims=True)
        gy = np.median(dy.astype(np.float32), axis=(1, 2), keepdims=True)
        dx = dx - bg * gx
        dy = dy - bg * gy
        mag = np.sqrt(dx ** 2 + dy ** 2)
    bounds = [0, len(mag)]
    v, windows, rois, grid, v2 = velocity(dx, dy, mag, bounds, fps, a, dbg, energy)
    p = to_position(v, fps, a)
    if getattr(a, "bp_q", 0.0) > 0.0:
        f0 = main_frequency(v, fps)
        if f0 > 0.0:
            p = _bp_q_filter(p, fps, f0, a.bp_q)
    ps = gaussian_filter1d(p, a.smooth * fps) if a.smooth > 0 else p
    pos = enhance(post_enhance(normalise(ps, fps, a), fps, a), a)
    if a.invert:
        pos = 100 - pos
    pts = keyframes(pos, fps, a)
    out = {"v": v, "p": p, "pos": pos, "pts": pts, "windows": windows, "rois": rois, "grid": grid}
    if v2 is not None:
        b = a2 if a2 is not None else a
        p2 = to_position(v2, fps, b)
        if getattr(b, "bp_q", 0.0) > 0.0:
            f0_2 = main_frequency(v2, fps)
            if f0_2 > 0.0:
                p2 = _bp_q_filter(p2, fps, f0_2, b.bp_q)
        ps2 = gaussian_filter1d(p2, b.smooth * fps) if b.smooth > 0 else p2
        pos2 = enhance(post_enhance(normalise(ps2, fps, b), fps, b), b)
        if getattr(a, "dual_axis_invert", False):
            pos2 = 100 - pos2
        pts2 = keyframes(pos2, fps, b)
        out.update({"v2": v2, "p2": p2, "pos2": pos2, "pts2": pts2})
    return out
