"""Stage 2a: region-of-interest selection and motion axis."""
import numpy as np
from scipy.signal import find_peaks, correlate

from .flow import log


def split_windows(bounds, wl):
    """Windows of about wl frames that never cross a scene boundary.

    Each tuple is (start, end, first_window_of_scene). A short leftover at the
    end of a scene is merged into the previous window.
    """
    out = []
    for k in range(len(bounds) - 1):
        s0, e0 = bounds[k], bounds[k + 1]
        first = len(out)
        for s in range(s0, e0, wl):
            out.append([s, min(e0, s + wl), s == s0])
        if len(out) - first > 1 and out[-1][1] - out[-1][0] < wl // 2:
            tail = out.pop()
            out[-1][1] = tail[1]
    return [tuple(w) for w in out]


def periodicity_score(dx, dy, mag, y0, x0, rh, rw, fps, a, ac_out=None, _sine_out=None):
    """Autocorrelation-based periodicity score for a region.

    Projects the motion in the region onto its dominant axis, then computes the
    normalised autocorrelation and returns the strength of the first peak in the
    funscript-relevant range (0.2 s to 4 s period).

    _sine_out: if a list is passed, the sinusoidality score (R² of the best-fit
    sine at the dominant frequency) is appended to it. 0.0 when no peak is found.
    """
    sl = (slice(None), slice(y0, y0 + rh), slice(x0, x0 + rw))
    mx = dx[sl].astype(np.float64)
    my = dy[sl].astype(np.float64)
    mg = mag[sl].astype(np.float64)
    w = mg ** 2
    eps = (a.noise ** 2) * rh * rw
    denom = w.sum(axis=(1, 2)) + eps
    if a.axis == "y":
        u = (w * my).sum(axis=(1, 2)) / denom
    else:
        sxx = (w * mx * mx).sum()
        syy = (w * my * my).sum()
        sxy = (w * mx * my).sum()
        _, vecs = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]))
        ux, uy = vecs[:, 1]
        u = (w * (mx * ux + my * uy)).sum(axis=(1, 2)) / denom
    u = u - u.mean()
    std = u.std()
    if std < 1e-9:
        if _sine_out is not None:
            _sine_out.append(0.0)
        return 0.0
    u = u / std
    ac = correlate(u, u, mode="full")[len(u) - 1:]
    ac = ac / ac[0]
    # look for peaks between 0.2 s and 4 s
    lo = max(1, int(0.2 * fps))
    hi = min(len(ac) - 1, int(4.0 * fps))
    if hi <= lo:
        if _sine_out is not None:
            _sine_out.append(0.0)
        return 0.0
    peaks, props = find_peaks(ac[lo:hi + 1], height=0.0)
    lag = None
    if len(peaks):
        lag = lo + int(peaks[int(np.argmax(props["peak_heights"]))])
    if ac_out is not None:
        # for debug only: the full curve and the chosen peak position
        ac_out.append({"ac": ac, "lo": lo, "hi": hi, "lag": lag})
    if _sine_out is not None:
        if lag is not None:
            t = np.arange(len(u)) / fps
            f0 = fps / lag
            sn = np.sin(2.0 * np.pi * f0 * t)
            cs = np.cos(2.0 * np.pi * f0 * t)
            ss_sn = np.dot(sn, sn)
            ss_cs = np.dot(cs, cs)
            if ss_sn > 1e-9 and ss_cs > 1e-9:
                r2 = float(np.clip(
                    (np.dot(u, sn) ** 2 / ss_sn + np.dot(u, cs) ** 2 / ss_cs)
                    / max(np.dot(u, u), 1e-9),
                    0.0, 1.0))
            else:
                r2 = 0.0
        else:
            r2 = 0.0
        _sine_out.append(r2)
    if lag is None:
        return 0.0
    return float(props["peak_heights"].max())


def roi_size(gy, gx, frac, aspect=0.0):
    """Size (height, width) of the automatic region, in cells.

    aspect 0 inherits the video ratio (frac of height and frac of width). With aspect > 0
    (width/height, 1 = square, 2 = twice as wide) the region has the same area but that
    ratio, clamped to fit within the frame."""
    if not aspect or aspect <= 0:
        return max(2, int(round(gy * frac))), max(2, int(round(gx * frac)))
    area = gy * gx * frac * frac
    rh = np.sqrt(area / aspect)
    rw = rh * aspect
    if rw > gx:
        rw, rh = gx, area / gx
    if rh > gy:
        rh, rw = gy, area / gy
    return max(2, min(gy, int(round(rh)))), max(2, min(gx, int(round(rw))))


def global_axis(dx, dy, mag):
    """PCA over all flow to estimate the dominant motion direction of the clip."""
    w = mag.astype(np.float64) ** 2
    mx, my = dx.astype(np.float64), dy.astype(np.float64)
    sxx = (w * mx * mx).sum(); syy = (w * my * my).sum(); sxy = (w * mx * my).sum()
    if sxx + syy < 1e-9:
        return None
    _, vecs = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]))
    return (float(vecs[0, 1]), float(vecs[1, 1]))


def _roi_axis(dx, dy, mag, s, e, cy, cx, rh, rw):
    """PCA axis for a specific ROI window slice."""
    sl = (slice(s, e), slice(cy, cy + rh), slice(cx, cx + rw))
    w = mag[sl].astype(np.float64) ** 2
    mx, my = dx[sl].astype(np.float64), dy[sl].astype(np.float64)
    sxx = (w * mx * mx).sum(); syy = (w * my * my).sum(); sxy = (w * mx * my).sum()
    if sxx + syy < 1e-9:
        return None
    _, vecs = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]))
    return (float(vecs[0, 1]), float(vecs[1, 1]))


def choose_rois(dx, dy, mag, bounds, fps, a, dbg=None, chap_axis=None):
    """Picks the block of cells with the most oscillatory motion, per time window.

    Scores each candidate region by a combination of mean magnitude and
    periodicity (autocorrelation peak strength), so regions with rhythmic
    back-and-forth motion score higher than equally bright but random noise.

    Extra stability controls (all default to 0 = disabled):
      roi_dist_weight  — reduces candidate score by distance from the current region,
                         preventing jumps to a distant area when scores are similar.
      roi_calm         — vetoes any switch when the window's mean motion is below this
                         fraction of the chapter average (keeps the region during pauses).
      roi_period_floor — vetoes any switch when the best candidate's periodicity is below
                         this absolute threshold (requires the new region to be rhythmic).
    """
    from scipy.signal import convolve2d
    T, gy, gx = mag.shape
    wl = max(1, int(a.roi_window * fps))
    windows = split_windows(bounds, wl)
    rois = []
    if a.region:
        # fixed region given by the user, as fractions of the frame
        x0, y0, x1, y1 = (float(v) for v in a.region.split(":"))
        cx0, cx1 = int(np.floor(x0 * gx)), int(np.ceil(x1 * gx))
        cy0, cy1 = int(np.floor(y0 * gy)), int(np.ceil(y1 * gy))
        cx0, cy0 = min(max(cx0, 0), gx - 1), min(max(cy0, 0), gy - 1)
        rw = max(1, min(cx1, gx) - cx0)
        rh = max(1, min(cy1, gy) - cy0)
        rois = [(cy0, cx0)] * len(windows)
        if dbg is not None:
            for k, (s, e, _) in enumerate(windows):
                dbg.append({"window": k, "start": s, "end": e, "fixed": True, "cands": [],
                            "E": mag[s:e].astype(np.float32).mean(axis=0),
                            "prev": None, "prev_score": 0.0, "threshold": 0.0, "now": None,
                            "best": (cy0, cx0), "best_score": 0.0, "switched": False,
                            "chosen": (cy0, cx0),
                            "chosen_info": {"mag": 0.0, "period": 0.0, "score": 0.0}})
        return windows, rois, rh, rw
    rh, rw = roi_size(gy, gx, a.roi, getattr(a, "roi_aspect", 0.0))
    kernel = np.ones((rh, rw))
    roi_dist_weight = getattr(a, "roi_dist_weight", 0.0)
    roi_calm = getattr(a, "roi_calm", 0.0)
    roi_period_floor = getattr(a, "roi_period_floor", 0.0)
    roi_sine_weight = getattr(a, "roi_sine_weight", 0.0)
    roi_chapter_weight = getattr(a, "roi_chapter_weight", 0.0)
    max_dist = float(np.sqrt(gy ** 2 + gx ** 2)) if (roi_dist_weight > 0 or roi_chapter_weight > 0) else 1.0
    chapter_mag = float(mag.mean()) if roi_calm > 0 else 1.0
    # chapter anchor: top-left corner of the highest-magnitude rh×rw block
    # averaged over all frames — a stable gravity centre independent of window history
    if roi_chapter_weight > 0:
        chap_avg = mag.mean(axis=0).astype(np.float32)
        S_chap = convolve2d(chap_avg, kernel, mode="valid")
        chapter_anchor = np.unravel_index(np.argmax(S_chap), S_chap.shape)
    else:
        chapter_anchor = None
    cur = None
    cur_score = 0.0
    for wi, (s, e, _) in enumerate(windows):
        E = mag[s:e].astype(np.float32).mean(axis=0)
        S_mag = convolve2d(E, kernel, mode="valid")
        # normalise magnitude map to [0, 1] so it mixes with the periodicity score
        S_mag_norm = S_mag / (S_mag.max() + 1e-9)
        # evaluate periodicity for the top-N magnitude candidates to avoid
        # computing autocorrelation for every cell in the grid
        n_cand = min(getattr(a, 'candidates', 6), S_mag_norm.size)
        flat = S_mag_norm.ravel()
        cand_idx = np.argpartition(flat, -n_cand)[-n_cand:]
        scores = {}
        period_data = {}
        info = []
        # always include the current region as a candidate so it can defend its score
        # via hysteresis even if it dropped out of the top-N magnitude candidates
        extra_idxs = list(cand_idx)
        if cur is not None:
            cur_fi = int(cur[0]) * S_mag_norm.shape[1] + int(cur[1])
            if cur_fi not in extra_idxs and 0 <= cur[0] < S_mag_norm.shape[0] and 0 <= cur[1] < S_mag_norm.shape[1]:
                extra_idxs.append(cur_fi)
        # calm factor: scale all candidate scores by relative window motion.
        # In quiet windows every candidate scores lower, so the stored score wins
        # via hysteresis without a hard veto.
        calm_factor = (min(1.0, float(mag[s:e].mean()) / (chapter_mag * roi_calm + 1e-9))
                       if roi_calm > 0 else 1.0)
        for fi in extra_idxs:
            cy, cx = np.unravel_index(fi, S_mag_norm.shape)
            acs = [] if dbg is not None else None
            sine_buf = [] if roi_sine_weight > 0 else None
            p = periodicity_score(dx[s:e], dy[s:e], mag[s:e], cy, cx, rh, rw, fps, a, acs, sine_buf)
            sine = sine_buf[0] if sine_buf else 0.0
            base = a.period_weight * p + (1.0 - a.period_weight) * float(S_mag_norm[cy, cx])
            # period floor: soft ramp — candidates below the floor score proportionally less
            if roi_period_floor > 0:
                base *= min(1.0, p / (roi_period_floor + 1e-9))
            # sinusoidality: scale score by how closely the motion resembles a pure sine
            if roi_sine_weight > 0:
                base *= (1.0 - roi_sine_weight + roi_sine_weight * sine)
            # chapter gravity: pull toward the chapter's most active region
            # baked into scores (not in eff) because the anchor is a fixed chapter property
            if roi_chapter_weight > 0 and chapter_anchor is not None:
                d_c = np.sqrt((cy - chapter_anchor[0]) ** 2 + (cx - chapter_anchor[1]) ** 2) / max_dist
                base *= max(0.0, 1.0 - roi_chapter_weight * d_c)
            # calm factor applied last so it scales the fully-combined score
            base *= calm_factor
            scores[(cy, cx)] = base  # raw quality score — distance kept out for hysteresis tracking
            period_data[(cy, cx)] = p
            if dbg is not None:
                # effective score = what the program uses to rank candidates (includes distance)
                eff = base
                if roi_dist_weight > 0 and cur is not None:
                    d = np.sqrt((cy - cur[0]) ** 2 + (cx - cur[1]) ** 2) / max_dist
                    eff = base * max(0.0, 1.0 - roi_dist_weight * d)
                entry = {"i": len(info), "y": int(cy), "x": int(cx),
                         "mag": float(S_mag_norm[cy, cx]), "period": float(p),
                         "score": float(eff),
                         "ac": acs[0] if acs else None}
                if roi_sine_weight > 0:
                    entry["sine"] = float(sine)
                info.append(entry)
        # Distance is applied when picking the winner, not baked into scores.
        # This keeps inspector scores as pure quality values while still penalising
        # far jumps: a distant candidate must beat the threshold by more.
        if roi_dist_weight > 0 and cur is not None:
            def _eff(key, _c=cur, _md=max_dist, _dw=roi_dist_weight, _s=scores):
                cy, cx = key
                d = np.sqrt((cy - _c[0]) ** 2 + (cx - _c[1]) ** 2) / _md
                return _s[key] * max(0.0, 1.0 - _dw * d)
            best = max(scores, key=_eff)
            best_eff = _eff(best)
        else:
            best = max(scores, key=scores.__getitem__)
            best_eff = scores[best]
        best_score = scores[best]  # raw quality score stored for hysteresis next window
        prev_cur, prev_score = cur, cur_score
        roi_score_min = getattr(a, "roi_score_min", 0.0)
        switched = cur is None or best_eff > a.switch * cur_score
        if switched and cur is not None and roi_score_min > 0 and best_eff < roi_score_min:
            switched = False
        axis_lock = getattr(a, "axis_lock", 0.0)
        if switched and cur is not None and chap_axis is not None and axis_lock > 0.1:
            cand_ax = _roi_axis(dx, dy, mag, s, e, best[0], best[1], rh, rw)
            if cand_ax is not None:
                cos_a = abs(cand_ax[0] * chap_axis[0] + cand_ax[1] * chap_axis[1])
                if cos_a < np.sin(np.radians(axis_lock)):
                    switched = False
        if switched:
            cur = best
            cur_score = best_score
        rois.append((int(cur[0]), int(cur[1])))
        if dbg is not None:
            by_pos = {(c["y"], c["x"]): c for c in info}
            best_info = by_pos[(int(best[0]), int(best[1]))]
            now_info = None
            if prev_cur is not None:
                key = (int(prev_cur[0]), int(prev_cur[1]))
                now_info = by_pos.get(key)
                if now_info is None:
                    # the previous region is no longer among the top candidates: score it separately
                    acs = []
                    pp = periodicity_score(dx[s:e], dy[s:e], mag[s:e], key[0], key[1], rh, rw, fps, a, acs)
                    mm = float(S_mag_norm[key])
                    now_info = {"i": len(info), "y": key[0], "x": key[1], "mag": mm,
                                "period": float(pp),
                                "score": a.period_weight * float(pp) + (1.0 - a.period_weight) * mm,
                                "ac": acs[0] if acs else None, "extra": True}
                    info.append(now_info)
            chosen = best_info if switched else now_info

            def lean(c):
                return None if c is None else {k: x for k, x in c.items() if k != "ac"}

            dbg.append({"window": wi, "start": s, "end": e, "fixed": False, "cands": info,
                        "E": E, "prev": None if prev_cur is None else (int(prev_cur[0]), int(prev_cur[1])),
                        "prev_score": float(prev_score), "threshold": float(a.switch * prev_score),
                        "now": lean(now_info), "best": (int(best[0]), int(best[1])),
                        "best_score": float(best_score), "switched": bool(switched),
                        "chosen": (int(cur[0]), int(cur[1])), "chosen_info": lean(chosen)})
    return windows, rois, rh, rw


# Screen direction (x right, y down) that corresponds to position 100.
# "chapter" computes it from the chapter's own motion (see chapter_axis), "auto" is just
# continuity with the previous window (old behaviour). Neither has a fixed direction.
AXIS_REFS = {"chapter": None, "down": (0.0, 1.0), "up": (0.0, -1.0), "right": (1.0, 0.0),
             "left": (-1.0, 0.0), "auto": None, "audio": None}


def axis_vec(mode):
    """Reference vector for an axis-ref: a name from AXIS_REFS, or an angle in screen degrees
    (0 = right, 90 = down, 180 = left, 270 = up). None for chapter/auto/invalid."""
    if mode in AXIS_REFS:
        return AXIS_REFS[mode]
    try:
        r = np.radians(float(mode))
    except (TypeError, ValueError):
        return None
    return float(np.cos(r)), float(np.sin(r))


def chapter_axis(dx, dy, mag, windows, rois, rh, rw, fps=None, a=None):
    """Dominant axis of the whole chapter, with a stable conventional direction. None if no motion.

    Each window votes with its own axis (normalised covariance, so a strong window does not drown
    weak ones), weighted by periodicity: an object that merely passes or drifts (a distractor
    during a pause) is barely periodic and weighs little; rhythmic back-and-forth weighs a lot.
    The direction is whichever points upward, or leftward if the axis is nearly horizontal.
    It is just a stable convention: if the video goes the other way, the chapter's invert flag flips it.
    """
    sxx = syy = sxy = 0.0
    for (s, e, _), (y0, x0) in zip(windows, rois):
        sl = (slice(s, e), slice(y0, y0 + rh), slice(x0, x0 + rw))
        mx = dx[sl].astype(np.float64)
        my = dy[sl].astype(np.float64)
        w = mag[sl].astype(np.float64) ** 2
        cxx, cyy, cxy = (w * mx * mx).sum(), (w * my * my).sum(), (w * mx * my).sum()
        tr = cxx + cyy
        if tr < 1e-12:
            continue
        wt = 1.0
        if a is not None and fps:
            wt = max(float(periodicity_score(dx[s:e], dy[s:e], mag[s:e], y0, x0, rh, rw, fps, a)), 0.02) ** 2
        sxx += wt * cxx / tr
        syy += wt * cyy / tr
        sxy += wt * cxy / tr
    if sxx + syy < 1e-12:
        return None
    _, vecs = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]))
    ux, uy = float(vecs[0, 1]), float(vecs[1, 1])
    if (uy >= 0) if abs(uy) >= 0.3 else (ux >= 0):
        ux, uy = -ux, -uy
    return ux, uy


def audio_axis(dx, dy, mag, windows, rois, rh, rw, cref, energy, fps, a):
    """Resolve the sign of cref (see chapter_axis) from audio loudness: --axis-ref audio.

    Projects motion onto the fixed cref (one sign-consistent axis for the whole chapter, unlike
    each window's own PCA axis) to get a scalar series whose zero-crossings are the chapter's
    real turning points, and splits it into alternating half-stroke segments. The "plap" sound
    normally happens at full insertion, so whichever of the two groups is consistently louder
    becomes the +100 direction. Returns (sign, info): sign is 1 or -1 to apply to cref; info is
    always populated (for GUI/debug display) and sign stays 1 (unchanged, falls back to the
    chapter convention) whenever the result isn't confident.
    """
    margin = getattr(a, "audio_margin", 1.15)
    min_seg = int(getattr(a, "audio_min_segments", 3))
    if cref is None:
        return 1, {"ok": False, "reason": "no chapter axis"}
    if energy is None:
        return 1, {"ok": False, "reason": "no audio track"}
    T = len(mag)
    ux, uy = cref
    eps = (a.noise ** 2) * rh * rw
    v_raw = np.zeros(T)
    for (s, e, _), (y0, x0) in zip(windows, rois):
        sl = (slice(s, e), slice(y0, y0 + rh), slice(x0, x0 + rw))
        mx = dx[sl].astype(np.float64)
        my = dy[sl].astype(np.float64)
        w = mag[sl].astype(np.float64) ** 2
        u = mx * ux + my * uy
        v_raw[s:e] = (w * u).sum(axis=(1, 2)) / (w.sum(axis=(1, 2)) + eps)
    n = min(T, len(energy))
    if n < 2:
        return 1, {"ok": False, "reason": "too short"}
    v_raw, en = v_raw[:n], energy[:n]
    signs = np.sign(v_raw)
    signs[signs == 0] = 1
    bounds = [0] + (np.flatnonzero(np.diff(signs) != 0) + 1).tolist() + [n]
    segments = []
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        if s1 - s0 < 2:
            continue
        segments.append((int(s0), int(s1), int(signs[s0]), float(np.mean(en[s0:s1]))))
    pos = [e for *_, sg, e in segments if sg > 0]
    neg = [e for *_, sg, e in segments if sg < 0]
    info = {"segments": segments, "n_pos": len(pos), "n_neg": len(neg)}
    if len(pos) < min_seg or len(neg) < min_seg:
        info.update(ok=False, reason=f"too few segments ({len(pos)} vs {len(neg)}, need {min_seg})")
        return 1, info
    e_pos, e_neg = float(np.median(pos)), float(np.median(neg))
    info.update(e_pos=e_pos, e_neg=e_neg)
    if e_pos <= 0 or e_neg <= 0:
        info.update(ok=False, reason="silent segments")
        return 1, info
    ratio = max(e_pos, e_neg) / min(e_pos, e_neg)
    info["ratio"] = ratio
    if ratio < margin:
        info.update(ok=False, reason=f"ratio {ratio:.2f} < margin {margin:.2f}")
        return 1, info
    sign = 1 if e_pos > e_neg else -1
    info.update(ok=True, chosen_sign=sign)
    return sign, info
