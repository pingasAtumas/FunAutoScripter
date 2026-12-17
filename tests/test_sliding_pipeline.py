"""Manual check for src/realtime/pipeline.py's sliding-window design (no test framework in this
repo -- see Testing in CLAUDE.md). Run with:

    nix-shell --run "python tests/test_sliding_pipeline.py"

Validates that re-running the *unmodified* src.signal.compute() on a trailing sliding buffer of
the last buffer_s seconds (SlidingWindowEngine's approach) produces a position curve that
tracks the one-shot offline sig.compute() call over the whole clip reasonably closely, away
from the buffer-length startup transient. Exact match is not expected even away from the
startup transient: the sliding buffer's own windowing (choose_rois' window boundaries,
normalise's hop centers) is anchored to the buffer's own start, which moves every frame, while
the offline one-shot anchors everything to the clip's actual start -- same function, different
window phase. This checks overall correlation/shape, not byte-identity, and separately times
how long each sig.compute() call takes against the buffer, which is the real-time path's
dominant per-tick cost.
"""
import math
import os
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import flow as fl
from src import signal as sig
from src.pipeline import build_parser

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def make_synthetic_video(path, seconds=20.0, fps=30, freq_hz=1.2, amp_px=40, size=(320, 240)):
    w, h = size
    cy = h // 2
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(0)
    n = int(seconds * fps)
    for i in range(n):
        frame = rng.integers(0, 40, (h, w, 3), dtype=np.uint8)
        t = i / fps
        y = int(cy + amp_px * math.sin(2 * math.pi * freq_hz * t))
        cv2.rectangle(frame, (w // 2 - 30, y - 30), (w // 2 + 30, y + 30), (220, 200, 180), -1)
        cv2.rectangle(frame, (w // 2 - 30, y - 30), (w // 2 + 30, y + 30), (60, 60, 60), 2)
        writer.write(frame)
    writer.release()


def build_args(video, out):
    a = build_parser().parse_args([video])
    a.output = out
    a.fps = 30
    a.width = 192
    a.cell = 12
    a.region = "0.25:0.15:0.75:0.85"
    return a


def main():
    tmp = tempfile.mkdtemp(prefix="funautoscripter_rt_test_")
    video = os.path.join(tmp, "synth.mp4")
    make_synthetic_video(video)
    a = build_args(video, os.path.join(tmp, "synth.funscript"))
    fps = a.fps
    buffer_s = 12.0

    dx, dy, mag = fl.load_or_extract(a)
    r_offline = sig.compute(a, dx, dy, mag)
    pos_offline = r_offline["pos"]

    maxlen = int(buffer_s * fps)
    from collections import deque
    dx_buf, dy_buf, mag_buf = deque(maxlen=maxlen), deque(maxlen=maxlen), deque(maxlen=maxlen)
    pos_live = np.full(len(mag), np.nan)
    min_frames = max(16, int(0.5 * fps))
    compute_times_ms = []
    for i in range(len(mag)):
        dx_buf.append(dx[i])
        dy_buf.append(dy[i])
        mag_buf.append(mag[i])
        if len(mag_buf) < min_frames:
            continue
        t0 = time.perf_counter()
        r = sig.compute(a, np.array(dx_buf), np.array(dy_buf), np.array(mag_buf))
        compute_times_ms.append((time.perf_counter() - t0) * 1000.0)
        p = r["pos"]
        pos_live[i] = p[-1] if len(p) else 50.0

    startup = int(buffer_s * fps)
    valid = ~np.isnan(pos_live[startup:])
    a_off, a_live = pos_offline[startup:][valid], pos_live[startup:][valid]
    corr = float(np.corrcoef(a_off, a_live)[0, 1]) if valid.sum() > 10 else -1.0
    print(f"sliding-window vs one-shot correlation (past startup transient): {corr:.3f}")
    check("sliding-window position tracks the one-shot offline result (corr >= 0.8)", corr >= 0.8)

    avg_ms = sum(compute_times_ms) / len(compute_times_ms) if compute_times_ms else -1.0
    p95_ms = float(np.percentile(compute_times_ms, 95)) if compute_times_ms else -1.0
    frame_budget_ms = 1000.0 / fps
    print(f"sig.compute() over the buffer: avg {avg_ms:.2f} ms, p95 {p95_ms:.2f} ms "
          f"(frame budget at {fps} fps: {frame_budget_ms:.1f} ms)")
    check(f"sig.compute() p95 fits the {fps} fps frame budget", p95_ms < frame_budget_ms)

    r_offline_2 = sig.compute(a, dx, dy, mag)
    check("offline sig.compute() is unaffected: deterministic, re-run matches",
          np.allclose(r_offline_2["pos"], pos_offline))

    if failures:
        print(f"\n{len(failures)} check(s) failed: {failures}")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
