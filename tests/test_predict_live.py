"""Manual check for src/realtime/predict.py against the *real* pipeline, not an idealized sine
(no test framework in this repo -- see Testing in CLAUDE.md). Run with:

    nix-shell --run "python tests/test_predict_live.py"

tests/test_predict.py already validates blend_predict()'s math on a synthetic, noise-free sine
array. This goes one level further: a synthetic video is run once through the real offline
pipeline (full future information available) to get ground truth, and separately through the
same sliding-buffer simulation tests/test_sliding_pipeline.py uses -- but now at every tick also
computing the periodicity ingredients (src.roi.periodicity_score, exactly as
SlidingWindowEngine._process() does) and calling predict.blend_predict() with a realistic lead
time. For each tick, both the predicted value and the raw (unpredicted) live value are compared
against the offline ground truth sampled lead_s seconds *ahead* of that tick -- the actual real
future value, known only because this is a synthetic test with the whole clip available. This
checks whether prediction helps on a real (noisy, flow-derived) signal, not just a clean sine.
"""
import math
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import flow as fl
from src import roi
from src import signal as sig
from src.pipeline import build_parser
from src.realtime import predict

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def make_synthetic_video(path, seconds=24.0, fps=30, freq_hz=1.2, amp_px=40, size=(320, 240)):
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
    a.region = "0.25:0.15:0.75:0.85"  # fixed region -- deterministic, same as test_sliding_pipeline.py
    return a


def main():
    tmp = tempfile.mkdtemp(prefix="funautoscripter_predict_live_test_")
    video = os.path.join(tmp, "synth.mp4")
    make_synthetic_video(video)
    a = build_args(video, os.path.join(tmp, "synth.funscript"))
    fps = a.fps
    buffer_s = 12.0
    lead_s = 0.08  # ~80ms, within the measured 10-60ms typical / occasional spike range

    dx, dy, mag = fl.load_or_extract(a)
    r_offline = sig.compute(a, dx, dy, mag)
    pos_offline = r_offline["pos"]  # ground truth: the real future, known only in this test

    maxlen = int(buffer_s * fps)
    from collections import deque
    dx_buf, dy_buf, mag_buf = deque(maxlen=maxlen), deque(maxlen=maxlen), deque(maxlen=maxlen)
    min_frames = max(16, int(0.5 * fps))

    errs_raw, errs_pred = [], []
    lead_frames = int(round(lead_s * fps))

    for i in range(len(mag)):
        dx_buf.append(dx[i])
        dy_buf.append(dy[i])
        mag_buf.append(mag[i])
        if len(mag_buf) < min_frames:
            continue
        if i + lead_frames >= len(pos_offline):
            break  # no ground truth that far ahead near the clip's own end
        dx_arr, dy_arr, mag_arr = np.array(dx_buf), np.array(dy_buf), np.array(mag_buf)
        dbg = []
        r = sig.compute(a, dx_arr, dy_arr, mag_arr, dbg, a2=sig.build_a2(a))
        pos_arr = r["pos"]
        if not len(pos_arr):
            continue
        raw_now = float(pos_arr[-1])

        rois = r["rois"]
        rh, rw = r["grid"]
        if not rois:
            continue
        y0, x0 = rois[-1]
        ac_out, sine_out = [], []
        confidence = roi.periodicity_score(dx_arr, dy_arr, mag_arr, y0, x0, rh, rw, fps, a, ac_out, sine_out)
        lag = ac_out[0]["lag"] if ac_out and ac_out[0]["lag"] else None
        freq_hz = (fps / lag) if lag else 0.0

        predicted = predict.blend_predict(pos_arr, fps, freq_hz, confidence, lead_s,
                                          max_lead_s=0.2, conf_power=2.0, lin_window_s=0.3, sine_cycles=3.0)

        truth_future = float(pos_offline[i + lead_frames])
        errs_raw.append(abs(raw_now - truth_future))
        errs_pred.append(abs(predicted - truth_future))

    n_ticks = len(errs_raw)
    check("collected a meaningful number of live ticks", n_ticks > 100)

    # Startup transient: both the sliding buffer and the periodicity estimate need some real
    # history before they're representative -- same caveat test_sliding_pipeline.py documents.
    startup = int(buffer_s * fps)
    raw_tail = np.array(errs_raw[startup:]) if n_ticks > startup else np.array(errs_raw)
    pred_tail = np.array(errs_pred[startup:]) if n_ticks > startup else np.array(errs_pred)

    mae_raw, mae_pred = raw_tail.mean(), pred_tail.mean()
    print(f"mean |error| vs offline ground truth {lead_s*1000:.0f}ms ahead, past startup transient "
          f"({len(raw_tail)} ticks):")
    print(f"  no prediction (raw 'now'): {mae_raw:.2f}")
    print(f"  with prediction:           {mae_pred:.2f}")
    check("prediction reduces mean error vs. the real future value, on the actual pipeline "
          "(not just an idealized sine)", mae_pred < mae_raw)

    if failures:
        print(f"\n{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
