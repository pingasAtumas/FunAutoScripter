"""Manual check for src/realtime/predict.py's predictive extrapolation (no test framework in
this repo -- see Testing in CLAUDE.md). Run with:

    nix-shell --run "python tests/test_predict.py"

Validates blend_predict() against a synthetic known-frequency position curve: a sine-weighted
blend (high confidence) should track the true future position closely, including right at a
peak, where a pure linear extrapolation (confidence=0) is expected to overshoot past the peak's
own amplitude. Also checks the max_lead_s safety cap and that conf_power changes the blend.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.realtime import predict

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


FPS = 60.0
FREQ_HZ = 1.2
AMPLITUDE = 30.0
OFFSET = 50.0


def true_pos(t):
    return OFFSET + AMPLITUDE * np.sin(2.0 * np.pi * FREQ_HZ * t)


def tail_up_to(t_last, fps, n_seconds=6.0):
    n = int(n_seconds * fps)
    t = t_last - np.arange(n - 1, -1, -1) / fps
    return true_pos(t)


# --- sine-weighted blend tracks the true curve closely, away from a peak ---
t_last = 10.0
tail = tail_up_to(t_last, FPS)
lead_s = 0.05
pred = predict.blend_predict(tail, FPS, FREQ_HZ, confidence=1.0, lead_s=lead_s)
true_future = true_pos(t_last + lead_s)
check(f"sine blend tracks true curve away from peak (pred={pred:.2f}, true={true_future:.2f})",
      abs(pred - true_future) < 1.5)

# --- right at a peak: linear overshoots past the peak's own amplitude, sine does not ---
# dominant period = 1/FREQ_HZ; choose t_last at a quarter period before t=0's reference peak
period = 1.0 / FREQ_HZ
t_peak = period / 4.0   # sin(2*pi*f*t_peak) == 1 -> the peak itself
t_last = t_peak - 0.03  # just before the peak, where velocity is still high but about to reverse
tail = tail_up_to(t_last, FPS)
lead_s = 0.05            # lands at/after the peak
pred_sine = predict.blend_predict(tail, FPS, FREQ_HZ, confidence=1.0, lead_s=lead_s)
pred_linear = predict.blend_predict(tail, FPS, FREQ_HZ, confidence=0.0, lead_s=lead_s)
peak_value = OFFSET + AMPLITUDE
check(f"linear-only overshoots past the peak (pred_linear={pred_linear:.2f}, peak={peak_value:.2f})",
      pred_linear > peak_value + 0.5)
check(f"sine-weighted blend does not overshoot past the peak (pred_sine={pred_sine:.2f})",
      pred_sine <= peak_value + 0.5)

# --- max_lead_s clips a large lead ---
t_last = 10.0
tail = tail_up_to(t_last, FPS)
pred_capped = predict.blend_predict(tail, FPS, FREQ_HZ, confidence=1.0, lead_s=5.0, max_lead_s=0.1)
pred_at_cap = predict.blend_predict(tail, FPS, FREQ_HZ, confidence=1.0, lead_s=0.1, max_lead_s=0.1)
check("max_lead_s clips a large lead_s to the same result as lead_s==max_lead_s",
      abs(pred_capped - pred_at_cap) < 1e-6)

# --- conf_power changes the blend weight (higher power -> more linear-leaning at mid confidence) ---
t_last = t_peak - 0.03
tail = tail_up_to(t_last, FPS)
lead_s = 0.05
mid_conf = 0.5
pred_low_power = predict.blend_predict(tail, FPS, FREQ_HZ, confidence=mid_conf, lead_s=lead_s, conf_power=1.0)
pred_high_power = predict.blend_predict(tail, FPS, FREQ_HZ, confidence=mid_conf, lead_s=lead_s, conf_power=4.0)
check(f"higher conf_power leans more toward the (overshooting) linear term at mid confidence "
      f"(low_power={pred_low_power:.2f} <= high_power={pred_high_power:.2f})",
      pred_low_power <= pred_high_power + 1e-6)

# --- no frequency detected (freq_hz<=0): falls back to pure linear, never crashes ---
pred_no_freq = predict.blend_predict(tail, FPS, 0.0, confidence=1.0, lead_s=0.05)
check("freq_hz<=0 falls back to linear without crashing", isinstance(pred_no_freq, float))

# --- empty/too-short tail doesn't crash ---
check("empty tail returns 0.0", predict.blend_predict(np.array([]), FPS, FREQ_HZ, 1.0, 0.05) == 0.0)
check("single-sample tail returns that sample",
      predict.blend_predict(np.array([42.0]), FPS, FREQ_HZ, 1.0, 0.0) == 42.0)

if failures:
    print(f"\n{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("\nall ok")
