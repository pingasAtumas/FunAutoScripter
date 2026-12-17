"""Manual check that SlidingWindowEngine picks up live Settings-window changes while running,
instead of freezing them at whatever they were when Start was clicked (no test framework in
this repo -- see Testing in CLAUDE.md). Run with:

    nix-shell --run "python tests/test_live_settings_sync.py"

Confirmed bug this guards against: an earlier version took a one-time copy.copy() of the GUI's
self.a at construction. Toggling a slider (confirmed via "invert") after clicking Start changed
the GUI's own overlay (which reads self.a.invert directly, live) but never touched the actual
computed signal, which kept using whatever the setting was at Start -- display and output
silently disagreeing. Fixed by having SlidingWindowEngine take a fresh copy.copy() of the live
GUI object every processed frame instead of once at construction.
"""
import math
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pipeline import build_parser
from src.realtime.pipeline import SlidingWindowEngine

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def make_synthetic_video(path, seconds=8.0, fps=30, freq_hz=1.2, amp_px=30, size=(256, 192)):
    w, h = size
    cy = h // 2
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(0)
    n = int(seconds * fps)
    for i in range(n):
        frame = rng.integers(0, 40, (h, w, 3), dtype=np.uint8)
        t = i / fps
        y = int(cy + amp_px * math.sin(2 * math.pi * freq_hz * t))
        cv2.rectangle(frame, (w // 2 - 20, y - 20), (w // 2 + 20, y + 20), (220, 200, 180), -1)
        writer.write(frame)
    writer.release()


class FrameFeedSource:
    """Feeds pre-decoded video frames one at a time, like ScreenSource.read()."""
    def __init__(self, frames, fps):
        self.frames, self.fps, self.i = frames, fps, 0

    def read(self):
        if self.i >= len(self.frames):
            return None
        f = self.frames[self.i]
        self.i += 1
        return f, self.i / self.fps

    def close(self):
        pass


def main():
    tmp = tempfile.mkdtemp(prefix="funautoscripter_live_sync_test_")
    video = os.path.join(tmp, "s.mp4")
    fps = 30
    make_synthetic_video(video, fps=fps)
    gui_a = build_parser().parse_args([video])
    gui_a.output = os.path.join(tmp, "s.funscript")
    gui_a.width = 192
    gui_a.cell = 12
    gui_a.invert = False

    cap = cv2.VideoCapture(video)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    source = FrameFeedSource(frames, fps)
    # a is gui_a itself, by reference -- exactly how start_realtime() calls this in the GUI.
    engine = SlidingWindowEngine(source, gui_a, output=None, buffer_s=4.0, fps=fps)

    for _ in range(100):  # past the minimum-history guard, into a real result
        got = source.read()
        if got is None:
            break
        frame, ts = got
        engine.latest_frame, engine.latest_frame_ts = frame, ts
        engine._process(frame, ts)

    check("engine produced a result before the live-toggle check", engine.latest_result is not None)
    pos_before = engine.latest_pos

    # The actual bug: mutate the SAME object the GUI's invert checkbox mutates, without
    # recreating the engine -- exactly what toggling the checkbox while Live Processing runs
    # does. One more frame, nothing else changed.
    gui_a.invert = True
    frame, ts = source.read()
    engine.latest_frame, engine.latest_frame_ts = frame, ts
    engine._process(frame, ts)
    pos_after = engine.latest_pos

    expected = 100.0 - pos_before
    print(f"invert=False -> {pos_before:.2f}; invert=True (next frame) -> {pos_after:.2f}; "
          f"expected ~{expected:.2f}")
    check("toggling invert on the live object changes the computed signal on the next frame "
          "(not frozen at whatever it was when the engine was created)",
          abs(pos_after - pos_before) > 5.0)
    check("the change actually matches an inversion (100 - pos), not just drift",
          abs(pos_after - expected) < 15.0)

    if failures:
        print(f"\n{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
