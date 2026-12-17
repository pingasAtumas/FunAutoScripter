"""Per-frame optical flow step: a mechanical transcription (not a new algorithm) of
src.flow._extract_loop's per-iteration body, exposed as push(frame) -> (dx, dy, mag) | None
instead of a whole-file read loop -- only because _extract_loop has no reusable single-step
entry point to call into directly. Same cv2.calcOpticalFlowFarneback parameters, same cell
aggregation formula. Nothing here is imported by, or changes, src/flow.py itself.
"""
import cv2
import numpy as np


class FlowStep:
    def __init__(self, cell=12):
        self.cell = cell
        self.prev = None

    def push(self, gray):
        """gray: 2D uint8 array, dimensions already multiples of `cell`. Returns (dx, dy, mag)
        per-cell arrays of shape (gy, gx), or None on the first frame (no flow yet -- same as
        the offline loop's all-zero first frame; the caller just skips this tick)."""
        h, w = gray.shape
        gy, gx = h // self.cell, w // self.cell
        if self.prev is None:
            self.prev = gray
            return None
        fl = cv2.calcOpticalFlowFarneback(self.prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        cells = fl.reshape(gy, self.cell, gx, self.cell, 2).mean(axis=(1, 3))
        mag = np.sqrt((fl ** 2).sum(axis=2)).reshape(gy, self.cell, gx, self.cell).mean(axis=(1, 3))
        self.prev = gray
        return cells[..., 0].astype(np.float16), cells[..., 1].astype(np.float16), mag.astype(np.float16)

    def reset(self):
        self.prev = None
