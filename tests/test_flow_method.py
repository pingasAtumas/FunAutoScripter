"""Manual check for src/flow.py's --flow-method option (no test framework in this repo -- see
Testing in CLAUDE.md). Run with:

    nix-shell --run "python tests/test_flow_method.py"

Covers the pure-logic pieces without ffmpeg: cache_key only changes for non-default flow_method/
flow_winsize/flow_dis_preset (so existing caches stay valid), and _calc_flow dispatches to
Farneback/DIS (with a configurable window size / preset) and produces a correctly-shaped flow
field for both, on CPU and (if available) OpenCL.
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import flow as fl

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


_fake_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
_fake_video.write(b"\0" * 1024)
_fake_video.close()


def base_args(**over):
    a = argparse.Namespace(video=_fake_video.name, width=192, cell=12, fps=30, crop="none", zoom=None,
                            start=0.0, duration=0.0)
    for k, v in over.items():
        setattr(a, k, v)
    return a


# --- cache_key: default flow_method matches the key from before this option existed ---
k_default = fl.cache_key(base_args(), 1920, 1080)
k_explicit_default = fl.cache_key(base_args(flow_method="farneback"), 1920, 1080)
k_dis = fl.cache_key(base_args(flow_method="dis"), 1920, 1080)
check("default flow_method (no attribute) == explicit 'farneback' key", k_default == k_explicit_default)
check("'dis' produces a different cache key (invalidates cache)", k_dis != k_default)
check("'farneback' key has no flow_method field (old caches stay valid)", "flow_method" not in k_default)

k_winsize_default = fl.cache_key(base_args(flow_winsize=15), 1920, 1080)
k_winsize_changed = fl.cache_key(base_args(flow_winsize=21), 1920, 1080)
check("default flow_winsize == no-attribute key", k_winsize_default == k_default)
check("non-default flow_winsize changes the key", k_winsize_changed != k_default)
check("flow_winsize set while using 'dis' is ignored (doesn't affect DIS)",
      fl.cache_key(base_args(flow_method="dis", flow_winsize=21), 1920, 1080) == k_dis)

k_preset_default = fl.cache_key(base_args(flow_method="dis", flow_dis_preset="fast"), 1920, 1080)
k_preset_changed = fl.cache_key(base_args(flow_method="dis", flow_dis_preset="medium"), 1920, 1080)
check("default flow_dis_preset == 'dis' key with no preset override", k_preset_default == k_dis)
check("non-default flow_dis_preset changes the key", k_preset_changed != k_dis)
check("flow_dis_preset set while using 'farneback' is ignored (doesn't affect Farneback)",
      fl.cache_key(base_args(flow_method="farneback", flow_dis_preset="medium"), 1920, 1080) == k_default)

# --- _calc_flow: both methods produce a dense (H, W, 2) flow field ---
rng = np.random.default_rng(0)
h, w = 60, 80
base = cv2.GaussianBlur(rng.integers(0, 255, (h, w), dtype=np.uint8), (0, 0), 2)
prev = base
cur = np.roll(base, 2, axis=1)

for method in ("farneback", "dis"):
    dis = fl._make_dis() if method == "dis" else None
    out = fl._calc_flow(method, prev, cur, use_cl=False, dis=dis)
    check(f"{method}: CPU output shape is (H, W, 2)", out.shape == (h, w, 2))
    check(f"{method}: CPU output is finite", np.isfinite(out).all())

out_w15 = fl._calc_flow("farneback", prev, cur, use_cl=False, dis=None, winsize=15)
out_w31 = fl._calc_flow("farneback", prev, cur, use_cl=False, dis=None, winsize=31)
check("farneback: different winsize changes the flow field", not np.allclose(out_w15, out_w31))

for preset in ("ultrafast", "fast", "medium"):
    dis = fl._make_dis(preset)
    out = fl._calc_flow("dis", prev, cur, use_cl=False, dis=dis)
    check(f"dis preset {preset}: output shape is (H, W, 2)", out.shape == (h, w, 2))

if cv2.ocl.haveOpenCL():
    cv2.ocl.setUseOpenCL(True)
    if cv2.ocl.useOpenCL():
        for method in ("farneback", "dis"):
            dis = fl._make_dis() if method == "dis" else None
            out = fl._calc_flow(method, prev, cur, use_cl=True, dis=dis)
            check(f"{method}: OpenCL output shape is (H, W, 2)", out.shape == (h, w, 2))
    else:
        print("skip: OpenCL found but no usable device, skipping OpenCL checks")
else:
    print("skip: no OpenCL runtime, skipping OpenCL checks")

# --- read_cache_flow_params round-trips flow_method/flow_winsize/flow_dis_preset (regression:
# the GUI's "Match settings to cached flow" button used to read/restore only crop/zoom/width/
# cell/fps/projection, so it silently did nothing when a cache mismatch was caused by a
# different --flow-method -- the button stayed visible after clicking it) ---
a = base_args(flow_method="dis", flow_dis_preset="medium", output=_fake_video.name, cache_tag="")
key = fl.cache_key(a, 1920, 1080)
np.savez(fl.cache_path(a), key=key)
params = fl.read_cache_flow_params(a)
check("read_cache_flow_params recovers flow_method from the cache key", params["flow_method"] == "dis")
check("read_cache_flow_params recovers flow_dis_preset from the cache key", params["flow_dis_preset"] == "medium")
check("read_cache_flow_params recovers default flow_winsize", params["flow_winsize"] == 15)
os.unlink(fl.cache_path(a))

a2 = base_args(flow_method="farneback", flow_winsize=21, output=_fake_video.name, cache_tag="")
key2 = fl.cache_key(a2, 1920, 1080)
np.savez(fl.cache_path(a2), key=key2)
params2 = fl.read_cache_flow_params(a2)
check("read_cache_flow_params recovers flow_winsize from the cache key", params2["flow_winsize"] == 21)
check("read_cache_flow_params recovers default flow_method", params2["flow_method"] == "farneback")
check("read_cache_flow_params recovers default flow_dis_preset", params2["flow_dis_preset"] == "fast")
os.unlink(fl.cache_path(a2))

os.unlink(_fake_video.name)

if failures:
    print(f"\n{len(failures)} check(s) failed: {failures}")
    sys.exit(1)
print("\nall checks passed")
