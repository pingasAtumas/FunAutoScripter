"""Manual check for src/gui/pretranscode.py (no test framework in this repo -- see Testing in
CLAUDE.md). Run with:

    nix-shell --run "python tests/test_pretranscode.py"

Covers the pure-logic pieces (encoder fallback, command shape) without ffmpeg, plus the sidecar
redirect / copy-back / delete-cleanup behaviour against real files in a temp dir.
"""
import json
import os
import shutil
import sys
import tempfile
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.gui import pretranscode as p

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


with mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"):
    check("resolve_encoder(gpu) uses nvenc when GPU found", p.resolve_encoder("gpu") == "h264_nvenc")
    check("resolve_encoder(auto) uses nvenc when GPU found", p.resolve_encoder("auto") == "h264_nvenc")
    check("resolve_encoder(cpu) always uses libx264", p.resolve_encoder("cpu") == "libx264")

with mock.patch("shutil.which", return_value=None):
    check("resolve_encoder(gpu) falls back to libx264 with no GPU", p.resolve_encoder("gpu") == "libx264")
    check("resolve_encoder(auto) falls back to libx264 with no GPU", p.resolve_encoder("auto") == "libx264")

cmd = p.build_cmd("in.mp4", "out.mp4", "1280", "libx264")
check("build_cmd never requests -hwaccel (decode must stay CPU)", "-hwaccel" not in cmd)
check("build_cmd scales to the requested width", any(a.startswith("scale=1280:-2") for a in cmd))

d = tempfile.mkdtemp(prefix="funautoscripter_pretranscode_test_")
try:
    source = os.path.join(d, "video.mp4")
    open(source, "w").close()

    def _cv(args):
        return args[args.index("-c:v") + 1]

    with mock.patch.object(p, "_run_ffmpeg") as run_ffmpeg, \
         mock.patch.object(p.fl, "probe", return_value=(0, 0, 10.0)), \
         mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"):
        run_ffmpeg.side_effect = [(1, ["nvenc error"]), (0, [])]
        p.run_downscale(source, "1280", "gpu")
        check("GPU failure triggers exactly one CPU retry", run_ffmpeg.call_count == 2)
        check("...first attempt used nvenc", _cv(run_ffmpeg.call_args_list[0][0][0]) == "h264_nvenc")
        check("...retry used libx264", _cv(run_ffmpeg.call_args_list[1][0][0]) == "libx264")

        run_ffmpeg.reset_mock()
        run_ffmpeg.side_effect = [(1, ["cancelled"])]
        proc_holder = {"cancelled": True}
        try:
            p.run_downscale(source, "1280", "gpu", proc_holder=proc_holder)
            check("cancelled run raises", False)
        except RuntimeError:
            check("cancelled run does not retry with CPU", run_ffmpeg.call_count == 1)
    os.remove(p.sidecar_path(p.proxy_path(source)))   # written by the successful run above
    proxy = p.proxy_path(source)
    open(proxy, "w").close()
    with open(p.sidecar_path(proxy), "w", encoding="utf-8") as f:
        json.dump({"source": source}, f)

    check("source_for(proxy) resolves back to the original", p.source_for(proxy) == source)
    check("source_for(a plain video) returns it unchanged", p.source_for(source) == source)

    proxy_fs = os.path.splitext(proxy)[0] + ".funscript"
    with open(proxy_fs, "w", encoding="utf-8") as f:
        json.dump({"actions": [{"at": 0, "pos": 50}]}, f)
    written = p.copy_funscripts_to_source(proxy)
    source_fs = os.path.splitext(source)[0] + ".funscript"
    check("copy_funscripts_to_source copies to the original's path", written == [source_fs])
    check("...and the file actually exists there", os.path.exists(source_fs))
    check("...the proxy's own copy is left in place", os.path.exists(proxy_fs))
    check("copy_funscripts_to_source on a non-proxy video is a no-op", p.copy_funscripts_to_source(source) == [])

    flowcache = os.path.splitext(proxy)[0] + ".flowcache.npz"
    open(flowcache, "w").close()
    p.delete_proxy(proxy)
    check("delete_proxy removes the proxy video", not os.path.exists(proxy))
    check("delete_proxy removes the sidecar", not os.path.exists(p.sidecar_path(proxy)))
    check("delete_proxy removes the proxy's own funscript", not os.path.exists(proxy_fs))
    check("delete_proxy removes the proxy's flow cache", not os.path.exists(flowcache))
    check("delete_proxy leaves the original video untouched", os.path.exists(source))
    check("delete_proxy leaves the original's funscript untouched", os.path.exists(source_fs))
finally:
    shutil.rmtree(d, ignore_errors=True)

if failures:
    print(f"\n{len(failures)} check(s) failed")
    sys.exit(1)
print("\nall checks passed")
