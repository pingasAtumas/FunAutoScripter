"""GUI App class and main() for FunAutoScripter."""
import argparse
import copy
import glob
import json
import os
import shutil
import sys
import threading
import time
import numpy as np
import cv2
from scipy.interpolate import Akima1DInterpolator
import dearpygui.dearpygui as dpg
import funautoscripter as fl
from src.gui.utils import (crop_half_rect, post_crop_rect, projection_maps, fmt_time, mix,
                            line_theme, make_theme, heat_rgb, hue_rgb,
                            nice_step, layout_path, config_path, load_config, OVERLAYS, HEAT)
from src.gui import online, iw3, pretranscode
from src import realtime as rt
from src.gui.config import (CW, CH, PALETTE_RGB, PARAMS, TIPS, TIPS_UI, AXMODES, SEL_MODES,
                            CROPS, OV_H, OV_BAND, CH_COLORS, WINDOWS, THEMES, DEFAULT_THEME,
                             PRESET_ATTRS, PARAM_BY_ATTR, BUILTIN_PRESETS, BOOT_ATTRS, CATEGORIES,
                             presets_path, clean_param, load_user_presets)
from src.gui.frame_source import FrameSource


def _fmt_eta(seconds):
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


class App:
    def __init__(self, video=None, captura=None, tempo=None):
        self.alive = True
        self.a = fl.build_parser().parse_args(["_"])        # default values only
        self.a.video = None
        self.defaults = {p[1]: getattr(self.a, p[1], None) for p in PARAMS if hasattr(self.a, p[1])}
        self.user_presets = load_user_presets()
        self.cfg = load_config()
        self.load_params()
        self.cfg_last = None
        self.cfg_time = 0.0
        self.src = None
        self.flow = None            # (dx, dy, mag, W, H)
        self.pending_flow = None
        self.pending = None
        self.worker_flow = None     # (dx, dy, mag) for the background thread only
        self.worker_fid = 0
        self.fid = 0                # identifier of the currently applied flow
        self.chapters = [{"start": 0.0, "zoom": None, "region": None, "invert": False, "axis_ref": None, "why": None}]
        self.active = 0
        self.chap_items = []
        self.chap_done = False
        self.bulk = False
        self._fit_memo = {}
        self.warn_text = ""
        self.bulk_msg = ""
        self.auto_flow = bool(captura)   # only tests trigger flow automatically
        self.sig = None              # crop, zoom, width, cell and fps with which the applied flow was computed
        self.worker_sig = None
        self.working = False
        self.cancel_flag = False
        self.flowing = False
        self.res = None
        self.dbg = []
        self.status = "Open a video or a folder."
        self.error = None
        self.progress = 0.0
        self.need_flow = False
        self.need_compute = False
        self.last_change = 0.0
        self.compute_ms = 0.0
        self.t = 0.0
        self.playing = False
        self.speed = 1.0
        self.last_tick = time.perf_counter()
        self.mode = "none"
        self.view = (0, 0, CW, CH)
        self.vplot_size = (0, 0)
        self.vplot_rect = (0, 0, CW, CH)
        self.vplot_lb = None        # letterbox limits (x0,x1,y0,y1) from _update_vplot_letterbox
        self.vplot_view = None      # user-set view; None = follow letterbox
        self.vplot_pan_anchor = None  # (sx, sy, x0, x1, y0, y1) for right-drag pan
        self.vplot_wheel = 0.0      # accumulated wheel delta from handler
        self.show_axis = "primary"  # "primary" or "secondary" — which script is shown in timeline
        self._reload_after_process = None  # path to reload once a process/batch run finishes
        self.loaded_pts = None
        self.last_slider = None   # (tag, lo, hi, kind, step) — last interacted slider for Ctrl+arrow nudge
        self.cur_win = -1
        self.dirty_view = True
        self.fresh = False
        self.drag_until = 0.0
        self.rect_reset = False
        self.sel = None
        self.drag = None
        self.folder_items = {}
        self.rows = []
        self.folder = None
        self.bulk_done = False
        # Online queue: self.online_items holds every item ever added this session, in order, for
        # display; items are dicts mutated in place as they move through stages, so the display
        # always reflects current state. online_pending1 holds references to the same dicts and
        # is just a FIFO work list for the stage-1 worker pool to pop from.
        self.online_items = []
        self.online_pending1 = []       # stage 1 (download [+ process]), concurrency = p_online_parallel
        self.online_stage1_running = 0
        self.online_cancelled = False
        self._online_row_count = 0      # rows already built in the online queue display
        self.refresh_dirs = set()       # folder views to rescan once a worker writes into them
        self._online_cv_old_threads = None
        # 3D conversion queue: shared by the Online window ("convert to 3D after processing"),
        # the Folder window ("Queue selected for 3D") and the 3D Conversion window's own picker --
        # one GPU/Docker-bound worker, concurrency always 1. self.iw3_items holds every item ever
        # queued this session (display); self.iw3_pending is the FIFO work list. An online_items
        # entry that gets converted carries a reference to its iw3_items entry ("iw3_ref") so its
        # row can show live conversion status; the iw3 worker mirrors stage/detail/error back onto
        # it (_sync_online_from_iw3) so neither side needs special-case rendering for the other.
        self.iw3_items = []
        self.iw3_pending = []
        self.iw3_queue_running = False
        self.iw3_cancelled = False
        self._iw3_row_count = 0
        # "Install dependencies" button state (builds the nunif docker image, see
        # iw3.install_nunif_image). _iw3_status_cache holds (docker_available, nunif_available),
        # refreshed once at panel build and again after an install finishes -- not every frame,
        # since both checks spawn a subprocess.
        self._iw3_status_cache = (False, False)
        self.iw3_install_running = False
        self.iw3_install_done = False
        self.iw3_install_log = []
        self.iw3_install_error = None
        self.iw3_install_proc = {}
        # Pre-downscale: makes a smaller proxy video to work on when the source's hardware
        # decoder OOMs (8K VR). is_proxy/proxy_source track whether the *currently open* video
        # is itself a proxy (set in load_video()), to show the "Delete temp file" button and
        # redirect the funscript output path back to the original. Width/encoder are plain App
        # state (not PARAMS/pipeline args): they don't affect fl.process() at all, only this
        # one-off button, same as theme_name.
        self.pretranscode_width = self.cfg.get("pretranscode_width", "2560")
        self.pretranscode_encoder = self.cfg.get("pretranscode_encoder", "auto")
        self.pretranscode_running = False
        self.pretranscode_cancel_batch = False   # stops a multi-video run between videos
        self.pretranscode_done = False
        self.pretranscode_log = []
        self.pretranscode_error = None
        self.pretranscode_proc = {}
        self.is_proxy = False
        self.proxy_source = None
        # Real-time window: live screen capture -> the exact same self.a used by every offline
        # slider, re-run every frame over a trailing sliding buffer (src/realtime, see
        # CLAUDE.md's "Real-time mode") -> T-Code over a COM port. Plain App state, like
        # pretranscode_width above -- not PARAMS/pipeline args, only this window's own controls.
        self.rt_capture_x = int(self.cfg.get("rt_capture_x", 0))
        self.rt_capture_y = int(self.cfg.get("rt_capture_y", 0))
        self.rt_capture_width = int(self.cfg.get("rt_capture_width", 1280))
        self.rt_capture_height = int(self.cfg.get("rt_capture_height", 720))
        self.rt_fps = int(self.cfg.get("rt_fps", 60))
        self.rt_buffer_s = float(self.cfg.get("rt_buffer_s", 12.0))
        self.rt_view_w_s = float(self.cfg.get("rt_view_w_s", 2.0))  # Signals window view width
                                                                      # while Live Processing runs
        self.rt_source = None
        self.rt_engine = None
        # (x, y, width, height) the running ScreenSource was actually started with -- used to map
        # a drag-selection on the live preview back to absolute screen pixels, since rt_capture_*
        # above may have since been edited without restarting capture. None while not running.
        self.rt_live_capture_geom = None
        self.rt_status = "idle"
        self.rt_error = ""
        # Live Playback window: connects a COM port and streams whatever position is currently
        # available -- the Live Processing window's live tracking if it's running, otherwise
        # the already-computed/loaded funscript (self.res["pts"]/self.res["pts2"] or
        # self.loaded_pts), Makima-smoothed between keyframes. Two axis IDs for dual-axis.
        self.lp_serial_port = self.cfg.get("lp_serial_port", "")
        self.lp_baud = int(self.cfg.get("lp_baud", 115200))
        self.lp_axis_id = self.cfg.get("lp_axis_id", "L0")
        self.lp_axis2_id = self.cfg.get("lp_axis2_id", "L2")
        self.lp_offset_s = float(self.cfg.get("lp_offset_s", 0.0))   # shifts the pre-processed
                                                                      # curve's sample time only
                                                                      # (not live tracking), to
                                                                      # compensate for device
                                                                      # response lag or A/V sync
        # Per-axis safety/device settings (TCodeOutput.configure()), independent of the
        # funscript's own --max-speed/--invert. Defaults are all no-ops (full range, no limit).
        self.lp_min_pos = float(self.cfg.get("lp_min_pos", 0.0))
        self.lp_max_pos = float(self.cfg.get("lp_max_pos", 100.0))
        self.lp_invert = bool(self.cfg.get("lp_invert", False))
        self.lp_max_speed = float(self.cfg.get("lp_max_speed", 0.0))
        self.lp_min_interval_ms = float(self.cfg.get("lp_min_interval_ms", 0.0))
        self.lp2_min_pos = float(self.cfg.get("lp2_min_pos", 0.0))
        self.lp2_max_pos = float(self.cfg.get("lp2_max_pos", 100.0))
        self.lp2_invert = bool(self.cfg.get("lp2_invert", False))
        self.lp2_max_speed = float(self.cfg.get("lp2_max_speed", 0.0))
        self.lp2_min_interval_ms = float(self.cfg.get("lp2_min_interval_ms", 0.0))
        # Connection-level dispatch delay (TCodeOutput.configure_delay()), not per-axis --
        # shifts when a value is sent over serial, distinct from lp_offset_s above which shifts
        # which point of the funscript timeline is sampled.
        self.lp_output_delay_ms = float(self.cfg.get("lp_output_delay_ms", 0.0))
        # Predictive latency compensation (src/realtime/predict.py), live-tracking source
        # only -- extrapolates engine.latest_pos/pos2 forward by the measured capture lag
        # instead of sending it as-is. Off by default; every constant it introduces is one
        # of these GUI-tunable attributes, not a hardcoded default in predict.py.
        self.lp_predict = bool(self.cfg.get("lp_predict", False))
        self.lp_predict_max_lead_ms = float(self.cfg.get("lp_predict_max_lead_ms", 200.0))
        self.lp_predict_conf_power = float(self.cfg.get("lp_predict_conf_power", 2.0))
        self.lp_predict_lin_window_s = float(self.cfg.get("lp_predict_lin_window_s", 0.3))
        self.lp_predict_sine_cycles = float(self.cfg.get("lp_predict_sine_cycles", 3.0))
        self.lp_output = None
        self.lp_spline = None
        self.lp_spline2 = None
        self.lp_times = None
        self.lp_times2 = None
        self._lp_spline_key = None
        self.lp_status = "idle"
        self.captura, self.tempo_ini = captura, tempo
        self.cap_state = 0
        self.settle = 0
        tn = self.cfg.get("theme")
        self.theme_name = tn if tn in THEMES else DEFAULT_THEME
        self.pal = THEMES[self.theme_name]
        self.styled = []             # (item, tipo) dos textos que mudam de cor com o tema
        self.series_rgb = {}         # series tag -> (colour or "fg", thickness)
        self.theme_items = {}        # temas criados, para os apagar ao trocar
        self.layout_path = layout_path()
        self.have_layout = False
        self.layout_reset = False
        self.layout_t = time.time()
        self.frame = 0
        self.ov_other = {}
        self.ov_res_key = None
        self.ov_other2 = {}
        self.ov_res2_key = None
        self.ov_res2_val = None
        self.prog_prefix, self.prog_t0 = "", time.time()
        self.accel_lines = None
        self.preset_ref = self.cfg.get("preset_ref", "Default")
        if self.preset_ref not in BUILTIN_PRESETS and self.preset_ref not in self.user_presets:
            self.preset_ref = "Default"
        self.pending_apply = False
        self.ov_memo = {}
        self.axis_drag = None
        self.axinfo = ""
        self.suggested = None
        self.suggest_armed = 0.0
        self.ov_res_val = None           # chapter -> (t, fs) for chapters other than the active one
        self.ov_cache = []
        self.ov_dirty = True
        self.need_ov = False
        self.ov_w, self.ov_D = 0, 0.0
        self.ov_drag = None
        self.ov_hover = None
        self.ov_dyn_key = None
        self.ov_redraw_t = 0.0
        self.vid_progress = []   # [(fraction, overlay_text)] indexed by row, updated by bulk thread
        self.build_ui()
        self.apply_ui_config()
        threading.Thread(target=self.worker, daemon=True).start()
        if video:
            self.open_path(video)

    # ------------------------------------------------------------ settings
    def load_params(self):
        """Applies saved values from the last session to the namespace (ignores invalid entries)."""
        saved = self.cfg.get("params", {})
        for grp, attr, label, kind, lo, hi, fmt, stage in PARAMS:
            if attr not in saved:
                continue
            v = saved[attr]
            try:
                if kind == "int" or attr == "fps":
                    v = int(v)
                elif kind == "float":
                    v = min(max(float(v), lo), hi)
                elif kind == "bool":
                    v = bool(v)
                elif v not in hi:
                    continue
            except (TypeError, ValueError):
                continue
            setattr(self.a, attr, v)
        name = self.cfg.get("crop")
        if name in CROPS:
            self.a.crop = CROPS[name]
        vz = self.cfg.get("vr_zoom", 0.0)
        if isinstance(vz, (int, float)):
            self.a.vr_zoom = min(max(float(vz), 0.0), 0.5)
        proj = self.cfg.get("projection")
        if proj in ("none", "fisheye", "equirect", "hequirect"):
            self.a.projection = proj
        for attr, lo, hi in (("in_fov", 100.0, 240.0), ("out_fov", 60.0, 179.0), ("yaw", -180.0, 180.0), ("pitch", -90.0, 90.0)):
            v = self.cfg.get(attr)
            if isinstance(v, (int, float)):
                setattr(self.a, attr, min(max(float(v), lo), hi))
        pps = self.cfg.get("projection_prescale")
        if isinstance(pps, (int, float)):
            self.a.projection_prescale = int(min(max(float(pps), 192.0), 7680.0))

    def apply_ui_config(self):
        """Restores widget-only state (overlays, follow cursor, speed, crop)."""
        c = self.cfg
        for tag in OVERLAYS:
            if tag in c.get("overlays", {}):
                dpg.set_value(tag, bool(c["overlays"][tag]))
        if isinstance(c.get("follow_w"), (int, float)):
            dpg.set_value("follow_w", float(c["follow_w"]))
        sp = c.get("speed")
        if isinstance(sp, str) and sp in ("0.25x", "0.5x", "1x", "2x"):
            dpg.set_value("p_speed", sp)
            self.speed = float(sp.rstrip("x"))
        name = c.get("crop")
        if name in CROPS:
            dpg.set_value("p_crop", name)
        if isinstance(c.get("vr_zoom"), (int, float)):
            dpg.set_value("p_vr_zoom", int(round(float(c["vr_zoom"]) * 100)))
        if c.get("projection") in ("none", "fisheye", "equirect", "hequirect"):
            dpg.set_value("p_projection", c["projection"])
        for attr, tag in (("in_fov", "p_in_fov"), ("out_fov", "p_out_fov"), ("yaw", "p_yaw"), ("pitch", "p_pitch")):
            if isinstance(c.get(attr), (int, float)):
                dpg.set_value(tag, float(c[attr]))
        if isinstance(c.get("projection_prescale"), (int, float)):
            dpg.set_value("p_projection_prescale", int(c["projection_prescale"]))
        self._update_vr_proj_visibility()

    def snapshot_config(self):
        a = self.a
        crop_name = next((k for k, v in CROPS.items() if v == a.crop), "full video")
        return {
            "params": {attr: getattr(a, attr) for _, attr, *_ in PARAMS},
            "crop": crop_name,
            "vr_zoom": getattr(a, "vr_zoom", 0.0),
            "projection": getattr(a, "projection", "none"),
            "in_fov": getattr(a, "in_fov", 180.0),
            "out_fov": getattr(a, "out_fov", 130.0),
            "yaw": getattr(a, "yaw", 0.0),
            "pitch": getattr(a, "pitch", 0.0),
            "projection_prescale": getattr(a, "projection_prescale", fl.PROJECTION_PRESCALE),
            "overlays": {t: bool(dpg.get_value(t)) for t in OVERLAYS},
            "follow_w": float(dpg.get_value("follow_w")),
            "speed": dpg.get_value("p_speed"),
            "theme": self.theme_name,
            "pretranscode_width": self.pretranscode_width,
            "pretranscode_encoder": self.pretranscode_encoder,
            "rt_capture_x": self.rt_capture_x, "rt_capture_y": self.rt_capture_y,
            "rt_capture_width": self.rt_capture_width, "rt_capture_height": self.rt_capture_height,
            "rt_fps": self.rt_fps, "rt_buffer_s": self.rt_buffer_s, "rt_view_w_s": self.rt_view_w_s,
            "lp_serial_port": self.lp_serial_port, "lp_baud": self.lp_baud,
            "lp_axis_id": self.lp_axis_id, "lp_axis2_id": self.lp_axis2_id, "lp_offset_s": self.lp_offset_s,
            "lp_min_pos": self.lp_min_pos, "lp_max_pos": self.lp_max_pos, "lp_invert": self.lp_invert,
            "lp_max_speed": self.lp_max_speed, "lp_min_interval_ms": self.lp_min_interval_ms,
            "lp2_min_pos": self.lp2_min_pos, "lp2_max_pos": self.lp2_max_pos, "lp2_invert": self.lp2_invert,
            "lp2_max_speed": self.lp2_max_speed, "lp2_min_interval_ms": self.lp2_min_interval_ms,
            "lp_output_delay_ms": self.lp_output_delay_ms,
            "lp_predict": self.lp_predict, "lp_predict_max_lead_ms": self.lp_predict_max_lead_ms,
            "lp_predict_conf_power": self.lp_predict_conf_power,
            "lp_predict_lin_window_s": self.lp_predict_lin_window_s,
            "lp_predict_sine_cycles": self.lp_predict_sine_cycles,
            "windows": {t: bool(dpg.get_value("mi_" + t)) for t, _, _ in WINDOWS},
            "ov_mode": dpg.get_value("ov_mode"),
            "live": dpg.get_value("p_live"),
            "preset_ref": self.preset_ref,
            "last_path": self.cfg.get("ultimo") or self.cfg.get("last_path"),
        }

    def save_config(self, force=False):
        """Saves settings if they changed (at most once per second, or immediately with force)."""
        now = time.time()
        if not force and now - self.cfg_time < 1.0:
            return
        self.cfg_time = now
        try:
            snap = self.snapshot_config()
        except Exception:
            return
        if snap == self.cfg_last:
            return
        self.cfg_last = snap
        self.cfg = snap
        try:
            path = config_path()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(snap, f, ensure_ascii=False, indent=1)
            os.replace(tmp, path)
        except OSError:
            pass

    # ------------------------------------------------ stale flow detection
    @staticmethod
    def flow_sig(a):
        return {"crop": a.crop, "zoom": a.zoom, "vr_zoom": getattr(a, "vr_zoom", 0.0),
                "projection": getattr(a, "projection", "none"), "in_fov": getattr(a, "in_fov", 180.0),
                "out_fov": getattr(a, "out_fov", 130.0), "yaw": getattr(a, "yaw", 0.0),
                "pitch": getattr(a, "pitch", 0.0),
                "projection_prescale": getattr(a, "projection_prescale", fl.PROJECTION_PRESCALE),
                "width": a.width, "cell": a.cell, "fps": a.fps,
                "flow_method": getattr(a, "flow_method", "farneback"),
                "flow_winsize": getattr(a, "flow_winsize", 15),
                "flow_dis_preset": getattr(a, "flow_dis_preset", "fast")}

    def cache_ok(self):
        """Is there a cached flow that matches current settings? (If so, opening the video is instant.)"""
        return fl.flow_available(self.a)

    def fps(self):
        return self.sig["fps"] if self.sig else self.a.fps

    def geometry_stale(self):
        """The selected crop, zoom or VR projection no longer matches the computed flow."""
        if self.sig is None:
            return False
        now = self.flow_sig(self.a)
        keys = ("crop", "zoom", "vr_zoom", "projection", "in_fov", "out_fov", "yaw", "pitch", "projection_prescale")
        return any(now[k] != self.sig.get(k) for k in keys)

    def stale_reasons(self):
        if self.sig is None:
            return []
        now = self.flow_sig(self.a)
        names = {"crop": "3D/VR crop", "vr_zoom": "VR edge crop", "zoom": "zoom",
                 "projection": "VR projection", "in_fov": "lens FOV", "out_fov": "output FOV",
                 "yaw": "VR yaw", "pitch": "VR pitch", "projection_prescale": "VR pre-remap resolution",
                 "width": "analysis width", "cell": "cell size", "fps": "analysis fps",
                 "flow_method": "flow method", "flow_winsize": "Farneback window size",
                 "flow_dis_preset": "DIS preset"}
        return [names[k] for k in names if now[k] != self.sig[k]]

    def cache_mismatch(self):
        """A flow cache exists on disk for this video, but current settings don't match it
        (so it won't be picked up automatically)."""
        return bool(self.a.video) and not self.cache_ok() and fl.read_cache_flow_params(self.a) is not None

    def match_settings_to_cache(self):
        """Copies crop/zoom/width/cell/fps/flow_method/flow_winsize/flow_dis_preset from the
        on-disk flow cache onto current settings, so the existing cache is valid again and loads
        instantly instead of recomputing."""
        if not self.a.video:
            return
        params = fl.read_cache_flow_params(self.a)
        if params is None:
            self.status = "no flow cache found for this video"
            return
        a = self.a
        a.crop, a.vr_zoom, a.zoom = params["crop"], params["vr_zoom"], params["zoom"]
        a.width, a.cell, a.fps = params["width"], params["cell"], params["fps"]
        a.projection, a.in_fov, a.out_fov = params["projection"], params["in_fov"], params["out_fov"]
        a.yaw, a.pitch = params["yaw"], params["pitch"]
        a.projection_prescale = int(params["projection_prescale"])
        a.flow_method = params["flow_method"]
        a.flow_winsize = params["flow_winsize"]
        a.flow_dis_preset = params["flow_dis_preset"]
        if dpg.does_item_exist("p_crop"):
            name = next((k for k, v in CROPS.items() if v == a.crop), "full video")
            dpg.set_value("p_crop", name)
        is_vr = a.crop in ("left", "right", "top", "bottom")
        if dpg.does_item_exist("p_vr_zoom"):
            dpg.set_value("p_vr_zoom", int(round(a.vr_zoom * 100)))
            dpg.configure_item("p_vr_zoom", show=is_vr)
        if dpg.does_item_exist("p_projection"):
            dpg.set_value("p_projection", a.projection)
        for attr, tag in (("in_fov", "p_in_fov"), ("out_fov", "p_out_fov"), ("yaw", "p_yaw"), ("pitch", "p_pitch"),
                          ("projection_prescale", "p_projection_prescale")):
            if dpg.does_item_exist(tag):
                dpg.set_value(tag, getattr(a, attr))
        self._update_vr_proj_visibility()
        if dpg.does_item_exist("p_width"):
            dpg.set_value("p_width", a.width)
        if dpg.does_item_exist("p_cell"):
            dpg.set_value("p_cell", a.cell)
        if dpg.does_item_exist("p_fps"):
            dpg.set_value("p_fps", str(a.fps))
        if dpg.does_item_exist("p_flow_method"):
            dpg.set_value("p_flow_method", a.flow_method)
        if dpg.does_item_exist("p_flow_winsize"):
            dpg.set_value("p_flow_winsize", a.flow_winsize)
        if dpg.does_item_exist("p_flow_dis_preset"):
            dpg.set_value("p_flow_dis_preset", a.flow_dis_preset)
        self.update_sel_text()
        self.sync_chapter()
        self.warn_key = None
        self.reset_flow_state(request=True)
        self.status = "settings matched to the existing flow cache"

    # ------------------------------------------------------------------ background worker
    def request_compute(self):
        if self.bulk:
            return
        self.need_compute = True
        self.last_change = time.time()

    def cancel(self):
        """Stops flow computation. Everything stays as it was before the button was clicked."""
        if self.flowing or self.bulk:
            self.cancel_flag = True
            self.status = "cancelling..."

    def request_flow(self):
        if self.src is None or self.bulk:
            return
        if self.geometry_stale():
            self.a.region = None            # old region was relative to the old geometry
            self.update_sel_text()
            self.sync_chapter()
        self.need_flow = True
        self.last_change = time.time()

    def worker(self):
        while self.alive:
            time.sleep(0.03)
            if not (self.need_flow or self.need_compute or self.need_ov):
                continue
            if time.time() - self.last_change < 0.12:
                continue
            ov_only = not (self.need_flow or self.need_compute)
            self.working = not ov_only      # overview update does not block anything: can be interrupted
            try:
                if self.need_flow:
                    self.need_flow = self.need_compute = False
                    self.do_flow()
                elif self.need_compute:
                    self.need_compute = False
                    self.do_compute()
                elif time.time() - self.last_change >= 0.8 and not self.bulk:
                    # only when idle: rebuild the overview for other chapters
                    self.need_ov = False
                    self.do_overview()
            except fl.Cancelled:
                self.status = "calculation cancelled"
                self.progress = 0.0
            except (Exception, SystemExit) as e:
                self.error = f"error: {e}"
                self.status = self.error
            finally:
                self.working = False
                self.flowing = False
                self.cancel_flag = False

    def busy(self):
        return self.need_flow or self.need_compute or self.working or self.bulk

    def start_progress(self, prefix):
        """Status text while flow runs: what is being done, with what backend and at what speed."""
        self.prog_prefix, self.prog_t0, self.progress = prefix, time.time(), 0.0
        self.status = prefix

    def on_progress(self, n, total):
        if self.cancel_flag:
            raise fl.Cancelled()
        self.progress = n / total if total else 0.0
        el = time.time() - self.prog_t0
        if self.prog_prefix and el > 1.0 and n:
            fps_calc = n / el
            eta = (total - n) / fps_calc if fps_calc > 0 else 0.0
            self.status = f"{self.prog_prefix} | {fl.BACKEND['text']} | {fps_calc:.0f} fps | ETA {_fmt_eta(eta)}"

    def do_flow(self):
        a = copy.copy(self.a)
        self.flowing = True
        self.cancel_flag = False
        self.start_progress("Computing optical flow (Esc to stop)")
        _, W, H, _ = fl.decode_cmd(a)
        sig = self.flow_sig(a)
        dx, dy, mag = fl.flow_for(a, self.on_progress)
        self.prog_prefix = ""
        self.progress = 1.0
        self.worker_fid += 1
        self.worker_flow = (dx, dy, mag)
        self.worker_sig = sig
        self.pending_flow = (dx, dy, mag, W, H, sig, self.worker_fid)
        self.do_compute()

    def do_compute(self):
        if self.worker_flow is None:
            return
        a = copy.copy(self.a)
        for k, v in self.worker_sig.items():     # stored flow parameters take precedence
            setattr(a, k, v)
        a.invert = self.eff_invert()              # the active chapter's invert flag applies here
        c = self.chapters[self.active]
        if c.get("axis_ref"):
            a.axis_ref = str(c["axis_ref"])
        if c.get("axis") is not None:
            a.axis = str(c["axis"])
            if c["axis"] == "angle" and c.get("axis_angle") is not None:
                a.axis_angle = float(c["axis_angle"])
        dx, dy, mag = self.worker_flow
        if getattr(a, "axis", "auto") == "angle":
            a.axis = str(float(getattr(a, "axis_angle", 90.0)))
        t0 = time.time()
        dbg = []
        r = fl.compute(a, dx, dy, mag, dbg, a2=fl.build_a2(a))
        self.pending = self.derive(a, r, dbg, mag)
        self.compute_ms = (time.time() - t0) * 1000.0
        elapsed = time.time() - self.prog_t0
        self.status = f"ready  (done in {elapsed:.1f} s)"
        self.need_ov = True

    def derive(self, a, r, dbg, mag):
        v, windows = r["v"], r["windows"]
        T, fps = len(v), a.fps
        t = a.start + np.arange(T) / fps
        pts = r["pts"]
        if pts:
            kx = np.array([x for x, _ in pts]) / 1000.0
            ky = np.array([y for _, y in pts])
            fs = np.interp(t, kx, ky)
        else:
            kx, ky, fs = np.array([]), np.array([]), np.zeros(T)
        pts2 = r.get("pts2")
        if pts2:
            kx2 = np.array([x for x, _ in pts2]) / 1000.0
            ky2 = np.array([y for _, y in pts2])
            fs2 = np.interp(t, kx2, ky2)
        else:
            kx2, ky2, fs2 = np.array([]), np.array([]), np.zeros(T)
        widx = np.zeros(T, int)
        for k, (s, e, _) in enumerate(windows):
            widx[s:e] = k
        out = dict(r)
        out.update(fid=self.worker_fid, t=t, raw=np.cumsum(v), fs=fs, fs_speed=np.gradient(fs) * fps, kx=kx, ky=ky,
                   fs2=fs2, kx2=kx2, ky2=ky2,
                   widx=widx, dbg=dbg, vm=float(np.percentile(np.abs(v), 99)) + 1e-9,
                   mag_max=float(np.percentile(mag[::5].astype(np.float32), 99)) + 1e-9)
        for key in ("mag", "period", "score"):
            out["ch_" + key] = np.array([dbg[k]["chosen_info"][key] for k in widx], float)
        out["best"] = np.array([dbg[k]["best_score"] for k in widx], float)
        # the initial selection is not a switch
        out["flip_t"] = [float(t[windows[k][0]]) for k, d in enumerate(dbg) if d.get("axis_flip")]
        out["switch_t"] = [float(t[windows[d["window"]][0]]) for d in dbg
                           if d["switched"] and d["prev"] is not None]
        return out

    # --------------------------------------------------------------- video
    def open_path(self, path):
        path = os.path.abspath(os.path.expanduser(path))
        if os.path.exists(path):
            self.cfg["last_path"] = path
        if os.path.isdir(path):
            vids = fl.find_videos(path, False)
            self.folder = path
            self.fill_folder(vids)
            self.show_window("w_folder", True)
            self.status = f"{len(vids)} videos in {path}"
            if vids and not self.bulk:
                self.load_video(vids[0])
        elif os.path.exists(path):
            self.load_video(path)
        else:
            self.status = f"not found: {path}"

    def _restore_cache_params(self, a):
        """Read flow parameters from an existing cache and apply them to `a` and the UI sliders."""
        params = fl.read_cache_flow_params(a)
        if params is None:
            return
        if params["vr_zoom"] != getattr(a, "vr_zoom", 0.0):
            a.vr_zoom = params["vr_zoom"]
            if dpg.does_item_exist("p_vr_zoom"):
                dpg.set_value("p_vr_zoom", int(round(a.vr_zoom * 100)))
        changed = False
        for attr, tag in (("projection", "p_projection"), ("in_fov", "p_in_fov"), ("out_fov", "p_out_fov"),
                          ("yaw", "p_yaw"), ("pitch", "p_pitch")):
            if params[attr] != getattr(a, attr, None):
                setattr(a, attr, params[attr])
                changed = True
                if dpg.does_item_exist(tag):
                    dpg.set_value(tag, params[attr])
        if int(params["projection_prescale"]) != getattr(a, "projection_prescale", fl.PROJECTION_PRESCALE):
            a.projection_prescale = int(params["projection_prescale"])
            changed = True
            if dpg.does_item_exist("p_projection_prescale"):
                dpg.set_value("p_projection_prescale", a.projection_prescale)
        if changed:
            self._update_vr_proj_visibility()

    def _read_funscript_pts(self, path):
        """Return [(ms, pos), ...] from a .funscript file, or None on failure."""
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
            actions = doc.get("actions") or []
            return [(int(a["at"]), int(a["pos"])) for a in actions] if actions else None
        except Exception:
            return None

    def load_video(self, path):
        a = self.a
        if self.src:
            self.src.close()
        a.video = path
        real_video = pretranscode.source_for(path)
        self.is_proxy = real_video != path
        self.proxy_source = real_video if self.is_proxy else None
        a.output = os.path.splitext(path)[0] + ".funscript"
        if self.is_proxy:
            self.status = f"downscaled proxy -- funscripts saved here are also copied for {os.path.basename(real_video)}"
        self._refresh_pretranscode_widgets()
        self.loaded_pts = self._read_funscript_pts(a.output)
        self._restore_cache_params(a)
        self.src = FrameSource(path)
        self.chapters = fl.load_chapters("auto", path) or self.default_chapters()
        self.active = 0
        self.apply_chapter_args()
        self.fresh = True
        self.set_mode("none")
        dpg.set_value("out_path", a.output)
        if dpg.does_item_exist("p_iw3_video"):
            dpg.set_value("p_iw3_video", path)
        self.update_sel_text()
        dpg.set_viewport_title("FunAutoScripter: " + os.path.basename(path))
        for i, v in enumerate(self.rows):
            dpg.set_value(f"vs_{i}", v == path)
        # no saved chapters: detect them now (if the full video flow exists or is computed automatically)
        auto = (not os.path.exists(fl.chapters_file(path)) and getattr(self, "auto_detect", True)
                and (self.auto_flow or fl.cache_valid(fl._full_args(self.a))))
        self.reset_flow_state(request=not auto)
        self.refresh_chapters()
        if auto:
            self.suggest_chapters()

    # ----------------------------------------------------------------- UI
    def txt(self, kind, text="", **kw):
        """Text whose colour depends on the theme (kind: text, head, muted, warn)."""
        item = dpg.add_text(text, color=self.pal[kind], **kw)
        self.styled.append((item, kind))
        return item

    def fit_text(self, text, px):
        """Truncates text with "..." to fit in px pixels (single line). Returns full text if measurement fails."""
        try:
            if px <= 20 or dpg.get_text_size(text)[0] <= px:
                return text
            lo, hi = 0, len(text)
            while lo < hi:                      # longest prefix that fits with the ellipsis
                mid = (lo + hi + 1) // 2
                if dpg.get_text_size(text[:mid].rstrip() + "...")[0] <= px:
                    lo = mid
                else:
                    hi = mid - 1
            return text[:lo].rstrip() + "..."
        except Exception:
            return text

    def set_fitted(self, tag, tip, text):
        """Puts text on one line, truncated to the available width of the control window. Full text
        goes in the tooltip. Only recalculates when text or width changes."""
        try:
            win = dpg.get_item_rect_size("w_ctrl")[0]
        except Exception:
            win = dpg.get_item_width("w_ctrl")
        x = dpg.get_item_pos(tag)[0]            # relative to the control window
        avail = int(win - max(x, 0) - 24)
        memo = self._fit_memo.get(tag)
        if memo == (text, avail):
            return
        self._fit_memo[tag] = (text, avail)
        dpg.set_value(tag, self.fit_text(text, avail))
        dpg.set_value(tip, text)

    def win(self, tag, shown, **kw):
        """Dockable window. The title (without internal id) is what identifies the window in the layout file."""
        label = next(l for t, l, _ in WINDOWS if t == tag)
        return dpg.window(tag=tag, label=label, use_internal_label=False, show=shown[tag],
                          on_close=lambda s: self.on_win_close(tag), **kw)

    def build_ui(self):
        print(f"[layout] layout_path={self.layout_path}")
        print(f"[layout] layout_path exists before create_context: {os.path.exists(self.layout_path)}")
        try:
            os.makedirs(os.path.dirname(self.layout_path), exist_ok=True)
        except OSError as e:
            print(f"[layout] makedirs failed: {e}")
        self._layout_from_default = False
        if not os.path.exists(self.layout_path):
            src = self._default_layout_src()
            print(f"[layout] no layout.ini, trying to copy from src={src}")
            print(f"[layout] src exists: {os.path.exists(src)}")
            try:
                import shutil
                if os.path.exists(src):
                    shutil.copy2(src, self.layout_path)
                    self._layout_from_default = True
                    print(f"[layout] copy succeeded, layout_path exists: {os.path.exists(self.layout_path)}")
            except Exception as e:
                print(f"[layout] copy failed: {e}")
        else:
            print("[layout] layout.ini already exists, skipping copy")
        self.have_layout = os.path.exists(self.layout_path)
        print(f"[layout] have_layout={self.have_layout}, _layout_from_default={self._layout_from_default}")
        dpg.create_context()
        dpg.configure_app(docking=True, docking_space=True, docking_shift_only=False, init_file=self.layout_path)
        self.buf = np.zeros((CH, CW, 4), np.float32)
        self.buf[..., 3] = 1.0
        self.buf[..., :3] = 0.09
        self.flat = self.buf.reshape(-1)
        with dpg.texture_registry():
            dpg.add_raw_texture(CW, CH, self.flat, format=dpg.mvFormat_Float_rgba, tag="tex")
        self.cand_themes = [line_theme(c, 1.8) for c in PALETTE_RGB]
        with dpg.theme() as self.th_stale:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (200, 110, 20, 255))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (230, 135, 30, 255))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (255, 160, 50, 255))
        with dpg.theme() as self.th_changed:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (190, 110, 20, 120))
                dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (215, 130, 30, 160))
                dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, (235, 150, 40, 190))
        with dpg.theme() as self.th_ok:
            with dpg.theme_component(dpg.mvButton):
                pass
        with dpg.theme() as self.th_vid_scripted:
            with dpg.theme_component(dpg.mvSelectable):
                dpg.add_theme_color(dpg.mvThemeCol_Text, (80, 200, 80, 255))
        with dpg.theme() as self.th_vid_cached:
            with dpg.theme_component(dpg.mvSelectable):
                dpg.add_theme_color(dpg.mvThemeCol_Text, (80, 160, 220, 255))
        with dpg.theme() as self.th_vid_both:
            with dpg.theme_component(dpg.mvSelectable):
                dpg.add_theme_color(dpg.mvThemeCol_Text, (200, 170, 50, 255))

        with dpg.file_dialog(directory_selector=False, show=False, callback=self.on_file, tag="dlg_file",
                             width=720, height=420, modal=True):
            for ext in (".*", ".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".wmv", ".flv", ".ts", ".mpg", ".mpeg"):
                dpg.add_file_extension(ext)
        dpg.add_file_dialog(directory_selector=True, show=False, callback=self.on_file, tag="dlg_dir",
                            width=720, height=420, modal=True)
        with dpg.file_dialog(directory_selector=False, show=False, callback=self.on_export_cfg,
                             tag="dlg_export_cfg", width=720, height=420, modal=True, default_filename="settings.json"):
            dpg.add_file_extension(".json")
            dpg.add_file_extension(".*")
        with dpg.file_dialog(directory_selector=False, show=False, callback=self.on_import_cfg,
                             tag="dlg_import_cfg", width=720, height=420, modal=True):
            dpg.add_file_extension(".json")
            dpg.add_file_extension(".*")
        with dpg.file_dialog(directory_selector=False, show=False, callback=self.on_iw3_video,
                             tag="dlg_iw3_video", width=720, height=420, modal=True):
            for ext in (".*", ".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"):
                dpg.add_file_extension(ext)
        dpg.add_file_dialog(directory_selector=True, show=False, callback=self.on_iw3_outdir,
                            tag="dlg_iw3_outdir", width=720, height=420, modal=True)

        shown = {t: bool(self.cfg.get("windows", {}).get(t, d)) for t, _, d in WINDOWS}
        self.build_menu(shown)
        with self.win("w_ctrl", shown):
            with dpg.group(horizontal=True):
                dpg.add_button(label="1. Open Video", tag="btn_open_video", callback=lambda: dpg.show_item("dlg_file"))
                dpg.add_button(label="Open Folder", tag="btn_open_folder", callback=lambda: dpg.show_item("dlg_dir"))
                dpg.add_button(label="2. Process This Video", tag="btn_process", callback=lambda: self.start_process_current())
                dpg.add_button(label="Process Chapter", tag="btn_flow", callback=lambda: self.request_flow())
                dpg.add_combo(self.preset_names(), label="preset", tag="p_preset", width=160,
                              default_value=self.preset_ref, callback=self.on_preset)
                dpg.add_checkbox(label="invert", tag="p_invert_boot", default_value=bool(self.a.invert),
                                 callback=lambda s, v: self.on_param(v, ("invert", "bool", "c")))
                self.txt("warn", "", tag="preset_diff_short", wrap=0)
                dpg.add_input_text(tag="out_path", label="output", width=220)
                dpg.add_button(label="3. Save", tag="btn_save_top", callback=lambda: self.save())
                dpg.add_checkbox(label="redo existing scripts", tag="b_over", default_value=False)
                dpg.add_button(label="Cancel", tag="btn_cancel", show=False, callback=lambda: self.cancel())
                dpg.add_progress_bar(tag="prog", width=200, default_value=0.0)
                dpg.add_text("", tag="status")
                with dpg.tooltip("status"):
                    dpg.add_text("", tag="status_tip", wrap=600)
            with dpg.group(horizontal=True):
                self.txt("warn", "", tag="warn")
                dpg.add_button(label="Match settings to cached flow", tag="btn_match_cache", show=False,
                               callback=lambda: self.match_settings_to_cache())
            with dpg.tooltip("warn"):
                dpg.add_text("", tag="warn_tip", wrap=600)
        with self.win("w_video", shown):
            self.build_video_panel()
        with self.win("w_vidctrl", shown):
            self.build_vidctrl_panel()
        with self.win("w_chapters", shown):
            self.build_chapters_panel()
        with self.win("w_ov", shown, no_scrollbar=True):
            self.build_overview()
        with self.win("w_params", shown):
            self.build_params()
        with self.win("w_folder", shown):
            self.build_folder_panel()
        with self.win("w_online", shown):
            self.build_online_panel()
        with self.win("w_iw3", shown):
            self.build_iw3_panel()
        with self.win("w_realtime", shown):
            self.build_realtime_panel()
        with self.win("w_pretranscode", shown):
            self.build_pretranscode_panel()
        with self.win("w_liveplay", shown):
            self.build_liveplay_panel()
        with self.win("w_tl", shown, no_scrollbar=True):
            self.build_timeline()


        with dpg.handler_registry():
            dpg.add_key_press_handler(dpg.mvKey_Spacebar, callback=lambda: self.key("space"))
            dpg.add_key_press_handler(dpg.mvKey_Escape, callback=lambda: self.cancel())
            dpg.add_key_press_handler(dpg.mvKey_Left, callback=lambda: self.key("left"))
            dpg.add_key_press_handler(dpg.mvKey_Right, callback=lambda: self.key("right"))
            dpg.add_key_press_handler(dpg.mvKey_Up, callback=lambda: self.key("up"))
            dpg.add_key_press_handler(dpg.mvKey_Down, callback=lambda: self.key("down"))
            dpg.add_key_press_handler(dpg.mvKey_I, callback=lambda: self.key("i"))
            dpg.add_key_press_handler(dpg.mvKey_Open_Brace, callback=lambda: self.key("prev"))
            dpg.add_key_press_handler(dpg.mvKey_Close_Brace, callback=lambda: self.key("next"))
            dpg.add_key_press_handler(dpg.mvKey_Home, callback=lambda: self.key("home"))
            dpg.add_key_press_handler(dpg.mvKey_Return, callback=lambda: self.key("enter"))
            dpg.add_key_press_handler(dpg.mvKey_S, callback=lambda: self.key("s"))
            dpg.add_key_press_handler(dpg.mvKey_D, callback=lambda: self.key("d"))
            dpg.add_key_press_handler(dpg.mvKey_R, callback=lambda: self.key("r"))
            dpg.add_key_press_handler(dpg.mvKey_N, callback=lambda: self.key("n"))
            dpg.add_key_press_handler(dpg.mvKey_G, callback=lambda: self.key("g"))
            dpg.add_key_press_handler(dpg.mvKey_O, callback=lambda: self.key("o"))
            dpg.add_mouse_wheel_handler(callback=lambda s, v: self._on_mouse_wheel(v))
        with dpg.window(label="Cheat Sheet", tag="w_help", show=False, width=660, height=560, pos=(250, 150)):
            self.build_help_panel()
        with dpg.window(label="Acceleration", tag="w_accel", show=False, width=760, height=420, pos=(200, 150)):
            dpg.add_input_text(tag="accel_text", multiline=True, readonly=True, width=-1, height=-1)
        self.apply_tips()
        dpg.create_viewport(title="FunAutoScripter", width=1640, height=1010)
        dpg.set_viewport_resize_callback(self.on_resize)
        dpg.setup_dearpygui()
        self.set_theme(self.theme_name)

    SHORTCUTS = [
        ("Space", "play or pause"),
        ("Left / Right", "one frame (with Shift, ten frames)"),
        ("Up / Down", "next or previous funscript keyframe"),
        ("Ctrl+Left / Right", "nudge last-touched slider by one step"),
        ("Ctrl+Up / Down", "nudge last-touched slider by ten steps"),
        ("I", "invert the active chapter"),
        ("[ and ]", "previous and next chapter"),
        ("Home", "start of the active chapter"),
        ("D", "toggle direction mode (where 100 points)"),
        ("Enter", "apply pending slider changes"),
        ("Ctrl+O", "open video"),
        ("Ctrl+Shift+O", "open folder"),
        ("Ctrl+S", "save the funscript"),
        ("Esc", "cancel computation"),
        ("R", "process chapter (calculate flow)"),
        ("N", "new chapter at cursor"),
        ("G", "suggest chapters (automatic)"),
    ]

    # Every editable (non-readonly) add_input_text tag in the app. Keep in sync when adding a new
    # one, otherwise typing in it will trigger keyboard shortcuts (space = play/pause, arrows =
    # frame/keyframe step, etc.) instead of entering the character.
    TEXT_FIELDS = ("preset_name", "out_path", "p_online_url", "p_iw3_video", "p_iw3_outdir")

    def typing(self):
        """Is a text field active? If so, keys are not shortcuts."""
        return any(dpg.does_item_exist(t) and dpg.is_item_active(t) for t in self.TEXT_FIELDS)

    def key(self, k):
        if self.typing():
            return
        ctrl = dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl)
        shift = dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)
        if k == "space":
            self.toggle_play()
        elif k in ("left", "right") and ctrl:
            self._nudge_last_slider(-1 if k == "left" else 1, large=False)
        elif k in ("up", "down") and ctrl:
            self._nudge_last_slider(-1 if k == "down" else 1, large=True)
        elif k in ("up", "down"):
            self.keyframe_step(k == "up")
        elif k in ("left", "right"):
            self.frame_step((10 if shift else 1) * (-1 if k == "left" else 1))
        elif k == "o":
            if ctrl and shift:
                dpg.show_item("dlg_dir")
            elif ctrl:
                dpg.show_item("dlg_file")
        elif k == "s":
            if ctrl:
                self.save()
        elif k == "r":
            if not ctrl:
                self.request_flow()
        elif k == "n" and not ctrl:
            if self.src is not None:
                self.new_chapter()
        elif k == "g" and not ctrl:
            if self.src is not None:
                self.suggest_chapters()
        elif self.src is None or ctrl:
            return
        elif k == "i":
            self.on_chap_invert(None, not self.chapters[self.active].get("invert"))
        elif k in ("prev", "next"):
            j = self.active + (-1 if k == "prev" else 1)
            if 0 <= j < len(self.chapters):
                self.activate(j)
        elif k == "home":
            self.scrub_to(self.chapters[self.active]["start"])
        elif k == "d":
            self.set_mode("axis" if self.mode != "axis" else "none")
        elif k == "enter" and self.pending_apply:
            self.apply_pending()

    def run_accel_test(self):
        """GPU and CPU diagnostic (fl.accel_report), runs in a thread and shown in a window."""
        dpg.set_value("accel_text", "Testing... (first OpenCL run compiles kernels, may take a few seconds)")
        dpg.show_item("w_accel")
        a = copy.copy(self.a)

        def work():
            try:
                self.accel_lines = fl.accel_report(a)
            except Exception as e:
                self.accel_lines = [f"test error: {e}"]
        threading.Thread(target=work, daemon=True).start()

    def apply_tips(self):
        """Hover tooltip for each element (parameters and buttons)."""
        tips = {"p_" + k: v for k, v in TIPS.items()}
        tips.update(TIPS_UI)
        param_tags = {"p_" + p[1] for p in PARAMS}
        for tag, text in tips.items():
            if dpg.does_item_exist(tag):
                body = text
                with dpg.tooltip(tag):
                    dpg.add_text(body, wrap=340)

    # ------------------------------------------------ menu, windows, theme, layout
    def build_menu(self, shown):
        with dpg.viewport_menu_bar():
            with dpg.menu(label="File"):
                dpg.add_menu_item(label="Open video...    Ctrl+O", callback=lambda: dpg.show_item("dlg_file"))
                dpg.add_menu_item(label="Open folder...   Ctrl+Shift+O", callback=lambda: dpg.show_item("dlg_dir"))
                dpg.add_separator()
                dpg.add_menu_item(label="Export settings...", callback=lambda: dpg.show_item("dlg_export_cfg"))
                dpg.add_menu_item(label="Import settings...", callback=lambda: dpg.show_item("dlg_import_cfg"))
            with dpg.menu(label="Windows"):
                for tag, label, _ in WINDOWS:
                    dpg.add_menu_item(label=label, check=True, default_value=shown[tag], tag="mi_" + tag,
                                      callback=(lambda t: lambda s, v: self.show_window(t, bool(v)))(tag))
                dpg.add_separator()
                dpg.add_menu_item(label="Save layout now", callback=lambda: self.save_layout(msg=True))
                dpg.add_menu_item(label="Reset layout (restart)", callback=lambda: self.reset_layout())
            with dpg.menu(label="Help"):
                dpg.add_menu_item(label="Keyboard shortcuts / cheat sheet",
                                  callback=lambda: (dpg.configure_item("w_help", show=True), dpg.focus_item("w_help")))
                dpg.add_menu_item(label="Test acceleration (GPU / OpenCL)...", callback=lambda: self.run_accel_test())
            with dpg.menu(label="Theme"):
                for name in THEMES:
                    dpg.add_menu_item(label=name, check=True, default_value=(name == self.theme_name),
                                      tag="th_" + name, callback=(lambda n: lambda s, v: self.set_theme(n))(name))

    def show_window(self, tag, on):
        dpg.configure_item(tag, show=on)
        dpg.set_value("mi_" + tag, on)
        if on:
            dpg.focus_item(tag)
        self.ov_dirty = True

    def on_win_close(self, tag):
        dpg.set_value("mi_" + tag, False)

    def bind_series(self, tag):
        rgb, wgt = self.series_rgb[tag]
        th = line_theme(self.pal["fg"] if rgb == "fg" else rgb, wgt)
        old = self.theme_items.get(tag)
        dpg.bind_item_theme(tag, th)
        self.theme_items[tag] = th
        if old is not None:
            dpg.delete_item(old)

    def set_theme(self, name):
        sp = THEMES.get(name)
        if sp is None:
            return
        self.theme_name, self.pal = name, sp
        old = self.theme_items.get("global")
        th = make_theme(sp)
        dpg.bind_theme(th)
        self.theme_items["global"] = th
        if old is not None:
            dpg.delete_item(old)
        dpg.set_viewport_clear_color(list(sp["bg"]) + [255])
        for item, kind in self.styled:
            dpg.configure_item(item, color=sp[kind])
        for tag in self.series_rgb:
            self.bind_series(tag)
        for i in range(2):
            if dpg.does_item_exist(f"ph{i}"):
                dpg.configure_item(f"ph{i}", color=list(sp["fg"]) + [200])
        for n in THEMES:
            dpg.set_value("th_" + n, n == name)
        self.ov_dirty = True

    def save_layout(self, msg=False):
        if self.layout_reset:
            return
        try:
            dpg.save_init_file(self.layout_path)
            if msg:
                self.status = "layout saved"
        except Exception:
            pass

    def reset_layout(self):
        self.layout_reset = True
        dpg.stop_dearpygui()

    def apply_default_layout(self):
        """First run (no layout file): arranges windows side by side. With the layout file active,
        DearPyGui ignores creation-time positions, so they are applied after the window is open."""
        W, H = dpg.get_viewport_client_width(), dpg.get_viewport_client_height()
        y0 = 24
        ctrl_h = 56
        y1 = y0 + ctrl_h
        ov_h = OV_H + 70
        vidctrl_h = 195
        rh = 500 if H >= 900 else max(300, int((H - y1 - ov_h - vidctrl_h) * 0.6))
        vw = CW + 44
        pw = 360
        iw = max(300, W - vw - pw)
        boxes = {
            "w_ctrl": (0, y0, W, ctrl_h),
            "w_video": (0, y1, vw, rh),
            "w_vidctrl": (0, y1 + rh, vw, vidctrl_h),
            "w_params": (vw, y1, pw, rh + vidctrl_h),
            "w_chapters": (vw + pw, y1, iw, rh + vidctrl_h),
            "w_folder": (max(0, W - 330), y1, 330, rh + vidctrl_h),
            "w_online": (max(0, W - 330), y1, 330, rh + vidctrl_h),
            "w_iw3": (max(0, W - 330), y1, 330, rh + vidctrl_h),
            "w_realtime": (max(0, W - 330), y1, 330, rh + vidctrl_h),
            "w_liveplay": (max(0, W - 330), y1, 330, rh + vidctrl_h),
            "w_pretranscode": (max(0, W - 330), y1, 330, rh + vidctrl_h),
            "w_ov": (0, y1 + rh + vidctrl_h, W, ov_h),
            "w_tl": (0, y1 + rh + vidctrl_h + ov_h, W, max(200, H - (y1 + rh + vidctrl_h + ov_h))),
        }
        for tag, (x, y, w, h) in boxes.items():
            dpg.set_item_pos(tag, [x, y])
            dpg.set_item_width(tag, w)
            dpg.set_item_height(tag, h)

    def build_video_panel(self):
        with dpg.plot(tag="vplot", width=-1, height=-1, no_title=True, no_menus=True,
                      no_mouse_pos=True, no_box_select=True):
            dpg.add_plot_axis(dpg.mvXAxis, tag="vx", no_gridlines=True, no_tick_marks=True,
                              no_tick_labels=True)
            with dpg.plot_axis(dpg.mvYAxis, tag="vy", no_gridlines=True, no_tick_marks=True,
                               no_tick_labels=True):
                dpg.add_image_series("tex", [0, 0], [CW, CH], tag="vimg")
            dpg.set_axis_limits("vx", 0, CW)
            dpg.set_axis_limits("vy", 0, CH)

    def build_vidctrl_panel(self):
        with dpg.group(horizontal=True):
            dpg.add_button(label="Play/Pause", tag="btn_play", callback=lambda: self.toggle_play())
            dpg.add_combo(["0.25x", "0.5x", "1x", "2x"], default_value="1x", width=70, tag="p_speed", callback=self.on_speed)
        with dpg.group(horizontal=True):
            dpg.add_text("", tag="t_label")
            dpg.add_text("Loading...", tag="t_loading", color=(220, 60, 60), show=False)
        dpg.add_separator()
        self.txt("head", "Overlays")
        with dpg.group(horizontal=True):
            dpg.add_checkbox(label="ROI", tag="ly_roi", default_value=True)
            dpg.add_checkbox(label="candidates", tag="ly_cand", default_value=True)
            dpg.add_checkbox(label="window average", tag="ly_heat", default_value=False)
        with dpg.group(horizontal=True):
            dpg.add_checkbox(label="frame magnitude", tag="ly_mag", default_value=False)
            dpg.add_checkbox(label="periodicity", tag="ly_per", default_value=False)
            dpg.add_checkbox(label="axis", tag="ly_axis", default_value=True)

    def render_group_rows(self, grp):
        specs = [s for s in PARAMS if s[0] == grp and s[1] not in BOOT_ATTRS]
        for spec in specs:
            grp_, attr, label, kind, lo, hi, fmt, stage = spec
            val = getattr(self.a, attr)
            cb = self.make_cb((attr, kind, stage))
            tag = "p_" + attr
            show = (attr != "axis_angle" or getattr(self.a, "axis", "auto") == "angle")
            with dpg.group(horizontal=True, show=show, tag=f"pg_{attr}"):
                btn = dpg.add_button(label="R", width=18, tag=f"rb_{attr}",
                                     callback=self._on_reset_btn, user_data=attr)
                with dpg.tooltip(btn):
                    dpg.add_text("Reset to preset value")
                if kind == "float":
                    dpg.add_slider_float(label=label, tag=tag, default_value=float(val), min_value=lo, max_value=hi,
                                         format=fmt, callback=cb, width=160)
                elif kind == "int":
                    dpg.add_slider_int(label=label, tag=tag, default_value=int(val), min_value=lo, max_value=hi,
                                       callback=cb, width=160)
                elif kind == "bool":
                    dpg.add_checkbox(label=label, tag=tag, default_value=bool(val), callback=cb)
                else:
                    dpg.add_combo(hi, label=label, tag=tag, default_value=str(val), callback=cb, width=160)

    def build_category_content(self, idx):
        name, groups = CATEGORIES[idx]
        if name == "VR / 3D":
            dpg.add_text("3D Crop (stereo half)")
            dpg.add_combo(list(CROPS), default_value=next((k for k, v in CROPS.items() if v == self.a.crop), "full video"),
                         width=200, tag="p_crop", callback=self.on_crop)
            is_vr = self.a.crop in ("left", "right", "top", "bottom")
            dpg.add_slider_int(label="VR edge crop %", tag="p_vr_zoom", min_value=0, max_value=50,
                               default_value=int(round(getattr(self.a, "vr_zoom", 0.0) * 100)),
                               width=170, show=is_vr, callback=self.on_vr_zoom)
            dpg.add_spacer(height=6)
            dpg.add_text("VR projection (lens/map correction)")
            proj = getattr(self.a, "projection", "none") or "none"
            dpg.add_combo(["none", "fisheye", "equirect", "hequirect"], default_value=proj,
                         width=200, tag="p_projection", callback=self.on_projection)
            dpg.add_slider_float(label="lens FOV (deg)", tag="p_in_fov", min_value=100.0, max_value=240.0,
                                 format="%.0f", default_value=getattr(self.a, "in_fov", 180.0),
                                 width=170, show=proj == "fisheye", callback=self.on_in_fov)
            dpg.add_slider_float(label="output FOV (deg)", tag="p_out_fov", min_value=60.0, max_value=179.0,
                                 format="%.0f", default_value=getattr(self.a, "out_fov", 130.0),
                                 width=170, show=proj != "none", callback=self.on_out_fov)
            dpg.add_slider_float(label="yaw (deg)", tag="p_yaw", min_value=-180.0, max_value=180.0,
                                 format="%.0f", default_value=getattr(self.a, "yaw", 0.0),
                                 width=170, show=proj != "none", callback=self.on_yaw)
            dpg.add_slider_float(label="pitch (deg)", tag="p_pitch", min_value=-90.0, max_value=90.0,
                                 format="%.0f", default_value=getattr(self.a, "pitch", 0.0),
                                 width=170, show=proj != "none", callback=self.on_pitch)
            dpg.add_slider_int(label="pre-remap cap (px)", tag="p_projection_prescale", min_value=192, max_value=7680,
                               default_value=int(getattr(self.a, "projection_prescale", fl.PROJECTION_PRESCALE)),
                               width=170, show=proj != "none", callback=self.on_projection_prescale)
            return
        if name == "Presets":
            self.txt("muted", "", tag="preset_info", wrap=0)
            self.txt("warn", "", tag="preset_diff", wrap=0)
            dpg.add_button(label="Reset to preset", tag="b_pre_reset", show=False, callback=lambda: self.reset_to_preset())
            with dpg.group(horizontal=True):
                dpg.add_input_text(tag="preset_name", hint="name", width=130)
                dpg.add_button(label="Save", tag="b_pre_save", callback=lambda: self.save_preset())
                dpg.add_button(label="Delete", tag="b_pre_del", callback=lambda: self.delete_preset())
            return
        for grp in groups:
            slug = grp.lower().replace(" ", "_")
            dual = getattr(self.a, "dual_axis", False)
            link = getattr(self.a, "a2_link", True)
            show_grp = grp != "Axis 2" or (dual and not link)
            with dpg.group(tag=f"catgrp_{slug}", show=show_grp):
                if len(groups) > 1:
                    self.txt("head", grp)
                self.render_group_rows(grp)
            if grp != groups[-1]:
                dpg.add_separator()

    def on_settings_cat(self, sender, app_data, user_data):
        for i in range(len(CATEGORIES)):
            dpg.set_value(f"settingscat_{i}", i == user_data)
            dpg.configure_item(f"settingscat_content_{i}", show=(i == user_data))
        self.refresh_diff()

    def build_params(self):
        with dpg.group(horizontal=True):
            dpg.add_checkbox(label="recalculate while dragging", tag="p_live", default_value=bool(self.cfg.get("live", True)),
                             callback=lambda s, v: self.on_live(v))
            dpg.add_button(label="Apply changes", tag="btn_apply", callback=lambda: self.apply_pending())
        dpg.add_separator()
        with dpg.group(horizontal=True):
            with dpg.child_window(width=180, height=-1, tag="settings_sidebar"):
                for i, (name, _) in enumerate(CATEGORIES):
                    dpg.add_selectable(label=name, tag=f"settingscat_{i}", default_value=(i == 0),
                                       callback=self.on_settings_cat, user_data=i)
            with dpg.child_window(width=-1, height=-1, tag="settings_content"):
                for i in range(len(CATEGORIES)):
                    with dpg.group(tag=f"settingscat_content_{i}", show=(i == 0)):
                        self.build_category_content(i)
        self.refresh_diff()

    def build_chapters_panel(self):
        self.txt("head", "Tracking")
        sel_labels = [label for _, label in SEL_MODES]
        sel_by_label = {label: mode for mode, label in SEL_MODES}
        dpg.add_radio_button(sel_labels, default_value=sel_labels[0], tag="sel_mode",
                             callback=lambda s, v: self.set_mode(sel_by_label[v]))
        with dpg.group(horizontal=True):
            dpg.add_button(label="Apply selection", tag="b_sel_apply", callback=lambda: self.apply_selection())
            dpg.add_button(label="Clear", tag="b_sel_clear", callback=lambda: self.clear_selection())
        dpg.add_text("region: automatic   crop: none", tag="sel_text")
        dpg.add_separator()
        self.txt("head", "Direction")
        dpg.add_checkbox(label="invert this chapter", tag="chap_inv", callback=self.on_chap_invert)
        dpg.add_checkbox(label="exclude from Save", tag="chap_excl", callback=self.on_chap_exclude)
        dpg.add_combo(AXMODES, tag="chap_axmode", default_value=AXMODES[0], width=200)
        dpg.add_slider_int(label="angle (deg)", tag="chap_ang", default_value=90, min_value=0, max_value=359, width=170)
        dpg.add_button(label="Apply direction", tag="btn_apply_axis", callback=lambda: self.apply_chap_axis())
        self.txt("muted", "", tag="chap_axinfo", wrap=0)
        self.txt("head", "Chapter axis")
        dpg.add_combo(["inherit", "auto", "angle"], tag="chap_axis", default_value="inherit", width=130,
                      callback=lambda s, v: dpg.configure_item("chap_axis_ang", show=(v == "angle")))
        dpg.add_slider_float(label="angle (deg)", tag="chap_axis_ang", default_value=90.0, min_value=0.0, max_value=360.0,
                             format="%.1f", width=170, show=False)
        with dpg.group(horizontal=True):
            dpg.add_button(label="Apply axis", tag="btn_apply_chap_axis", callback=lambda: self.apply_chap_axis_mode())
            dpg.add_button(label="Draw on video", tag="b_chap_axis_draw", callback=lambda: self.set_mode("axisangle"))
        dpg.add_separator()
        self.txt("head", "Manage")
        dpg.add_button(label="Suggest chapters (automatic)", width=-1, tag="btn_suggest",
                       callback=lambda: self.suggest_chapters())
        dpg.add_listbox(items=[], tag="chap_list", num_items=4, width=-1, callback=self.on_pick_chapter)
        with dpg.group(horizontal=True):
            dpg.add_button(label="New chapter at cursor", tag="b_chap_new", callback=lambda: self.new_chapter())
            dpg.add_button(label="Remove", tag="b_chap_del", callback=lambda: self.remove_chapter())
            dpg.add_button(label="Remove all", tag="b_chap_del_all", callback=lambda: self.remove_all_chapters())
        dpg.add_button(label="Calculate flow for all chapters", tag="b_chap_flow", width=-1, callback=lambda: self.start_chapters_flow())
        dpg.add_text("", tag="chap_text", wrap=0)
        dpg.add_separator()
        self.txt("head", "Auto Detection")
        self.render_group_rows("Auto Chapters")

    def build_timeline(self):
        names = ["Integral", "Script"]
        with dpg.group(horizontal=True):
            dpg.add_slider_float(label="follow width (s)", tag="follow_w", default_value=20.0, min_value=3.0,
                                 max_value=120.0, format="%.0f", width=140,
                                 callback=lambda s, v: self._record_slider(s, "follow_w", "%.0f"))
        with dpg.group(horizontal=True, tag="ax_view_row", show=False):
            dpg.add_text("View axis:")
            dpg.add_radio_button(["Primary", "Secondary"], tag="ax_view", horizontal=True,
                                 default_value="Primary", callback=self.on_ax_view)
            dpg.add_text("", tag="ax_view_label", color=(180, 180, 180))
        with dpg.subplots(2, 1, tag="subs", width=-1, height=-1, link_all_x=True, no_title=True,
                          row_ratios=[1.0, 1.4]):
            for i, name in enumerate(names):
                with dpg.plot(tag=f"pl{i}", no_title=True, no_box_select=True):
                    dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                    # time ticks only on the last row; others gain height (x axis is shared)
                    dpg.add_plot_axis(dpg.mvXAxis, tag=f"tx{i}", no_label=True, no_tick_labels=(i < 1))
                    # range_fit: vertical scale adjusts only to points in the visible time range.
                    # Without this, the integral (which has drift) squashes the signal of interest.
                    with dpg.plot_axis(dpg.mvYAxis, tag=f"ty{i}", label=name, auto_fit=(i == 0),
                                       range_fit=(i == 0)):
                        pass
                    if i == 0:
                        dpg.add_plot_axis(dpg.mvYAxis2, tag="ty0b", label="raw", auto_fit=True, range_fit=True,
                                          opposite=True)
                    dpg.add_drag_line(tag=f"ph{i}", default_value=0.0, vertical=True, show_label=False,
                                      color=list(self.pal["fg"]) + [200], callback=self.on_playhead)
        spec = [(0, "s_p", "filtered", (255, 160, 60)),
                (1, "s_pos", "signal", (150, 150, 150)),
                (1, "s_fs", "funscript", "fg")]
        for row, tag, label, rgb in spec:
            dpg.add_line_series([0.0, 1.0], [0.0, 0.0], label=label, tag=tag, parent=f"ty{row}")
            self.series_rgb[tag] = (rgb, 1.5)
        dpg.add_line_series([0.0, 1.0], [0.0, 0.0], label="raw integral", tag="s_raw", parent="ty0b")
        self.series_rgb["s_raw"] = ((90, 150, 255), 1.0)
        dpg.add_scatter_series([0.0], [0.0], label="keyframes", tag="s_kf", parent="ty1")
        dpg.add_line_series([0.0, 0.0], [0.0, 0.0], label="predicted", tag="s_predict", parent="ty1")
        self.series_rgb["s_predict"] = ((255, 140, 0), 2.0)
        dpg.set_axis_limits("ty1", -3.0, 103.0)

    def on_resize(self):
        pass

    def on_ax_view(self, sender, value):
        self.show_axis = "secondary" if value == "Secondary" else "primary"
        self._update_timeline_axis()

    def _update_timeline_axis(self):
        """Switch all timeline series between primary and secondary axis."""
        r = self.res
        if r is None:
            return
        dual = getattr(self.a, "dual_axis", False)
        sec = dual and self.show_axis == "secondary" and r.get("v2") is not None
        tl = r["t"].tolist()
        if sec:
            kx, ky, fs = r["kx2"], r["ky2"], r["fs2"]
            p   = r.get("p2", r["p"])
            raw = np.cumsum(r["v2"])
            pos = r.get("pos2", r["pos"])
        else:
            kx, ky, fs = r["kx"], r["ky"], r["fs"]
            p, raw, pos = r["p"], r["raw"], r["pos"]
        dpg.set_value("s_kf",  [kx.tolist(), ky.tolist()])
        dpg.set_value("s_fs",  [tl, fs.tolist()])
        dpg.set_value("s_p",   [tl, p.tolist()])
        dpg.set_value("s_raw", [tl, raw.tolist()])
        dpg.set_value("s_pos", [tl, pos.tolist()])
        invert = (getattr(self.a, "dual_axis_invert", False) if sec else self.eff_invert())
        up = "0" if invert else "100"
        dpg.configure_item("s_p",   label=f"filtered (+ = {up})")
        dpg.configure_item("s_raw", label=f"raw (+ = {up})")
        if dpg.does_item_exist("ax_view_row"):
            dpg.configure_item("ax_view_row", show=dual)
        if dpg.does_item_exist("ax_view_label"):
            axis_id = getattr(self.a, "axis2_id", "L2") if sec else getattr(self.a, "axis_id", "L0")
            suffix = fl.AXIS_SUFFIX.get(axis_id, "")
            label = f"({axis_id} – {suffix})" if suffix else f"({axis_id} – stroke)"
            dpg.set_value("ax_view_label", label)
        self.dirty_view = True

    # --------------------------------------------- overview timeline
    def build_overview(self):
        with dpg.group(horizontal=True):
            dpg.add_text("colour by")
            dpg.add_combo(list(self.OV_MODES), default_value=self.cfg.get("ov_mode", "velocity")
                          if self.cfg.get("ov_mode") in self.OV_MODES else "velocity", width=130,
                          tag="ov_mode", callback=lambda s, v: self.on_ov_mode())
            self.txt("muted", self.OV_MODES[dpg.get_value("ov_mode")], tag="ov_legend")
            self.txt("muted", "  axis", tag="ov_axis_label", show=False)
            dpg.add_combo(["Axis 1", "Axis 2"], default_value="Axis 1", width=80,
                          tag="ov_axis", show=False, callback=lambda s, v: self.mark_ov())
            help_item = self.txt("head", "(?)")
            with dpg.tooltip(help_item):
                dpg.add_text("velocity: how fast the funscript moves.\n"
                             "position: funscript value (0 to 100).\n"
                             "motion: how much the selected region moves.\n"
                             "periodicity: how rhythmic the motion is (what the region selection uses).\n"
                             "confidence: score of the selected region (periodicity and motion).\n"
                             "amplitude: stroke range in 2 s windows.\n"
                             "pace: strokes (one up and one down) per second in 4 s windows.\n"
                             "Red means 4 strokes per second or more. Shows where the action speeds up or slows down.\n"
                             "direction: motion axis angle. A colour change mid-video usually marks\n"
                             "a good chapter split point.\n"
                             "The white line at the bottom is the funscript outline.\n"
                             "Click or drag to seek. Click on the chapter band to switch chapters.\n"
                             "The light rectangle shows the visible range in the Signals window.")
        with dpg.drawlist(width=800, height=OV_H, tag="ov_dl"):
            dpg.add_draw_layer(tag="ov_static")
            dpg.add_draw_layer(tag="ov_dyn")
        self.txt("text", "", tag="ov_info")

    def mark_ov(self):
        self.ov_dirty = True

    def on_ov_mode(self):
        dpg.set_value("ov_legend", self.OV_MODES[dpg.get_value("ov_mode")])
        self.ov_dirty = True

    def ov_axis2_selected(self):
        return (dpg.does_item_exist("ov_axis") and dpg.get_value("ov_axis") == "Axis 2"
                and getattr(self.a, "dual_axis", False))

    def ov_segments(self):
        """Per chapter: (start, end, data, chapter). Active chapter comes from the current result, others from the flow cache."""
        chs = self.chapters  # single snapshot so segment tuples stay consistent with each other
        sec = self.ov_axis2_selected()
        segs = []
        for i, c in enumerate(chs):
            data = None
            if i == self.active and self.res is not None and not self.geometry_stale():
                data = self.ov_series_res2(self.res, self.fps()) if sec else self.ov_series_res(self.res, self.fps())
            else:
                data = self.ov_other2.get(i) if sec else self.ov_other.get(i)
            end = chs[i + 1]["start"] if i + 1 < len(chs) else (self.src.dur if self.src else 1e9)
            segs.append((c["start"], end, data, c))
        return segs

    def ov_total(self, segs):
        dur = self.src.dur if (self.src and self.src.dur < 1e8) else 0.0
        last = max([float(d["t"][-1]) for _, _, d, _ in segs if d is not None] or [0.0])
        return max(dur, last, 1.0)

    def _draw_ov_pts(self, pts, x0, x1, seg_s, seg_e, eb0, eb1, D, w, P):
        """Draw funscript keyframe outline in the overview for a script-only (no flow) chapter."""
        X = lambda t: min(max(t / D, 0.0), 1.0) * w
        pts_in = [(ms / 1000.0, pos) for ms, pos in pts if seg_s <= ms / 1000.0 <= seg_e]
        if not pts_in:
            return
        for j in range(len(pts_in) - 1):
            t0, p0 = pts_in[j]
            t1, p1 = pts_in[j + 1]
            xa, xb = X(t0), X(t1)
            ya = eb1 - p0 / 100.0 * (eb1 - eb0)
            yb = eb1 - p1 / 100.0 * (eb1 - eb0)
            dpg.draw_line((xa, ya), (xb, yb), color=(180, 190, 210, 200), thickness=1.5, parent=P)

    def draw_overview(self):
        """Static part: chapters, colour intensity, funscript outline and time ruler."""
        w = self.ov_w
        P = "ov_static"
        dpg.delete_item(P, children_only=True)
        self.ov_cache = []
        dpg.draw_rectangle((0, 0), (w, OV_H), color=(0, 0, 0, 0), fill=(22, 22, 27, 255), parent=P)
        if self.src is None:
            return
        segs = self.ov_segments()
        D = self.ov_D = self.ov_total(segs)
        X = lambda t: min(max(t / D, 0.0), 1.0) * w
        mode = dpg.get_value("ov_mode")
        hb0, hb1 = OV_BAND + 3, OV_BAND + 33
        eb0, eb1 = hb1 + 3, hb1 + 31
        for i, (s, e, data, c) in enumerate(segs):
            e = min(e, D)
            x0, x1 = X(s), X(e)
            col = CH_COLORS[i % len(CH_COLORS)]
            act = i == self.active
            dpg.draw_rectangle((x0 + 1, 1), (max(x1 - 1, x0 + 2), OV_BAND), rounding=4, thickness=2 if act else 1,
                               color=(255, 255, 255, 255) if act else col + (255,),
                               fill=col + (215 if act else 130,), parent=P)
            label = (f"{i + 1}" + (f"  {self.ref_text(c.get('axis_ref'))}" if c.get("axis_ref") else "")
                     + ("  zoom" if c.get("zoom") else "") + ("  inverted" if c.get("invert") else ""))
            while label and 7 * len(label) + 10 > x1 - x0:
                label = label[:-1]
            if label:
                dpg.draw_text((x0 + 6, 4), label, color=(255, 255, 255, 255), size=13, parent=P)
            if data is None:
                dpg.draw_rectangle((x0, hb0), (x1, eb1), color=(0, 0, 0, 0), fill=(40, 40, 46, 255), parent=P)
                pts = self.loaded_pts
                if pts and i == self.active:
                    self._draw_ov_pts(pts, x0, x1, s, e, eb0, eb1, D, w, P)
                elif x1 - x0 > 130:
                    dpg.draw_text((x0 + 8, hb0 + 12), "no flow computed", color=(150, 150, 156, 255), size=13, parent=P)
                continue
            t, fs, spd = data["t"], data["fs"], data["spd"]
            col_series = data["m"][mode]
            self.ov_cache.append((s, e, t, fs, spd, data["m"]))
            nb = max(1, int((x1 - x0) // 2))
            edges = np.linspace(s, e, nb + 1)
            idx = np.searchsorted(t, edges)
            for k in range(nb):
                i0 = int(idx[k])
                i1 = max(int(idx[k + 1]), i0 + 1)
                if i0 >= len(t):
                    break
                f, cs = fs[i0:i1], col_series[i0:i1]
                xa, xb = X(edges[k]), X(edges[k + 1])
                rgb = hue_rgb(float(cs.mean())) if mode == "direction" else heat_rgb(float(cs.mean()))
                dpg.draw_rectangle((xa, hb0), (xb, hb1), color=rgb + (255,), fill=rgb + (255,), parent=P)
                ya = eb1 - float(f.max()) / 100.0 * (eb1 - eb0)
                yb = eb1 - float(f.min()) / 100.0 * (eb1 - eb0)
                xm = (xa + xb) / 2.0
                dpg.draw_line((xm, ya), (xm, max(yb, ya + 1)), color=(205, 210, 220, 235), thickness=2, parent=P)
        step = nice_step(D, w)
        tk = 0.0
        while tk < D:
            x = X(tk)
            dpg.draw_line((x, OV_H - 13), (x, OV_H - 8), color=(150, 150, 158, 255), parent=P)
            dpg.draw_text((x + 3, OV_H - 15), f"{int(tk // 60)}:{int(tk % 60):02d}", color=(150, 150, 158, 255),
                          size=12, parent=P)
            tk += step

    def draw_overview_dyn(self):
        """Dynamic part updated each frame: visible signal window, mouse and cursor."""
        w, D = self.ov_w, self.ov_D
        if w <= 0 or D <= 0 or self.src is None:
            return
        try:
            lo, hi = dpg.get_axis_limits("tx0")
        except Exception:
            lo = hi = 0.0
        key = (round(self.t, 3), round(lo, 2), round(hi, 2), None if self.ov_hover is None else int(self.ov_hover * 10),
               w, D)
        if key == self.ov_dyn_key:
            return
        self.ov_dyn_key = key
        P = "ov_dyn"
        dpg.delete_item(P, children_only=True)
        X = lambda t: min(max(t / D, 0.0), 1.0) * w
        bottom = OV_H - 14
        if hi > lo:
            dpg.draw_rectangle((X(lo), 0), (max(X(hi), X(lo) + 2), bottom), color=(255, 255, 255, 150),
                               fill=(255, 255, 255, 24), parent=P)
        if self.ov_hover is not None:
            xh = X(self.ov_hover)
            dpg.draw_line((xh, 0), (xh, bottom), color=(255, 255, 255, 110), parent=P)
        x = X(self.t)
        dpg.draw_line((x, 0), (x, bottom), color=(255, 255, 255, 255), thickness=2, parent=P)
        dpg.draw_triangle((x - 5, 0), (x + 5, 0), (x, 7), color=(255, 255, 255, 255), fill=(255, 255, 255, 255),
                          parent=P)

    def ov_at(self, t):
        """(chapter, funscript, velocity, colour-mode value) at time t, or None where there is no data."""
        ci = self.chapter_at(t)
        mode = dpg.get_value("ov_mode")
        for s, e, tt, fs, spd, m in self.ov_cache:
            if s - 1e-6 <= t <= e + 1e-6 and len(tt):
                j = min(max(int(np.searchsorted(tt, t)), 0), len(tt) - 1)
                return ci, float(fs[j]), float(spd[j]), float(m[mode][j])
        return ci, None, None, None

    def ov_press(self, x, y):
        t = min(max(x / self.ov_w * self.ov_D, 0.0), self.ov_D)
        band = y < OV_BAND + 1
        ci = self.chapter_at(t)
        if ci != self.active:
            if self.busy():
                self.status = "wait for the computation to finish (or cancel) before switching chapters"
                self.ov_drag = None
                return
            self.activate(ci, jump=band)
            if not band:
                self.t = t
                self.dirty_view = True
        else:
            self.scrub_to(t)

    def scrub_to(self, t):
        self.playing = False
        self.set_time(t)
        wd = dpg.get_value("follow_w")
        for i in range(2):
            dpg.set_axis_limits(f"tx{i}", self.t - wd * 0.5, self.t + wd * 0.5)

    def handle_overview(self):
        if self.src is None or not dpg.is_item_visible("ov_dl"):
            return
        has_a2 = getattr(self.a, "dual_axis", False) and (
            (self.res is not None and self.res.get("v2") is not None)
            or any(v is not None for v in self.ov_other2.values()))
        for tag in ("ov_axis_label", "ov_axis"):
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, show=has_a2)
        if not has_a2 and dpg.does_item_exist("ov_axis"):
            dpg.set_value("ov_axis", "Axis 1")
        now = time.time()
        avail = int(dpg.get_item_rect_size("w_ov")[0]) - 18
        if avail >= 120 and abs(avail - self.ov_w) >= 4 and now - self.ov_redraw_t > 0.12:
            dpg.configure_item("ov_dl", width=avail)
            self.ov_w = avail
            self.ov_dirty = True
        if self.ov_dirty and self.ov_w > 0 and now - self.ov_redraw_t > 0.05:
            self.ov_dirty = False
            self.ov_redraw_t = now
            self.draw_overview()
            self.ov_dyn_key = None
        if self.ov_w <= 0 or self.ov_D <= 0:
            return
        mx, my = dpg.get_mouse_pos(local=False)
        rx, ry = dpg.get_item_rect_min("ov_dl")
        x, y = mx - rx, my - ry
        hov = dpg.is_item_hovered("ov_dl") and 0 <= x <= self.ov_w and 0 <= y <= OV_H
        down = dpg.is_mouse_button_down(0)
        if down and self.ov_drag is None and hov:
            self.ov_drag = "band" if y < OV_BAND + 1 else "scrub"
            self.ov_press(x, y)
        elif not down:
            self.ov_drag = None
        elif self.ov_drag == "scrub":
            self.scrub_to(min(max(x / self.ov_w * self.ov_D, 0.0), self.ov_D))
        self.ov_hover = (min(max(x, 0), self.ov_w) / self.ov_w * self.ov_D) if hov else None
        tt = self.ov_hover if self.ov_hover is not None else self.t
        ci, v, s, mv = self.ov_at(tt)
        mode = dpg.get_value("ov_mode")
        extra = "" if v is None else (f"   funscript {v:.0f}   velocity {s:.0f} u/s"
                                      + ("" if mode in ("velocity", "position") else
                                         f"   {mode} {mv * 180:.0f}°" if mode == "direction" else f"   {mode} {mv * 100:.0f}%"))
        hover_band = hov and y < OV_BAND + 1
        if hover_band:
            ch = self.chapters[ci]
            ch_end = self.chapter_end(ci)
            ch_dur = ch_end - ch["start"]
            parts = [f"chapter {ci + 1}  |  {fmt_time(ch['start'])} – {fmt_time(ch_end)}  ({ch_dur:.1f} s)"]
            if ch.get("zoom"):
                parts.append(f"zoom {ch['zoom']}")
            if ch.get("region"):
                r2 = ch["region"]
                parts.append(f"region {r2}")
            why = ch.get("why")
            if why and why != "manual":
                parts.append(f"detected: {why}")
            elif why == "manual":
                parts.append("manual chapter")
            dpg.set_value("ov_info", "  |  ".join(parts))
        else:
            dpg.set_value("ov_info", f"{'mouse' if self.ov_hover is not None else 'cursor'} {fmt_time(tt)}   chapter {ci + 1}{extra}")
        self.draw_overview_dyn()

    OV_MODES = {
        "velocity": "blue = slow, red = at the limit (max speed)",
        "position": "blue = 0, red = 100",
        "motion": "blue = region still, red = lots of motion",
        "periodicity": "blue = irregular motion, red = very rhythmic",
        "confidence": "blue = low-confidence region, red = very confident",
        "amplitude": "blue = short strokes, red = full-range strokes",
        "pace": "strokes per second: blue = few, red = 4 or more",
        "direction": "colour = motion axis angle (same colour = same direction)",
    }

    def ov_series(self, t, fs, v, widx, dbg, kx, fps):
        """Per-frame series for the overview, each normalised to 0..1 (or a hue in direction mode)."""
        from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
        T = len(t)
        spd = np.abs(np.gradient(fs, t)) if T > 1 else np.zeros(T)
        av = np.abs(v)
        k3 = max(3, int(2.0 * fps))
        per = np.array([dbg[k]["chosen_info"]["period"] for k in widx], float)
        sco = np.array([dbg[k]["chosen_info"]["score"] for k in widx], float)
        ang = np.array([(np.arctan2(dbg[k]["axis"][1], dbg[k]["axis"][0]) % np.pi) / np.pi if "axis" in dbg[k] else 0.0
                        for k in widx], float)
        if len(kx):
            hist = np.zeros(T)
            ix = np.clip(np.round((np.asarray(kx) - t[0]) * fps).astype(int), 0, T - 1)
            np.add.at(hist, ix, 1.0)
            rate = uniform_filter1d(hist, size=2 * k3) * fps / 2.0       # strokes (2 keyframes) per second
        else:
            rate = np.zeros(T)
        rng = maximum_filter1d(fs, k3) - minimum_filter1d(fs, k3)
        vm = float(np.percentile(av, 99)) + 1e-9
        m = {"velocity": spd / max(float(self.a.max_speed), 1.0), "position": fs / 100.0, "motion": av / vm,
             "periodicity": per, "confidence": sco, "amplitude": rng / 100.0, "pace": rate / 4.0, "direction": ang}
        return {"t": t, "fs": fs, "spd": spd, "m": {k: np.clip(a_, 0.0, 1.0) for k, a_ in m.items()}}

    def ov_series_res(self, r, fps):
        key = id(r)
        if self.ov_res_key != key:
            self.ov_res_key = key
            self.ov_res_val = self.ov_series(np.asarray(r["t"], float), np.asarray(r["fs"], float), r["v"],
                                             r["widx"], r["dbg"], r["kx"], fps)
        return self.ov_res_val

    def ov_series_res2(self, r, fps):
        """Like ov_series_res but for the secondary axis."""
        if r.get("v2") is None:
            return None
        key = (id(r), "a2")
        if self.ov_res2_key != key:
            self.ov_res2_key = key
            kx2 = r["kx2"]
            self.ov_res2_val = self.ov_series(np.asarray(r["t"], float), np.asarray(r["fs2"], float),
                                              r["v2"], r["widx"], r["dbg"], kx2, fps)
        return self.ov_res2_val

    def ov_series_flow(self, b, fw):
        """Same as ov_series_res but for a non-active chapter; returns (primary, secondary_or_None)."""
        dx, dy, mag = fw
        if getattr(b, "axis", "auto") == "angle":
            b = copy.copy(b)
            b.axis = str(float(getattr(b, "axis_angle", 90.0)))
        dbg = []
        r = fl.compute(b, dx, dy, mag, dbg, a2=fl.build_a2(b))
        v = r["v"]
        t = b.start + np.arange(len(v)) / b.fps
        pts = r["pts"]
        kx = np.array([x / 1000.0 for x, _ in pts])
        fs = np.interp(t, kx, [y for _, y in pts]) if pts else np.zeros(len(v))
        widx = np.zeros(len(v), int)
        for k, (s0, e0, _) in enumerate(r["windows"]):
            widx[s0:e0] = k
        primary = self.ov_series(t, fs, v, widx, dbg, kx, b.fps)
        secondary = None
        if r.get("v2") is not None:
            pts2 = r.get("pts2") or []
            kx2 = np.array([x / 1000.0 for x, _ in pts2])
            fs2 = np.interp(t, kx2, [y for _, y in pts2]) if len(kx2) else np.zeros(len(v))
            secondary = self.ov_series(t, fs2, r["v2"], widx, dbg, kx2, b.fps)
        return primary, secondary

    def ov_param_key(self, base):
        """Parameters outside the chapter that affect the funscript shown in the overview."""
        return (tuple(getattr(base, k) for k in PRESET_ATTRS), base.axis_ref, base.axis, base.width, base.cell,
                base.fps, base.crop, bool(base.invert))

    def do_overview(self):
        """Funscript for non-active chapters, computed from whatever flow caches exist.

        Processes one chapter at a time, caches results (only redoes what changed), and aborts
        as soon as the user interacts, so it never delays the UI."""
        chs = [dict(c) for c in self.chapters]
        act = self.active
        base = copy.copy(self.a)
        pk = self.ov_param_key(base)
        for i in [k for k in self.ov_other if k >= len(chs)]:
            self.ov_other.pop(i, None)
            self.ov_other2.pop(i, None)
        if len(chs) > 1:
            for i in range(len(chs)):
                if i == act:
                    continue
                if self.need_flow or self.need_compute or self.active != act or self.alive is False:
                    self.need_ov = True              # interrupted: resumes when idle again
                    break
                key = (pk, json.dumps({k: v for k, v in chs[i].items() if k != "why"}, sort_keys=True),
                       self.chapter_end(i))
                if self.ov_memo.get(i, (None,))[0] == key and i in self.ov_other:
                    continue
                b = fl.chapter_args(base, chs, i)
                try:
                    fw = fl.flow_for(b, cached_only=True)
                    if fw is not None:
                        primary, secondary = self.ov_series_flow(b, fw)
                        self.ov_other[i] = primary
                        self.ov_other2[i] = secondary
                        self.ov_memo[i] = (key, True)
                    else:
                        self.ov_other.pop(i, None)
                        self.ov_other2.pop(i, None)
                except Exception:
                    pass
                time.sleep(0.01)                    # let the UI breathe between chapters
                self.ov_dirty = True
        self.ov_dirty = True

    # ---------------------------------------------------------- callbacks
    def on_file(self, sender, app_data):
        path = os.path.normpath(app_data.get("file_path_name") or "")
        if not os.path.exists(path):
            # DPG bug: duplicates the last folder component in file_path_name
            # when using directory_selector=True (e.g. /foo/bar/bar). current_path
            # is the actual selected directory in that case.
            cur = app_data.get("current_path") or ""
            if cur and os.path.isdir(cur):
                path = os.path.normpath(cur)
            else:
                # DPG appends the active filter extension to file_path_name for files
                # (e.g. "video.mp4.*") — the selections dict always has the real path.
                sels = app_data.get("selections") or {}
                if sels:
                    path = os.path.normpath(next(iter(sels.values()), path))
        if path and os.path.exists(path):
            self.open_path(path)

    def make_cb(self, user):
        # DearPyGui passes (sender, value, user_data) to callbacks with 3 args,
        # which overrides the default value. With 2 args it receives only (sender, value).
        def cb(sender, value):
            self._record_slider(sender, user[1], user[2])
            self.on_param(value, user)
        return cb

    def _record_slider(self, tag, *_):
        """Store this slider as the last touched for Ctrl+arrow nudge."""
        try:
            conf = dpg.get_item_configuration(tag)
            lo = conf.get("min_value", 0)
            hi = conf.get("max_value", 1)
            kind = "int" if isinstance(lo, int) and isinstance(hi, int) else "float"
            attr = tag[2:] if tag.startswith("p_") else None
            fmt = PARAM_BY_ATTR[attr][6] if attr and attr in PARAM_BY_ATTR else ("%.0f" if kind == "int" else "%.1f")
            step = self._fmt_step(fmt, kind)
            self.last_slider = (tag, lo, hi, kind, step)
        except Exception:
            pass

    @staticmethod
    def _fmt_step(fmt, kind):
        """Smallest meaningful step for a slider given its format string."""
        if kind == "int":
            return 1
        try:
            dot = fmt.index(".")
            decimals = int(fmt[dot + 1: -1])
            return 10.0 ** (-decimals)
        except Exception:
            return 0.1

    def _nudge_last_slider(self, direction, large=False):
        """Increment or decrement the last-touched slider by one (or ten) steps."""
        if self.last_slider is None:
            return
        tag, lo, hi, kind, step = self.last_slider
        if not dpg.does_item_exist(tag):
            return
        delta = step * (10 if large else 1) * direction
        cur = dpg.get_value(tag)
        if kind == "int":
            new_val = int(min(max(round(cur + delta), int(lo)), int(hi)))
        else:
            new_val = float(min(max(cur + delta, lo), hi))
        dpg.set_value(tag, new_val)
        # fire the item's callback so the change takes effect
        dpg.configure_item(tag, default_value=new_val)
        cb = dpg.get_item_callback(tag)
        if cb:
            cb(tag, new_val)

    def _on_reset_btn(self, sender, app_data, user_data):
        self.reset_param(user_data)

    def reset_param(self, attr):
        """Reset a single parameter to its current preset value (or parser default if not in preset)."""
        try:
            if attr not in PARAM_BY_ATTR:
                self.status = f"reset: {attr} not in PARAM_BY_ATTR"
                return
            grp_, attr_, label, kind, lo, hi, fmt, stage = PARAM_BY_ATTR[attr]
            if self.preset_ref in BUILTIN_PRESETS:
                preset_vals = BUILTIN_PRESETS[self.preset_ref][1]
            elif self.preset_ref in self.user_presets:
                preset_vals = self.user_presets[self.preset_ref]
            else:
                preset_vals = {}
            raw = preset_vals.get(attr, self.defaults.get(attr))
            if raw is None:
                self.status = f"reset: {attr} raw=None"
                return
            val = clean_param(attr, raw)
            if val is None:
                self.status = f"reset: {attr} val=None after clean"
                return
            tag = "p_" + attr
            if not dpg.does_item_exist(tag):
                self.status = f"reset: tag {tag} not found"
                return
            dpg.set_value(tag, str(val) if kind == "combo" else val)
            cb = dpg.get_item_callback(tag)
            if cb:
                cb(tag, val)
            else:
                self.on_param(val, (attr, kind, stage))
            self.status = f"reset {attr} → {val}"
        except Exception as e:
            self.status = f"reset error: {e}"

    def _refresh_a2_visibility(self):
        dual = getattr(self.a, "dual_axis", False)
        link = getattr(self.a, "a2_link", True)
        if dpg.does_item_exist("catgrp_axis_2"):
            dpg.configure_item("catgrp_axis_2", show=(dual and not link))

    def _refresh_axis_angle_visibility(self):
        show = getattr(self.a, "axis", "auto") == "angle"
        tag = "pg_axis_angle" if dpg.does_item_exist("pg_axis_angle") else "p_axis_angle"
        if dpg.does_item_exist(tag):
            dpg.configure_item(tag, show=show)

    def on_param(self, value, user):
        attr, kind, stage = user
        if kind == "int" or attr == "fps":
            value = int(value)
        elif kind == "float":
            value = float(value)
        setattr(self.a, attr, value)
        if attr in ("dual_axis", "a2_link"):
            self._refresh_a2_visibility()
        if attr == "axis":
            self._refresh_axis_angle_visibility()
        if attr in PARAM_BY_ATTR and attr in PRESET_ATTRS:
            self.refresh_diff()
        if stage == "c":
            if dpg.get_value("p_live"):
                self.request_compute()
            else:
                self.pending_apply = True
                dpg.configure_item("btn_apply", label="Apply changes *")

    def on_live(self, live):
        if live and self.pending_apply:
            self.apply_pending()

    def apply_pending(self):
        self.pending_apply = False
        dpg.configure_item("btn_apply", label="Apply changes")
        self.request_compute()

    # ------------------------------------------------------- presets
    def preset_names(self):
        return list(BUILTIN_PRESETS) + [n for n in self.user_presets if n not in BUILTIN_PRESETS]

    def refresh_presets(self, select=None):
        dpg.configure_item("p_preset", items=self.preset_names())
        if select is not None:
            dpg.set_value("p_preset", select)

    def on_preset(self, sender, name):
        """Loads the selected preset: starts from default values and applies the differences."""
        if name in BUILTIN_PRESETS:
            desc, vals = BUILTIN_PRESETS[name]
        elif name in self.user_presets:
            desc, vals = "Your preset.", self.user_presets[name]
        else:
            return
        full = dict(self.defaults)
        full.update(vals)
        for attr in PRESET_ATTRS:
            v = clean_param(attr, full[attr])
            if v is None:
                continue
            setattr(self.a, attr, v)
            dpg.set_value("p_" + attr, str(v) if PARAM_BY_ATTR[attr][3] == "combo" else v)
        dpg.set_value("preset_info", desc)
        dpg.set_value("preset_name", "" if name in BUILTIN_PRESETS else name)
        self.preset_ref = name
        self.refresh_diff()
        self.status = f"preset '{name}' loaded"
        self.request_compute()

    def preset_desc(self, name):
        if name in BUILTIN_PRESETS:
            return BUILTIN_PRESETS[name][0]
        return "Your preset." if name in self.user_presets else ""

    def ref_values(self, name):
        vals = BUILTIN_PRESETS[name][1] if name in BUILTIN_PRESETS else self.user_presets.get(name, {})
        full = dict(self.defaults)
        full.update(vals)
        out = {}
        for k, v in full.items():
            v = clean_param(k, v)
            if v is not None:
                out[k] = v
        return out

    def refresh_diff(self):
        """Marks parameters that differ from the reference preset and lists which ones."""
        ref = self.preset_ref
        vals = self.ref_values(ref)
        fmt = lambda v: f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
        changed = []
        for attr in PRESET_ATTRS:
            cur, r = getattr(self.a, attr), vals.get(attr)
            if r is None:
                continue
            kind = PARAM_BY_ATTR[attr][3]
            diff = (abs(float(cur) - float(r)) > 1e-9) if kind in ("float", "int") else str(cur) != str(r)
            tag, label = "p_" + attr, PARAM_BY_ATTR[attr][2]
            if dpg.does_item_exist(tag):
                dpg.bind_item_theme(tag, self.th_changed if diff else 0)
                dpg.configure_item(tag, label=label + (" *" if diff else ""))
            if diff:
                changed.append(f"{label}: {fmt(r)} -> {fmt(cur)}")
        if dpg.does_item_exist("preset_diff_short"):
            dpg.set_value("preset_diff_short", f"{len(changed)} changed" if changed else "")
        if not dpg.does_item_exist("preset_diff"):
            return
        dpg.set_value("preset_info", self.preset_desc(ref))
        if changed:
            shown = "; ".join(changed[:6]) + (f"; and {len(changed) - 6} more" if len(changed) > 6 else "")
            dpg.set_value("preset_diff", f"{len(changed)} changed from '{ref}' (highlighted in orange):\n{shown}")
        else:
            dpg.set_value("preset_diff", f"Identical to '{ref}'.")
        dpg.configure_item("b_pre_reset", show=bool(changed), label=f"Reset to preset '{ref}'")

    def reset_to_preset(self):
        self.on_preset(None, self.preset_ref)

    def write_user_presets(self):
        path = presets_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.user_presets, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)

    def save_preset(self):
        name = dpg.get_value("preset_name").strip()
        if not name:
            self.status = "enter a name for the preset"
            return
        if name in BUILTIN_PRESETS:
            self.status = f"'{name}' is a built-in preset, choose a different name"
            return
        self.user_presets[name] = {attr: getattr(self.a, attr) for attr in PRESET_ATTRS}
        try:
            self.write_user_presets()
        except OSError as e:
            self.status = f"error saving preset: {e}"
            return
        self.refresh_presets(name)
        self.preset_ref = name
        self.refresh_diff()
        self.status = f"preset '{name}' saved"

    def delete_preset(self):
        name = dpg.get_value("p_preset")
        if name in BUILTIN_PRESETS:
            self.status = "built-in presets cannot be deleted"
            return
        if name not in self.user_presets:
            self.status = "select one of your presets first"
            return
        del self.user_presets[name]
        try:
            self.write_user_presets()
        except OSError as e:
            self.status = f"error saving: {e}"
            return
        self.refresh_presets("")
        if self.preset_ref == name:
            self.preset_ref = "Default"
            self.refresh_diff()
        dpg.set_value("preset_info", "")
        self.status = f"preset '{name}' deleted"

    def on_crop(self, sender, value):
        self.a.crop = CROPS[value]
        is_vr = self.a.crop in ("left", "right", "top", "bottom")
        dpg.configure_item("p_vr_zoom", show=is_vr)
        self.dirty_view = True

    def on_vr_zoom(self, sender, value):
        self._record_slider(sender, "vr_zoom", "%.0f")
        self.a.vr_zoom = value / 100.0
        self.dirty_view = True

    def _update_vr_proj_visibility(self):
        proj = getattr(self.a, "projection", "none") or "none"
        if dpg.does_item_exist("p_in_fov"):
            dpg.configure_item("p_in_fov", show=proj == "fisheye")
        for tag in ("p_out_fov", "p_yaw", "p_pitch", "p_projection_prescale"):
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, show=proj != "none")

    def on_projection(self, sender, value):
        self._record_slider(sender)
        self.a.projection = value
        self._update_vr_proj_visibility()
        self.dirty_view = True

    def on_in_fov(self, sender, value):
        self._record_slider(sender)
        self.a.in_fov = value
        self.dirty_view = True

    def on_out_fov(self, sender, value):
        self._record_slider(sender)
        self.a.out_fov = value
        self.dirty_view = True

    def on_yaw(self, sender, value):
        self._record_slider(sender)
        self.a.yaw = value
        self.dirty_view = True

    def on_pitch(self, sender, value):
        self._record_slider(sender)
        self.a.pitch = value
        self.dirty_view = True

    def on_projection_prescale(self, sender, value):
        self._record_slider(sender)
        self.a.projection_prescale = int(value)
        self.dirty_view = True

    def on_speed(self, sender, value):
        self.speed = float(value.rstrip("x"))

    def on_playhead(self, sender):
        self.drag_until = time.time() + 0.25
        self.set_time(dpg.get_value(sender))

    def toggle_play(self):
        self.playing = not self.playing
        self.last_tick = time.perf_counter()

    def frame_step(self, n):
        """Left and right arrow keys: one frame back or forward (signals follow the cursor)."""
        if self.src is None:
            return
        self.scrub_to(self.t + n / self.fps())

    def keyframe_step(self, forward):
        """Up and down arrow keys: jump to the next/previous funscript keyframe. Uses the computed
        result if available, otherwise the keyframes of a loaded .funscript (no flow needed)."""
        if self.src is None:
            return
        pts = self.res["pts"] if self.res is not None else self.loaded_pts
        if not pts:
            return
        cur_ms = self.t * 1000.0
        times = [p[0] for p in pts]
        if forward:
            later = [t for t in times if t > cur_ms + 1e-6]
            nt = min(later) if later else times[-1]
        else:
            earlier = [t for t in times if t < cur_ms - 1e-6]
            nt = max(earlier) if earlier else times[0]
        self.scrub_to(nt / 1000.0)

    def set_time(self, t):
        r = self.res
        if r is not None:
            t = min(max(t, r["t"][0]), r["t"][-1])
        self.t = t
        self.dirty_view = True

    # -------------------------------------------------- region and zoom (mouse)
    def set_mode(self, mode):
        # "rt_region" (screen-capture region, Live Processing) has nothing to do with the open
        # video's chapters -- skip the offline chapter-activation side effect for it.
        if mode not in ("none", "rt_region") and self.src is not None and not self.bulk:
            ci = self.chapter_at(self.t)
            if ci != self.active and not self.busy():
                self.activate(ci, jump=False)
        self.mode = mode
        label = dict(SEL_MODES).get(mode)
        if label is not None:
            dpg.set_value("sel_mode", label)
        self.axis_drag = None
        self.rect_reset = mode in ("region", "zoom", "rt_region")
        self.dirty_view = True

    def place_rect(self):
        """Places the rectangle at the current selection (or centred), in screen pixels (origin top-left)."""
        ox, oy, fw, fh = self.view
        spec = self.a.region if self.mode == "region" else self.a.zoom if self.mode == "zoom" else None
        f = [0.2, 0.2, 0.8, 0.8]
        if spec:
            f = [float(v) for v in spec.split(":")]
        self.sel = [ox + f[0] * fw, oy + f[1] * fh, ox + f[2] * fw, oy + f[3] * fh]
        self.dirty_view = True

    def rect_fractions(self):
        x0, y0, x1, y1 = self.sel
        ox, oy, fw, fh = self.view
        fx0, fx1 = (min(x0, x1) - ox) / fw, (max(x0, x1) - ox) / fw
        fy0, fy1 = (min(y0, y1) - oy) / fh, (max(y0, y1) - oy) / fh
        c = lambda v: min(max(v, 0.0), 1.0)
        return c(fx0), c(fy0), c(fx1), c(fy1)

    def mouse_px(self):
        """Mouse position over the video in canvas pixels, or None if outside the image."""
        if not dpg.is_item_hovered("vplot"):
            return None
        px, py = dpg.get_plot_mouse_pos()
        if not (0 <= px <= CW and 0 <= py <= CH):
            return None
        return px, CH - py

    def handle_mouse(self):
        """Draw, move or resize the rectangle with the mouse (dpg's drag_rect was not visible in this plot)."""
        if self.mode in ("axis", "axisangle"):
            down = dpg.is_mouse_button_down(0)
            m = self.mouse_px()
            if down and m is not None:
                if self.axis_drag is None:
                    self.axis_drag = [m[0], m[1], m[0], m[1]]
                else:
                    self.axis_drag[2:] = list(m)
                self.dirty_view = True
            elif not down and self.axis_drag is not None:
                x0, y0, x1, y1 = self.axis_drag
                self.axis_drag = None
                n = float(np.hypot(x1 - x0, y1 - y0))
                if n >= 14:
                    if self.mode == "axis":
                        self.set_axis_ref_from_screen((x1 - x0) / n, (y1 - y0) / n)
                    else:
                        self.set_chap_axis_from_screen((x1 - x0) / n, (y1 - y0) / n)
                    self.set_mode("none")
                self.dirty_view = True
            return
        if self.mode == "none" or self.sel is None:
            self.drag = None
            return
        down = dpg.is_mouse_button_down(0)
        m = self.mouse_px()
        if down and self.drag is None and m is not None:
            x, y = m
            x0, y0, x1, y1 = self.sel
            lx, hx, ly, hy = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
            e = 9
            near_x = [("l", abs(x - lx)), ("r", abs(x - hx))]
            near_y = [("t", abs(y - ly)), ("b", abs(y - hy))]
            inside = lx - e <= x <= hx + e and ly - e <= y <= hy + e
            ex = min(near_x, key=lambda q: q[1]) if inside else None
            ey = min(near_y, key=lambda q: q[1]) if inside else None
            sx = ex[0] if ex and ex[1] <= e else None
            sy = ey[0] if ey and ey[1] <= e else None
            if sx or sy:
                self.drag = ("edge", sx, sy)
            elif inside:
                self.drag = ("move", x - lx, y - ly, hx - lx, hy - ly)
            else:
                self.drag = ("new", x, y)
        elif not down:
            self.drag = None
        if self.drag is not None and m is not None:
            x, y = m
            ox, oy, fw, fh = self.view
            x = min(max(x, ox), ox + fw)
            y = min(max(y, oy), oy + fh)
            d = self.drag
            lx, hx = min(self.sel[0], self.sel[2]), max(self.sel[0], self.sel[2])
            ly, hy = min(self.sel[1], self.sel[3]), max(self.sel[1], self.sel[3])
            if d[0] == "new":
                lx, hx, ly, hy = min(d[1], x), max(d[1], x), min(d[2], y), max(d[2], y)
            elif d[0] == "move":
                w, h = d[3], d[4]
                lx = min(max(x - d[1], ox), ox + fw - w)
                ly = min(max(y - d[2], oy), oy + fh - h)
                hx, hy = lx + w, ly + h
            else:
                if d[1] == "l": lx = min(x, hx - 4)
                if d[1] == "r": hx = max(x, lx + 4)
                if d[2] == "t": ly = min(y, hy - 4)
                if d[2] == "b": hy = max(y, ly + 4)
            self.sel = [lx, ly, hx, hy]
            self.dirty_view = True

    def draw_sel(self, canvas):
        if self.mode == "axis":
            fl.put(canvas, "drag toward 100", (10, CH - 10), 0.5, (255, 220, 0))
            if self.axis_drag is not None:
                x0, y0, x1, y1 = [int(v) for v in self.axis_drag]
                cv2.arrowedLine(canvas, (x0, y0), (x1, y1), (255, 220, 0), 3, tipLength=0.18)
                fl.put(canvas, "100", (x1 + 6, y1 - 6), 0.5, (255, 220, 0))
            return
        if self.mode == "axisangle":
            fl.put(canvas, "drag to set the motion axis", (10, CH - 10), 0.5, (255, 220, 0))
            if self.axis_drag is not None:
                x0, y0, x1, y1 = [int(v) for v in self.axis_drag]
                cv2.line(canvas, (x0, y0), (x1, y1), (255, 220, 0), 3)
            return
        if self.mode == "none" or self.sel is None:
            return
        x0, y0, x1, y1 = [int(round(v)) for v in self.sel]
        x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        col = (0, 200, 255) if self.mode == "region" else (255, 160, 0)
        ov = canvas.copy()
        cv2.rectangle(ov, (x0, y0), (x1, y1), col, -1)
        canvas[:] = cv2.addWeighted(canvas, 0.78, ov, 0.22, 0)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), col, 2)
        for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1), ((x0 + x1) // 2, y0), ((x0 + x1) // 2, y1),
                       (x0, (y0 + y1) // 2), (x1, (y0 + y1) // 2)):
            cv2.rectangle(canvas, (cx - 4, cy - 4), (cx + 4, cy + 4), (255, 255, 255), -1)
            cv2.rectangle(canvas, (cx - 4, cy - 4), (cx + 4, cy + 4), col, 1)

    def apply_selection(self):
        if self.mode in ("none", "axis") or (self.res is None and self.mode == "region"):
            return
        x0, y0, x1, y1 = self.rect_fractions()
        if x1 - x0 < 0.03 or y1 - y0 < 0.03:
            self.status = "selection too small"
            return
        if self.mode == "rt_region":
            self._apply_rt_region_selection(x0, y0, x1, y1)
            self.set_mode("none")
            return
        spec = f"{x0:.4f}:{y0:.4f}:{x1:.4f}:{y1:.4f}"
        if self.mode == "region":
            if self.geometry_stale():
                self.status = "process chapter before choosing the region (crop or zoom changed)"
                return
            self.a.region = spec
            self.request_compute()
        else:
            self.a.zoom = spec               # preview only; flow recalculates on button press
            self.a.region = None
        self.update_sel_text()
        self.sync_chapter()
        self.set_mode("none")

    def _apply_rt_region_selection(self, fx0, fy0, fx1, fy1):
        """Converts a fractional drag-selection on the Live Processing preview into absolute
        compositor-output pixel coordinates, using the geometry the running ScreenSource was
        actually started with (self.rt_live_capture_geom) -- not the possibly-since-edited
        rt_capture_* fields, so the mapping always matches what's actually on screen in the
        preview. Restarts capture with the refined geometry if it was running, since wf-recorder's
        capture area is fixed for the life of the process."""
        geom = self.rt_live_capture_geom
        if geom is None:
            self.status = "start Live Processing first, to have a live preview to select from"
            return
        gx, gy, gw, gh = geom
        self.rt_capture_x = gx + int(round(fx0 * gw))
        self.rt_capture_y = gy + int(round(fy0 * gh))
        self.rt_capture_width = max(2, int(round((fx1 - fx0) * gw)))
        self.rt_capture_height = max(2, int(round((fy1 - fy0) * gh)))
        for tag, val in (("p_rt_x", self.rt_capture_x), ("p_rt_y", self.rt_capture_y),
                          ("p_rt_w", self.rt_capture_width), ("p_rt_h", self.rt_capture_height)):
            if dpg.does_item_exist(tag):
                dpg.set_value(tag, val)
        was_running = self.rt_engine is not None
        if was_running:
            self.stop_realtime()
            self.start_realtime()
        self.status = (f"capture region set to {self.rt_capture_width}x{self.rt_capture_height} "
                        f"at {self.rt_capture_x},{self.rt_capture_y}"
                        + (", restarted capture" if was_running else ""))

    def clear_selection(self):
        if self.mode == "axis":                  # clearing direction reverts to the settings default
            self.chapters[self.active]["axis_ref"] = None
            dpg.set_value("chap_axmode", AXMODES[0])
            self.set_mode("none")
            self.chapter_changed()
            return
        if self.mode == "axisangle":              # cancel drawing without touching region/zoom
            self.set_mode("none")
            return
        if self.mode == "rt_region":               # cancel without touching the capture geometry
            self.set_mode("none")
            return
        if self.mode == "region" or (self.mode == "none" and self.a.region and not self.a.zoom):
            self.a.region = None
            self.request_compute()
        else:
            self.a.zoom = None
            self.a.region = None
            self.dirty_view = True
        self.update_sel_text()
        self.sync_chapter()
        self.set_mode("none")

    def update_warning(self):
        rs = self.stale_reasons()
        no_flow = self.sig is None and self.src is not None and not self.busy()
        mismatch = self.cache_mismatch()
        key = (tuple(rs), no_flow, mismatch)
        if key == getattr(self, "warn_key", None):
            return
        self.warn_key = key
        if dpg.does_item_exist("btn_match_cache"):
            dpg.configure_item("btn_match_cache", show=mismatch)
        if no_flow:
            self.warn_text = ("Warning: this video has no computed flow yet. Set the crop and zoom while watching "
                              "the video, then click Process Chapter when ready.")
            dpg.bind_item_theme("btn_flow", self.th_stale)
        elif rs:
            geo = self.geometry_stale()
            msg = ("Warning: you changed " + ", ".join(rs) + ". The plot and signals still use the old flow; "
                   "click Process Chapter to update them.")
            if geo:
                msg += " Meanwhile the video shows a preview with the new crop."
            self.warn_text = msg
            dpg.bind_item_theme("btn_flow", self.th_stale)
        else:
            self.warn_text = ""
            dpg.bind_item_theme("btn_flow", self.th_ok)

    def update_sel_text(self):
        dpg.set_value("sel_text", f"region: {'fixed' if self.a.region else 'automatic'}   "
                                  f"zoom: {('active' if not self.geometry_stale() else 'set, needs recalculation') if self.a.zoom else 'none'}")

    def save(self):
        path = dpg.get_value("out_path")
        dual = getattr(self.a, "dual_axis", False)
        axis2_id = getattr(self.a, "axis2_id", "L2")
        path2 = fl.axis2_path(path, axis2_id) if dual else None
        if self.folder_items and os.path.exists(path) and not dpg.get_value("b_over"):
            self.status = "script already exists — tick 'redo existing scripts' to overwrite"
            return
        if len(self.chapters) > 1:
            self.sync_chapter()
            missing = [str(i + 1) for i in range(len(self.chapters))
                     if not self.chapters[i].get("excluded")
                     and not fl.flow_available(fl.chapter_args(self.a, self.chapters, i))]
            if missing:
                self.status = "missing flow for chapters " + ", ".join(missing) + ': use "Compute flow for all chapters"'
                return
            try:
                ch_result = fl.process_chapters(copy.copy(self.a), self.chapters)
                if dual:
                    pts, pts2 = ch_result
                else:
                    pts, pts2 = ch_result, None
                n = fl.write_funscript(path, pts)
                extra = ""
                if dual and pts2:
                    fl.write_funscript(path2, pts2)
                    extra = f" + {len(pts2)} {axis2_id}"
                self.status = f"saved: {n}{extra} actions in {path} ({len(self.chapters)} chapters)" + self._copy_proxy_scripts()
                if self.folder_items:
                    self.open_path_refresh()
            except (OSError, Exception) as e:
                self.status = f"error saving: {e}"
            return
        if self.res is None:
            return
        try:
            n = fl.write_funscript(path, self.res["pts"])
            extra = ""
            if dual and self.res.get("pts2"):
                fl.write_funscript(path2, self.res["pts2"])
                extra = f" + {len(self.res['pts2'])} {axis2_id}"
            self.status = f"saved: {n}{extra} actions in {path}" + self._copy_proxy_scripts()
            if self.folder_items:
                self.open_path_refresh()
        except OSError as e:
            self.status = f"error saving: {e}"

    def _copy_proxy_scripts(self):
        """If the open video is a pre-downscale proxy, copies the funscript(s) just written for
        it to the original video's path too (see pretranscode.copy_funscripts_to_source). Returns
        a short suffix to append to a status message, or "" if not a proxy."""
        if not self.is_proxy:
            return ""
        written = pretranscode.copy_funscripts_to_source(self.a.video)
        return f" (also copied for {os.path.basename(self.proxy_source)})" if written else ""

    def on_export_cfg(self, sender, app_data):
        path = app_data.get("file_path_name", "")
        if not path:
            return
        if not path.endswith(".json"):
            path += ".json"
        try:
            data = {}
            for spec in PARAMS:
                _, attr, _, kind, _, _, _, _ = spec
                val = getattr(self.a, attr, None)
                if val is not None:
                    data[attr] = val
            with open(path, "w") as f:
                import json as _json
                _json.dump(data, f, indent=2)
            self.status = f"settings exported: {path}"
        except OSError as e:
            self.status = f"export error: {e}"

    def on_import_cfg(self, sender, app_data):
        path = app_data.get("file_path_name", "")
        if not path or not os.path.exists(path):
            return
        try:
            import json as _json
            with open(path) as f:
                data = _json.load(f)
            for spec in PARAMS:
                _, attr, _, kind, lo, hi, _, stage = spec
                if attr in data:
                    val = data[attr]
                    setattr(self.a, attr, val)
                    tag = "p_" + attr
                    if dpg.does_item_exist(tag):
                        if kind == "bool":
                            dpg.set_value(tag, bool(val))
                        elif kind == "float":
                            dpg.set_value(tag, float(val))
                        elif kind == "int":
                            dpg.set_value(tag, int(val))
                        else:
                            dpg.set_value(tag, str(val))
            self.need_compute = True
            self.last_change = time.time()
            self.status = f"settings imported: {path}"
        except (OSError, Exception) as e:
            self.status = f"import error: {e}"

    def open_path_refresh(self):
        """Re-reads which videos already have a script (preserves marks)."""
        marked = {v for v in self.rows if self.is_marked(v)}
        self.fill_folder(list(self.rows), marked)

    # ------------------------------------------------------------ chapters
    def default_chapters(self):
        return [{"start": 0.0, "zoom": None, "region": None, "invert": False, "axis_ref": None, "axis": None, "axis_angle": None, "why": None}]

    def eff_invert(self):
        """Effective invert for the active chapter: global invert XOR chapter invert."""
        return bool(self.a.invert) != bool(self.chapters[self.active].get("invert"))

    def on_chap_invert(self, sender, value):
        if not self.a.video:
            return
        self.chapters[self.active]["invert"] = bool(value)
        self.write_chapters_file()
        self.refresh_chapters()
        self.request_compute()

    def on_chap_exclude(self, sender, value):
        if not self.a.video:
            return
        self.chapters[self.active]["excluded"] = bool(value)
        self.write_chapters_file()
        self.refresh_chapters()

    @staticmethod
    def ref_text(ref):
        """Chapter axis-ref in compact form: an angle (90°) or a name string."""
        try:
            return f"{int(round(float(ref)))}°"
        except (TypeError, ValueError):
            return str(ref)

    def apply_chap_axis(self):
        """Applies the selected direction from the list and angle slider. Only applied here, not while dragging."""
        if not self.a.video:
            return
        value = dpg.get_value("chap_axmode")
        c = self.chapters[self.active]
        if value == AXMODES[0]:
            c["axis_ref"] = None
        elif value == "angle":
            c["axis_ref"] = str(int(dpg.get_value("chap_ang")))
        else:
            c["axis_ref"] = value
        self.chapter_changed()

    def apply_chap_axis_mode(self):
        if not self.a.video:
            return
        value = dpg.get_value("chap_axis")
        c = self.chapters[self.active]
        if value == "inherit":
            c["axis"] = None
            c["axis_angle"] = None
        elif value == "angle":
            c["axis"] = "angle"
            c["axis_angle"] = float(dpg.get_value("chap_axis_ang"))
        else:
            c["axis"] = value
            c["axis_angle"] = None
        self.chapter_changed()

    def chapter_changed(self):
        self.write_chapters_file()
        self.refresh_chapters()
        self.request_compute()

    def set_axis_ref_from_screen(self, ux, uy):
        """Sets the chapter axis-ref from a screen direction where the user wants 100 to point.
        'invert' swaps the direction afterwards, so the effective invert is undone here."""
        s = -1.0 if self.eff_invert() else 1.0
        deg = int(round(np.degrees(np.arctan2(s * uy, s * ux)))) % 360
        self.chapters[self.active]["axis_ref"] = str(deg)
        dpg.set_value("chap_ang", deg)
        dpg.set_value("chap_axmode", "angle")
        self.chapter_changed()

    def set_chap_axis_from_screen(self, ux, uy):
        """Locks the chapter's motion axis to the angle of a line drawn on the video."""
        deg = float(np.degrees(np.arctan2(uy, ux))) % 360
        self.chapters[self.active]["axis"] = "angle"
        self.chapters[self.active]["axis_angle"] = deg
        dpg.set_value("chap_axis", "angle")
        dpg.set_value("chap_axis_ang", deg)
        dpg.configure_item("chap_axis_ang", show=True)
        self.chapter_changed()

    def chapter_end(self, i):
        if i + 1 < len(self.chapters):
            return self.chapters[i + 1]["start"]
        return self.src.dur if self.src else 1e9

    def chapter_at(self, t):
        k = 0
        for i, c in enumerate(self.chapters):
            if c["start"] <= t + 1e-6:
                k = i
        return k

    def apply_chapter_args(self):
        """Applies the active chapter's time offset, zoom and region to the namespace."""
        a, c = self.a, self.chapters[self.active]
        a.zoom, a.region = c.get("zoom"), c.get("region")
        if len(self.chapters) > 1:
            a.start = c["start"]
            a.duration = (self.chapter_end(self.active) - c["start"]) if self.active + 1 < len(self.chapters) else 0.0
            a.cache_tag = f".ch{self.active}"
        else:
            a.start, a.duration, a.cache_tag = 0.0, 0.0, ""

    def sync_chapter(self):
        """Saves the current zoom and region into the active chapter and writes the chapters file."""
        if not self.a.video:
            return
        c = self.chapters[self.active]
        c["zoom"], c["region"] = self.a.zoom, self.a.region
        self.write_chapters_file()
        self.refresh_chapters()

    def write_chapters_file(self, auto=False):
        """Writes the chapters file next to the video. auto marks a file from detection: the batch can
        redo it, but any manual edit removes that mark."""
        path = fl.chapters_file(self.a.video)
        trivial = (len(self.chapters) == 1 and not self.chapters[0]["zoom"] and not self.chapters[0]["region"]
                   and not self.chapters[0].get("invert") and not self.chapters[0].get("axis_ref")
                   and not self.chapters[0].get("axis"))
        try:
            if trivial:
                if os.path.exists(path):
                    os.remove(path)
            else:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"auto": bool(auto), "chapters": self.chapters}, f, ensure_ascii=False, indent=1)
        except OSError:
            pass

    def refresh_chapters(self):
        if not dpg.does_item_exist("chap_list"):
            return
        items = []
        for i, c in enumerate(self.chapters):
            end = self.chapter_end(i)
            b = fl.chapter_args(self.a, self.chapters, i) if self.a.video else None
            ok = bool(b) and fl.flow_available(b)
            ax_tag = (f"  axis:{c['axis']}" + (f"@{c['axis_angle']:.0f}°" if c.get("axis_angle") is not None else "")) if c.get("axis") else ""
            tags = ("100 -> " + self.ref_text(c["axis_ref"]) + "  " if c.get("axis_ref") else "") + ("zoom" if c["zoom"] else "no zoom") + (" + region" if c["region"] else "") + (" + inverted" if c.get("invert") else "") + (" [excluded]" if c.get("excluded") else "") + ax_tag + ("  [flow ok]" if ok else "")
            items.append(f"{i + 1}. {fmt_time(c['start'])} a {fmt_time(end)}  {tags}")
        self.chap_items = items
        dpg.configure_item("chap_list", items=items, num_items=min(max(len(items), 2), 6))
        dpg.set_value("chap_list", items[self.active])
        dpg.set_value("chap_inv", bool(self.chapters[self.active].get("invert")))
        if dpg.does_item_exist("chap_excl"):
            dpg.set_value("chap_excl", bool(self.chapters[self.active].get("excluded")))
        ar = self.chapters[self.active].get("axis_ref")
        try:
            float(ar)
            dpg.set_value("chap_axmode", "angle")
            dpg.set_value("chap_ang", int(round(float(ar))) % 360)
        except (TypeError, ValueError):
            dpg.set_value("chap_axmode", ar if ar in AXMODES else AXMODES[0])
        ax = self.chapters[self.active].get("axis") or "inherit"
        if dpg.does_item_exist("chap_axis"):
            dpg.set_value("chap_axis", ax)
        if dpg.does_item_exist("chap_axis_ang"):
            ang = self.chapters[self.active].get("axis_angle")
            if ang is not None:
                dpg.set_value("chap_axis_ang", float(ang))
            dpg.configure_item("chap_axis_ang", show=(ax == "angle"))
        n = len(self.chapters)
        dpg.set_value("chap_text", "single chapter (whole video)" if n == 1 else
                      f"{n} chapters. Zoom or region applies to the chapter where the cursor is.")
        self.ov_dirty = True            # overview shows chapters
        self.need_ov = n > 1

    def reset_flow_state(self, request=True):
        """Drops the current flow and results. Reads the cache if it exists, otherwise shows a warning (nothing computes automatically)."""
        self.res, self.flow, self.pending, self.error = None, None, None, None
        self.pending_flow = None
        self.worker_flow = None
        self.sig = None
        self.worker_sig = None
        self.cur_win = -1
        self.warn_key = None
        if request and (self.auto_flow or self.cache_ok()):
            self.request_flow()
        else:
            self.status = "no flow computed"
        self._show_loaded_pts()
        self.dirty_view = True

    def _show_loaded_pts(self):
        """Populate the funscript timeline series from the loaded script (fallback when there is no flow result)."""
        if self.res is not None or self.loaded_pts is None:
            return
        if not dpg.does_item_exist("s_kf"):
            return
        kx = [p[0] / 1000.0 for p in self.loaded_pts]
        ky = [float(p[1]) for p in self.loaded_pts]
        dpg.set_value("s_kf", [kx, ky])
        # Build continuous line by interpolating keyframes at ~30 fps
        if kx:
            t0, t1 = kx[0], kx[-1]
            dur = self.src.dur if (self.src and self.src.dur < 1e8) else t1
            t1 = max(t1, dur)
            n = max(2, int((t1 - t0) * 30))
            t_arr = np.linspace(t0, t1, n)
            fs_arr = np.interp(t_arr, kx, ky)
            dpg.set_value("s_fs", [t_arr.tolist(), fs_arr.tolist()])
            span = max(t1 - t0, 1.0)
            for i in range(2):
                dpg.set_axis_limits(f"tx{i}", t0, t0 + min(span, 25.0))

    def activate(self, i, jump=True):
        if self.busy():
            self.status = "wait for the computation to finish (or cancel) before switching chapters"
            return False
        if self.res is not None and not self.geometry_stale():
            try:                     # the outgoing chapter is shown in the overview without waiting for recalculation
                self.ov_other[self.active] = self.ov_series_res(self.res, self.fps())
                self.ov_other2[self.active] = self.ov_series_res2(self.res, self.fps())
                self.ov_memo.pop(self.active, None)
            except Exception:
                pass
        self.active = i
        self.apply_chapter_args()
        self.set_mode("none")
        self.update_sel_text()
        if jump:
            self.set_time(self.chapters[i]["start"])
        self.reset_flow_state()
        self.refresh_chapters()
        return True

    def on_pick_chapter(self, sender, value):
        try:
            i = int(value.split(".")[0]) - 1
        except ValueError:
            return
        if i != self.active:
            if not self.activate(i):
                dpg.set_value("chap_list", self.chap_items[self.active])

    def new_chapter(self):
        t = self.t
        j = self.chapter_at(t)
        if t - self.chapters[j]["start"] < 1.0 or self.chapter_end(j) - t < 1.0:
            self.status = "place the cursor at least 1 s from the chapter edges to split it"
            return
        if self.busy():
            self.status = "wait for the computation to finish (or cancel) before creating a chapter"
            return
        self.sync_chapter()
        self.chapters.insert(j + 1, {"start": round(float(t), 2), "zoom": self.chapters[j]["zoom"], "region": None, "invert": False,
                              "axis_ref": None, "axis": None, "axis_angle": None, "why": "manual"})
        self.ov_other, self.ov_other2, self.ov_memo = {}, {}, {}
        self.write_chapters_file()
        self.activate(j + 1, jump=False)

    def remove_all_chapters(self):
        if len(self.chapters) == 1:
            self.status = "already one chapter"
            return
        if self.busy():
            self.status = "wait for the computation to finish (or cancel) before removing"
            return
        self.chapters = self.default_chapters()
        self.ov_other, self.ov_other2, self.ov_memo = {}, {}, {}
        self.write_chapters_file()
        self.activate(0, jump=False)
        self.status = "all chapters removed"

    def remove_chapter(self):
        if len(self.chapters) == 1:
            self.status = "there is only one chapter"
            return
        if self.busy():
            self.status = "wait for the computation to finish (or cancel) before removing"
            return
        if self.active == 0:
            del self.chapters[1]          # the first remains and absorbs the next
            self.status = "chapter 2 merged into chapter 1"
        else:
            del self.chapters[self.active]  # o anterior passa a ocupar o seu tempo
        self.ov_other, self.ov_other2, self.ov_memo = {}, {}, {}
        self.write_chapters_file()
        self.activate(max(self.active - 1, 0), jump=False)

    def suggest_chapters(self):
        """Detects chapters in the whole video (no zoom). If manual work exists, asks to click again."""
        if self.src is None or self.bulk or self.busy():
            return
        work = len(self.chapters) > 1 or any(c.get("zoom") or c.get("region") or c.get("invert") or c.get("axis_ref")
                                              for c in self.chapters)
        if work and time.time() - self.suggest_armed > 6.0:
            self.suggest_armed = time.time()
            self.status = "chapters or settings already exist: click again within 6 s to replace them"
            dpg.configure_item("btn_suggest", label="Click again to replace current chapters")
            return
        self.suggest_armed = 0.0
        dpg.configure_item("btn_suggest", label="Suggest chapters (automatic)")
        base = copy.copy(self.a)
        self.bulk = True
        self.cancel_flag = False
        threading.Thread(target=self.suggest_run, args=(base,), daemon=True).start()

    def suggest_run(self, base):
        try:
            self.start_progress("Computing full video flow for chapter detection")
            fa = fl._full_args(base)
            fa.zoom, fa.region = None, None
            dx, dy, mag = fl.load_or_extract(fa, self.on_progress)
            self.status = "Detecting chapters..."
            chs = fl.detect_chapters(dx, dy, mag, fa.fps, fa)
            self.suggested = chs
            self.status = f"{len(chs)} chapter(s) detected"
        except fl.Cancelled:
            self.status = "detection cancelled"
        except (Exception, SystemExit) as e:
            self.status = f"detection error: {e}"
        finally:
            self.prog_prefix = ""
            self.bulk = False
            self.cancel_flag = False
            self.progress = 0.0

    def apply_suggested(self):
        chs, self.suggested = self.suggested, None
        self.chapters = chs
        self.active = 0
        self.ov_other, self.ov_other2, self.ov_memo = {}, {}, {}
        self.write_chapters_file(auto=True)
        self.apply_chapter_args()
        self.set_mode("none")
        self.update_sel_text()
        self.set_time(0.0)
        self.reset_flow_state()
        self.refresh_chapters()

    def start_chapters_flow(self):
        """Computes the flow for all chapters in sequence (each cached separately)."""
        if self.bulk or self.busy() or self.src is None:
            return
        self.sync_chapter()
        chs = [dict(c) for c in self.chapters]
        base = copy.copy(self.a)
        self.bulk = True
        self.cancel_flag = False
        threading.Thread(target=self.chapters_run, args=(chs, base), daemon=True).start()

    def chapters_run(self, chs, base):
        cancelled, failed = False, []
        try:
            for i in range(len(chs)):
                if self.cancel_flag:
                    cancelled = True
                    break
                self.start_progress(f"Chapter {i + 1}/{len(chs)}")
                b = fl.chapter_args(base, chs, i)
                try:
                    fl.flow_for(b, self.on_progress)
                except fl.Cancelled:
                    cancelled = True
                    break
                except (Exception, SystemExit) as e:
                    failed.append(f"{i + 1}: {e}")
        finally:
            self.bulk = False
            self.cancel_flag = False
            self.progress = 0.0
            self.prog_prefix = ""
            self.status = "chapters: " + ("cancelled" if cancelled else (f"{len(failed)} failed" if failed else "all flows ready"))
            self.chap_done = True

    # ------------------------------------------------------------- online
    def build_online_panel(self):
        self.txt("head", "Online")
        if not online.yt_dlp_available():
            self.txt("warn", "yt-dlp not found on PATH — install it, or add pkgs.yt-dlp to shell.nix, "
                             "to use this.", wrap=320)
        dpg.add_input_text(label="video URL (or playlist)", tag="p_online_url", width=260, hint="https://...")
        dpg.add_checkbox(label="process after download", tag="p_online_process", default_value=True)
        dpg.add_checkbox(label="convert to 3D after processing", tag="p_online_convert", default_value=False)
        dpg.add_slider_int(label="parallel downloads", tag="p_online_parallel", min_value=1, max_value=4,
                           default_value=2, width=150)
        with dpg.group(horizontal=True):
            dpg.add_button(label="Add to Queue", tag="btn_online_dl", width=230,
                           callback=lambda: self.start_add_to_queue())
            dpg.add_button(label="Cancel", tag="btn_online_cancel", width=-1, show=False,
                           callback=lambda: self.cancel_online_queue())
        self.txt("muted", "", tag="online_status", wrap=320)
        with dpg.child_window(tag="online_queue_list_win", width=-1, height=220, border=True):
            pass

    def start_add_to_queue(self):
        url = (dpg.get_value("p_online_url") or "").strip()
        if not url:
            self.status = "enter a video URL first"
            return
        if not online.yt_dlp_available():
            self.status = "yt-dlp not found on PATH"
            return
        dest = self.folder or (os.path.dirname(self.a.video) if self.a.video else None)
        if not dest:
            dpg.show_item("dlg_dir")
            self.status = "choose a destination folder, then click Add to Queue again"
            return
        do_process = bool(dpg.get_value("p_online_process"))
        do_convert = bool(dpg.get_value("p_online_convert"))
        iw3_out = iw3_fmt = iw3_gpu = None
        if do_convert:
            iw3_out = (dpg.get_value("p_iw3_outdir") or "").strip()
            if not iw3_out:
                self.status = "pick a 3D output folder in the 3D Conversion tab first"
                return
            iw3_fmt = dpg.get_value("p_iw3_format") or "Full SBS"
            iw3_gpu = bool(dpg.get_value("p_iw3_gpu"))
        self.online_cancelled = False
        self.status = "listing URL..."
        threading.Thread(target=self.add_to_queue_run,
                         args=(url, dest, do_process, do_convert, iw3_out, iw3_fmt, iw3_gpu), daemon=True).start()

    def add_to_queue_run(self, url, dest_dir, do_process, do_convert, iw3_out, iw3_fmt, iw3_gpu):
        try:
            urls = online.list_entries(url)
        except Exception as e:
            self.status = f"could not list URL: {e}"
            return
        for u in urls:
            item = {"url": u, "dest_dir": dest_dir, "do_process": do_process, "do_convert": do_convert,
                    "iw3_out": iw3_out, "iw3_fmt": iw3_fmt, "iw3_gpu": iw3_gpu,
                    "stage": "queued", "detail": "", "error": None, "video": None, "proc": None,
                    "iw3_ref": None}
            self.online_items.append(item)
            self.online_pending1.append(item)
        self.status = f"added {len(urls)} video(s) to the queue"

    def _online_log(self, item, line):
        """Records `line` as this item's own current status, shown on its own row in the queue
        list -- not a shared scrolling log, which becomes an unreadable interleaved mess once
        several items are downloading/processing at once."""
        item["detail"] = line[-200:]
        self.status = line[-200:]

    def _maybe_spawn_online_workers(self):
        if self.online_pending1 and self.online_stage1_running < max(1, int(dpg.get_value("p_online_parallel") or 1)):
            parallel = max(1, int(dpg.get_value("p_online_parallel") or 1))
            if self.online_stage1_running == 0:
                # first worker of a fresh batch: bracket global OpenCV thread state the same way
                # process_many() does for folder-batch processing, so concurrent fl.process() calls
                # don't fight over cv2.setNumThreads (which is process-global, not per-thread).
                self._online_cv_old_threads = cv2.getNumThreads()
                share = max(1, (os.cpu_count() or 1) // parallel)
                fl.FIXED_THREADS["on"] = True
                cv2.setNumThreads(share)
            need = min(len(self.online_pending1), parallel - self.online_stage1_running)
            for _ in range(need):
                self.online_stage1_running += 1
                threading.Thread(target=self._online_stage1_worker, daemon=True).start()

    def _online_stage1_worker(self):
        try:
            while True:
                try:
                    item = self.online_pending1.pop(0)
                except IndexError:
                    return
                if self.online_cancelled:
                    item["stage"] = "cancelled"
                    continue
                self._run_online_stage1_item(item)
        finally:
            self.online_stage1_running -= 1
            if self.online_stage1_running == 0 and self._online_cv_old_threads is not None:
                fl.FIXED_THREADS["on"] = False
                cv2.setNumThreads(self._online_cv_old_threads)
                self._online_cv_old_threads = None

    def _run_online_stage1_item(self, item):
        item["stage"] = "downloading"
        try:
            video = online.download_video(item["url"], item["dest_dir"],
                                          progress=lambda l: self._online_log(item, l),
                                          on_proc=lambda p: item.__setitem__("proc", p))
        except Exception as e:
            item["stage"] = "cancelled" if self.online_cancelled else "failed"
            item["error"] = None if self.online_cancelled else str(e)
            return
        item["video"], item["proc"] = video, None
        self.refresh_dirs.add(item["dest_dir"])
        if self.online_cancelled:
            item["stage"] = "cancelled"
            return
        if item["do_process"]:
            item["stage"] = "processing"
            b = copy.copy(self.a)
            b.video, b.output = video, os.path.splitext(video)[0] + ".funscript"
            b.plot, b.debug = None, None
            b.region, b.zoom = None, None          # each downloaded video is unrelated content
            b.start, b.duration, b.cache_tag = 0.0, 0.0, ""

            def prog(n, total):
                if self.online_cancelled:
                    raise fl.Cancelled()
                item["frac"] = n / total if total else 0.0
                self._online_log(item, f"processing {n}/{total}")
            try:
                fl.process(b, progress=prog)
            except fl.Cancelled:
                item["stage"] = "cancelled"
                return
            except Exception as e:
                item["stage"] = "failed"
                item["error"] = str(e)
                return
        if item["do_convert"]:
            entries, skipped = self.add_videos_to_iw3_queue([video], item["iw3_out"], item["iw3_fmt"],
                                                             item["iw3_gpu"], online_ref=item)
            if skipped:
                item["stage"] = "failed"
                item["error"] = "no .funscript yet -- enable 'process' or script it first"
                return
            item["iw3_ref"] = entries[0]
            item["stage"] = "queued_for_convert"
        else:
            item["stage"] = "done"

    def cancel_online_queue(self):
        self.online_cancelled = True
        self.online_pending1.clear()
        for item in self.online_items:
            if item["stage"] == "downloading" and item.get("proc"):
                try:
                    item["proc"].terminate()
                except Exception:
                    pass
        self.status = "cancelling queue..."

    def _refresh_folder_dir(self, dest_dir):
        """Picks up newly-written files without disturbing whatever the user is currently doing:
        if dest_dir isn't the folder they have open, switches into it (first item of a session);
        if it already is, just rescans the file list in place (no forced video reload)."""
        if self.folder == dest_dir:
            vids = fl.find_videos(dest_dir, False)
            marked = {v for v in self.rows if self.is_marked(v)}
            self.fill_folder(vids, marked)
        else:
            self.open_path(dest_dir)

    def _queue_row_style(self, item):
        stage = item["stage"]
        if stage == "done":
            return (80, 200, 80, 255), 1.0
        if stage in ("failed", "cancelled"):
            return (220, 80, 80, 255), 1.0
        if stage in ("queued", "queued_for_convert"):
            return self.pal["muted"], 0.0
        return (80, 160, 220, 255), item.get("frac", 0.5)   # active, no literal % for most stages

    def _build_queue_row(self, parent, prefix, i):
        with dpg.group(parent=parent, tag=f"{prefix}_row_{i}"):
            dpg.add_text("", tag=f"{prefix}_name_{i}", wrap=300)
            dpg.add_progress_bar(tag=f"{prefix}_bar_{i}", width=-1, default_value=0.0, overlay="")

    def _render_item_queue(self, items, prefix, win_tag, count_attr):
        """Renders `items` (self.online_items or self.iw3_items) as one row per item, each with
        its own coloured status line and progress bar, inside `win_tag`. Replaces the old single
        wrapped-text blob, which became an unreadable run-on paragraph once a queue grew past a
        couple of entries."""
        if not dpg.does_item_exist(win_tag):
            return
        built = getattr(self, count_attr)
        for i in range(built, len(items)):
            self._build_queue_row(win_tag, prefix, i)
        if len(items) != built:
            setattr(self, count_attr, len(items))
            self._scroll_log_to_bottom(win_tag)
        for i, item in enumerate(items):
            name = os.path.basename(item.get("video") or item.get("url") or "?")
            color, frac = self._queue_row_style(item)
            detail = item.get("error") or item.get("detail")
            label = f"{i + 1}. {name} - {item['stage']}"
            if detail and item["stage"] != "done":
                label += f": {detail}"
            name_tag = f"{prefix}_name_{i}"
            if dpg.does_item_exist(name_tag):
                dpg.set_value(name_tag, label)
                dpg.configure_item(name_tag, color=color)
            bar_tag = f"{prefix}_bar_{i}"
            if dpg.does_item_exist(bar_tag):
                dpg.set_value(bar_tag, frac)
                dpg.configure_item(bar_tag, overlay=item["stage"])

    @staticmethod
    def _scroll_log_to_bottom(win_tag):
        """Keeps a log/queue child_window pinned to its latest line as text is appended --
        set_value() alone leaves whatever scroll position the user (or the last update) left it
        at, so without this the box just fills up with new lines scrolling out of view below.
        A huge sentinel (DPG/ImGui clamps it to the real max) is used instead of querying
        get_y_scroll_max() first, since that can be one frame stale right after set_value()."""
        if dpg.does_item_exist(win_tag):
            dpg.set_y_scroll(win_tag, 1e6)

    # --------------------------------------------------------------- iw3
    def build_iw3_panel(self):
        head = self.txt("head", "3D Conversion (iw3)")
        with dpg.tooltip(head):
            dpg.add_text("Converts already-scripted 2D video(s) to 3D and copies the paired "
                         ".funscript alongside each result. One shared queue: add videos here, "
                         "from the Folder tab ('Queue selected for 3D'), or via the Online tab's "
                         "'convert to 3D after processing' option.", wrap=360)
        self._iw3_status_cache = (iw3.docker_available(), iw3.nunif_image_available())
        docker_ok, nunif_ok = self._iw3_status_cache
        self.txt("warn", "docker not found on PATH." if not docker_ok else
                          "docker image 'nunif' not found." if not nunif_ok else "",
                 tag="iw3_image_warn", wrap=320, show=not nunif_ok)
        with dpg.group(horizontal=True):
            dpg.add_button(label="Install dependencies", tag="btn_iw3_install", width=230,
                           show=docker_ok and not nunif_ok, callback=lambda: self.start_iw3_install())
            dpg.add_button(label="Cancel", tag="btn_iw3_install_cancel", width=-1, show=False,
                           callback=lambda: self.cancel_iw3_install())
        with dpg.tooltip("btn_iw3_install"):
            dpg.add_text("Builds the 'nunif' docker image from nagadomi/nunif's own source on\n"
                         "GitHub (clones it, installs PyTorch, downloads its depth-estimation\n"
                         "model) -- the same thing as running the equivalent docker build by\n"
                         "hand. Needs internet and a few GB of disk; can take several minutes.",
                         wrap=360)
        with dpg.child_window(tag="iw3_install_log_win", width=-1, height=120, border=True, show=False):
            dpg.add_text("", tag="iw3_install_log_text", wrap=0)
        with dpg.group(horizontal=True):
            dpg.add_input_text(tag="p_iw3_video", width=200, hint="video to add")
            dpg.add_button(label="Browse", callback=lambda: dpg.show_item("dlg_iw3_video"))
        with dpg.group(horizontal=True):
            dpg.add_input_text(tag="p_iw3_outdir", width=200, hint="output folder")
            dpg.add_button(label="Browse", callback=lambda: dpg.show_item("dlg_iw3_outdir"))
        dpg.add_combo(list(iw3.FORMATS), default_value="Full SBS", tag="p_iw3_format", label="format", width=150)
        dpg.add_checkbox(label="use GPU", tag="p_iw3_gpu", default_value=True)
        with dpg.group(horizontal=True):
            dpg.add_button(label="Add to Queue", tag="btn_iw3_convert", width=230,
                           callback=lambda: self.start_iw3_queue_add())
            dpg.add_button(label="Cancel Queue", tag="btn_iw3_cancel", width=-1, show=False,
                           callback=lambda: self.cancel_iw3_queue())
        self.txt("muted", "", tag="iw3_status", wrap=320)
        with dpg.child_window(tag="iw3_queue_win", width=-1, height=220, border=True):
            pass

    # --------------------------------------------------------- real-time (screen -> COM port)
    def build_realtime_panel(self):
        """Live screen capture -> the exact same self.a every offline slider already mutates,
        re-run every frame over a trailing sliding buffer (src.realtime.SlidingWindowEngine,
        see CLAUDE.md's "Real-time mode"). Capture + analysis only, no device/COM output here
        at all -- that's the Live Playback window's job (and it already covers it), so this
        window needs no serial port picked to start, and works with nothing plugged in. No
        signal-parameter sliders live here either: highpass/lowpass/norm_window/floor/roi/
        switch/period_weight/axis_ref/min_amp/min_interval/max_speed/invert/region are the
        exact same ones already in the Settings window, operating on the exact same self.a --
        starting real-time mode just points the engine at that live object instead of a copy."""
        head = self.txt("head", "Live Processing")
        with dpg.tooltip(head):
            dpg.add_text("Captures the screen live (wf-recorder, wlroots/Hyprland) and shows "
                         "the live position curve, using the exact same signal settings as "
                         "the Settings window (same self.a object) -- no separate parameters "
                         "here, and no device/COM port needed to start. To send a computed "
                         "funscript to a device, use the Live Playback window instead. See "
                         "CLAUDE.md's \"Real-time mode\".\n\nDisclaimer: there is real "
                         "end-to-end latency (roughly one capture frame interval plus GUI "
                         "overhead, occasionally 60-90ms) -- noticeable on fast motion. "
                         "Linux + wlroots/Hyprland only for now; Windows and X11-only "
                         "desktops aren't supported yet.", wrap=360)
        self.txt("head", "Screen capture")
        with dpg.group(horizontal=True):
            dpg.add_input_int(label="x", default_value=self.rt_capture_x, width=90, tag="p_rt_x",
                               callback=lambda s, v: setattr(self, "rt_capture_x", v))
            with dpg.tooltip("p_rt_x"):
                dpg.add_text("x/y are compositor output coordinates (see `hyprctl monitors`)", wrap=360)
            dpg.add_input_int(label="y", default_value=self.rt_capture_y, width=90, tag="p_rt_y",
                               callback=lambda s, v: setattr(self, "rt_capture_y", v))
        with dpg.group(horizontal=True):
            dpg.add_input_int(label="width", default_value=self.rt_capture_width, width=90, tag="p_rt_w",
                               callback=lambda s, v: setattr(self, "rt_capture_width", v))
            dpg.add_input_int(label="height", default_value=self.rt_capture_height, width=90, tag="p_rt_h",
                               callback=lambda s, v: setattr(self, "rt_capture_height", v))
        dpg.add_button(label="Detect focused monitor (Hyprland)", callback=lambda: self.detect_rt_monitor())
        with dpg.group(horizontal=True, tag="g_rt_select_start"):
            dpg.add_button(label="Select capture region (drag on video)", tag="btn_rt_select_region",
                           callback=lambda: self.start_rt_region_select())
        with dpg.tooltip("btn_rt_select_region"):
            dpg.add_text("Requires Live Processing to already be running (Start below), so there's "
                         "a live preview to drag over. Drag a rectangle in the Video window above, "
                         "then Apply -- x/y/width/height are updated from where you dragged (mapped "
                         "back to real screen pixels) and capture restarts with that refined area.",
                         wrap=360)
        with dpg.group(horizontal=True, tag="g_rt_select_actions", show=False):
            dpg.add_button(label="Apply", tag="btn_rt_select_apply", callback=lambda: self.apply_selection())
            dpg.add_button(label="Cancel", tag="btn_rt_select_cancel", callback=lambda: self.clear_selection())
        self.txt("muted", "", tag="rt_select_hint", wrap=320)
        dpg.add_input_int(label="capture fps", default_value=self.rt_fps, width=90, tag="p_rt_fps",
                           callback=lambda s, v: setattr(self, "rt_fps", v))
        dpg.add_slider_float(label="buffer (s)", default_value=self.rt_buffer_s, min_value=2.0, max_value=30.0,
                              tag="p_rt_buffer", callback=lambda s, v: setattr(self, "rt_buffer_s", v))
        with dpg.tooltip("p_rt_buffer"):
            dpg.add_text("How much trailing history sig.compute() re-runs over every frame.\n"
                         "Must comfortably exceed norm_window (Settings window) so it has real\n"
                         "history to normalise against.", wrap=360)
        dpg.add_slider_float(label="Signals view width (s)", default_value=self.rt_view_w_s,
                              min_value=0.05, max_value=30.0, tag="p_rt_vieww",
                              callback=lambda s, v: setattr(self, "rt_view_w_s", v))
        with dpg.tooltip("p_rt_vieww"):
            dpg.add_text("How many seconds of the trailing buffer the Signals window's \"Script\"/\n"
                         "\"Integral\" plots show, continuously following the newest sample (the\n"
                         "right edge is always \"now\") -- turn this down to actually see a short\n"
                         "predicted segment (at most \"max lead (ms)\" wide) instead of it being a\n"
                         "sliver against the full buffer (s) width.", wrap=360)
        with dpg.group(horizontal=True):
            dpg.add_button(label="Start", tag="btn_rt_start", callback=lambda: self.start_realtime())
            dpg.add_button(label="Stop", tag="btn_rt_stop", callback=lambda: self.stop_realtime())
        with dpg.tooltip("btn_rt_start"):
            dpg.add_text("While running, the Video window shows the live capture (region box "
                         "in green) and the Signals window's filtered/signal/keyframe plots "
                         "show the current sliding buffer -- no separate preview here.", wrap=360)
        self.txt("muted", "idle", tag="rt_status_text", wrap=320)

    def detect_rt_monitor(self):
        """Fills rt_capture_x/y/width/height from the focused Hyprland output (`hyprctl
        monitors -j`). x/y default to 0, only valid on a single-monitor setup starting at the
        origin -- on a multi-monitor layout wf-recorder rejects (0, 0) as outside every output
        and capture silently never produces a single frame (confirmed empirically)."""
        if not shutil.which("hyprctl"):
            self.status = "hyprctl not found (only works on Hyprland)"
            return
        try:
            import json
            import subprocess
            # external_env() strips LD_LIBRARY_PATH -- nix-shell exports it for DearPyGui's own
            # OpenGL/X11 needs, inherited by every subprocess; hyprctl's dynamic linker searches
            # it before its own RPATH, which makes it fail with a libstdc++ GLIBCXX-version
            # mismatch when launched from inside this project's own nix-shell (confirmed).
            out = subprocess.check_output(["hyprctl", "monitors", "-j"], text=True, timeout=5,
                                          env=fl.external_env())
            mons = json.loads(out)
            mon = next((m for m in mons if m.get("focused")), mons[0] if mons else None)
            if not mon:
                self.status = "hyprctl reported no monitors"
                return
            self.rt_capture_x, self.rt_capture_y = int(mon["x"]), int(mon["y"])
            self.rt_capture_width, self.rt_capture_height = int(mon["width"]), int(mon["height"])
            for tag, val in (("p_rt_x", self.rt_capture_x), ("p_rt_y", self.rt_capture_y),
                              ("p_rt_w", self.rt_capture_width), ("p_rt_h", self.rt_capture_height)):
                if dpg.does_item_exist(tag):
                    dpg.set_value(tag, val)
            self.status = f"detected monitor {mon.get('name', '')}: {self.rt_capture_width}x{self.rt_capture_height}"
        except Exception as e:
            self.status = f"detect monitor failed: {e}"

    def start_rt_region_select(self):
        """Enters "rt_region" drag-selection mode on the live preview -- needs a running
        ScreenSource already (self.rt_live_capture_geom), since the mapping back to screen
        pixels depends on the exact geometry it was started with."""
        if self.rt_engine is None:
            self.status = "start Live Processing first, to have a live preview to select from"
            return
        self.set_mode("rt_region")

    def start_realtime(self):
        if self.rt_engine is not None:
            return
        try:
            self.rt_source = rt.ScreenSource(x=self.rt_capture_x, y=self.rt_capture_y,
                                             width=self.rt_capture_width, height=self.rt_capture_height,
                                             fps=self.rt_fps)
            # self.a itself, not a copy: the engine re-snapshots it fresh every processed frame
            # (SlidingWindowEngine._process()), so every Settings slider -- including invert --
            # keeps applying live while running, instead of being frozen at whatever it was when
            # Start was clicked. fps is passed separately since the capture rate and the video
            # pipeline's own a.fps (if a video happens to be open too) are independent.
            self.rt_engine = rt.SlidingWindowEngine(self.rt_source, self.a, output=None,
                                                     buffer_s=self.rt_buffer_s, fps=self.rt_fps)
            self.rt_engine.predict_enabled = self.lp_predict   # honour a toggle set before Start
            self.rt_engine.start()
            self.rt_live_capture_geom = (self.rt_capture_x, self.rt_capture_y,
                                          self.rt_capture_width, self.rt_capture_height)
            self.rt_status, self.rt_error = "running", ""
        except Exception as e:
            self.rt_status, self.rt_error = "failed to start", str(e)
            if self.rt_source:
                self.rt_source.close()
                self.rt_source = None
            self.rt_engine = None
            self.rt_live_capture_geom = None
        self.status = self.rt_status + (f" ({self.rt_error})" if self.rt_error else "")

    def stop_realtime(self):
        if self.rt_engine:
            self.rt_engine.stop()
            self.rt_engine = None
        if self.rt_source:
            self.rt_source.close()
            self.rt_source = None
        self.rt_live_capture_geom = None
        if self.mode == "rt_region":
            self.set_mode("none")   # the preview it was drawn over just went away
        self.rt_status = "idle"
        self.status = "real-time stopped"
        if self.res is not None:
            self._update_timeline_axis()   # restore the offline curves the live feed overwrote
        else:
            for tag in ("s_p", "s_pos", "s_raw"):
                dpg.set_value(tag, [[], []])
            dpg.set_value("s_kf", [[], []])
        if dpg.does_item_exist("s_predict"):
            dpg.set_value("s_predict", [[], []])
        self.dirty_view = True              # let render() repaint the Video window from self.src again

    def tick_realtime(self):
        """Called from tick(): pulls the running engine's latest frame/result into the Video
        and Signals windows (the same widgets the offline pipeline already uses -- no separate
        preview/plot here) and surfaces capture errors, without re-reading self.rt_engine more
        than once -- confirmed to race with the Stop button's callback (which sets it to None)
        and crash with a bare AttributeError if read again mid-tick."""
        if dpg.does_item_exist("g_rt_select_start"):
            dpg.configure_item("g_rt_select_start", show=self.mode != "rt_region")
        if dpg.does_item_exist("g_rt_select_actions"):
            dpg.configure_item("g_rt_select_actions", show=self.mode == "rt_region")
        if dpg.does_item_exist("rt_select_hint"):
            dpg.set_value("rt_select_hint", "drag a rectangle on the Video window above, then Apply"
                          if self.mode == "rt_region" else "")
        engine = self.rt_engine
        if engine is None:
            if dpg.does_item_exist("rt_status_text"):
                dpg.set_value("rt_status_text", self.rt_status + (f" ({self.rt_error})" if self.rt_error else ""))
            return
        src_error = getattr(self.rt_source, "error", None) if self.rt_source is not None else None
        if src_error:
            self.rt_status = "failed: " + src_error.strip().splitlines()[-1]
        elif self.rt_status.startswith("failed:"):
            self.rt_status = "running"   # clears a stale failure once ScreenSource.error itself clears (a frame arrived)
        if dpg.does_item_exist("rt_status_text"):
            lag_ms = (time.time() - engine.latest_frame_ts) * 1000.0 if engine.latest_frame_ts else 0.0
            dpg.set_value("rt_status_text",
                          f"{self.rt_status}  (compute {engine.last_compute_ms:.1f} ms, "
                          f"capture lag {lag_ms:.0f} ms)")
        if engine.latest_frame is not None:
            self._render_live_frame(engine)
        if engine.latest_result is not None:
            self._update_live_timeline(engine)

    def _render_live_frame(self, engine):
        """Writes the engine's latest captured frame -- plus the same region/candidate/
        periodicity/axis overlays offline playback draws (self.overlay(), toggled by the same
        ly_* checkboxes) -- directly into self.buf, the same raw-texture buffer render() writes
        into for normal offline playback -- the Video window displays whatever is in it either
        way, so this needs no separate preview widget. Also sets self.view to this frame's
        letterbox and draws the generic drag-rectangle (draw_sel/handle_mouse, normally
        offline-only) so the "rt_region" mode (selecting the screen-capture area, see
        _apply_rt_region_selection) can reuse that machinery directly on the live preview."""
        frame = engine.latest_frame
        gray = frame if frame.ndim == 2 else frame.mean(axis=2).astype(np.uint8)
        h, w = gray.shape
        s = min(CW / w, CH / h)
        fw, fh = max(2, int(w * s)), max(2, int(h * s))
        img = cv2.cvtColor(cv2.resize(gray, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        ox, oy = (CW - fw) // 2, (CH - fh) // 2
        self.view = (ox, oy, fw, fh)
        if self.rect_reset and self.mode == "rt_region":
            self.rect_reset = False
            self.place_rect()

        r, dbg, mag_arr, ov_info = engine.latest_result, engine.latest_dbg, engine.latest_mag_arr, engine.latest_overlay
        if r is not None and dbg and ov_info is not None:
            # derive() is the same per-result enrichment (fs/widx/vm/mag_max/...) offline
            # playback already runs once per compute() call -- a pure function of its args, so
            # it works identically against the live engine's own result/dbg/mag buffer.
            rd = self.derive(self.a, r, dbg, mag_arr)
            ti = len(rd["v"]) - 1   # the buffer's own newest sample -- "now", same convention
                                     # engine.latest_pos uses (pos_arr[-1])
            aw, ah = ov_info["frame_size"]
            cell = ov_info["cell"]
            pos2_arr = rd.get("pos2")
            self.overlay(img, ti, r=rd, dbg=dbg, mag=mag_arr, geom=(aw // cell, ah // cell),
                         pos_override=rd["pos"][ti],
                         pos2_override=float(pos2_arr[ti]) if pos2_arr is not None else None)

        canvas = np.full((CH, CW, 3), 24, np.uint8)
        canvas[oy:oy + fh, ox:ox + fw] = img
        if self.mode == "rt_region":
            self.draw_sel(canvas)
        self.buf[..., :3] = canvas[..., ::-1] * (1.0 / 255.0)
        self.buf[..., 3] = 1.0

    def _update_live_timeline(self, engine):
        """Feeds the current sliding-buffer result into the Signals window's existing plot
        series (s_p/s_pos/s_raw/s_kf, see build_timeline()) instead of a separate live plot --
        same widgets the offline pipeline already uses, just re-pointed at the live buffer
        while this is running. x-axis uses frame index / fps, the same convention
        sig.keyframes() itself uses for pts times, not real wall-clock gaps between captured
        frames (which jitter) -- close enough since fps is the nominal, mostly-steady rate."""
        if not dpg.does_item_exist("s_pos"):
            return
        r = engine.latest_result
        fps = engine.a.fps
        n = len(r["pos"])
        tl = (np.arange(n) / fps).tolist()
        dpg.set_value("s_p", [tl, r["p"].tolist()])
        dpg.set_value("s_pos", [tl, r["pos"].tolist()])
        dpg.set_value("s_raw", [tl, np.cumsum(r["v"]).tolist()])
        dpg.set_value("s_fs", [[], []])
        pts = r.get("pts") or []
        dpg.set_value("s_kf", [[p[0] / 1000.0 for p in pts], [p[1] for p in pts]])
        t_last = tl[-1]
        lead_shown = 0.0  # how far past "now" the view needs to reach to show the prediction
        if dpg.does_item_exist("s_predict"):
            if self.lp_predict and engine.latest_frame_ts is not None:
                lag_s, kw = self._lp_predict_lead_and_kwargs(engine)
                predicted = engine.predict_pos(lag_s, axis=1, **kw)
                lead_shown = min(lag_s, kw["max_lead_s"])  # predict_pos() clips internally too --
                                                            # keep the drawn line's reach honest
                dpg.set_value("s_predict", [[t_last, t_last + lead_shown], [r["pos"][-1], predicted]])
            else:
                dpg.set_value("s_predict", [[], []])
        # Continuously follows the newest sample, showing the trailing rt_view_w_s seconds of it
        # -- a precise, numeric "zoom" (the "Signals view width (s)" slider) rather than relying
        # on mouse drag/scroll (this plot has box-select disabled, and scroll-zoom alone can't
        # comfortably dial in something as small as a 50ms window). The right edge extends past
        # "now" by lead_shown when predicting -- the predicted point is in the *future*, so a
        # view ending exactly at "now" clips it off the right edge entirely; without this the
        # predicted segment is invisible regardless of how narrow the view is.
        dpg.set_axis_limits("tx0", max(0.0, t_last + lead_shown - self.rt_view_w_s), t_last + lead_shown)

    # --------------------------------------------------------- live playback (COM port)
    def build_liveplay_panel(self):
        """Connect/Disconnect a COM port and stream whatever position is currently available on
        it as T-Code, Makima-smoothed between keyframes for a pre-processed curve. Deliberately
        decoupled from whether a funscript happens to be loaded: connecting just opens the
        serial port; once connected, every tick sends whatever source is actually live right
        now -- the Live Processing window's engine if it's running (live tracking), otherwise
        the currently computed/loaded funscript's curve sampled at the video's own playback
        time (pre-processed) -- see _lp_current_pos(). Two axis dropdowns, matching the app's
        own dual-axis support (axis_id/axis2_id): axis 2 is only actually sent when a secondary
        curve exists (self.a.dual_axis + a computed pts2, or the live engine's dual-axis
        result), same connection, interleaved as its own T-Code lines."""
        head = self.txt("head", "Live Playback")
        with dpg.tooltip(head):
            dpg.add_text("Connect a COM port, then it streams whatever position is currently "
                         "available: the Live Processing window's live tracking if that's "
                         "running, otherwise the computed/loaded funscript sampled as this "
                         "video plays, Makima-smoothed between keyframes.", wrap=360)
        with dpg.group(horizontal=True):
            dpg.add_combo(rt.list_ports(), label="port", default_value=self.lp_serial_port, width=160,
                          tag="p_lp_port", callback=lambda s, v: setattr(self, "lp_serial_port", v))
            dpg.add_button(label="Refresh", callback=lambda: self.refresh_lp_ports())
        dpg.add_combo(["9600", "19200", "38400", "57600", "115200", "230400"], label="baud",
                      default_value=str(self.lp_baud), width=160,
                      callback=lambda s, v: setattr(self, "lp_baud", int(v)))
        dpg.add_combo(["L0", "L1", "L2", "R0", "R1", "R2"], label="axis 1", default_value=self.lp_axis_id,
                      width=100, callback=lambda s, v: setattr(self, "lp_axis_id", v))
        dpg.add_combo(["L0", "L1", "L2", "R0", "R1", "R2"], label="axis 2 (dual-axis)", default_value=self.lp_axis2_id,
                      width=100, callback=lambda s, v: setattr(self, "lp_axis2_id", v))
        dpg.add_slider_float(label="time offset (s)", default_value=self.lp_offset_s, min_value=-2.0, max_value=2.0,
                              tag="p_lp_offset", callback=lambda s, v: setattr(self, "lp_offset_s", v))
        with dpg.tooltip("p_lp_offset"):
            dpg.add_text("Shifts the pre-processed funscript curve's sample time relative to "
                         "video playback -- positive plays it later (compensates for a device "
                         "that reacts slowly), negative earlier. Only affects the pre-processed "
                         "source, not Live Processing's live tracking.", wrap=360)
        dpg.add_slider_float(label="output delay (ms)", default_value=self.lp_output_delay_ms, min_value=0.0,
                              max_value=1000.0, tag="p_lp_delay",
                              callback=lambda s, v: (setattr(self, "lp_output_delay_ms", v), self._apply_lp_settings()))
        self._build_liveplay_axis_limits("axis 1 limits", "lp_", "p_lp_")
        self._build_liveplay_axis_limits("axis 2 limits (dual-axis)", "lp2_", "p_lp2_")
        self._build_liveplay_predict()
        with dpg.group(horizontal=True):
            dpg.add_button(label="Connect", tag="btn_lp_start", callback=lambda: self.connect_liveplay())
            dpg.add_button(label="Disconnect", tag="btn_lp_stop", callback=lambda: self.disconnect_liveplay())
        self.txt("muted", "idle", tag="lp_status_text", wrap=320)

    def _build_liveplay_axis_limits(self, header, attr_prefix, tag_prefix):
        """Builds one axis's collapsible group of device safety settings (TCodeOutput.configure()):
        position rescale, inversion, speed limit and minimum update interval. `attr_prefix` is
        "lp_"/"lp2_" (backing attribute names), `tag_prefix` is "p_lp_"/"p_lp2_" (widget tags)."""
        def set_and_apply(attr):
            def cb(s, v):
                setattr(self, attr, v)
                self._apply_lp_settings()
            return cb
        with dpg.collapsing_header(label=header, default_open=False):
            dpg.add_slider_float(label="min position", default_value=getattr(self, attr_prefix + "min_pos"),
                                  min_value=0.0, max_value=100.0, tag=tag_prefix + "minpos",
                                  callback=set_and_apply(attr_prefix + "min_pos"))
            dpg.add_slider_float(label="max position", default_value=getattr(self, attr_prefix + "max_pos"),
                                  min_value=0.0, max_value=100.0, tag=tag_prefix + "maxpos",
                                  callback=set_and_apply(attr_prefix + "max_pos"))
            dpg.add_checkbox(label="invert", default_value=getattr(self, attr_prefix + "invert"),
                              tag=tag_prefix + "invert", callback=set_and_apply(attr_prefix + "invert"))
            dpg.add_slider_float(label="max speed (units/s)", default_value=getattr(self, attr_prefix + "max_speed"),
                                  min_value=0.0, max_value=500.0, tag=tag_prefix + "maxspeed",
                                  callback=set_and_apply(attr_prefix + "max_speed"))
            dpg.add_slider_float(label="min update interval (ms)",
                                  default_value=getattr(self, attr_prefix + "min_interval_ms"),
                                  min_value=0.0, max_value=500.0, tag=tag_prefix + "mininterval",
                                  callback=set_and_apply(attr_prefix + "min_interval_ms"))

    def _build_liveplay_predict(self):
        """Predictive latency compensation (src/realtime/predict.py), live-tracking source
        only: extrapolates the position forward by the measured capture lag instead of
        sending it as-is, blending a linear estimate with a sinusoidal-fit estimate anchored
        to the detected dominant period, weighted by periodicity confidence. Every constant
        it introduces is one of these sliders -- read fresh on every call in
        _lp_current_pos(), no restart needed for any of them."""
        with dpg.collapsing_header(label="predict position (compensate latency)", default_open=False):
            dpg.add_checkbox(label="enabled", default_value=self.lp_predict, tag="p_lp_predict",
                              callback=lambda s, v: self._set_lp_predict(v))
            dpg.add_slider_float(label="max lead (ms)", default_value=self.lp_predict_max_lead_ms,
                                  min_value=0.0, max_value=500.0, tag="p_lp_predict_lead",
                                  callback=lambda s, v: setattr(self, "lp_predict_max_lead_ms", v))
            dpg.add_slider_float(label="confidence exponent", default_value=self.lp_predict_conf_power,
                                  min_value=0.5, max_value=4.0, tag="p_lp_predict_power",
                                  callback=lambda s, v: setattr(self, "lp_predict_conf_power", v))
            dpg.add_slider_float(label="linear fit window (s)", default_value=self.lp_predict_lin_window_s,
                                  min_value=0.1, max_value=1.0, tag="p_lp_predict_linwin",
                                  callback=lambda s, v: setattr(self, "lp_predict_lin_window_s", v))
            dpg.add_slider_float(label="sine fit cycles", default_value=self.lp_predict_sine_cycles,
                                  min_value=1.0, max_value=6.0, tag="p_lp_predict_cycles",
                                  callback=lambda s, v: setattr(self, "lp_predict_sine_cycles", v))

    def _set_lp_predict(self, enabled):
        self.lp_predict = enabled
        if self.rt_engine is not None:
            self.rt_engine.predict_enabled = enabled

    def _apply_lp_settings(self):
        """Pushes the current lp_*/lp2_* backing attributes into the live TCodeOutput connection
        (if one exists) without reconnecting -- called from every new control's callback and once
        right after connect_liveplay() creates the connection."""
        if self.lp_output is None:
            return
        self.lp_output.configure(self.lp_axis_id, min_pos=self.lp_min_pos, max_pos=self.lp_max_pos,
                                  invert=self.lp_invert, max_speed=self.lp_max_speed,
                                  min_interval_ms=self.lp_min_interval_ms)
        self.lp_output.configure(self.lp_axis2_id, min_pos=self.lp2_min_pos, max_pos=self.lp2_max_pos,
                                  invert=self.lp2_invert, max_speed=self.lp2_max_speed,
                                  min_interval_ms=self.lp2_min_interval_ms)
        self.lp_output.configure_delay(self.lp_output_delay_ms)

    def refresh_lp_ports(self):
        ports = rt.list_ports()
        if dpg.does_item_exist("p_lp_port"):
            dpg.configure_item("p_lp_port", items=ports)
        if self.lp_serial_port not in ports and ports:
            self.lp_serial_port = ports[0]
            if dpg.does_item_exist("p_lp_port"):
                dpg.set_value("p_lp_port", self.lp_serial_port)

    def _liveplay_pts(self):
        if self.res and self.res.get("pts"):
            return self.res["pts"]
        return self.loaded_pts

    def _ensure_lp_splines(self):
        """(Re)fits the Makima splines for the pre-processed curve(s) only when the underlying
        keyframe list has actually changed (compared by identity+length, cheap) -- connecting no
        longer requires a funscript to already exist, so this has to be lazy/per-tick rather
        than a one-time fit at connect time, and must stay cheap since it runs every tick."""
        pts = self._liveplay_pts()
        pts2 = self.res.get("pts2") if (self.res and getattr(self.a, "dual_axis", False)) else None
        key = (id(pts), len(pts) if pts else 0, id(pts2), len(pts2) if pts2 else 0)
        if key == self._lp_spline_key:
            return
        self._lp_spline_key = key
        if pts and len(pts) >= 3:
            self.lp_times = np.array([t for t, _ in pts], dtype=float)
            self.lp_spline = Akima1DInterpolator(self.lp_times, [p for _, p in pts], method="makima")
        else:
            self.lp_times, self.lp_spline = None, None
        if pts2 and len(pts2) >= 3:
            self.lp_times2 = np.array([t for t, _ in pts2], dtype=float)
            self.lp_spline2 = Akima1DInterpolator(self.lp_times2, [p for _, p in pts2], method="makima")
        else:
            self.lp_times2, self.lp_spline2 = None, None

    def _lp_predict_lead_and_kwargs(self, engine):
        """(lag_s, kwargs) for engine.predict_pos() -- the measured capture lag (also shown as
        "capture lag" in the status line) doubling as the extrapolation lead time, plus every
        GUI-tunable constant predict_pos() takes, read fresh so slider changes apply live.
        Shared by _lp_current_pos() (Live Playback's actual output) and _update_live_timeline()
        (the Signals window's "predicted" series, so the graph shows the same extrapolation
        that's actually being sent, not a different one)."""
        lag_s = max(0.0, time.time() - engine.latest_frame_ts)
        kw = dict(max_lead_s=self.lp_predict_max_lead_ms / 1000.0,
                  conf_power=self.lp_predict_conf_power,
                  lin_window_s=self.lp_predict_lin_window_s,
                  sine_cycles=self.lp_predict_sine_cycles)
        return lag_s, kw

    def _lp_current_pos(self):
        """(pos1, pos2_or_None) from whichever source is actually live right now: the Live
        Processing engine if it's running (live tracking -- lp_offset_s does NOT apply here,
        there is no "funscript timeline" to shift), else the pre-processed curve sampled at the
        video's own playback time plus lp_offset_s (positive = play the curve later relative to
        the video, to compensate for device response lag or A/V sync; negative = earlier).
        Returns (None, None) if neither is available yet.

        When live-tracking and lp_predict is on, extrapolates forward by the measured
        capture lag (engine.latest_frame_ts) instead of returning the raw, already-stale
        latest_pos/latest_pos2 -- see SlidingWindowEngine.predict_pos()/src/realtime/predict.py."""
        engine = self.rt_engine
        if engine is not None and engine.latest_result is not None:
            if self.lp_predict and engine.latest_frame_ts is not None:
                lag_s, kw = self._lp_predict_lead_and_kwargs(engine)
                pos2 = engine.predict_pos(lag_s, axis=2, **kw) if engine.latest_pos2 is not None else None
                return engine.predict_pos(lag_s, axis=1, **kw), pos2
            return engine.latest_pos, engine.latest_pos2
        self._ensure_lp_splines()
        if self.lp_spline is None or self.src is None:
            return None, None
        t_ms = (self.t + self.lp_offset_s) * 1000.0
        lo, hi = float(self.lp_times[0]), float(self.lp_times[-1])
        pos1 = float(np.clip(self.lp_spline(np.clip(t_ms, lo, hi)), 0.0, 100.0))
        pos2 = None
        if self.lp_spline2 is not None:
            lo2, hi2 = float(self.lp_times2[0]), float(self.lp_times2[-1])
            pos2 = float(np.clip(self.lp_spline2(np.clip(t_ms, lo2, hi2)), 0.0, 100.0))
        return pos1, pos2

    def connect_liveplay(self):
        if self.lp_output is not None:
            return
        if not self.lp_serial_port:
            self.status = "pick a serial port first"
            return
        try:
            self.lp_output = rt.TCodeOutput(self.lp_serial_port, baud=self.lp_baud, axis_id=self.lp_axis_id)
            self._apply_lp_settings()
            self.lp_status = "connected"
        except Exception as e:
            # list_ports() is only used here, to help diagnose -- NOT as a precondition for the
            # connection attempt above: it doesn't enumerate every valid device (confirmed: a
            # virtual pty pair used for testing, and real-world devices like Bluetooth RFCOMM
            # ports, are often invisible to it too), so gating the attempt on membership in that
            # list would reject legitimate ports it simply doesn't know about. A common real
            # cause on Linux: the user isn't in the `dialout` group yet (or equivalent), so the
            # port is visible but open() raises a permission error -- surfaced verbatim since
            # the fix is system-specific, not guessed at.
            ports = rt.list_ports()
            self.lp_status = f"failed to connect: {e} (ports currently seen: {', '.join(ports) or 'none'})"
            if self.lp_output:
                self.lp_output.close()
            self.lp_output = None
        self.status = self.lp_status

    def disconnect_liveplay(self):
        if self.lp_output:
            self.lp_output.close()
        self.lp_output = None
        self.lp_spline = self.lp_spline2 = None
        self.lp_times = self.lp_times2 = None
        self._lp_spline_key = None
        self.lp_status = "idle"
        self.status = "live playback disconnected"

    def tick_liveplay(self):
        """Called from tick(): while connected, sends whatever position is currently available
        (see _lp_current_pos()) -- live tracking from the Live Processing window if it's
        running, otherwise the pre-processed curve sampled at the video's own playback time --
        so the device follows along regardless of which source is actually active."""
        if dpg.does_item_exist("lp_status_text"):
            status = self.lp_status
            if self.lp_predict and self.rt_engine is not None and self.rt_engine.latest_periodicity:
                status += f"  (predicting, conf {self.rt_engine.latest_periodicity['confidence']:.2f})"
            dpg.set_value("lp_status_text", status)
        if self.lp_output is None:
            return
        pos1, pos2 = self._lp_current_pos()
        if pos1 is not None:
            # t_ms here is only ever used to derive the MS interval between consecutive pushes
            # for pacing the device -- must be real wall-clock time, not self.t (video/content
            # time): at e.g. 2x playback speed, self.t advances 2x per real second, which would
            # tell the device "take longer than is actually elapsing" and make it lag behind.
            now_ms = time.time() * 1000.0
            self.lp_output.push(now_ms, pos1, axis_id=self.lp_axis_id)
            if pos2 is not None:
                self.lp_output.push(now_ms, pos2, axis_id=self.lp_axis2_id)
        if self.lp_output.error:
            err = self.lp_output.error
            self.disconnect_liveplay()
            self.lp_status = self.status = f"device disconnected: {err}"

    def on_iw3_video(self, sender, app_data):
        path = os.path.normpath(app_data.get("file_path_name") or "")
        if os.path.exists(path):
            dpg.set_value("p_iw3_video", path)

    def on_iw3_outdir(self, sender, app_data):
        path = os.path.normpath(app_data.get("file_path_name") or "")
        if not os.path.isdir(path):
            cur = app_data.get("current_path") or ""   # DPG directory-picker quirk, see on_file
            if cur and os.path.isdir(cur):
                path = os.path.normpath(cur)
        if os.path.isdir(path):
            dpg.set_value("p_iw3_outdir", path)

    def start_iw3_queue_add(self):
        video = (dpg.get_value("p_iw3_video") or "").strip()
        out_dir = (dpg.get_value("p_iw3_outdir") or "").strip()
        if not video or not os.path.exists(video):
            self.status = "pick a video to convert first"
            return
        if not out_dir:
            self.status = "pick an output folder first"
            return
        if not iw3.nunif_image_available():
            self.status = "docker image 'nunif' not found"
            return
        fmt = dpg.get_value("p_iw3_format") or "Full SBS"
        use_gpu = bool(dpg.get_value("p_iw3_gpu"))
        self.iw3_cancelled = False
        entries, skipped = self.add_videos_to_iw3_queue([video], out_dir, fmt, use_gpu)
        if skipped:
            self.status = f"no .funscript next to {os.path.basename(video)} yet — script it first"
        else:
            self.status = "added to 3D conversion queue"

    def add_videos_to_iw3_queue(self, videos, out_dir, fmt, gpu, online_ref=None):
        """Queues `videos` for 3D conversion on the single shared iw3 queue/worker. Skips (and
        counts) any video that doesn't have a .funscript next to it yet -- conversion pairs the
        two, so scripting always has to come first. `online_ref`, when given, is the matching
        self.online_items entry: the worker mirrors stage/detail/error onto it as conversion
        progresses, so the Online queue row reflects live status without its own logic."""
        entries, skipped = [], 0
        for video in videos:
            if not os.path.exists(os.path.splitext(video)[0] + ".funscript"):
                skipped += 1
                continue
            entry = {"video": video, "out_dir": out_dir, "fmt": fmt, "gpu": gpu,
                     "stage": "queued", "detail": "", "error": None, "container": None,
                     "online_ref": online_ref}
            self.iw3_items.append(entry)
            self.iw3_pending.append(entry)
            entries.append(entry)
        return entries, skipped

    @staticmethod
    def _sync_online_from_iw3(entry):
        ref = entry.get("online_ref")
        if ref is not None:
            ref["stage"], ref["detail"], ref["error"] = entry["stage"], entry["detail"], entry["error"]

    def _maybe_spawn_iw3_worker(self):
        if self.iw3_pending and not self.iw3_queue_running:
            self.iw3_queue_running = True
            threading.Thread(target=self._iw3_queue_worker, daemon=True).start()

    def _iw3_queue_worker(self):
        try:
            while True:
                try:
                    entry = self.iw3_pending.pop(0)
                except IndexError:
                    return
                if self.iw3_cancelled:
                    entry["stage"] = "cancelled"
                    self._sync_online_from_iw3(entry)
                    continue
                entry["stage"] = "converting"
                self._sync_online_from_iw3(entry)
                name = f"funautoscripter_iw3_{int(time.time() * 1000)}"
                entry["container"] = name

                def progress(line, entry=entry):
                    entry["detail"] = line[-200:]
                    self.status = line[-200:]
                    self._sync_online_from_iw3(entry)
                try:
                    out_path = iw3.convert_to_3d(entry["video"], entry["out_dir"], fmt=entry["fmt"],
                                                 use_gpu=entry["gpu"], container_name=name, progress=progress)
                    script = os.path.splitext(entry["video"])[0] + ".funscript"
                    shutil.copy2(script, os.path.splitext(out_path)[0] + ".funscript")
                    for axis2 in glob.glob(os.path.splitext(entry["video"])[0] + ".*.funscript"):
                        suffix = axis2[len(os.path.splitext(entry["video"])[0]):]   # e.g. ".R0.funscript"
                        shutil.copy2(axis2, os.path.splitext(out_path)[0] + suffix)
                    entry["stage"] = "done"
                    self.refresh_dirs.add(entry["out_dir"])
                except Exception as e:
                    entry["stage"] = "cancelled" if self.iw3_cancelled else "failed"
                    entry["error"] = None if self.iw3_cancelled else str(e)
                entry["container"] = None
                self._sync_online_from_iw3(entry)
        finally:
            self.iw3_queue_running = False

    def cancel_iw3_queue(self):
        self.iw3_cancelled = True
        self.iw3_pending.clear()
        for entry in self.iw3_items:
            if entry["stage"] == "converting" and entry.get("container"):
                iw3.cancel_conversion(entry["container"])
        self.status = "cancelling 3D conversion queue..."

    def start_iw3_install(self):
        if self.iw3_install_running:
            return
        self.iw3_install_running = True
        self.iw3_install_log = []
        self.iw3_install_error = None
        self.iw3_install_proc = {}
        self._refresh_iw3_install_widgets()
        self.status = "building nunif docker image (this can take several minutes)..."
        threading.Thread(target=self._iw3_install_worker, daemon=True).start()

    def _iw3_install_worker(self):
        try:
            iw3.install_nunif_image(progress=self.iw3_install_log.append, proc_holder=self.iw3_install_proc)
        except Exception as e:
            self.iw3_install_error = str(e)
        self.iw3_install_running = False
        self.iw3_install_done = True

    def cancel_iw3_install(self):
        iw3.cancel_install(self.iw3_install_proc)
        self.status = "cancelling dependency install..."

    def _refresh_iw3_install_widgets(self):
        """Updates the "Install dependencies" button/warning/log from cached state -- called on
        panel build, when install starts/finishes, and each tick while a build is running (for
        the log). Does not itself re-check docker/nunif (that spawns a subprocess; see
        _iw3_status_cache)."""
        docker_ok, nunif_ok = self._iw3_status_cache
        if dpg.does_item_exist("iw3_image_warn"):
            dpg.set_value("iw3_image_warn", "docker not found on PATH." if not docker_ok else
                          "docker image 'nunif' not found." if not nunif_ok else "")
            dpg.configure_item("iw3_image_warn", show=not nunif_ok)
        if dpg.does_item_exist("btn_iw3_install"):
            dpg.configure_item("btn_iw3_install", show=docker_ok and not nunif_ok and not self.iw3_install_running)
        if dpg.does_item_exist("btn_iw3_install_cancel"):
            dpg.configure_item("btn_iw3_install_cancel", show=self.iw3_install_running)
        if dpg.does_item_exist("iw3_install_log_win"):
            dpg.configure_item("iw3_install_log_win", show=self.iw3_install_running or bool(self.iw3_install_log))
        if dpg.does_item_exist("iw3_install_log_text"):
            dpg.set_value("iw3_install_log_text", "\n".join(self.iw3_install_log[-200:]))
            self._scroll_log_to_bottom("iw3_install_log_win")

    # --------------------------------------------------------- pre-downscale
    def build_pretranscode_panel(self):
        self.txt("head", "Pre-downscale")
        dpg.add_combo(["1280", "1920", "2560", "3840"], label="resolution (px)",
                     default_value=self.pretranscode_width, width=120,
                     tag="p_pretranscode_width", callback=lambda s, v: setattr(self, "pretranscode_width", v))
        gpu_ok = pretranscode.gpu_encoder_available()
        dpg.add_combo(["auto", "cpu", "gpu"], label="encoder" + ("" if gpu_ok else " (no GPU found)"),
                     default_value=self.pretranscode_encoder, width=120,
                     tag="p_pretranscode_encoder", callback=lambda s, v: setattr(self, "pretranscode_encoder", v))
        with dpg.group(horizontal=True):
            dpg.add_button(label="Downscale copy for processing", tag="btn_pretranscode",
                           show=not self.pretranscode_running, callback=lambda: self.start_pretranscode())
            dpg.add_button(label="Cancel", tag="btn_pretranscode_cancel", show=self.pretranscode_running,
                           callback=lambda: self.cancel_pretranscode())
            dpg.add_button(label="Delete temp file", tag="btn_pretranscode_delete", show=self.is_proxy,
                           callback=lambda: self.delete_pretranscode())
        with dpg.child_window(tag="pretranscode_log_win", width=-1, height=100, border=True, show=False):
            dpg.add_text("", tag="pretranscode_log_text", wrap=0)

    def start_pretranscode(self):
        """Downscales the single currently-open video (the Pre-downscale window's own
        button). For marked videos in the Folder window, see downscale_selected()/
        start_pretranscode_batch() below -- both share the same worker/state."""
        if not self.a.video:
            return
        self.start_pretranscode_batch([self.a.video])

    def downscale_selected(self):
        videos = self.marked_videos()
        if not videos:
            self.status = "select videos first"
            return
        self.start_pretranscode_batch(videos)

    def start_pretranscode_batch(self, videos):
        if self.pretranscode_running or not videos:
            return
        self.pretranscode_running = True
        self.pretranscode_cancel_batch = False
        self.pretranscode_log = []
        self.pretranscode_error = None
        self.pretranscode_proc = {}
        self._refresh_pretranscode_widgets()
        self.status = f"downscaling {len(videos)} video(s)..."
        threading.Thread(target=self._pretranscode_worker, args=(videos,), daemon=True).start()

    def _pretranscode_worker(self, videos):
        errors = []
        for i, video in enumerate(videos):
            if self.pretranscode_cancel_batch:
                break
            prefix = f"[{i + 1}/{len(videos)}] " if len(videos) > 1 else ""

            def on_progress(frac, line, prefix=prefix):
                self.pretranscode_log.append(line)
                if frac is not None:
                    self.status = f"{prefix}downscaling... {frac * 100:.0f}%"
            self.pretranscode_proc = {}
            try:
                pretranscode.run_downscale(video, self.pretranscode_width, self.pretranscode_encoder,
                                           progress=on_progress, proc_holder=self.pretranscode_proc)
            except Exception as e:
                errors.append((video, str(e)))
        if errors and not self.pretranscode_cancel_batch:
            self.pretranscode_error = "; ".join(f"{os.path.basename(v)}: {e}" for v, e in errors)
        elif len(videos) > 1:
            self.pretranscode_error = None
        self.pretranscode_running = False
        self.pretranscode_done = True

    def cancel_pretranscode(self):
        self.pretranscode_cancel_batch = True
        pretranscode.cancel_downscale(self.pretranscode_proc)
        self.status = "cancelling downscale..."

    def delete_pretranscode(self):
        """Deletes the currently open proxy video and everything generated for it (sidecar,
        funscript, flow cache, chapters -- see pretranscode.delete_proxy), then returns the GUI
        to its empty state -- never reloads the original (that's what the proxy is for)."""
        if not self.is_proxy or not self.a.video:
            return
        proxy = self.a.video
        if self.src:
            self.src.close()
            self.src = None
        pretranscode.delete_proxy(proxy)
        self.status = f"deleted {os.path.basename(proxy)}"
        self.a.video = None
        self.is_proxy = False
        self.proxy_source = None
        if dpg.does_item_exist("btn_pretranscode_delete"):
            dpg.configure_item("btn_pretranscode_delete", show=False)
        dpg.set_viewport_title("FunAutoScripter")

    def _refresh_pretranscode_widgets(self):
        """Updates the pre-downscale panel's buttons/log from current state -- called on panel
        build and each tick while a downscale is running (for the log)."""
        if dpg.does_item_exist("btn_pretranscode"):
            dpg.configure_item("btn_pretranscode", show=not self.pretranscode_running)
        if dpg.does_item_exist("btn_pretranscode_cancel"):
            dpg.configure_item("btn_pretranscode_cancel", show=self.pretranscode_running)
        if dpg.does_item_exist("btn_pretranscode_delete"):
            dpg.configure_item("btn_pretranscode_delete", show=self.is_proxy and not self.pretranscode_running)
        if dpg.does_item_exist("pretranscode_log_win"):
            dpg.configure_item("pretranscode_log_win", show=self.pretranscode_running or bool(self.pretranscode_log))
        if dpg.does_item_exist("pretranscode_log_text"):
            dpg.set_value("pretranscode_log_text", "\n".join(self.pretranscode_log[-200:]))
            self._scroll_log_to_bottom("pretranscode_log_win")

    # ------------------------------------------------- folder and batch
    def build_folder_panel(self):
        self.txt("head", "Folder")
        with dpg.group(horizontal=True):
            dpg.add_button(label="All", tag="b_all", callback=lambda: self.mark_all(True))
            dpg.add_button(label="None", tag="b_none", callback=lambda: self.mark_all(False))
            dpg.add_button(label="No script", tag="b_missing", callback=lambda: self.mark_missing())
        with dpg.child_window(tag="vid_rows", height=260, border=False):
            pass
        dpg.add_separator()
        with dpg.group(tag="batch_ctrl", show=False):
            self.txt("head", "Batch")
            dpg.add_checkbox(label="apply current crop and region to all", tag="b_same", default_value=False)
            dpg.add_checkbox(label="detect chapters (and direction)", tag="b_chap", default_value=True)
            dpg.add_button(label="Process selected", tag="btn_bulk", width=-1,
                           callback=lambda: self.start_bulk())
            dpg.add_button(label="Apply settings (without recalculating flow)", tag="btn_bulk_apply",
                           width=-1, callback=lambda: self.start_bulk(cache_only=True))
            dpg.add_separator()
            dpg.add_button(label="Detect chapters for selected", tag="btn_bulk_chap", width=-1,
                           callback=lambda: self.start_bulk_chapters())
            with dpg.tooltip("btn_bulk_chap"):
                dpg.add_text("Re-detect chapters and save .chapters.json for each marked video.\n"
                             "Requires a flow cache. Manually edited chapter files are preserved\n"
                             "unless 'redo existing scripts' is checked.", wrap=360)
            dpg.add_text("", tag="bulk_text", wrap=0)
            dpg.add_separator()
            dpg.add_button(label="Queue selected for 3D", tag="btn_bulk_iw3", width=-1,
                           callback=lambda: self.queue_selected_for_3d())
            with dpg.tooltip("btn_bulk_iw3"):
                dpg.add_text("Adds the marked videos that already have a .funscript to the shared\n"
                             "3D Conversion queue, using the output folder/format/GPU setting from\n"
                             "the 3D Conversion tab.", wrap=360)
            dpg.add_separator()
            dpg.add_button(label="Downscale selected", tag="btn_bulk_pretranscode", width=-1,
                           callback=lambda: self.downscale_selected())
            with dpg.tooltip("btn_bulk_pretranscode"):
                dpg.add_text("Makes a <name>.pretranscode.mp4 proxy for each marked video, one at\n"
                             "a time, using the resolution/encoder settings in the Pre-downscale\n"
                             "window (Windows menu). For sources whose hardware decoder runs out\n"
                             "of GPU memory at full resolution (e.g. 8K VR).", wrap=360)
            dpg.add_separator()
            self.txt("head", "Status")
            dpg.add_text("", tag="st_mode", color=self.pal["muted"])
            dpg.add_progress_bar(tag="st_prog", width=-1, default_value=0.0, overlay="")
            dpg.add_input_text(tag="st_detail", multiline=True, readonly=True, width=-1, height=150)

    def fill_folder(self, vids, marked=None):
        if dpg.does_item_exist("vid_rows"):
            dpg.delete_item("vid_rows", children_only=True)
        self.folder_items = {}
        self.rows = []
        self.vid_progress = [(0.0, "")] * len(vids)
        for i, v in enumerate(vids):
            stem = os.path.splitext(v)[0]
            has_script = os.path.exists(stem + ".funscript")
            has_cache = (os.path.exists(stem + ".funscript.flowcache.npz") or
                         bool(glob.glob(stem + ".funscript.ch*.flowcache.npz")))
            try:
                size_b = os.path.getsize(v)
                size_str = (f"{size_b/1e9:.1f} GB" if size_b >= 1e9 else
                            f"{size_b/1e6:.0f} MB" if size_b >= 1e6 else
                            f"{size_b/1e3:.0f} KB")
            except OSError:
                size_str = ""
            basename = os.path.basename(v)
            if has_script and has_cache:
                prefix, theme = "[c|s] ", self.th_vid_both
            elif has_script:
                prefix, theme = "[s] ", self.th_vid_scripted
            elif has_cache:
                prefix, theme = "[c] ", self.th_vid_cached
            else:
                prefix, theme = "", 0
            label = prefix + basename
            self.folder_items[basename] = v
            with dpg.group(parent="vid_rows"):
                with dpg.group(horizontal=True):
                    dpg.add_checkbox(tag=f"vc_{i}", default_value=(v in marked) if marked is not None else False,
                                     callback=lambda: self.update_bulk_text())
                    sel = dpg.add_selectable(label=label, tag=f"vs_{i}", callback=self.on_pick_row, user_data=v,
                                             default_value=(v == self.a.video))
                    if theme:
                        dpg.bind_item_theme(sel, theme)
                    dpg.add_text(size_str, color=self.pal["muted"])
                    dpg.add_text("—", tag=f"vd_{i}", color=self.pal["muted"])
                dpg.add_progress_bar(tag=f"vp_{i}", default_value=0.0, width=-1, show=False, overlay="")
            self.rows.append(v)
        if dpg.does_item_exist("batch_ctrl"):
            dpg.configure_item("batch_ctrl", show=bool(vids))
        self.update_bulk_text()
        if vids:
            threading.Thread(target=self._probe_durations, args=(list(vids),), daemon=True).start()

    def _probe_durations(self, vids):
        for i, v in enumerate(vids):
            try:
                _, _, dur = fl.probe(v)
                m, s = int(dur) // 60, int(dur) % 60
                h = m // 60
                dur_str = f"{h}:{m % 60:02d}:{s:02d}" if h else f"{m}:{s:02d}"
            except Exception:
                dur_str = "?"
            if dpg.does_item_exist(f"vd_{i}"):
                try:
                    dpg.set_value(f"vd_{i}", dur_str)
                except Exception:
                    pass

    def build_help_panel(self):
        self.txt("head", "Keyboard Shortcuts")
        dpg.add_separator()
        for key, what in self.SHORTCUTS:
            with dpg.group(horizontal=True):
                dpg.add_text(f"{key:<32}", color=(255, 200, 80))
                dpg.add_text(what)
        dpg.add_separator()
        self.txt("head", "Mouse — Video window")
        vid_rows = [
            ("Left-drag",            "draw selection (region / zoom / direction mode)"),
            ("Right-drag",           "pan"),
            ("Scroll wheel",         "zoom in / out"),
            ("Double right-click",   "reset view"),
        ]
        for key, what in vid_rows:
            with dpg.group(horizontal=True):
                dpg.add_text(f"{key:<32}", color=(255, 200, 80))
                dpg.add_text(what)
        dpg.add_separator()
        self.txt("head", "Mouse — Overview / Timeline")
        ov_rows = [
            ("Click / drag",         "scrub to time"),
            ("Click chapter band",   "switch to that chapter"),
        ]
        for key, what in ov_rows:
            with dpg.group(horizontal=True):
                dpg.add_text(f"{key:<32}", color=(255, 200, 80))
                dpg.add_text(what)
        dpg.add_separator()
        self.txt("head", "Typical Workflow")
        steps = [
            ("Single video",          ""),
            ("1. Open video",         "File > Open video  (Ctrl+O)"),
            ("2. Process",            "Click 'Process' — computes flow, script and saves"),
            ("3. Tune (optional)",    "Adjust sliders, then Save (Ctrl+S) to re-save"),
            ("",                      ""),
            ("Folder batch",          ""),
            ("1. Open folder",        "File > Open folder  (Ctrl+Shift+O)"),
            ("2. Mark videos",        "Check boxes in Folder window  (All / No script)"),
            ("3. Process",            "Click 'Process selected'"),
            ("",                      ""),
            ("Advanced",              ""),
            ("  Region",              "Region mode → draw box → Apply selection"),
            ("  Chapters",            "Suggest chapters for scenes with different zoom/region"),
            ("  Dual axis",           "Enable in Parameters → saves a second perpendicular script"),
        ]
        for step, desc in steps:
            with dpg.group(horizontal=True):
                dpg.add_text(f"{step:<26}", color=(255, 200, 80))
                dpg.add_text(desc)
        dpg.add_separator()
        self.txt("muted", "Hover over any control to see its tooltip.", wrap=0)

    def tick_status(self):
        """Called from tick(): refresh the Status window contents."""
        if not dpg.does_item_exist("st_mode"):
            return
        if self.flowing:
            dpg.set_value("st_mode", "Computing optical flow...")
            dpg.set_value("st_prog", self.progress)
            dpg.configure_item("st_prog", overlay=f"{self.progress*100:.0f}%")
            dpg.set_value("st_detail", self.status)
        elif self.bulk:
            dpg.set_value("st_mode", self.bulk_msg or "Batch processing...")
            dpg.set_value("st_prog", self.progress)
            dpg.configure_item("st_prog", overlay=f"{self.progress*100:.0f}%")
            lines = []
            for ri, (frac, txt) in enumerate(self.vid_progress):
                if ri < len(self.rows) and (frac > 0 or txt):
                    name = os.path.basename(self.rows[ri])
                    bar = "█" * int(frac * 20) + "░" * (20 - int(frac * 20))
                    lines.append(f"{name}\n  [{bar}] {frac*100:.0f}%  {txt}")
            dpg.set_value("st_detail", "\n".join(lines) if lines else "")
        else:
            dpg.set_value("st_mode", "Idle")
            dpg.set_value("st_prog", 0.0)
            dpg.configure_item("st_prog", overlay="")
            # keep last status text visible until next batch starts
            if not (self.flowing or self.bulk):
                dpg.set_value("st_detail", self.status)

    def is_marked(self, v):
        return v in self.rows and dpg.get_value(f"vc_{self.rows.index(v)}")

    def marked_videos(self):
        return [v for i, v in enumerate(self.rows) if dpg.get_value(f"vc_{i}")]

    def mark_all(self, on):
        for i in range(len(self.rows)):
            dpg.set_value(f"vc_{i}", on)
        self.update_bulk_text()

    def mark_missing(self):
        for i, v in enumerate(self.rows):
            dpg.set_value(f"vc_{i}", not os.path.exists(os.path.splitext(v)[0] + ".funscript"))
        self.update_bulk_text()

    def queue_selected_for_3d(self):
        videos = self.marked_videos()
        if not videos:
            self.status = "select videos first"
            return
        out_dir = (dpg.get_value("p_iw3_outdir") or "").strip()
        if not out_dir:
            self.status = "pick an output folder in the 3D Conversion tab first"
            return
        if not iw3.nunif_image_available():
            self.status = "docker image 'nunif' not found"
            return
        fmt = dpg.get_value("p_iw3_format") or "Full SBS"
        gpu = bool(dpg.get_value("p_iw3_gpu"))
        self.iw3_cancelled = False
        entries, skipped = self.add_videos_to_iw3_queue(videos, out_dir, fmt, gpu)
        self.status = (f"queued {len(entries)} for 3D conversion" +
                       (f", skipped {skipped} (no .funscript)" if skipped else ""))

    def update_bulk_text(self):
        if self.bulk:
            return
        n = len(self.marked_videos())
        dpg.set_value("bulk_text", f"{n} selected")
        dpg.configure_item("btn_bulk", label=f"Process selected ({n})")
        dpg.configure_item("btn_bulk_apply", label=f"Apply settings, no flow recalculation ({n})")

    def on_pick_row(self, sender, value, user_data):
        for i in range(len(self.rows)):
            dpg.set_value(f"vs_{i}", self.rows[i] == user_data)
        if self.bulk:
            self.status = "computing: wait or cancel (Esc) before opening another video"
        else:
            self.load_video(user_data)      # also the currently open video: useful to reload, e.g. in a single-video folder

    def start_bulk(self, cache_only=False):
        vids = self.marked_videos()
        if self.bulk or self.busy() or not vids:
            if not vids:
                dpg.set_value("bulk_text", "mark at least one video")
            return
        over, same, chap = dpg.get_value("b_over"), dpg.get_value("b_same"), dpg.get_value("b_chap")
        base = copy.copy(self.a)
        self.bulk = True
        self.cancel_flag = False
        dpg.set_value("bulk_text", f"processing {len(vids)} video(s)...")
        self.show_window("w_folder", True)
        if cache_only:
            over = True                      # goal is to regenerate scripts with new settings
        if self.a.video in vids:             # reload it afterward so flow/script reflect what was just written
            self._reload_after_process = self.a.video
        threading.Thread(target=self.bulk_run, args=(vids, base, over, same, chap, cache_only), daemon=True).start()

    def start_process_current(self):
        """One-click process for the current video: compute flow, generate script, save."""
        if self.src is None or self.bulk or self.busy():
            return
        base = copy.copy(self.a)
        vids = [self.a.video]
        self.bulk = True
        self.cancel_flag = False
        self._reload_after_process = self.a.video
        dpg.set_value("bulk_text", f"processing {os.path.basename(self.a.video)}...")
        self.show_window("w_folder", True)
        threading.Thread(target=self.bulk_run, args=(vids, base, True, True, True, False), daemon=True).start()

    def bulk_run(self, vids, base, over, same, chap, cache_only=False):
        """Generates scripts with current settings, several videos in parallel if requested.

        Each video uses its cache if it exists and saves it when done, so an interrupted batch
        resumes from where it stopped (videos that already have a script are skipped unless redo is set)."""
        skipped, items = [], []
        res = []
        done_n = 0
        t0 = time.time()
        try:
            for v in vids:
                out = os.path.splitext(v)[0] + ".funscript"
                if os.path.exists(out) and not over:
                    skipped.append(v)
                    continue
                b = copy.copy(base)
                b.video, b.output = v, out
                b.plot, b.debug = None, None
                b.start, b.duration, b.cache_tag = 0.0, 0.0, ""      # active chapter does not apply in batch
                if not same:
                    b.region, b.zoom = None, None
                b.chapters = "detect" if chap else "none"
                b.cache_only = cache_only          # only uses cached flow, never computes it
                items.append(b)
            workers = max(1, int(getattr(base, "folder_jobs", 1) or 1))
            frames = [0] * len(items)          # frames processed per video
            totals = [0] * len(items)
            ended = [False] * len(items)
            running = set()
            vid_t0 = {}          # batch index → time when first frame reported for that video
            # probe durations upfront so ETA for not-started videos uses real lengths, not averages
            est_frames = []
            for b in items:
                try:
                    _, _, dur = fl.probe(b.video)
                    est_frames.append(max(1, int(dur * base.fps)))
                except Exception:
                    est_frames.append(0)
            self.start_progress("")
            # reset per-video progress bars for videos not in this batch
            self.vid_progress = [(0.0, "")] * len(self.rows)
            # map batch index → row index so progress bars can be updated
            row_idx = {}
            for j, b in enumerate(items):
                try:
                    row_idx[j] = self.rows.index(b.video)
                except ValueError:
                    pass

            def show():
                nonlocal done_n
                tot_frac = sum((1.0 if ended[k] else (frames[k] / totals[k] if totals[k] else 0.0))
                               for k in range(len(items)))
                self.progress = tot_frac / max(1, len(items))
                el = time.time() - t0
                fps = sum(frames) / el if el > 1.0 else 0
                names = ", ".join(os.path.basename(items[k].video) for k in sorted(running)[:2])
                self.bulk_msg = f"{done_n}/{len(items)} done"
                eta_str = ""
                if fps > 0:
                    known_remaining = sum(max(0, totals[k] - frames[k])
                                         for k in range(len(items)) if totals[k] > 0 and not ended[k])
                    not_started_est = sum(est_frames[k]
                                         for k in range(len(items)) if totals[k] == 0 and not ended[k])
                    est_remaining = known_remaining + not_started_est
                    eta_str = f" | ETA {_fmt_eta(est_remaining / fps)}"
                self.status = (f"Batch {done_n}/{len(items)}" + (f", {len(running)} running" if workers > 1 else "")
                               + f": {names} | {fl.BACKEND['text']} | {fps:.0f} fps{eta_str}")

            def prog(i, n, total):
                if self.cancel_flag:
                    raise fl.Cancelled()
                if i not in vid_t0:
                    vid_t0[i] = time.time()
                running.add(i)
                frames[i], totals[i] = n, total
                show()
                ri = row_idx.get(i)
                if ri is not None:
                    frac = n / total if total else 0.0
                    el_vid = time.time() - vid_t0[i]
                    fps_vid = n / el_vid if el_vid > 0.5 and n > 0 else 0.0
                    eta_vid = (total - n) / fps_vid if fps_vid > 0 else 0.0
                    detail = (f"{fps_vid:.0f} fps  ETA {_fmt_eta(eta_vid)}" if fps_vid > 0
                              else f"{n}/{total}")
                    self.vid_progress[ri] = (frac, detail)

            _STATUS_LABEL = {"ok": "done", "empty": "no keyframes", "failed": "failed",
                             "cancelled": "cancelled", "noflow": "no flow cache"}

            def on_item(i, st, det):
                nonlocal done_n
                ended[i] = True
                running.discard(i)
                done_n += 1
                show()
                ri = row_idx.get(i)
                if ri is not None:
                    self.vid_progress[ri] = (1.0, _STATUS_LABEL.get(st, st))

            res = fl.process_many(items, workers, prog, lambda: self.cancel_flag, on_item)
        except Exception as e:
            self.status = f"batch error: {e}"
        finally:
            self.prog_prefix = ""
            self.bulk = False
            self.progress = 0.0
        done = [b.video for b, r in zip(items, res) if r[0] == "ok"]
        empty = [b.video for b, r in zip(items, res) if r[0] == "empty"]
        failed = [(b.video, r[1]) for b, r in zip(items, res) if r[0] == "failed"]
        noflow = [b.video for b, r in zip(items, res) if r[0] == "noflow"]
        cancelled = self.cancel_flag or any(r[0] == "cancelled" for r in res)
        self.cancel_flag = False
        elapsed = time.time() - t0
        txt = (f"done in {elapsed:.1f} s — {len(done)} created, {len(skipped)} skipped, "
               f"{len(empty)} no keyframes, {len(failed)} failed"
               + (f", {len(noflow)} no cached flow" if cache_only else "")
               + (", cancelled" if cancelled else ""))
        self.status = "batch: " + txt
        self.bulk_summary = (txt, failed + [(v, "no cached flow for current settings") for v in noflow], empty)
        self.bulk_done = True

    def start_bulk_chapters(self):
        vids = self.marked_videos()
        if self.bulk or self.busy() or not vids:
            if not vids:
                dpg.set_value("bulk_text", "mark at least one video")
            return
        over = dpg.get_value("b_over")
        base = copy.copy(self.a)
        self.bulk = True
        self.cancel_flag = False
        dpg.set_value("bulk_text", f"detecting chapters for {len(vids)} video(s)...")
        self.show_window("w_folder", True)
        threading.Thread(target=self.bulk_chapters_run, args=(vids, base, over), daemon=True).start()

    def bulk_chapters_run(self, vids, base, over):
        """Detect chapters from cached flow for each video and save .chapters.json."""
        import json as _json
        done, skipped, noflow, failed = [], [], [], []
        t0 = time.time()
        self.start_progress("")
        try:
            for i, v in enumerate(vids):
                if self.cancel_flag:
                    break
                self.prog_prefix = f"[{i+1}/{len(vids)}] "
                self.progress = i / len(vids)
                dpg.set_value("bulk_text", f"[{i+1}/{len(vids)}] {os.path.basename(v)}")
                chap_path = fl.chapters_file(v)
                # respect manually edited files unless redo is set
                if os.path.exists(chap_path) and not over:
                    try:
                        with open(chap_path, encoding="utf-8") as f:
                            if not _json.load(f).get("auto", True):
                                skipped.append(v)
                                continue
                    except Exception:
                        pass
                b = copy.copy(base)
                b.video, b.output = v, os.path.splitext(v)[0] + ".funscript"
                b.start, b.duration, b.cache_tag = 0.0, 0.0, ""
                b.region, b.zoom = None, None
                try:
                    dx, dy, mag = fl.load_or_extract(b)
                except Exception:
                    noflow.append(v)
                    continue
                try:
                    chs = fl.detect_chapters(dx, dy, mag, b.fps, b)
                    if len(chs) > 1:
                        fl.write_chapters_json(chap_path, chs, auto=True)
                        done.append(v)
                    else:
                        skipped.append(v)  # single chapter, no file needed
                except Exception as e:
                    failed.append((v, str(e)))
        except Exception as e:
            self.status = f"chapter detection error: {e}"
        finally:
            self.prog_prefix = ""
            self.bulk = False
            self.progress = 0.0
        elapsed = time.time() - t0
        txt = (f"done in {elapsed:.1f} s — {len(done)} saved, {len(skipped)} skipped"
               f" (single chapter or manual), {len(noflow)} no cached flow"
               + (f", {len(failed)} failed" if failed else "")
               + (", cancelled" if self.cancel_flag else ""))
        self.cancel_flag = False
        self.status = "chapter detection: " + txt
        self.bulk_summary = (txt, failed + [(v, "no cached flow") for v in noflow], [])
        self.bulk_done = True

    # ------------------------------------------------- apply results
    def apply_flow(self):
        dx, dy, mag, W, H, sig, fid = self.pending_flow
        self.pending_flow = None
        self.flow = (dx, dy, mag, W, H)
        self.sig = sig
        self.fid = fid
        self.update_sel_text()
        self.res = None              # old result no longer matches this flow
        self.geom = (mag.shape[2], mag.shape[1])
        if not (self.a.start <= self.t < self.chapter_end(self.active)):
            self.t = self.a.start
        self.dirty_view = True

    def apply_result(self):
        r, self.pending = self.pending, None
        self.res = r
        self.loaded_pts = None   # flow result supersedes any loaded script
        self.dbg = r["dbg"]
        t = r["t"]
        self._update_timeline_axis()
        self.ov_dirty = True
        if self.fresh:
            self.fresh = False
            self.t = float(t[0])
            span = float(t[-1] - t[0])
            for i in range(2):
                dpg.set_axis_limits(f"tx{i}", float(t[0]), float(t[0] + min(span, 25.0)))
            if self.tempo_ini is not None:
                self.t = float(t[0] + self.tempo_ini)
        self.cur_win = -1
        self.dirty_view = True
        if self.mode != "none":
            self.rect_reset = True

    # ----------------------------------------------------------- rendering
    def frame_index(self):
        r = self.res
        return int(min(max(round((self.t - self.a.start) * self.fps()), 0), len(r["t"]) - 1))

    def rect(self, y0, x0, fw, fh, geom, grid):
        gx, gy = geom
        rh, rw = grid
        return (int(x0 * fw / gx), int(y0 * fh / gy), int((x0 + rw) * fw / gx), int((y0 + rh) * fh / gy))

    def overlay(self, img, ti, r=None, dbg=None, mag=None, geom=None, pos_override=None, pos2_override=None):
        """Draws the region/candidate/periodicity/axis overlays (toggled by the ly_* checkboxes)
        onto img in place. Defaults to the offline state (self.res/self.dbg/self.flow[2]/self.geom)
        so existing call sites are unchanged; Live Processing (_render_live_frame) passes its own
        engine.latest_result/latest_dbg/latest_mag_arr and a geom derived from the live analysis
        frame's own grid instead, for overlay parity with offline playback. pos_override/
        pos2_override replace r["fs"][ti]/r["fs2"][ti] in the magenta position-arrow readout only:
        "fs" is derive()'s keyframe-interpolated reconstruction, which in live mode gets
        recomputed from scratch every tick over a constantly shifting trailing buffer -- the
        newest keyframe near "now" is still being revised as more data arrives, so fs jumps
        around in a way the actual output signal doesn't. Live Processing passes r["pos"][ti]/
        r["pos2"][ti] instead -- the same continuous value engine.latest_pos/latest_pos2 (and
        therefore Live Playback's actual T-Code output) is drawn from, so this debugging view
        shows exactly what's being sent, not an unstable approximation of it."""
        r = r if r is not None else self.res
        dbg = dbg if dbg is not None else self.dbg
        mag = mag if mag is not None else self.flow[2]
        geom = geom if geom is not None else self.geom
        grid = r["grid"]
        fh, fw = img.shape[:2]
        d = dbg[int(r["widx"][ti])]
        get = dpg.get_value
        if get("ly_heat"):
            E = d["E"]
            h = cv2.applyColorMap((np.clip(E / (E.max() + 1e-9), 0, 1) * 255).astype(np.uint8),
                                  cv2.COLORMAP_INFERNO)
            h = cv2.resize(h, (fw, fh), interpolation=cv2.INTER_NEAREST)
            img[:] = cv2.addWeighted(img, 0.65, h, 0.35, 0)
        if get("ly_mag"):
            m = np.clip(mag[ti].astype(np.float32) / r["mag_max"], 0, 1)
            h = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            h = cv2.resize(h, (fw, fh), interpolation=cv2.INTER_NEAREST)
            img[:] = cv2.addWeighted(img, 0.5, h, 0.5, 0)
        if get("ly_per") and d["cands"]:
            ov = img.copy()
            for c in d["cands"]:
                b = self.rect(c["y"], c["x"], fw, fh, geom, grid)
                col = cv2.applyColorMap(np.array([[int(255 * min(max(c["period"], 0), 1))]], np.uint8),
                                        cv2.COLORMAP_JET)[0, 0]
                cv2.rectangle(ov, (b[0], b[1]), (b[2], b[3]), tuple(int(q) for q in col), -1)
            img[:] = cv2.addWeighted(img, 0.6, ov, 0.4, 0)
            for c in d["cands"]:
                b = self.rect(c["y"], c["x"], fw, fh, geom, grid)
                fl.put(img, f"P {c['period']:.2f}", (b[0] + 3, b[1] + 13), 0.4)
        if get("ly_cand"):
            for c in d["cands"]:
                b = self.rect(c["y"], c["x"], fw, fh, geom, grid)
                col = fl.PALETTE[c["i"] % len(fl.PALETTE)]
                fl.box(img, b, col, 1)
                fl.put(img, f"{c['score']:.2f}", (b[0] + 3, b[1] + 13), 0.4, col)
            if d["prev"] is not None and tuple(d["prev"]) != tuple(d["chosen"]):
                b = self.rect(d["prev"][0], d["prev"][1], fw, fh, geom, grid)
                fl.box(img, b, (255, 255, 0), 2)
        if get("ly_axis"):
            self.draw_compass(img, d, r)
        roi = self.rect(d["chosen"][0], d["chosen"][1], fw, fh, geom, grid)
        if get("ly_roi"):
            fl.box(img, roi, (0, 255, 0), 3)
        if get("ly_axis") and "axis" in d:
            ux, uy = d["axis"]
            cx, cy = (roi[0] + roi[2]) // 2, (roi[1] + roi[3]) // 2
            # (ux, uy) is the motion axis. With "invert" the funscript 100 end points the other way,
            # so all scaling uses dx, dy = s * (ux, uy).
            s = -1.0 if self.eff_invert() else 1.0
            dx, dy = s * ux, s * uy
            px, py = -uy, ux                                    # perpendicular ao eixo
            YEL, MAG = (0, 255, 255), (255, 0, 255)             # BGR: yellow and magenta

            def ends(bx, by, ln, col, side, off):
                """Marks both ends of a vector: 100 (filled) and 0 (empty), with the label alongside."""
                for val, sg in (("100", 1.0), ("0", -1.0)):
                    ex, ey = bx + dx * ln * sg, by + dy * ln * sg
                    if sg > 0:
                        cv2.circle(img, (int(ex), int(ey)), 4, col, -1)
                    else:
                        cv2.circle(img, (int(ex), int(ey)), 4, col, 1)
                    tx, ty = ex + px * side * off, ey + py * side * off
                    fl.put(img, val, (int(tx - 4 * len(val)), int(ty + 4)), 0.4, col)

            # velocity (yellow): line with 0 and 100 ends, arrow pointing in the actual direction of motion
            cv2.line(img, (int(cx - dx * 30), int(cy - dy * 30)), (int(cx + dx * 30), int(cy + dy * 30)), (255, 255, 255), 1)
            ends(cx, cy, 30, YEL, -1.0, 14)
            ln = 50 * float(np.clip(r["v"][ti] / r["vm"], -1, 1))
            cv2.arrowedLine(img, (cx, cy), (int(cx + ux * ln), int(cy + uy * ln)), YEL, 3, tipLength=0.3)
            # funscript position (magenta), alongside, same scale. Arrow goes from 50 to the current value
            pos = float(pos_override) if pos_override is not None else float(r["fs"][ti])
            lp = 30 * (pos - 50.0) / 50.0
            bx, by = cx + px * 9, cy + py * 9
            cv2.line(img, (int(bx - dx * 30), int(by - dy * 30)), (int(bx + dx * 30), int(by + dy * 30)), (110, 110, 110), 1)
            ends(bx, by, 30, MAG, 1.0, 14)
            cv2.arrowedLine(img, (int(bx), int(by)), (int(bx + dx * lp), int(by + dy * lp)), MAG, 3, tipLength=0.3)
            fl.put(img, f"fs {pos:.0f}", (int(bx + dx * 46), int(by + dy * 46 + 4)), 0.4, MAG)

            # secondary (perpendicular) axis — only when dual_axis is on and data exists
            if getattr(self.a, "dual_axis", False) and r.get("v2") is not None:
                ux2, uy2 = -uy, ux                              # 90° CCW from primary
                s2 = -1.0 if getattr(self.a, "dual_axis_invert", False) else 1.0
                dx2, dy2 = s2 * ux2, s2 * uy2
                px2, py2 = ux, uy                               # perpendicular to secondary = primary axis
                GRN, ORG = (0, 180, 0), (0, 140, 255)          # BGR: green and orange
                # center offset 42px along the -100 direction of the primary axis to avoid overlap
                cx2, cy2 = cx - dx * 42, cy - dy * 42

                def ends2(bx, by, ln2, col, side, off):
                    for val, sg in (("100", 1.0), ("0", -1.0)):
                        ex, ey = bx + dx2 * ln2 * sg, by + dy2 * ln2 * sg
                        if sg > 0:
                            cv2.circle(img, (int(ex), int(ey)), 4, col, -1)
                        else:
                            cv2.circle(img, (int(ex), int(ey)), 4, col, 1)
                        tx, ty = ex + px2 * side * off, ey + py2 * side * off
                        fl.put(img, val, (int(tx - 4 * len(val)), int(ty + 4)), 0.4, col)

                cv2.line(img, (int(cx2 - dx2 * 30), int(cy2 - dy2 * 30)),
                         (int(cx2 + dx2 * 30), int(cy2 + dy2 * 30)), (60, 60, 60), 1)
                ends2(cx2, cy2, 30, GRN, -1.0, 14)
                ln2 = 50 * float(np.clip(float(r["v2"][ti]) / r["vm"], -1, 1))
                cv2.arrowedLine(img, (int(cx2), int(cy2)),
                                (int(cx2 + ux2 * ln2), int(cy2 + uy2 * ln2)), GRN, 3, tipLength=0.3)
                pos2 = float(pos2_override) if pos2_override is not None else float(r["fs2"][ti])
                lp2 = 30 * (pos2 - 50.0) / 50.0
                bx2, by2 = cx2 + px2 * 9, cy2 + py2 * 9
                cv2.line(img, (int(bx2 - dx2 * 30), int(by2 - dy2 * 30)),
                         (int(bx2 + dx2 * 30), int(by2 + dy2 * 30)), (40, 40, 40), 1)
                ends2(bx2, by2, 30, ORG, 1.0, 14)
                cv2.arrowedLine(img, (int(bx2), int(by2)),
                                (int(bx2 + dx2 * lp2), int(by2 + dy2 * lp2)), ORG, 3, tipLength=0.3)
                fl.put(img, f"fs2 {pos2:.0f}", (int(bx2 + dx2 * 46), int(by2 + dy2 * 46 + 4)), 0.4, ORG)

    @staticmethod
    def _angle_label(deg):
        # deg: 0=right, 90=down, 180=left, 270=up (screen coords)
        deg = deg % 360
        if deg < 23 or deg >= 338: return "right"
        if deg < 68: return "down-right"
        if deg < 113: return "down"
        if deg < 158: return "down-left"
        if deg < 203: return "left"
        if deg < 248: return "up-left"
        if deg < 293: return "up"
        return "up-right"

    def draw_compass(self, img, d, r):
        """Compass in the video corner: shows where 100 points (the axis-ref in effect for this chapter)."""
        ref = d.get("axis_ref")
        if ref is None:
            txt = "100: continuity (auto)"
        else:
            # ref is the real physical motion axis -- the arrow itself must never flip with
            # "invert" (it isn't a statement about 0/100, just which way the screen motion
            # actually goes). Only which end gets the "100" vs "0" label flips, exactly like the
            # velocity arrow elsewhere in this function (whose arrowedLine uses the unmodified
            # ux, uy and only its 0/100 end markers use the invert-flipped dx, dy).
            rx, ry = ref
            s = -1.0 if self.eff_invert() else 1.0
            lx, ly = s * rx, s * ry   # label placement only
            cx, cy, R = 38, 38, 24
            CY = (255, 220, 0)
            cv2.circle(img, (cx, cy), R + 6, (30, 30, 30), -1)
            cv2.circle(img, (cx, cy), R + 6, (120, 120, 120), 1)
            cv2.arrowedLine(img, (int(cx - rx * R), int(cy - ry * R)), (int(cx + rx * R), int(cy + ry * R)), CY, 3,
                            tipLength=0.35)
            fl.put(img, "100", (int(cx + lx * (R + 13) - 10), int(cy + ly * (R + 13) + 4)), 0.35, CY)
            fl.put(img, "0", (int(cx - lx * (R + 11) - 3), int(cy - ly * (R + 11) + 4)), 0.35, (200, 200, 200))
            deg = int(round(np.degrees(np.arctan2(ref[1], ref[0])))) % 360
            c = self.chapters[self.active]
            lbl = self._angle_label(deg)
            txt = f"{lbl} ({deg}°)  ({'chapter' if c.get('axis_ref') else 'computed'})"
            fl.put(img, txt, (cx + R + 12, cy + 4), 0.4, CY)
            info = f"in effect: 100 → {lbl} ({deg}°)  ({'set in this chapter' if c.get('axis_ref') else 'computed from motion'})"
            if info != self.axinfo:
                self.axinfo = info
                dpg.set_value("chap_axinfo", info)
            return
        if txt != self.axinfo:
            self.axinfo = txt
            dpg.set_value("chap_axinfo", "active: " + txt)
        fl.put(img, txt, (10, 20), 0.4, (255, 220, 0))

    def _update_vplot_letterbox(self):
        """Expand axis limits around [0,CW]×[0,CH] so the image is letterboxed in the window."""
        if not dpg.does_item_exist("vplot"):
            return
        size = dpg.get_item_rect_size("vplot")
        if not size or len(size) < 2:
            return
        pw, ph = max(1, int(size[0])), max(1, int(size[1]))
        if (pw, ph) == self.vplot_size:
            return
        self.vplot_size = (pw, ph)
        aspect = pw / ph
        img_aspect = CW / CH
        if aspect >= img_aspect:
            w = CH * aspect
            mx = (w - CW) / 2.0
            lb = (-mx, CW + mx, 0.0, float(CH))
        else:
            h = CW / aspect
            my = (h - CH) / 2.0
            lb = (0.0, float(CW), -my, CH + my)
        if self.vplot_view is not None and self.vplot_lb is not None:
            # Window resized while the user has a custom view: maintain zoom level and image centre.
            old_lw = self.vplot_lb[1] - self.vplot_lb[0]
            vx0, vx1, vy0, vy1 = self.vplot_view
            vw = vx1 - vx0
            z = old_lw / vw if vw > 0 else 1.0
            vcx, vcy = (vx0 + vx1) / 2, (vy0 + vy1) / 2
            new_lw = lb[1] - lb[0]
            new_lh = lb[3] - lb[2]
            nvw, nvh = new_lw / z, new_lh / z
            self.vplot_view = (vcx - nvw / 2, vcx + nvw / 2, vcy - nvh / 2, vcy + nvh / 2)
            dpg.set_axis_limits("vx", self.vplot_view[0], self.vplot_view[1])
            dpg.set_axis_limits("vy", self.vplot_view[2], self.vplot_view[3])
        self.vplot_lb = lb
        if self.vplot_view is None:
            dpg.set_axis_limits("vx", lb[0], lb[1])
            dpg.set_axis_limits("vy", lb[2], lb[3])
        dpg.configure_item("vimg", bounds_min=[0, 0], bounds_max=[CW, CH])
        self.vplot_rect = (0, 0, CW, CH)
        self.dirty_view = True

    def _on_mouse_wheel(self, delta):
        """Accumulate scroll wheel delta (called from handler_registry callback)."""
        if dpg.does_item_exist("vplot") and dpg.is_item_hovered("vplot"):
            self.vplot_wheel += delta

    def _handle_vplot_pan_zoom(self):
        """Right-drag to pan, scroll to zoom, double-right-click to reset view."""
        if not dpg.does_item_exist("vplot"):
            return
        hovered = dpg.is_item_hovered("vplot")
        view = self.vplot_view if self.vplot_view is not None else self.vplot_lb
        if view is None:
            return
        x0, x1, y0, y1 = view
        changed = False

        wheel = self.vplot_wheel
        self.vplot_wheel = 0.0
        if hovered:
            # Scroll to zoom (centred on mouse)
            if wheel:
                px, py = dpg.get_plot_mouse_pos()
                factor = 0.85 ** wheel   # scroll up (wheel>0) = zoom in
                x0 = px - (px - x0) * factor
                x1 = px + (x1 - px) * factor
                y0 = py - (py - y0) * factor
                y1 = py + (y1 - py) * factor
                changed = True

            # Start right-drag pan
            if dpg.is_mouse_button_clicked(1):
                sx, sy = dpg.get_mouse_pos()
                self.vplot_pan_anchor = (sx, sy, x0, x1, y0, y1)

            # Double-right-click to reset
            if dpg.is_mouse_button_double_clicked(1):
                self.vplot_view = None
                self.vplot_pan_anchor = None
                if self.vplot_lb is not None:
                    lx0, lx1, ly0, ly1 = self.vplot_lb
                    dpg.set_axis_limits("vx", lx0, lx1)
                    dpg.set_axis_limits("vy", ly0, ly1)
                    self.dirty_view = True
                return

        # Continue right-drag pan
        if self.vplot_pan_anchor is not None and dpg.is_mouse_button_down(1):
            sx, sy = dpg.get_mouse_pos()
            anc_sx, anc_sy, ax0, ax1, ay0, ay1 = self.vplot_pan_anchor
            size = dpg.get_item_rect_size("vplot")
            pw, ph = max(1, size[0]), max(1, size[1])
            dx = (sx - anc_sx) / pw * (ax1 - ax0)
            dy = (sy - anc_sy) / ph * (ay1 - ay0)
            x0, x1 = ax0 - dx, ax1 - dx
            y0, y1 = ay0 + dy, ay1 + dy
            changed = True
        elif not dpg.is_mouse_button_down(1):
            self.vplot_pan_anchor = None

        if changed:
            self.vplot_view = (x0, x1, y0, y1)
            dpg.set_axis_limits("vx", x0, x1)
            dpg.set_axis_limits("vy", y0, y1)
            self.dirty_view = True

    def render(self):
        if self.src is None:
            return
        if self.mode == "rt_region":
            return  # selecting a screen-capture region: the Video window shows the live preview
                     # exclusively (_render_live_frame), regardless of any offline video also open
        a = self.a
        zoom_mode = self.mode == "zoom"
        ci = self.chapter_at(self.t)
        zoom_now = a.zoom if ci == self.active else self.chapters[ci]["zoom"]
        frame = self.src.get(self.t)
        if frame is None:
            return
        hx, hy, hw, hh = crop_half_rect(a.crop, self.src.sw, self.src.sh)
        half = frame[hy:hy + hh, hx:hx + hw]
        projection = getattr(a, "projection", "none") or "none"
        if projection != "none":
            # Mirrors decode_cmd()'s pre-v360 downscale exactly, so the preview shows the same
            # resolution/detail tradeoff --projection-prescale actually produces in the analysis,
            # not just a cheaper approximation of it.
            prescale = getattr(a, "projection_prescale", fl.PROJECTION_PRESCALE)
            pre_w = min(hw, int(prescale)) if prescale > 0 else hw
            if pre_w < hw:
                pre_h = max(2, int(round(pre_w * hh / hw)))
                half = cv2.resize(half, (pre_w, pre_h), interpolation=cv2.INTER_AREA)
                hw, hh = pre_w, pre_h
            maps = projection_maps(hw, hh, projection, getattr(a, "in_fov", 180.0), getattr(a, "out_fov", 130.0),
                                   getattr(a, "yaw", 0.0), getattr(a, "pitch", 0.0))
            if maps is not None:
                half = cv2.remap(half, maps[0], maps[1], interpolation=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT)
        x, y, w, h = post_crop_rect(a.crop, zoom_now, half.shape[1], half.shape[0],
                                    use_zoom=not zoom_mode, vr_zoom=getattr(a, "vr_zoom", 0.0))
        crop = half[y:y + h, x:x + w]
        s = min(CW / w, CH / h)
        fw, fh = max(2, int(w * s)), max(2, int(h * s))
        img = cv2.resize(crop, (fw, fh), interpolation=cv2.INTER_AREA)
        ox, oy = (CW - fw) // 2, (CH - fh) // 2
        self.view = (ox, oy, fw, fh)
        if self.res is not None and self.flow is not None and not zoom_mode and not self.geometry_stale() and ci == self.active:
            self.overlay(img, self.frame_index())
        canvas = np.full((CH, CW, 3), 24, np.uint8)
        canvas[oy:oy + fh, ox:ox + fw] = img
        if self.rect_reset:
            self.rect_reset = False
            self.place_rect()
        self.draw_sel(canvas)
        self.buf[..., :3] = canvas[..., ::-1] * (1.0 / 255.0)

    # -------------------------------------------------------------- main loop
    def tick(self):
        now = time.perf_counter()
        dt, self.last_tick = now - self.last_tick, now
        self.tick_realtime()
        self.tick_liveplay()
        if self.chap_done:
            self.chap_done = False
            self.refresh_chapters()
            if self.sig is None and self.src is not None and self.cache_ok():
                self.request_flow()
        if self.accel_lines is not None:
            dpg.set_value("accel_text", "\n".join(self.accel_lines))
            self.accel_lines = None
        if self.suggested is not None and not self.busy():
            self.apply_suggested()
        if self.bulk_done:
            self.bulk_done = False
            txt, failed, empty = self.bulk_summary
            extra = "".join("\nerror: " + os.path.basename(v) + ": " + e[:60] for v, e in failed[:3])
            extra += "".join("\nno keyframes: " + os.path.basename(v) for v in empty[:3])
            if self.rows:
                self.open_path_refresh()
            dpg.set_value("bulk_text", txt + extra)
            if self._reload_after_process is not None:
                path = self._reload_after_process
                self._reload_after_process = None
                if self.is_proxy and self.a.video == path:
                    written = pretranscode.copy_funscripts_to_source(path)
                    if written:
                        dpg.set_value("bulk_text", txt + extra + f"\nalso copied for {os.path.basename(self.proxy_source)}")
                if self.src is not None and self.a.video == path:
                    self.load_video(path)
        self._maybe_spawn_online_workers()
        online_active = bool(self.online_pending1 or self.online_stage1_running)
        if self.online_items:
            self._render_item_queue(self.online_items, "oq", "online_queue_list_win", "_online_row_count")
        if dpg.does_item_exist("online_status"):
            dpg.set_value("online_status", "queue running..." if online_active else
                          ("idle" if self.online_items else ""))
        if dpg.does_item_exist("btn_online_cancel"):
            dpg.configure_item("btn_online_cancel", show=online_active)
        self._maybe_spawn_iw3_worker()
        iw3_active = bool(self.iw3_pending or self.iw3_queue_running)
        if self.iw3_items:
            self._render_item_queue(self.iw3_items, "iq", "iw3_queue_win", "_iw3_row_count")
        if dpg.does_item_exist("iw3_status"):
            dpg.set_value("iw3_status", "queue running..." if iw3_active else
                          ("idle" if self.iw3_items else ""))
        if dpg.does_item_exist("btn_iw3_cancel"):
            dpg.configure_item("btn_iw3_cancel", show=iw3_active)
        if self.iw3_install_done:
            self.iw3_install_done = False
            self._iw3_status_cache = (iw3.docker_available(), iw3.nunif_image_available())
            self.status = ("dependency install failed: " + self.iw3_install_error[:150]
                            if self.iw3_install_error else "nunif image installed")
            self._refresh_iw3_install_widgets()
        elif self.iw3_install_running:
            self._refresh_iw3_install_widgets()
        if self.pretranscode_done:
            self.pretranscode_done = False
            if self.pretranscode_cancel_batch:
                self.status = "downscale cancelled"
            elif self.pretranscode_error:
                self.status = "downscale failed: " + self.pretranscode_error[:200]
            else:
                self.status = "downscale finished"
            self._refresh_pretranscode_widgets()
        elif self.pretranscode_running:
            self._refresh_pretranscode_widgets()
        if self.refresh_dirs:
            for d in list(self.refresh_dirs):
                self._refresh_folder_dir(d)
            self.refresh_dirs.clear()
        dpg.configure_item("btn_cancel", show=self.flowing or self.bulk)
        self.handle_mouse()
        self._update_vplot_letterbox()
        self._handle_vplot_pan_zoom()
        self.save_config()
        self.update_warning()
        self.handle_overview()
        if self.src is not None and self.src._seek_result is not None:
            self.dirty_view = True
        if self.pending_flow is not None:
            self.apply_flow()
        if self.pending is not None and self.flow is not None:
            if self.pending["fid"] == self.fid:
                self.apply_result()
            elif self.pending["fid"] < self.fid:
                self.pending = None          # stale result from a previous flow, discard
        dpg.set_value("prog", self.progress if (self.flowing or self.bulk) else 0.0)
        self.tick_status()
        if self.vid_progress:
            for ri, (frac, txt) in enumerate(self.vid_progress):
                if dpg.does_item_exist(f"vp_{ri}"):
                    try:
                        show = frac > 0 or bool(txt)
                        dpg.set_value(f"vp_{ri}", frac)
                        dpg.configure_item(f"vp_{ri}", overlay=txt, show=show)
                    except Exception:
                        pass
        ms = f"   (recompute {self.compute_ms:.0f} ms)" if self.res is not None else ""
        self.set_fitted("status", "status_tip", self.status + ms)
        self.set_fitted("warn", "warn_tip", self.warn_text)
        loading = bool(self.src and self.src.loading)
        if dpg.does_item_exist("t_loading"):
            dpg.configure_item("t_loading", show=loading)
        if self.src is not None and self.playing:
            if not loading:
                self.set_time(self.t + dt * self.speed)
                end = self.res["t"][-1] if self.res is not None else (self.src.dur if self.src.dur < 1e8 else 1e9)
                if self.t >= end:
                    self.playing = False
        if self.src is not None and (self.dirty_view or self.playing):
            self.dirty_view = False
            self.render()
            if self.res is not None:
                r = self.res
                ti = self.frame_index()
                dpg.set_value("t_label", f"{self.t:.2f} s   funscript {r['fs'][ti]:.0f}   sinal {r['pos'][ti]:.0f}   v {r['v'][ti]:+.2f}")
            elif self.src is not None:
                dpg.set_value("t_label", f"{self.t:.2f} s")
            if time.time() > self.drag_until:
                for i in range(2):
                    dpg.set_value(f"ph{i}", self.t)
            if self.playing:
                lo = self.t - dpg.get_value("follow_w") * 0.5
                for i in range(2):
                    dpg.set_axis_limits(f"tx{i}", lo, lo + dpg.get_value("follow_w"))

    def step(self):
        """One step of the main loop (called before rendering the frame)."""
        self.tick()
        self.frame += 1
        if time.time() - self.layout_t > 15.0:
            self.layout_t = time.time()
            self.save_layout()
        if self.captura:
            self.capture_step()

    def _default_layout_src(self):
        import sys as _sys
        src = os.path.join(os.path.dirname(__file__), "default_layout.ini")
        if not os.path.exists(src) and getattr(_sys, "frozen", False):
            src = os.path.join(_sys._MEIPASS, "src", "gui", "default_layout.ini")
        return src

    def run(self):
        dpg.show_viewport()
        while dpg.is_dearpygui_running():
            self.step()
            dpg.render_dearpygui_frame()
        self.stop_realtime()
        self.disconnect_liveplay()
        self.save_config(force=True)
        self.save_layout()
        self.alive = False
        dpg.destroy_context()
        if self.layout_reset:
            try:
                os.remove(self.layout_path)
            except OSError:
                pass

    def capture_step(self):
        """For headless testing: waits for the result, saves a screenshot and exits."""
        if self.cap_state == 0 and self.res is not None:
            self.settle += 1
            if self.settle > 20:
                dpg.output_frame_buffer(self.captura)
                self.cap_state = 1
                self.settle = 0
        elif self.cap_state == 1:
            self.settle += 1
            if self.settle > 10:
                dpg.stop_dearpygui()


def main():
    ap = argparse.ArgumentParser(description="FunAutoScripter GUI (DearPyGui).")
    ap.add_argument("path", nargs="?", help="video or folder")
    ap.add_argument("--captura", metavar="PNG", help="save a screenshot and exit (for testing)")
    ap.add_argument("--tempo", type=float, help="initial cursor time in seconds (for testing)")
    a = ap.parse_args()
    path = a.path
    if not path and not a.captura:
        cfg = load_config()
        ult = cfg.get("last_path") or cfg.get("ultimo")
        path = ult if ult and os.path.exists(ult) else None
    app = App(path, a.captura, a.tempo)
    app.run()


if __name__ == "__main__":
    main()
