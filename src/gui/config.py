"""GUI constants, presets and theme definitions."""
import json
import os

import funautoscripter as fl

from .utils import config_path, mix

CW, CH = 576, 324          # video canvas size in pixels
PALETTE_RGB = [(c[2], c[1], c[0]) for c in fl.PALETTE]   # engine uses BGR

# (group, attribute, label, type, min, max or options, format, stage)
# stage "c" = recalculates immediately (fast), "f" = requires flow recalculation
PARAMS = [
    ("Treble Enhancement", "hp2", "cut bass (Hz)", "float", 0.0, 3.0, "%.2f", "c"),
    ("Treble Enhancement", "hfboost", "treble boost", "float", 0.0, 6.0, "%.1f", "c"),
    ("Treble Enhancement", "hf_freq", "treble from (Hz)", "float", 0.3, 5.0, "%.1f", "c"),
    ("Treble Enhancement", "renorm", "renormalise (s)", "float", 0.0, 20.0, "%.1f", "c"),
    ("Treble Enhancement", "renorm_floor", "renorm floor", "float", 0.02, 1.0, "%.2f", "c"),
    ("Enhancement", "smooth", "smooth (s)", "float", 0.0, 0.5, "%.2f", "c"),
    ("Enhancement", "boost", "boost light strokes", "float", 1.0, 4.0, "%.2f", "c"),
    ("Enhancement", "gain", "amplitude gain", "float", 0.5, 4.0, "%.2f", "c"),
    ("Enhancement", "offset", "shift centre", "float", -40.0, 40.0, "%.0f", "c"),
    ("Region", "roi", "region size", "float", 0.1, 1.0, "%.2f", "c"),
    ("Region", "roi_aspect", "aspect ratio (0 = video's)", "float", 0.0, 4.0, "%.2f", "c"),
    ("Region", "roi_window", "window (s)", "float", 0.5, 12.0, "%.1f", "c"),
    ("Region", "switch", "switch (--switch)", "float", 0.0, 3.0, "%.2f", "c"),
    ("Region", "roi_score_min", "min score to switch", "float", 0.0, 1.0, "%.2f", "c"),
    ("Region", "period_weight", "periodicity weight", "float", 0.0, 1.0, "%.2f", "c"),
    ("Region", "roi_dist_weight", "proximity bonus", "float", 0.0, 2.0, "%.2f", "c"),
    ("Region", "roi_chapter_weight", "chapter gravity", "float", 0.0, 2.0, "%.2f", "c"),
    ("Region", "roi_calm", "calm threshold", "float", 0.0, 1.0, "%.2f", "c"),
    ("Region", "roi_period_floor", "min periodicity to switch", "float", 0.0, 1.0, "%.2f", "c"),
    ("Region", "roi_sine_weight", "sinusoidality weight", "float", 0.0, 1.0, "%.2f", "c"),
    ("Region", "candidates", "region candidates evaluated", "int", 3, 12, "%d", "c"),
    ("Region", "axis", "axis", "combo", None, ["auto", "angle"], None, "c"),
    ("Region", "axis_angle", "angle (degrees)", "float", 0.0, 360.0, "%.1f", "c"),
    ("Region", "axis_ref", "100 points to", "combo", None, ["chapter", "down", "up", "left", "right", "auto"], None, "c"),
    ("Region", "axis_margin", "direction margin", "float", 0.0, 0.9, "%.2f", "c"),
    ("Region", "axis_lock", "axis lock (deg)", "float", 0.0, 90.0, "%.0f", "c"),
    ("Region", "noise", "noise (px/frame)", "float", 0.0, 0.3, "%.3f", "c"),
    ("Signal", "bg_subtract", "background subtract", "float", 0.0, 1.0, "%.2f", "c"),
    ("Signal", "highpass", "highpass (Hz)", "float", 0.02, 1.0, "%.2f", "c"),
    ("Signal", "lowpass", "lowpass (Hz)", "float", 1.0, 14.0, "%.1f", "c"),
    ("Signal", "norm_window", "scaling window (s)", "float", 2.0, 60.0, "%.0f", "c"),
    ("Signal", "low_pct", "low percentile", "float", 0.0, 20.0, "%.1f", "c"),
    ("Signal", "high_pct", "high percentile", "float", 80.0, 100.0, "%.1f", "c"),
    ("Signal", "floor", "floor", "float", 0.0, 1.0, "%.2f", "c"),
    ("Signal", "bp_q", "autocorr bandpass Q (0 = off)", "float", 0.0, 10.0, "%.1f", "c"),
    ("Signal", "invert", "invert", "bool", None, None, None, "c"),
    ("Dual Axis", "dual_axis", "dual axis", "bool", None, None, None, "c"),
    ("Dual Axis", "axis_id", "primary axis (TCode)", "combo", None, ["L0","L1","L2","R0","R1","R2"], None, "c"),
    ("Dual Axis", "axis2_id", "secondary axis (TCode)", "combo", None, ["L0","L1","L2","R0","R1","R2"], None, "c"),
    ("Dual Axis", "dual_axis_invert", "invert secondary", "bool", None, None, None, "c"),
    ("Dual Axis", "a2_link", "same settings as axis 1", "bool", None, None, None, "c"),
    ("Axis 2", "a2_hp2", "cut bass (Hz)", "float", 0.0, 3.0, "%.2f", "c"),
    ("Axis 2", "a2_hfboost", "treble boost", "float", 0.0, 6.0, "%.1f", "c"),
    ("Axis 2", "a2_hf_freq", "treble from (Hz)", "float", 0.3, 5.0, "%.1f", "c"),
    ("Axis 2", "a2_renorm", "renormalise (s)", "float", 0.0, 20.0, "%.1f", "c"),
    ("Axis 2", "a2_renorm_floor", "renorm floor", "float", 0.02, 1.0, "%.2f", "c"),
    ("Axis 2", "a2_smooth", "smooth (s)", "float", 0.0, 0.5, "%.2f", "c"),
    ("Axis 2", "a2_boost", "boost light strokes", "float", 1.0, 4.0, "%.2f", "c"),
    ("Axis 2", "a2_gain", "amplitude gain", "float", 0.5, 4.0, "%.2f", "c"),
    ("Axis 2", "a2_offset", "shift centre", "float", -40.0, 40.0, "%.0f", "c"),
    ("Axis 2", "a2_highpass", "highpass (Hz)", "float", 0.02, 1.0, "%.2f", "c"),
    ("Axis 2", "a2_lowpass", "lowpass (Hz)", "float", 1.0, 14.0, "%.1f", "c"),
    ("Axis 2", "a2_bp_q", "autocorr bandpass Q (0 = off)", "float", 0.0, 10.0, "%.1f", "c"),
    ("Axis 2", "a2_norm_window", "scaling window (s)", "float", 2.0, 60.0, "%.0f", "c"),
    ("Axis 2", "a2_floor", "floor", "float", 0.0, 1.0, "%.2f", "c"),
    ("Axis 2", "a2_min_amp", "min amplitude", "float", 1.0, 50.0, "%.0f", "c"),
    ("Axis 2", "a2_min_interval", "min interval (s)", "float", 0.03, 1.0, "%.2f", "c"),
    ("Axis 2", "a2_max_speed", "max speed (u/s)", "float", 50.0, 1000.0, "%.0f", "c"),
    ("Keyframes", "min_amp", "min amplitude", "float", 1.0, 50.0, "%.0f", "c"),
    ("Keyframes", "min_interval", "min interval (s)", "float", 0.03, 1.0, "%.2f", "c"),
    ("Keyframes", "max_speed", "max speed (u/s)", "float", 50.0, 1000.0, "%.0f", "c"),
    ("Auto Chapters", "chap_sens", "overall sensitivity", "float", 0.0, 1.0, "%.2f", "d"),
    ("Auto Chapters", "chap_by", "split by", "combo", None,
     ["cuts,angle,zone,soft", "cuts,angle,zone", "cuts,soft", "cuts", "soft", "angle,zone,soft", "angle,zone",
      "cuts,angle,soft", "cuts,zone,soft"], None, "d"),
    ("Auto Chapters", "chap_soft", "soft transitions", "float", 0.0, 1.0, "%.2f", "d"),
    ("Auto Chapters", "chap_soft_span", "time each side (s)", "float", 1.0, 6.0, "%.1f", "d"),
    ("Auto Chapters", "chap_angle", "axis change (deg)", "float", 10.0, 80.0, "%.0f", "d"),
    ("Auto Chapters", "chap_shift", "zone change", "float", 0.1, 0.8, "%.2f", "d"),
    ("Auto Chapters", "chap_persist", "must last (s)", "float", 1.0, 20.0, "%.1f", "d"),
    ("Auto Chapters", "chap_min", "min chapter (s)", "float", 2.0, 90.0, "%.0f", "d"),
    ("Auto Chapters", "chap_win", "analysis window (s)", "float", 0.5, 4.0, "%.1f", "d"),
    ("Auto Chapters", "cut_ratio", "cut: times normal", "float", 2.0, 12.0, "%.1f", "d"),
    ("Auto Chapters", "cut_min", "cut: min motion", "float", 0.05, 3.0, "%.2f", "d"),
    ("Processing Speed", "jobs", "parallel chunks (0 = auto)", "int", 0, 16, "%d", "d"),
    ("Processing Speed", "folder_jobs", "parallel videos in batch", "int", 1, 8, "%d", "d"),
    ("Processing Speed", "hwaccel", "hardware decode", "bool", None, None, None, "d"),
    ("Processing Speed", "opencl", "OpenCL (experimental)", "bool", None, None, None, "d"),
    ("Flow (needs recalculation)", "width", "analysis width", "int", 96, 768, "%d", "f"),
    ("Flow (needs recalculation)", "cell", "cell (px)", "int", 6, 24, "%d", "f"),
    ("Flow (needs recalculation)", "fps", "analysis fps", "combo", None, ["15", "20", "24", "30", "60"], None, "f"),
    ("Flow (needs recalculation)", "flow_method", "flow method", "combo", None, ["farneback", "dis"], None, "f"),
    ("Flow (needs recalculation)", "flow_winsize", "Farneback window (px)", "int", 5, 31, "%d", "f"),
    ("Flow (needs recalculation)", "flow_dis_preset", "DIS preset", "combo", None, ["ultrafast", "fast", "medium"], None, "f"),
]

# Attribute promoted out of its group onto the Control toolbar, next to the preset picker.
# Keep this short: only safe, single-purpose, obviously-useful-on-day-one controls belong here.
BOOT_ATTRS = ("invert",)

# Named categories in the Settings window's sidebar. Each nests the PARAMS groups listed.
# Chapters/Auto Chapters are NOT here - they're per-video state, shown in the Chapters window.
# VR/3D and Dual Axis are split into their own categories (rather than folded into Motion &
# Region) since they only matter to the subset of users who actually shoot VR or own a
# dual-axis device - most people never open them.
CATEGORIES = [
    ("Enhancement", ["Enhancement", "Treble Enhancement"]),
    ("Motion & Region", ["Region"]),
    ("Signal & Keyframes", ["Signal", "Keyframes"]),
    ("Dual Axis", ["Dual Axis", "Axis 2"]),
    ("VR / 3D", []),   # no PARAMS group; built directly (crop combo + edge-crop slider)
    ("Performance", ["Processing Speed", "Flow (needs recalculation)"]),
    ("Presets", []),   # no PARAMS group; built directly (preset management widgets)
]

TIPS = {
    "hp2": "Cuts the low frequencies from the scaled funscript. Removes slow oscillation and preserves fast strokes. 0 disables.",
    "hfboost": "Boosts content above the treble frequency. 1 doubles fast-stroke amplitude relative to slow strokes. 0 disables.",
    "hf_freq": "Frequency (Hz) above which treble boost applies.",
    "renorm": "Re-normalises and amplifies the funscript with a short window (seconds, from 0.5 up). Lifts small strokes. 0 disables.",
    "renorm_floor": "Like floor, but for the renormalisation step. Lower amplifies weak sections more (and noise too).",
    "smooth": "Smooths the signal before scaling to 0-100, in seconds. 0 disables.",
    "boost": "Opens up light strokes without affecting the extremes. Above 1 emphasises small movements.",
    "gain": "Amplitude around the centre after scaling. Above 1 increases the stroke range.",
    "offset": "Shifts the funscript centre, in 0-100 units.",
    "roi": "Automatic region size as a fraction of the frame. This is the area; the aspect ratio is set below.",
    "roi_aspect": "Width/height ratio of the automatic region. 1 is square, 2 is twice as wide, 0.5 twice as tall. 0 uses the video's ratio.",
    "roi_window": "How often (in seconds) the best region is re-evaluated.",
    "switch": "The new region must score this many times more than the current one to replace it. Higher means the region changes less.",
    "roi_score_min": "Hard minimum effective score for a region switch. If the best candidate's effective score (after all multipliers) is below this value, the current region is always kept, regardless of how low the previous score was. Prevents a 0.08 from beating a 0.06 and triggering a switch. 0 disables.",
    "period_weight": "0 picks the region by motion alone, 1 by periodicity (rhythmic back-and-forth) alone.",
    "roi_dist_weight": "Scales candidate effective score by distance from the current region: factor = max(0, 1 - weight x d), where d is distance divided by the grid diagonal. At 2.0, candidates at the opposite corner score 0 when the current region is at center (d=0.5). At 1.0, only a candidate at the full diagonal away scores 0. 0 disables.",
    "roi_chapter_weight": "Pulls every candidate toward the chapter's most active region (highest average magnitude across all chapter frames). Same scale as proximity bonus: at 2.0 the borders score 0 when the best region is at center. Unlike proximity bonus this anchor is fixed for the whole chapter, so it also stabilises the first window when there is no previous region. 0 disables.",
    "roi_calm": "If a window's average motion is below this fraction of the chapter's average, the current region is kept without evaluating candidates. 0.3 means: if motion drops below 30% of the chapter average, lock the region. Prevents the region from drifting to background noise during pauses. 0 disables.",
    "roi_period_floor": "Minimum periodicity score (0 to 1) the winning candidate must have to trigger a region switch. If no candidate is rhythmic enough, the current region is kept. Useful to prevent switching to random noise or slow drift. 0 disables.",
    "roi_sine_weight": "Scales each candidate's score by its sinusoidality: R^2 of the best-fit sine at the dominant frequency. 0 disables. At 1.0 the score is fully multiplied by sinusoidality: square waves, irregular bursts or noisy oscillations score near zero even if periodic. A pure sine scores 1.0; a square wave scores ~0.4; random noise near 0.",
    "candidates": "Number of region candidates evaluated per window. Higher = more thorough but slower region selection.",
    "axis": "auto follows the principal direction of motion (PCA). angle locks the axis to a fixed screen angle set by the slider below (90 deg = vertical).",
    "axis_angle": "Forced axis angle in screen degrees (0 = right, 90 = down, 180 = left, 270 = up). Only used when axis = angle.",
    "axis_ref": "Which end of the axis is 100. chapter uses the chapter's dominant direction, down/up/left/right fix a screen direction, auto only follows the previous window. Each chapter can have its own.",
    "axis_margin": "If a window's axis is nearly perpendicular to the reference (cosine below this), the direction is ambiguous and follows the previous window.",
    "axis_lock": "How strongly to lock the tracking axis to the chapter's dominant direction. 0 = no locking (default, current behaviour). 90 = always use chapter axis regardless of local motion. Applied to both ROI selection and per-window PCA.",
    "noise": "Optical flow noise floor, in pixels per frame. Values below this are ignored.",
    "bg_subtract": "Subtracts the per-frame spatial median of the optical flow to remove camera motion (pan, tilt, shake). The median is dominated by the background as long as the subject occupies less than half the frame. 0 disables. 1.0 fully removes the estimated camera motion. Values between 0 and 1 blend the correction.",
    "highpass": "Removes slow drift from the integral, in Hz. Higher makes the signal flatter during slow sections.",
    "lowpass": "Removes fast jitter, in Hz. Lower gives smoother strokes.",
    "bp_q": "Bandpass filter centred on the dominant motion frequency detected by autocorrelation. Q = centre frequency / bandwidth: Q 1 passes one octave around the main frequency, Q 5 passes only a narrow band. 0 disables. Useful to focus on the main stroke rhythm and suppress unrelated motion.",
    "norm_window": "Window in seconds used to scale the signal to 0-100. Short adapts quickly, long is more stable.",
    "low_pct": "Signal percentile mapped to 0.",
    "high_pct": "Signal percentile mapped to 100.",
    "floor": "Minimum local range relative to the typical range. Prevents amplifying noise during pauses.",
    "invert": "Inverts the entire funscript. To invert only one chapter, use the chapter checkbox in the Chapters window (key I).",
    "dual_axis": "Generate a second funscript for the motion perpendicular to the primary axis. Saved as <name>.<axis2>.funscript alongside the primary.",
    "axis_id": "TCode axis label for the primary funscript (L0 = stroke, L1 = surge, L2 = sway, R0 = twist, R1 = roll, R2 = pitch). Label only - does not change the motion analysis.",
    "axis2_id": "TCode axis label for the secondary (perpendicular) funscript. The file is saved as <name>.<axis2>.funscript.",
    "dual_axis_invert": "Invert the secondary (perpendicular) axis.",
    "a2_link": "When on, the secondary axis uses the same signal settings as the primary. Uncheck to reveal independent sliders for the perpendicular axis.",
    "a2_hp2": "Same as 'cut bass' but for the secondary axis only.",
    "a2_hfboost": "Same as 'treble boost' but for the secondary axis only.",
    "a2_hf_freq": "Same as 'treble from' but for the secondary axis only.",
    "a2_renorm": "Same as 'renormalise' but for the secondary axis only.",
    "a2_renorm_floor": "Same as 'renorm floor' but for the secondary axis only.",
    "a2_smooth": "Same as 'smooth' but for the secondary axis only.",
    "a2_boost": "Same as 'boost' but for the secondary axis only.",
    "a2_gain": "Same as 'amplitude gain' but for the secondary axis only.",
    "a2_offset": "Same as 'shift centre' but for the secondary axis only.",
    "a2_highpass": "Same as 'highpass' but for the secondary axis only.",
    "a2_lowpass": "Same as 'lowpass' but for the secondary axis only.",
    "a2_bp_q": "Same as 'autocorr bandpass Q' but for the secondary axis only.",
    "a2_norm_window": "Same as 'scaling window' but for the secondary axis only.",
    "a2_floor": "Same as 'floor' but for the secondary axis only.",
    "a2_min_amp": "Same as 'min amplitude' but for the secondary axis only.",
    "a2_min_interval": "Same as 'min interval' but for the secondary axis only.",
    "a2_max_speed": "Same as 'max speed' but for the secondary axis only.",
    "min_amp": "Smallest stroke kept, in 0-100 units. Higher means fewer keyframes.",
    "min_interval": "Minimum time between keyframes, in seconds.",
    "max_speed": "Maximum funscript speed in units per second. Limits jumps.",
    "chap_sens": "Overall detection sensitivity. 0.5 uses settings as-is. Higher lowers all thresholds (more chapters), lower raises them.",
    "chap_by": "What separates chapters: cuts (hard cuts), soft (soft transitions), angle (motion axis rotates), zone (motion moves to another screen area).",
    "chap_soft": "Sensitivity for soft transitions (fades, dissolves, slowly changing scenes). Added to overall sensitivity.",
    "chap_soft_span": "Seconds on each side compared when detecting a soft transition. The transition must be shorter than this.",
    "chap_angle": "How many degrees the motion axis must rotate to count as a new chapter.",
    "chap_shift": "How far the motion must shift on screen (fraction of frame) to count as a new chapter.",
    "chap_persist": "How long an axis or zone change must persist. A short pause will not split a chapter.",
    "chap_min": "Minimum chapter length. Shorter chapters are merged with their neighbour (hard cuts always apply).",
    "chap_win": "Window in seconds used to measure the motion axis and zone.",
    "cut_ratio": "A cut is a peak in average motion above this times the local normal level.",
    "cut_min": "Minimum average motion in pixels for a peak to qualify as a cut.",
    "jobs": "How many video chunks are processed in parallel, one per core. 0 picks automatically (up to 6). 1 is sequential. Result is identical.",
    "folder_jobs": "Batch only: how many videos are processed at the same time. Cores are shared among videos, so total time barely changes, but short videos fill the processor better. With OpenCL, 2 or 3 videos can share GPU idle time. 1 is sequential. Each video saves its cache when done, so an interrupted batch resumes from where it stopped.",
    "hwaccel": "Decodes the video with hardware (GPU, NVDEC on NVIDIA), if available. Helps with 4K and VR where decoding is slower than flow computation. Falls back to CPU if unavailable.",
    "opencl": "Experimental: computes flow on the GPU via OpenCL if OpenCV finds one. The status bar shows what is in use. Help > Test acceleration shows whether it is worth enabling. Results may differ slightly from CPU path.",
    "width": "Flow analysis width in pixels. Wider gives more detail but takes longer. Requires flow recalculation.",
    "cell": "Grid cell size in pixels. Requires flow recalculation.",
    "fps": "Frames per second for analysis. Lower is faster but may miss fast strokes. Requires flow recalculation.",
    "flow_method": "Dense optical flow algorithm. Farneback is the original, well-tested choice. DIS is typically several times faster on CPU, classical/non-AI like Farneback, but less tested here -- verify quality against real video before relying on it. Help > Test acceleration reports throughput for both. Requires flow recalculation.",
    "flow_winsize": "Farneback only. Averaging window size in pixels. Larger is more robust to noise and fast motion but blurs fine detail and is slower; smaller keeps detail but is noisier. Requires flow recalculation.",
    "flow_dis_preset": "DIS only. Speed/quality preset. ultrafast is quickest and coarsest, medium is slowest and most accurate. Requires flow recalculation.",
}
TIPS_UI = {
    "b_open": "Choose a video to analyse.",
    "b_dir": "Choose a folder to process multiple videos in batch.",
    "btn_open_video": "Open a single video to work on.  Shortcut: Ctrl+O",
    "btn_open_folder": "Open a folder to process many videos at once, in the Folder window.  Shortcut: Ctrl+Shift+O",
    "btn_process": "Compute flow, generate script and save for the open video - all in one step. Uses current parameters and settings. To process many videos at once, use 'Process Marked Videos' in the Folder window.",
    "btn_flow": "Calculate optical flow for the active chapter.  Shortcut: R",
    "btn_match_cache": "This video already has a flow cache on disk, but your current crop/zoom/width/cell/fps "
                       "settings don't match it. Click to copy the settings the cache was computed with, so it "
                       "loads instantly instead of recalculating.",
    "btn_save_top": "Save the funscript to disk. Process already saves automatically - use this only after a manual correction.  Shortcut: Ctrl+S",
    "btn_cancel": "Stop current computation.  Shortcut: Esc",
    "btn_play": "Play or pause (space).",
    "p_speed": "Playback speed. Seek by clicking in the Overview window.",
    "follow_w": "Width in seconds of the visible signal window when following the cursor. The Integral scale follows only the visible range.",
    "ly_roi": "Green box: the region the motion is extracted from.",
    "ly_cand": "Region candidates and their scores. The yellow one is the previous region when it changed.",
    "ly_heat": "Heat map of the average motion in the current window.",
    "ly_mag": "Flow magnitude of the current frame.",
    "ly_per": "Periodicity of each candidate: how rhythmic the back-and-forth is.",
    "ly_axis": "Compass showing the chapter's direction setting and velocity (yellow) and position (magenta) vectors, with the 0 and 100 ends marked.",
    "sel_mode": "Automatic already finds and tracks motion on its own - try Process first and only switch to a manual mode to correct it. Region: fixes which part of the frame is tracked (does not need flow recalculation). Crop: trims the video before analysis, for subtle or small motion (requires Calculate Flow for Chapter). Direction: draw where 100 (the top of the stroke) points.",
    "b_sel_apply": "Applies the drawn rectangle as region or crop.",
    "b_sel_clear": "Clears the region, crop or chapter direction, depending on the current mode.",
    "p_crop": "For 3D videos, analyses only one half (left/right or top/bottom eye). Independent of VR projection below.",
    "p_vr_zoom": "Manual residual edge trim, as a percentage of each edge. A simple crop, independent of VR projection. Triggers flow recalculation.",
    "p_projection": "Corrects VR lens/map distortion before analysis (fisheye or 360 equirectangular video). Independent of the 3D crop above - a VR180 clip can be mono or side-by-side either way. Triggers flow recalculation.",
    "p_in_fov": "Input fisheye lens field of view in degrees. Typical VR180 lenses: 180-200. Triggers flow recalculation.",
    "p_out_fov": "Output flat field of view in degrees after correction. Keep well under 180 - edges stretch toward infinity near 180. Triggers flow recalculation.",
    "p_yaw": "VR look direction: left/right, in degrees. Triggers flow recalculation.",
    "p_pitch": "VR look direction: up/down, in degrees. Triggers flow recalculation.",
    "p_projection_prescale": "Downscales to at most this many pixels (widest side) before the VR projection correction, which remaps every pixel and gets much slower on high-resolution VR sources. Lower = faster, higher = more correction detail. Triggers flow recalculation.",
    "p_live": "On: sliders recalculate while dragging. Off: sliders only change the value and calculation happens on Apply Changes (Enter).",
    "btn_apply": "Apply pending parameter changes.  Shortcut: Enter",
    "chap_inv": "Inverts only this chapter, to correct the direction at the end (key I). Saved to the video's .chapters.json.",
    "chap_excl": "Chapter contributes no keyframes when saving. Flow cache is kept.",
    "chap_axmode": "Where 100 points in this chapter. \"angle\" uses the slider value. Only takes effect on Apply Direction.",
    "chap_ang": "Direction of 100 on screen in degrees: 0 = right, 90 = down, 180 = left, 270 = up. Only takes effect on Apply Direction.",
    "btn_apply_axis": "Applies the selected direction and angle to this chapter.",
    "chap_axis": "inherit = use the global axis setting from Settings.",
    "btn_apply_chap_axis": "Locks this chapter's motion axis to the selected mode and angle.",
    "b_chap_axis_draw": "Draw the chapter's motion axis as a line directly on the video.",
    "p_preset": "Load a preset. Signal parameters only (does not affect flow or invert). Parameters that differ from it are highlighted in orange.",
    "p_invert_boot": "Inverts the entire funscript. To invert only one chapter use the chapter checkbox in the Chapters window (key I).",
    "preset_diff_short": "How many settings differ from the loaded preset. See Settings > Presets for the full list.",
    "preset_name": "Name under which to save the current parameters as your own preset. Signal parameters only - does not affect flow or invert.",
    "b_pre_save": "Saves the current parameters as a preset with this name.",
    "b_pre_del": "Deletes your selected preset.",
    "b_pre_reset": "Resets to the reference preset values.",
    "chap_list": "Video chapters. Click to activate one (also [ and ]). Each chapter has its own direction, zoom and region; the funscript joins them over time. Without chapters, the whole video is one.",
    "b_chap_new": "Splits the chapter at the current cursor position.  Shortcut: N",
    "b_chap_del": "Merges this chapter into the previous one.",
    "b_chap_del_all": "Removes all chapters and resets to a single chapter covering the whole video.",
    "b_chap_flow": "Computes the flow for all chapters that do not have it yet.",
    "btn_suggest": "Detects cuts and axis or zone changes from the full video flow and assigns each chapter its direction. Settings are in \"Auto Detection\" below, and only take effect when clicking this button (or in batch with --chapters detect).  Shortcut: G",
    "out_path": "Where the funscript is saved.",
    "vid_rows": "Click a video's name to open it, check its box to include it in batch. Legend: [s] = has a script, [c] = has a flow cache, [c|s] = both.",
    "b_all": "Marks all videos.",
    "b_none": "Unmarks all.",
    "b_missing": "Marks only videos that do not yet have a funscript.",
    "p_online_url": "Video or playlist URL. A playlist is expanded into one queue entry per video (yt-dlp --flat-playlist), each going through the same pipeline below. Requires yt-dlp on PATH.",
    "p_online_process": "After downloading, run the normal pipeline to generate a .funscript (same as the 'Process' button, with region/zoom reset since each download is unrelated content).",
    "p_online_convert": "After processing, also convert to 3D with iw3, using the output folder, format and GPU setting from the 3D Conversion tab, and pair the result with a renamed copy of the .funscript. Requires 'process after download' (or an existing .funscript) to produce something to pair.",
    "p_online_iw3_outdir": "Folder the converted 3D video (and its paired .funscript) will be written to.",
    "p_online_iw3_format": "Stereo packing for the converted output: Full/Half SBS, Full/Half Top-Bottom, or VR180.",
    "p_online_iw3_gpu": "Use the GPU for 3D conversion (--device nvidia.com/gpu=all). Off uses CPU, much slower.",
    "p_online_parallel": "How many videos to download/process at once (stage 1). 3D conversion (stage 2) always runs one at a time regardless of this — it's GPU/Docker-bound and doesn't parallelize the same way.",
    "btn_online_dl": "Lists the URL (expanding a playlist into one entry per video) and adds the result to the queue. Downloading and processing run with the configured parallelism; 3D conversion, if enabled, always runs one video at a time after its processing finishes.",
    "btn_online_cancel": "Stops everything currently running or queued (downloads, processing, 3D conversion) and clears the rest of the queue. Finished items are left as they are.",
    "online_queue_list": "Every video added this session, each on its own line: current stage (queued, downloading, processing, queued_for_convert, converting, done, failed, cancelled) and, while active, its own live progress (percentage/speed/ETA or frame count) or error.",
    "p_iw3_video": "2D video to convert to 3D. Must already have a .funscript next to it (script it first).",
    "p_iw3_outdir": "Folder the converted video (and a copy of its .funscript, renamed to match) will be written to.",
    "p_iw3_format": "Stereo packing for the output video: Full/Half SBS, Full/Half Top-Bottom, or VR180.",
    "p_iw3_gpu": "Use the GPU inside the Docker container (--gpus all / iw3's --gpu 0). Off uses CPU, which is much slower for depth estimation.",
    "btn_iw3_convert": "Runs iw3 (nagadomi/nunif) via Docker to convert the video to 3D, then copies its .funscript into the output folder with a matching name. Requires Docker and the 'nunif' image to already be built.",
    "iw3_log": "iw3's own output, updated live while converting.",
    "btn_iw3_cancel": "Stops the running conversion (docker kill on the container). The output folder may contain a partial/incomplete file afterward.",
    "b_over": "Allows Save (and batch processing) to overwrite a video that already has a funscript. Off by default to avoid accidental overwrites.",
    "b_same": "Uses the current crop and region for all videos in the batch.",
    "b_chap": "Detects chapters (and each chapter's direction) for each video if it has no .chapters.json.",
    "btn_bulk": "Processes the marked videos one after another.",
    "btn_bulk_apply": "Redoes the funscript for marked videos using current settings, only from cached flow. Never computes flow: videos without valid cache for the current width, cell and fps are skipped and shown in the summary. Also redoes videos that already have a script.",
    "ov_mode": "Which quantity colours the timeline. Hover over (?) to see each one.",
    "p_pretranscode_width": "Width (widest side) of the downscaled proxy. Lower is faster to decode and process but loses detail.",
    "p_pretranscode_encoder": "Encoder for the proxy. auto uses the GPU (NVENC) if an NVIDIA card is found, otherwise CPU (libx264). Decoding the source is always done on the CPU, regardless of this setting -- that is the whole point, since it's the hardware decoder running out of GPU memory on huge sources.",
    "btn_pretranscode": "Makes a smaller, faster-to-decode copy of the open video next to it (<name>.pretranscode.mp4), for sources whose hardware decoder runs out of GPU memory at full resolution (e.g. 8K VR). Open that file instead to work on it -- when you save, the funscript is also copied back to pair with this original video.",
    "btn_pretranscode_cancel": "Stops the running downscale. The partial output file may remain.",
    "btn_pretranscode_delete": "Deletes this proxy video and its sidecar/cache files. Does not touch the original video or its funscript.",
    "p_lp_delay": "Delays sending each value over serial by this many milliseconds, to compensate for a device's own mechanical or communication latency. Independent of 'time offset (s)' above, which shifts which point of the funscript timeline is sampled, not when the result is dispatched.",
    "p_lp_minpos": "Rescales the full 0-100 output range so 0 maps to this value instead of 0 -- the whole motion range is preserved, just compressed/shifted, not clipped. Independent of the funscript's own --invert/--max-speed.",
    "p_lp_maxpos": "Rescales the full 0-100 output range so 100 maps to this value instead of 100 -- the whole motion range is preserved, just compressed/shifted, not clipped. Independent of the funscript's own --invert/--max-speed.",
    "p_lp_invert": "Inverts this axis's output (100 - position) at the device connection, independent of the funscript's own --invert.",
    "p_lp_maxspeed": "Caps how fast the sent position may change, in 0-100 units per second. 0 = no limit. Independent of the funscript's own --max-speed, which only affects offline keyframe generation.",
    "p_lp_mininterval": "Minimum time between two values actually sent to the device for this axis, in milliseconds. A tick arriving sooner is silently dropped. 0 = no limit.",
    "p_lp2_minpos": "Same as axis 1's min position, applied to axis 2.",
    "p_lp2_maxpos": "Same as axis 1's max position, applied to axis 2.",
    "p_lp2_invert": "Same as axis 1's invert, applied to axis 2.",
    "p_lp2_maxspeed": "Same as axis 1's max speed, applied to axis 2.",
    "p_lp2_mininterval": "Same as axis 1's min update interval, applied to axis 2.",
    "p_lp_predict": "Extrapolates the live-tracking position forward by the measured capture lag instead of sending it as-is, blending a linear estimate with a sinusoidal-fit estimate anchored to the detected rhythm, weighted by periodicity confidence. Only applies to Live Processing's live tracking, not the pre-processed funscript source.",
    "p_lp_predict_lead": "Hard cap on how far ahead to extrapolate, regardless of measured lag -- protects against an occasional latency spike causing a wild overshoot.",
    "p_lp_predict_power": "How sharply the sinusoidal term's influence ramps up with periodicity confidence (weight = confidence ^ this). Higher = trust the sine fit only when confidence is very high; lower = blend it in more readily.",
    "p_lp_predict_linwin": "How much recent history the linear (velocity) extrapolation term's slope is estimated from.",
    "p_lp_predict_cycles": "How many oscillation periods of recent history the sinusoidal-fit term uses.",
}
AXMODES = ["(from settings)", "chapter", "down", "up", "left", "right", "auto", "angle"]
SEL_MODES = [("none", "Automatic"), ("region", "Region (tracked area)"),
             ("zoom", "Crop (before analysis)"), ("axis", "Direction (where 100 points)")]
CROPS = {"full video": None, "SBS, left half": "left", "SBS, right half": "right",
         "TB, top half": "top", "TB, bottom half": "bottom"}

OV_H = 96                    # height of the overview timeline
OV_H2 = 66                   # height of the axis-2 overview strip
OV_BAND = 20                 # chapter band height within it
CH_COLORS = [(70, 120, 200), (60, 170, 130), (190, 110, 60), (150, 90, 190), (180, 160, 60), (190, 80, 120)]
# Dockable windows: (tag, title, open by default). The title is the key in the layout file,
# so it must not be changed (otherwise windows reset to their initial position).
WINDOWS = [("w_ctrl", "Control", True), ("w_video", "Video", True), ("w_vidctrl", "Video Controls", True),
           ("w_chapters", "Chapters", True), ("w_ov", "Overview", True), ("w_params", "Settings", True),
           ("w_tl", "Signals", True), ("w_folder", "Folder", False), ("w_online", "Online", False),
           ("w_iw3", "3D Conversion", False), ("w_realtime", "Live Processing", False),
           ("w_liveplay", "Live Playback", False), ("w_pretranscode", "Pre-downscale", False)]

# Each theme starts from three colours (background, text, accent) and derives the rest from them.
# head = headings, muted = secondary text, warn = warnings, fg = lines that must contrast with the background.
THEMES = {
    "Dark": dict(bg=(30, 30, 33), text=(232, 232, 232), accent=(60, 130, 215), dark=True,
                 head=(120, 200, 255), muted=(150, 150, 150), warn=(255, 170, 40), fg=(255, 255, 255)),
    "Light": dict(bg=(238, 238, 241), text=(25, 25, 28), accent=(40, 110, 200), dark=False,
                  head=(20, 90, 165), muted=(105, 105, 110), warn=(190, 100, 0), fg=(0, 0, 0)),
    "Night Blue": dict(bg=(16, 22, 38), text=(220, 228, 245), accent=(80, 140, 255), dark=True,
                       head=(130, 190, 255), muted=(140, 155, 185), warn=(255, 190, 70), fg=(255, 255, 255)),
    "High Contrast": dict(bg=(0, 0, 0), text=(255, 255, 255), accent=(255, 210, 0), dark=True,
                          head=(0, 255, 255), muted=(205, 205, 205), warn=(255, 160, 0), fg=(255, 255, 255)),
    "Amber": dict(bg=(32, 26, 20), text=(240, 225, 200), accent=(220, 140, 40), dark=True,
                  head=(255, 190, 100), muted=(170, 150, 125), warn=(255, 120, 80), fg=(255, 245, 225)),
    "Forest": dict(bg=(18, 26, 20), text=(215, 235, 215), accent=(80, 185, 100), dark=True,
                   head=(130, 220, 150), muted=(130, 155, 130), warn=(255, 210, 60), fg=(210, 245, 210)),
    "Rose": dict(bg=(30, 20, 26), text=(240, 225, 235), accent=(210, 80, 130), dark=True,
                 head=(255, 150, 180), muted=(170, 130, 150), warn=(255, 190, 60), fg=(255, 235, 245)),
    "Slate": dict(bg=(22, 26, 34), text=(200, 210, 230), accent=(100, 150, 210), dark=True,
                  head=(160, 195, 245), muted=(130, 145, 170), warn=(255, 190, 60), fg=(230, 240, 255)),
    "Mocha": dict(bg=(28, 22, 18), text=(230, 218, 205), accent=(165, 100, 60), dark=True,
                  head=(215, 160, 110), muted=(155, 135, 115), warn=(255, 200, 80), fg=(245, 235, 220)),
    "Teal": dict(bg=(14, 28, 32), text=(210, 235, 238), accent=(45, 185, 185), dark=True,
                 head=(100, 220, 220), muted=(125, 160, 165), warn=(255, 200, 60), fg=(215, 245, 245)),
    "Purple": dict(bg=(22, 16, 36), text=(228, 218, 248), accent=(155, 100, 230), dark=True,
                   head=(195, 155, 255), muted=(145, 130, 175), warn=(255, 190, 70), fg=(240, 230, 255)),
    "Sepia": dict(bg=(42, 36, 28), text=(235, 222, 200), accent=(185, 135, 70), dark=True,
                  head=(230, 185, 120), muted=(165, 148, 120), warn=(255, 155, 60), fg=(250, 238, 215)),
    "Soft Light": dict(bg=(246, 244, 240), text=(40, 38, 35), accent=(100, 130, 180), dark=False,
                       head=(50, 100, 165), muted=(120, 115, 105), warn=(185, 90, 0), fg=(0, 0, 0)),
    "Solarized": dict(bg=(0, 43, 54), text=(131, 148, 150), accent=(38, 139, 210), dark=True,
                      head=(42, 161, 152), muted=(88, 110, 117), warn=(203, 75, 22), fg=(253, 246, 227)),
    "Dracula": dict(bg=(40, 42, 54), text=(248, 248, 242), accent=(189, 147, 249), dark=True,
                    head=(80, 250, 123), muted=(98, 114, 164), warn=(255, 184, 108), fg=(255, 255, 255)),
    "Gruvbox": dict(bg=(29, 32, 33), text=(235, 219, 178), accent=(215, 153, 33), dark=True,
                    head=(142, 192, 124), muted=(146, 131, 116), warn=(251, 73, 52), fg=(251, 241, 199)),
    "Nord": dict(bg=(46, 52, 64), text=(216, 222, 233), accent=(129, 161, 193), dark=True,
                 head=(136, 192, 208), muted=(76, 86, 106), warn=(235, 203, 139), fg=(236, 239, 244)),
}
DEFAULT_THEME = "Dark"

# Only parameters that recalculate immediately (stage "c"). Excluded: flow params (need recalculation)
# and "invert" (depends on the video, not the style). Each preset only lists what differs from
# the default; the rest reverts to the default value when loaded.
PRESET_ATTRS = [p[1] for p in PARAMS if p[7] == "c" and p[1] not in ("invert", "axis_ref")]
PARAM_BY_ATTR = {p[1]: p for p in PARAMS}

BUILTIN_PRESETS = {
    "Default": ("Default values.", {}),
    "Light": ("Smooth and calm motion: fewer strokes, softer, reduced amplitude and speed.", {
        "smooth": 0.06, "lowpass": 3.0, "gain": 0.8, "floor": 0.45, "min_amp": 20.0,
        "min_interval": 0.2, "max_speed": 300.0, "norm_window": 15.0}),
    "Strong": ("Large, pronounced strokes: full range, opens light strokes, accepts higher speed.", {
        "gain": 1.4, "boost": 1.3, "low_pct": 1.0, "high_pct": 99.0, "lowpass": 7.0,
        "min_amp": 8.0, "min_interval": 0.1, "max_speed": 650.0, "floor": 0.3}),
    "Precise": ("Faithfully follows real motion: stable region, low noise, fine detail preserved.", {
        "period_weight": 0.6, "roi_window": 2.0, "noise": 0.03, "lowpass": 6.0,
        "norm_window": 15.0, "floor": 0.3, "min_amp": 8.0, "min_interval": 0.08, "max_speed": 500.0}),
    "Enhanced": ("Brings out small, fast strokes (treble boost and renormalisation). "
                 "May amplify noise during pauses.", {
        "hp2": 0.6, "hfboost": 1.5, "hf_freq": 1.5, "renorm": 4.0, "renorm_floor": 0.25,
        "boost": 1.3, "gain": 1.1, "noise": 0.03, "min_amp": 8.0}),
    "Precise Agressive": ("Fast, detailed response with a stable tracked region: tuned region-stability "
                          "weights (period, chapter pull, calm, sine shape, distance) resist false switches "
                          "while keeping full-frequency detail.", {
        "roi": 0.2, "roi_aspect": 1.0, "roi_window": 2.0, "switch": 0.5, "roi_score_min": 0.15,
        "period_weight": 0.6, "roi_dist_weight": 0.5, "roi_chapter_weight": 0.7, "roi_calm": 0.3,
        "roi_period_floor": 0.4, "roi_sine_weight": 0.3, "noise": 0.03, "highpass": 0.46, "lowpass": 14.0,
        "norm_window": 15.0, "floor": 0.3, "hfboost": 1.4,
        "min_amp": 8.0, "min_interval": 0.21, "max_speed": 1000.0}),
}


def presets_path():
    """User presets file, stored next to gui.json."""
    return os.path.join(os.path.dirname(config_path()), "presets.json")


def clean_param(attr, v):
    """Valid value for the parameter (clamped to the slider range), or None if invalid."""
    _, _, _, kind, lo, hi, _, _ = PARAM_BY_ATTR[attr]
    try:
        if kind == "float":
            return min(max(float(v), lo), hi)
        if kind == "int":
            return int(v)
        if kind == "bool":
            return bool(v)
        return v if v in hi else None
    except (TypeError, ValueError):
        return None


def load_user_presets():
    try:
        with open(presets_path(), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict):
        return {}
    out = {}
    for name, vals in d.items():
        if isinstance(vals, dict):
            ok = {k: clean_param(k, x) for k, x in vals.items() if k in PRESET_ATTRS}
            out[str(name)] = {k: x for k, x in ok.items() if x is not None}
    return out
