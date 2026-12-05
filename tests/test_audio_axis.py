#!/usr/bin/env python3
"""Manual test for --axis-ref audio (see CLAUDE.md "Audio direction (--axis-ref audio)").

Builds a synthetic clip: a square oscillating vertically against a static background, with a
plap-like tone burst louder at one extreme than the other. Checks that --axis-ref audio reports
a confident decision when one extreme is clearly louder, that the chosen direction flips when
the loud extreme is swapped, and that it falls back ("not confident") when both extremes are
equally loud.

Run: python tests/test_audio_axis.py
(needs ffmpeg with libx264/aac, same as the rest of the project)
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = 30
DUR = 8.0
PERIOD = 2.0
SR = 44100


def make_audio(path, loud_at, quiet_at, a_loud=1.0, a_quiet=0.15):
    """A tone whose amplitude switches once per half-period: loud on the half-stroke that ends
    at loud_at (the "plap" extreme), quiet on the one ending at quiet_at. Covering the whole
    half-stroke (not a short burst) keeps the mean-energy-per-segment comparison unambiguous."""
    n = int(DUR * SR)
    t = np.arange(n) / SR
    rel = (t - loud_at) % PERIOD
    amp = np.where(rel >= PERIOD / 2, a_loud, a_quiet)
    sig = amp * np.sin(2 * np.pi * 800 * t)
    wavfile.write(path, SR, (sig * 32767).astype(np.int16))


def make_video(video_path, wav_path):
    # a white square overlaid on a static black background, oscillating vertically between
    # y=40 (top extreme, t=PERIOD*(n+0.75)) and y=160 (bottom extreme, t=PERIOD*(n+0.25)).
    # drawbox's x/y don't support per-frame expressions in this ffmpeg build (always frozen at
    # their t=0 value) — overlay's x/y do, so the moving square is a second input composited in.
    overlay = f"[0:v][1:v]overlay=x=140:y='100+60*sin(2*PI*t/{PERIOD})'[v]"
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "lavfi", "-i", f"color=c=black:s=320x240:r={FPS}:d={DUR}",
           "-f", "lavfi", "-i", f"color=c=white:s=40x40:r={FPS}:d={DUR}",
           "-i", wav_path,
           "-filter_complex", overlay, "-map", "[v]", "-map", "2:a",
           "-t", str(DUR), "-pix_fmt", "yuv420p", video_path]
    subprocess.run(cmd, check=True)


def run_case(name, loud_at, quiet_at, a_loud, a_quiet):
    with tempfile.TemporaryDirectory() as d:
        wav = os.path.join(d, "a.wav")
        video = os.path.join(d, "v.mp4")
        out = os.path.join(d, "out.funscript")
        make_audio(wav, loud_at, quiet_at, a_loud, a_quiet)
        make_video(video, wav)
        cmd = [sys.executable, os.path.join(ROOT, "funautoscripter.py"), video,
               "-o", out, "--axis-ref", "audio", "--fps", str(FPS), "--chapters", "none",
               "--region", "0.33:0.08:0.58:0.9"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        log = r.stderr
        confident = "axis-ref audio: ratio" in log
        flipped = "-> flipped" in log
        print(f"[{name}] confident={confident} flipped={flipped} rc={r.returncode}")
        if r.returncode != 0:
            print(log, file=sys.stderr)
        return confident, flipped


if __name__ == "__main__":
    # bottom extreme (t=0.5) louder than top (t=1.5): should be confident
    c1, f1 = run_case("loud-at-bottom", 0.5, 1.5, 1.0, 0.15)
    assert c1, "expected a confident decision when one extreme is clearly louder"
    # swap which extreme is loud: the chosen sign should flip relative to the first case
    c2, f2 = run_case("loud-at-top", 1.5, 0.5, 1.0, 0.15)
    assert c2
    assert f1 != f2, "swapping the loud extreme should flip the chosen sign"
    # near-equal loudness: should fall back (not confident)
    c3, _ = run_case("equal-loudness", 0.5, 1.5, 1.0, 0.95)
    assert not c3, "near-equal loudness should not be trusted"
    print("all checks passed")
