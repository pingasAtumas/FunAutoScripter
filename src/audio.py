"""Audio loudness envelope, used only by --axis-ref audio (see roi.audio_axis).

Fully independent of the flow cache (flow.cache_key/CACHE_VERSION): audio doesn't affect the
flow array, so this has its own cache file and is only ever extracted when --axis-ref audio is
actually requested.
"""
import copy
import json
import os
import subprocess

import numpy as np

from .flow import _ff_bin, log, probe

AUDIO_SR = 11025        # mono sample rate for the energy envelope: plenty for RMS, cheap to decode/store
AUDIO_CACHE_VERSION = 1


def _cache_path(a):
    return a.output + ".audiocache.npz"


def _cache_key(a):
    # one energy value per analysis frame, so only size/fps matter (independent of width/cell/crop/zoom)
    return json.dumps([AUDIO_CACHE_VERSION, os.path.getsize(a.video), a.fps])


def _has_audio_stream(path):
    """ffprobe check (no decode) for whether the video has an audio stream at all, so a genuine
    "no audio track" can be told apart from ffmpeg failing to decode one that IS there."""
    try:
        out = subprocess.run([_ff_bin("ffprobe"), "-v", "error", "-select_streams", "a",
                              "-show_entries", "stream=index", "-of", "csv=p=0", path],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
        return bool(out.stdout.strip())
    except (subprocess.SubprocessError, OSError):
        return False


def _decode_energy(a):
    """RMS energy per analysis frame for the whole video, or None if there's no audio stream."""
    _, _, dur = probe(a.video)
    if dur <= 0:
        return None
    if not _has_audio_stream(a.video):
        return None
    cmd = [_ff_bin("ffmpeg"), "-v", "error", "-nostdin", "-i", a.video,
           "-vn", "-ac", "1", "-ar", str(AUDIO_SR), "-f", "s16le", "-"]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        raw = proc.stdout
    except (subprocess.CalledProcessError, OSError) as e:
        # the video DOES have an audio stream (checked above), so this is a real decode failure,
        # not the normal "no audio track" case -- log it loudly instead of masking it as that.
        err = e.stderr.decode(errors="replace").strip()[-500:] if getattr(e, "stderr", None) else str(e)
        log(f"axis-ref audio: failed to decode audio from {a.video}: {err}")
        return None
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    if not len(samples):
        return None
    sq = samples * samples
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    hop = AUDIO_SR / a.fps
    total = int(round(dur * a.fps))
    bounds = np.minimum(np.round(np.arange(total + 1) * hop).astype(np.int64), len(samples))
    counts = np.diff(bounds)
    sums = cs[bounds[1:]] - cs[bounds[:-1]]
    energy = np.zeros(total)
    nz = counts > 0
    energy[nz] = np.sqrt(sums[nz] / counts[nz])
    return energy


def extract_energy_full(a):
    """RMS audio energy of the whole video (ignores a.start/a.duration, like chapters._full_args:
    a chapter is just a slice of this, see energy_for), one value per analysis frame (a.fps).
    None if the video has no audio stream. Cached to <output>.audiocache.npz."""
    cache = _cache_path(a)
    key = _cache_key(a)
    if os.path.exists(cache) and not getattr(a, "no_cache", False):
        z = np.load(cache, allow_pickle=False)
        if str(z["key"]) == key:
            return None if bool(z["empty"]) else z["energy"]
    energy = _decode_energy(a)
    if energy is None:
        np.savez_compressed(cache, energy=np.zeros(0), empty=np.array(True), key=np.array(key))
        return None
    np.savez_compressed(cache, energy=energy, empty=np.array(False), key=np.array(key))
    return energy


def energy_for(b):
    """Audio energy for a chapter/args, sliced from the full-video cache — audio isn't affected
    by zoom/crop, so a chapter never needs its own extraction (mirrors chapters.flow_for's
    full-cache-slice branch). None if there's no audio stream."""
    fa = copy.copy(b)
    fa.start, fa.duration = 0.0, 0.0
    full = extract_energy_full(fa)
    if full is None:
        return None
    T = len(full)
    f0 = min(T, int(round(b.start * b.fps)))
    f1 = min(T, int(round((b.start + b.duration) * b.fps))) if b.duration else T
    return full[f0:f1].copy()
