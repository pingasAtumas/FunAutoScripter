"""Live T-Code output over a serial (COM/UART) connection.

This is the real-time path's actual output: a live, continuous device-control stream, not a
file. TCode (https://stpihkal.docs.buttplug.io/hardware/tcode.html) is the de-facto serial
protocol most DIY stroker/OSR-style controllers speak -- one ASCII line per command,
"<AXIS><POS4>I<MS>\\n", where POS4 is the target position 0000-9999 (0-100 scaled by 100x) and
MS is how many milliseconds the device should take to get there (most firmwares linearly
interpolate over that interval on their own). Sent every signal tick via
src.realtime.makima.TrailingMakimaSmoother, with MS set to the actual time since the previous
command, so short-interval device-side interpolation fills in the (usually sub-frame) gaps.

Per-axis safety settings (independent of the funscript's own --max-speed/--invert, which only
affect offline keyframe generation, not live pacing) and a connection-level output delay are
applied in push() -- see configure()/configure_delay().
"""
from collections import deque

import serial
import serial.tools.list_ports

_DEFAULT_SETTINGS = {
    "min_pos": 0.0,
    "max_pos": 100.0,
    "invert": False,
    "max_speed": 0.0,       # 0-100 units/sec, 0 = off
    "min_interval_ms": 0.0,  # 0 = off
}


def list_ports():
    """Serial device paths currently visible to the OS, for a GUI dropdown."""
    return [p.device for p in serial.tools.list_ports.comports()]


class TCodeOutput:
    """One serial connection, potentially carrying several axes (the device reads one T-Code
    line per axis per update; multiple axes just mean more lines over the same connection, not
    separate connections). `axis_id` is the default used by push() when no per-call override is
    given; each axis tracks its own previous timestamp for the MS interval, so pushing two axes
    interleaved on the same connection doesn't corrupt either one's interval."""

    def __init__(self, port, baud=115200, axis_id="L0"):
        self.axis_id = axis_id
        self.ser = serial.Serial(port, baudrate=baud, timeout=0)
        self._last_t_ms = {}        # axis_id -> t_ms of the last value actually sent
        self._last_sent_pos = {}    # axis_id -> pos (post invert/rescale) of the last value actually sent
        self._settings = {}         # axis_id -> dict, see _DEFAULT_SETTINGS
        self._delay_buf = {}        # axis_id -> deque of (t_ms, pos_after_rescale)
        self.output_delay_ms = 0.0  # connection-level, not per-axis
        self.error = None   # set if a write ever fails (device unplugged, fd invalidated, ...)

    def configure(self, axis_id, min_pos=None, max_pos=None, invert=None, max_speed=None,
                  min_interval_ms=None):
        """Updates only the given (non-None) settings for one axis; unconfigured axes use
        _DEFAULT_SETTINGS (full range, no invert, no speed/interval limit -- a no-op, so this
        is safe to never call)."""
        s = self._settings.setdefault(axis_id, dict(_DEFAULT_SETTINGS))
        if min_pos is not None:
            s["min_pos"] = min_pos
        if max_pos is not None:
            s["max_pos"] = max_pos
        if invert is not None:
            s["invert"] = invert
        if max_speed is not None:
            s["max_speed"] = max_speed
        if min_interval_ms is not None:
            s["min_interval_ms"] = min_interval_ms

    def configure_delay(self, output_delay_ms):
        """Connection-level dispatch delay (ms), applied equally to every axis on this
        connection -- see push()'s delay-buffer step. 0 = off (identity, no buffering)."""
        self.output_delay_ms = max(0.0, output_delay_ms)

    def push(self, t_ms, pos, axis_id=None):
        """Never raises: a mid-session serial failure (device unplugged, OS invalidates the fd,
        ...) used to propagate straight up through tick_liveplay()/tick_realtime() and crash the
        whole app -- confirmed in practice (an unhandled SerialException during normal playback).
        Failures are recorded in self.error instead; callers should check it each tick and stop
        cleanly (same pattern as ScreenSource.error)."""
        if self.error:
            return
        axis_id = axis_id or self.axis_id
        s = self._settings.get(axis_id, _DEFAULT_SETTINGS)

        if s["invert"]:
            pos = 100.0 - pos
        lo, hi = s["min_pos"], s["max_pos"]
        pos = lo + (pos / 100.0) * (hi - lo)

        if self.output_delay_ms > 0:
            buf = self._delay_buf.setdefault(axis_id, deque())
            buf.append((t_ms, pos))
            cutoff = t_ms - self.output_delay_ms
            chosen = None
            while buf and buf[0][0] <= cutoff:
                chosen = buf.popleft()
            if chosen is None:
                return  # delay not filled yet for this axis
            t_ms, pos = chosen

        last_t = self._last_t_ms.get(axis_id)
        last_pos = self._last_sent_pos.get(axis_id)

        if last_t is not None and s["min_interval_ms"] > 0 and (t_ms - last_t) < s["min_interval_ms"]:
            return  # too soon since the last actual send for this axis -- silent drop

        if last_t is not None and last_pos is not None and s["max_speed"] > 0:
            dt_s = max(0.0, (t_ms - last_t) / 1000.0)
            max_delta = s["max_speed"] * dt_s
            pos = max(last_pos - max_delta, min(last_pos + max_delta, pos))

        interval_ms = 50 if last_t is None else max(1, min(2000, int(round(t_ms - last_t))))
        self._last_t_ms[axis_id] = t_ms
        self._last_sent_pos[axis_id] = pos
        scaled = max(0, min(9999, int(round(pos / 100.0 * 9999))))
        try:
            self.ser.write(f"{axis_id}{scaled:04d}I{interval_ms}\n".encode("ascii"))
        except Exception as e:
            self.error = str(e)

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass
