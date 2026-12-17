"""Live T-Code output over a serial (COM/UART) connection.

This is the real-time path's actual output: a live, continuous device-control stream, not a
file. TCode (https://stpihkal.docs.buttplug.io/hardware/tcode.html) is the de-facto serial
protocol most DIY stroker/OSR-style controllers speak -- one ASCII line per command,
"<AXIS><POS4>I<MS>\\n", where POS4 is the target position 0000-9999 (0-100 scaled by 100x) and
MS is how many milliseconds the device should take to get there (most firmwares linearly
interpolate over that interval on their own). Sent every signal tick via
src.realtime.makima.TrailingMakimaSmoother, with MS set to the actual time since the previous
command, so short-interval device-side interpolation fills in the (usually sub-frame) gaps.
"""
import serial
import serial.tools.list_ports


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
        self._last_t_ms = {}   # per axis_id
        self.error = None   # set if a write ever fails (device unplugged, fd invalidated, ...)

    def push(self, t_ms, pos, axis_id=None):
        """Never raises: a mid-session serial failure (device unplugged, OS invalidates the fd,
        ...) used to propagate straight up through tick_liveplay()/tick_realtime() and crash the
        whole app -- confirmed in practice (an unhandled SerialException during normal playback).
        Failures are recorded in self.error instead; callers should check it each tick and stop
        cleanly (same pattern as ScreenSource.error)."""
        if self.error:
            return
        axis_id = axis_id or self.axis_id
        last = self._last_t_ms.get(axis_id)
        interval_ms = 50 if last is None else max(1, min(2000, int(round(t_ms - last))))
        self._last_t_ms[axis_id] = t_ms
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
