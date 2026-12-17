"""Real-time screen-capture + COM-port T-Code mode -- a parallel path to the offline src/ engine.

Reuses src.signal.compute() (and everything it calls) completely unmodified, over a trailing
sliding buffer of live-captured flow -- see CLAUDE.md's "Real-time mode" section. Nothing here
is imported by, or changes, src/flow.py, src/roi.py, src/signal.py, src/output.py or
src/pipeline.py.
"""
from .screen_source import ScreenSource
from .flow_step import FlowStep
from .makima import TrailingMakimaSmoother
from .tcode_output import TCodeOutput, list_ports
from .pipeline import SlidingWindowEngine
