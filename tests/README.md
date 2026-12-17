# tests

Manual verification scripts (no test framework is set up — see "Testing" in `CLAUDE.md`). Each
file is runnable directly with `nix-shell --run "python tests/<file>.py"` and exits non-zero on
failure, so it works as an ad hoc regression check even without a runner.

- `test_pretranscode.py` — `src/gui/pretranscode.py`'s pure-logic pieces (encoder fallback,
  ffmpeg command shape) and its sidecar redirect / copy-back / delete-cleanup behaviour against
  real files in a temp dir.
- `test_flow_method.py` — `src/flow.py`'s `--flow-method`/`--flow-winsize`/`--flow-dis-preset`
  options: `cache_key()` only changes for non-default values, and a method's per-method tuning
  knob is ignored by the other method's key; both Farneback (at different window sizes) and DIS
  (at each preset) produce a correctly shaped dense flow field, on CPU and OpenCL when available;
  `read_cache_flow_params()` round-trips all three fields from a cache's key (regression: the
  GUI's "Match settings to cached flow" button used to ignore them).
- `test_sliding_pipeline.py` — the GUI's Live Processing window (`src/realtime/pipeline.py`):
  feeds a synthetic test video's cached flow through `SlidingWindowEngine`'s sliding-buffer
  design sample-by-sample and checks the streamed curve tracks a one-shot offline
  `sig.compute()` call on the same clip (0.988 correlation past the startup transient), and
  that `compute()` itself stays comfortably inside the 30fps frame budget (~3ms average).
