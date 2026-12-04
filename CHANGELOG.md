# Changelog

All notable changes to FunAutoScripter are recorded here, newest first. Versions correspond to git tags (`vX.Y.Z`).

## [Unreleased]

- Added `--projection {fisheye,equirect,hequirect}` with `--in-fov`/`--out-fov`/`--yaw`/`--pitch`: real VR lens/map distortion correction via ffmpeg's `v360` filter, independent of `--sbs`/`--tb`/`--crop`. Fixes #7.
- Cache key format changed to a fixed-shape layout (`CACHE_VERSION` 2 → 3); existing flow caches recompute once.
- Corrected `--vr-zoom`'s help text, which incorrectly claimed to remove fisheye distortion (it is a simple edge trim).
