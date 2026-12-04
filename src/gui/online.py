"""yt-dlp wrapper for the GUI's "Online" window: download a URL into a local folder."""
import os
import shutil
import subprocess


def yt_dlp_available():
    """Is the yt-dlp binary on PATH? (optional system dependency, only needed for this window)."""
    return shutil.which("yt-dlp") is not None


def download_video(url, dest_dir, progress=None):
    """Downloads `url` into `dest_dir` with yt-dlp. Returns the final file path.

    progress(line), if given, is called with each of yt-dlp's own stdout lines (its usual
    percentage/speed/ETA progress text) for status display. Raises RuntimeError if yt-dlp is
    missing, exits non-zero, or produces no file we can find.
    """
    if not yt_dlp_available():
        raise RuntimeError("yt-dlp not found on PATH (install it, or add pkgs.yt-dlp to shell.nix)")
    os.makedirs(dest_dir, exist_ok=True)
    cmd = ["yt-dlp", "--no-playlist", "--newline", "--progress",
           "-o", os.path.join(dest_dir, "%(title)s.%(ext)s"),
           "--print", "after_move:filepath", url]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in proc.stdout:
        line = line.rstrip("\n")
        lines.append(line)
        if progress:
            progress(line)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("yt-dlp failed:\n" + "\n".join(lines[-20:]))
    # --print after_move:filepath prints the final path as its own output line, after any
    # progress/info lines; take the last line that is an existing file.
    path = next((l for l in reversed(lines) if l and os.path.exists(l)), None)
    if not path:
        raise RuntimeError("yt-dlp finished but no output file was found:\n" + "\n".join(lines[-20:]))
    return path
