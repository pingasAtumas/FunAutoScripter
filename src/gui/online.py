"""yt-dlp wrapper for the GUI's "Online" window: download a URL into a local folder."""
import os
import shutil
import subprocess


def yt_dlp_available():
    """Is the yt-dlp binary on PATH? (optional system dependency, only needed for this window)."""
    return shutil.which("yt-dlp") is not None


def list_entries(url):
    """Expands `url` into the list of individual video URLs it refers to.

    Uses yt-dlp's --flat-playlist (metadata only, no download -- --print implies --simulate) so
    this is fast even for large playlists. A plain video URL (not a playlist) comes back as a
    single-element list containing that same URL, so callers never need to special-case "is this
    actually a playlist?" -- every URL, playlist or not, becomes 1-or-more queue entries the same
    way. Raises RuntimeError if yt-dlp is missing or the listing fails.
    """
    if not yt_dlp_available():
        raise RuntimeError("yt-dlp not found on PATH (install it, or add pkgs.yt-dlp to shell.nix)")
    cmd = ["yt-dlp", "--flat-playlist", "--print", "%(webpage_url)s", url]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise RuntimeError("yt-dlp failed to list URL:\n" + (out.stderr or out.stdout)[-2000:])
    entries = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if not entries:
        raise RuntimeError("yt-dlp found no video at this URL")
    return entries


def download_video(url, dest_dir, progress=None, on_proc=None):
    """Downloads `url` into `dest_dir` with yt-dlp. Returns the final file path.

    progress(line), if given, is called with each of yt-dlp's own stdout lines (its usual
    percentage/speed/ETA progress text) for status display. on_proc(proc), if given, is called
    with the subprocess.Popen right after it starts, so a caller running several downloads at
    once (the Online window's queue) can keep a handle on each one to cancel it individually --
    yt-dlp has no named-container concept to cancel by name the way iw3's Docker containers do.
    Raises RuntimeError if yt-dlp is missing, exits non-zero, or produces no file we can find.
    """
    if not yt_dlp_available():
        raise RuntimeError("yt-dlp not found on PATH (install it, or add pkgs.yt-dlp to shell.nix)")
    os.makedirs(dest_dir, exist_ok=True)
    cmd = ["yt-dlp", "--no-playlist", "--newline", "--progress",
           "--trim-filenames", "150",  # some titles exceed the filesystem's filename length limit
           "-o", os.path.join(dest_dir, "%(title)s.%(ext)s"),
           "--print", "after_move:filepath", url]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    if on_proc:
        on_proc(proc)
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
