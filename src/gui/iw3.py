"""iw3 (nagadomi/nunif) wrapper for the GUI's "3D Conversion" window: convert a scripted 2D
video to a 3D/stereo format via a pre-built local Docker image, in a separate process so this
project's own "no AI" rule is not touched by using it (iw3 is an external, user-provided tool;
this project does not ship or train any model)."""
import os
import shutil
import subprocess
import tempfile

IMAGE = "nunif"

# Builds the IMAGE from nagadomi/nunif's own source, exactly as documented by that project --
# see install_nunif_image() below for why this project builds it at all instead of only
# documenting the steps.
NUNIF_DOCKERFILE = """FROM nvidia/cuda:12.8.1-base-ubuntu24.04
LABEL maintainer="nagadomi <https://github.com/nagadomi>"

RUN apt-get update -y && apt-get install -y git-core python3-dev python3-pip libmagickwand-dev libraqm-dev

RUN git clone https://github.com/nagadomi/nunif.git /root/nunif && \\
    cd /root/nunif && \\
    pip3 install --break-system-packages -r requirements-torch.txt && \\
    pip3 install --break-system-packages -r requirements.txt && \\
    pip3 install --break-system-packages -r requirements-dev.txt && \\
    python3 -m waifu2x.download_models && \\
    python3 -m waifu2x.web.webgen.gen && \\
    python3 -m iw3.download_models

WORKDIR /root/nunif
"""

# User-facing format name -> iw3 CLI flag (empty string = iw3's own default, Full SBS).
FORMATS = {
    "Full SBS": "",
    "Half SBS": "--half-sbs",
    "Full TB": "--tb",
    "Half TB": "--half-tb",
    "VR180": "--vr180",
}


def _external_env():
    """Environment for spawning docker, with LD_LIBRARY_PATH removed -- see external_env() in
    src/flow.py (duplicated here rather than imported: this module is kept self-contained, with
    no dependency on the engine, like the rest of src/gui/iw3.py's design)."""
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    return env


def docker_available():
    return shutil.which("docker") is not None


def nunif_image_available():
    if not docker_available():
        return False
    try:
        out = subprocess.run(["docker", "images", "-q", IMAGE], capture_output=True, text=True, timeout=10,
                             env=_external_env())
        return bool(out.stdout.strip())
    except Exception:
        return False


def convert_to_3d(video_path, out_dir, fmt="Full SBS", use_gpu=True, progress=None, container_name=None):
    """Converts `video_path` to a 3D/stereo video with iw3, writing into `out_dir`.

    Returns the output file path. Raises RuntimeError if docker/the nunif image are missing, the
    conversion exits non-zero, or no output file is found afterward. progress(line), if given, is
    called with each of iw3's own stdout/stderr lines for status display. container_name, if given,
    names the container (via --name) so cancel_conversion() can stop it from another thread.
    """
    if not docker_available():
        raise RuntimeError("docker not found on PATH")
    if not nunif_image_available():
        raise RuntimeError(f"docker image '{IMAGE}' not found (see /home/raulc/Programs/iw3/HowToUse.md)")
    video_path = os.path.abspath(video_path)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    in_dir = os.path.dirname(video_path)
    in_name = os.path.basename(video_path)
    # --rm removes the container (and anything written outside a mount) after every run, so
    # without this, a model not already baked into the image (e.g. VDA_S) re-downloads on every
    # single conversion. Mount a persistent host cache onto the container's cache dir instead.
    cache_dir = os.path.expanduser("~/.cache/funautoscripter/iw3")
    os.makedirs(cache_dir, exist_ok=True)
    cmd = ["docker", "run", "--rm"]
    if container_name:
        cmd += ["--name", container_name]
    if use_gpu:
        # NOT --gpus all: as of Docker 29.9.2, --gpus all tries to resolve a CDI spec for every
        # known GPU vendor (including AMD) and fails hard if any of them is absent, even when
        # you only have an NVIDIA card and its CDI spec resolves fine on its own. Addressing the
        # NVIDIA CDI device directly sidesteps that multi-vendor check entirely.
        cmd += ["--device", "nvidia.com/gpu=all"]
    cmd += ["-v", f"{in_dir}:/data/in:ro", "-v", f"{out_dir}:/data/out", "-v", f"{cache_dir}:/root/.cache",
            IMAGE, "python3", "-m", "iw3",
            "-i", f"/data/in/{in_name}", "-o", "/data/out",
            "--gpu", "0" if use_gpu else "-1",
            "--depth-model", "VDA_S", "--batch-size", "1", "--preset", "ultrafast",
            "--ema-normalize", "--scene-detect", "--max-workers", "2", "--resume", "--yes"]
    flag = FORMATS.get(fmt, "")
    if flag:
        cmd.append(flag)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             env=_external_env())
    lines = []
    for line in proc.stdout:
        line = line.rstrip("\n")
        lines.append(line)
        if progress:
            progress(line)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("iw3 failed:\n" + "\n".join(lines[-20:]))
    # iw3 renames the output (e.g. "test.mp4" -> "test_LRF_Full_SBS.mp4", suffix depends on method
    # and format), so it is not simply out_dir/in_name. Prefer a file whose name starts with the
    # input's stem (works even if out_dir has older unrelated files); fall back to the newest file
    # in out_dir if nothing matches (covers container/extension changes we don't know about).
    stem = os.path.splitext(in_name)[0]
    candidates = [os.path.join(out_dir, f) for f in os.listdir(out_dir) if os.path.isfile(os.path.join(out_dir, f))]
    matches = [c for c in candidates if os.path.basename(c).startswith(stem)]
    pool = matches or candidates
    out_path = max(pool, key=os.path.getmtime) if pool else None
    if not out_path or not os.path.exists(out_path):
        raise RuntimeError("iw3 finished but no output file was found:\n" + "\n".join(lines[-20:]))
    return out_path


def cancel_conversion(container_name):
    """Stops a running conversion started with this container_name. --rm cleans it up once killed;
    convert_to_3d()'s docker run then exits non-zero and raises, same as any other failure."""
    if not container_name:
        return
    try:
        subprocess.run(["docker", "kill", container_name], capture_output=True, timeout=10, env=_external_env())
    except Exception:
        pass


def install_nunif_image(progress=None, proc_holder=None):
    """Builds IMAGE by running the same `docker build` a user would otherwise have to type by
    hand, from the Dockerfile above (which just clones nagadomi/nunif and follows its own
    install instructions). Deliberate, documented exception to this project's no-AI rule: this
    is the one place funautoscripter's own code fetches/builds something that ends up
    containing a trained model -- see "3D Conversion" in CLAUDE.md. It happens entirely inside
    the Docker build (our own Python process never imports torch or any model), and only runs
    when the user explicitly clicks "Install dependencies"; nothing calls this automatically.

    progress(line), if given, is called with each line of `docker build`'s output. proc_holder,
    if given, is a dict this function fills with proc_holder["proc"] = the build's
    subprocess.Popen, so a caller on another thread can cancel it (see cancel_install).
    Raises RuntimeError if docker is missing or the build fails or is cancelled.
    """
    if not docker_available():
        raise RuntimeError("docker not found on PATH")
    build_dir = tempfile.mkdtemp(prefix="funautoscripter_nunif_build_")
    try:
        with open(os.path.join(build_dir, "Dockerfile"), "w") as f:
            f.write(NUNIF_DOCKERFILE)
        proc = subprocess.Popen(["docker", "build", "-t", IMAGE, "."], cwd=build_dir,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 bufsize=1, env=_external_env())
        if proc_holder is not None:
            proc_holder["proc"] = proc
        lines = []
        for line in proc.stdout:
            line = line.rstrip("\n")
            lines.append(line)
            if progress:
                progress(line)
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError("docker build failed:\n" + "\n".join(lines[-20:]))
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)


def cancel_install(proc_holder):
    """Stops a build started with install_nunif_image(proc_holder=this dict)."""
    proc = (proc_holder or {}).get("proc")
    if proc and proc.poll() is None:
        proc.terminate()
