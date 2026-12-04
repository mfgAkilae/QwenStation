#!/usr/bin/env python3
"""Builds the Linux release: one executable file, dist/Qwen-Station-<version>-x86_64.AppImage.

    python3 build-linux.py              run the tests, then build
    python3 build-linux.py --skip-tests

The AppImage holds the app, a standalone Python 3.12, AND the native Linux q27 CUDA runtime
(libq27.so, libcudart.so.13, q27 frontend, and its 5 Python packages), extracted directly from
pinned OCI layers of ghcr.io/mkyt/qwen3-27b-5090:0.8.1 via HTTPS — zero Docker required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import make_icon

ROOT = Path(__file__).resolve().parent
TEXT = {".py", ".sh", ".env", ".html", ".json"}
SKIP_NAMES = {"__pycache__", "setup-qwen-lan.ps1", "q27-windows-x64.zip"}

# python-build-standalone 3.12.16: ABI-matches the Python 3.12 packages in the pinned q27 OCI layer.
PYTHON_URL = ("https://github.com/astral-sh/python-build-standalone/releases/download/20261110/"
              "cpython-3.12.16%2B20261110-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz")
PYTHON_SHA256 = "6a9e62dad033790aef722dbd370e0ce76ce17b73627ba3ae679f537049350b39"
# Static AppImage runtime: mounts with system fusermount, needs no libfuse2.
RUNTIME_URL = "https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64"
RUNTIME_SHA256 = "2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d"

# Pinned OCI layers (22..33, ~23.3 MB compressed) of ghcr.io/mkyt/qwen3-27b-5090:0.8.1 (linux/amd64
# manifest sha256:10c077f07ef21e009873fb310b6b1f7fce3f8195c3d168719a9deac9599b13a2).
Q27_OCI_REPO = "mkyt/qwen3-27b-5090"
Q27_OCI_LAYERS = (
    "sha256:e1a16c1dc0697d94c4f3c9820e6ae0aa4e9637abdfa990c5b419f7ad2c75b951",  # /opt/venv site-packages (Py3.12)
    "sha256:d560ce10b1ab8585913441a32ecb06ca292e3ef2bb82f17bbb063de94805cf66",  # /opt/q27/libcudart.so.13*
    "sha256:59c7e6022cf91458d624bf205d3202daafb88fc1817a97a594c7341ef87e089c",  # /opt/q27/libq27.so
    "sha256:d07b91535d20cd728358109ec38badd53288c948c13125e8eb3b5a76687f0174",
    "sha256:794573d94ef7fe2c37de4c20d72ddabf5f5ada2e065a648c6337509fdc40cff4",
    "sha256:6235f73c301e5ac3085190f6b3bdc07993854ae295af5e24517231f0498400da",
    "sha256:afcc62539e648c5704b68ccfcd0d52f0d5e2821b1eb0041c313cbeeb5fe44356",
    "sha256:212a7cf1002a5603090ed6527d87eaaaa6f70a93ca596ede476e8663aa8a0ff3",
    "sha256:cf72c9a0e74fd00f90eb8ec800f1ca0b44b94cdf96334210cd409c7aacf59fe8",
    "sha256:57356cbc874c14261a6c506646d63ad2af62fe1a0e1197b52b1b4a09ed55df45",
    "sha256:d93ee218acde0de0f4519ec34e5cb5cb8faa89c821bcf55bc24b423cad1a7e6b",
    "sha256:ae2e2dfbd152f1d6e495d2cbb1a0e9b5de0c17d616ac2ab6d58795223ac4ae6c",
)

PYTHON_DROP = (
    "include", "share", "lib/pkgconfig", "lib/libpython*", "lib/libtcl*", "lib/tcl*", "lib/tk*",
    "lib/itcl*", "lib/thread*",
    "lib/python3.*/test", "lib/python3.*/idlelib", "lib/python3.*/tkinter", "lib/python3.*/turtledemo",
    "lib/python3.*/ensurepip", "lib/python3.*/lib2to3", "lib/python3.*/pydoc_data",
    "lib/python3.*/config-*", "lib/python3.*/site-packages/pip*",
    "lib/python3.*/lib-dynload/_tkinter*", "bin/pip*", "bin/idle*", "bin/pydoc*", "bin/2to3*",
    "bin/python*-config",
)

SITE_DROP_PREFIXES = ("pip", "setuptools", "wheel", "pkg_resources", "_distutils_hack", "__pycache__")


def app_files() -> list[tuple[str, bytes, int]]:
    """(path in the image, content, mode) for everything of the app itself, without Python or q27."""
    sys.path.insert(0, str(ROOT))
    from qwen_station import __version__, installer

    station = [("station/run-station.py", (ROOT / "run-station.py").read_bytes(), 0o755)]
    for path in sorted((ROOT / "qwen_station").rglob("*")):
        if not path.is_file() or SKIP_NAMES.intersection(path.parts) or path.suffix == ".pyc":
            continue
        mode = 0o755 if path.suffix == ".sh" else 0o644
        station.append((f"station/{path.relative_to(ROOT).as_posix()}", path.read_bytes(), mode))
    station = [(name, data.replace(b"\r\n", b"\n") if Path(name).suffix in TEXT else data, mode)
               for name, data, mode in station]
    start = (ROOT / "packaging" / installer.START_FILE).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256()
    for name, data, _ in station:
        digest.update(name.encode() + b"\0" + data)
    digest.update(start + PYTHON_SHA256.encode())
    digest.update((ROOT / "packaging/bundle-runtimes.py").read_bytes())
    for layer in Q27_OCI_LAYERS:
        digest.update(layer.encode())
    return [
        (installer.START_FILE, start, 0o755),
        (installer.BUILD_FILE, f"{__version__} {digest.hexdigest()[:12]}\n".encode(), 0o644),
        ("qwen-station-q27.desktop", installer.desktop_entry(installer.START_FILE).encode(), 0o644),
        ("qwen-station-q27.png", make_icon.render(256), 0o644),
        *station,
    ]


def fetch(url: str, sha256: str) -> Path:
    """Download a pinned file once into .build/downloads and check its SHA256 every time."""
    target = ROOT / ".build" / "downloads" / url.rsplit("/", 1)[1].replace("%2B", "+")
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as response, open(f"{target}.part", "wb") as output:
            shutil.copyfileobj(response, output)
        os.replace(f"{target}.part", target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != sha256:
        raise SystemExit(f"{target} does not match its pinned SHA256. Delete it and check the pin.")
    return target


def fetch_q27_layers() -> list[Path]:
    """Download and SHA256-verify the pinned OCI layers from ghcr.io (anonymous Registry v2 HTTPS)."""
    cache_dir = ROOT / ".build" / "downloads" / "q27-oci"
    cache_dir.mkdir(parents=True, exist_ok=True)
    token = None
    paths: list[Path] = []
    for digest in Q27_OCI_LAYERS:
        hex_digest = digest.split(":", 1)[1]
        target = cache_dir / f"{hex_digest}.tar.gz"
        if not target.is_file():
            if token is None:
                tok_url = f"https://ghcr.io/token?service=ghcr.io&scope=repository:{Q27_OCI_REPO}:pull"
                token = json.load(urllib.request.urlopen(tok_url, timeout=60))["token"]
            blob_url = f"https://ghcr.io/v2/{Q27_OCI_REPO}/blobs/{digest}"
            print(f"Downloading q27 layer {hex_digest[:12]}...", flush=True)
            req = urllib.request.Request(blob_url, headers={"Authorization": f"Bearer {token}"})
            part = target.with_name(target.name + ".part")
            with urllib.request.urlopen(req, timeout=180) as response, open(part, "wb") as output:
                shutil.copyfileobj(response, output)
            os.replace(part, target)
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != hex_digest:
            raise SystemExit(f"OCI layer {target.name} SHA256 mismatch: expected {hex_digest}, got {actual}")
        paths.append(target)
    return paths


def install_q27_into(appdir: Path, work: Path) -> None:
    """Extract libq27.so, libcudart.so.13, q27 frontend, and Python 3.12 packages into AppDir."""
    layers = fetch_q27_layers()
    stage = work / "q27-oci-stage"
    stage.mkdir(parents=True, exist_ok=True)
    for blob in layers:
        with tarfile.open(blob, "r:*") as tf:
            tf.extractall(stage, filter="tar")

    q27_dir = appdir / "q27"
    lib_dst = q27_dir / "lib"
    app_dst = q27_dir / "app"
    lib_dst.mkdir(parents=True, exist_ok=True)

    # 1. Native shared libraries (/opt/q27/libq27.so, libcudart.so.13*)
    src_lib = stage / "opt" / "q27"
    for item in sorted(src_lib.iterdir()):
        dst = lib_dst / item.name
        if item.is_symlink():
            dst.symlink_to(os.readlink(item))
        elif item.is_file():
            shutil.copy2(item, dst)

    # 2. q27 Python frontend, bindings, reference helpers, draft vocab, and MIT license (/work/*)
    src_work = stage / "work"
    shutil.copytree(src_work, app_dst, symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))

    # 3. q27's 5 Python 3.12 runtime packages (/opt/venv/lib/python3.12/site-packages/*)
    src_site = stage / "opt" / "venv" / "lib" / "python3.12" / "site-packages"
    dst_site = appdir / "python" / "lib" / "python3.12" / "site-packages"
    dst_site.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_site.iterdir()):
        if any(item.name.startswith(prefix) for prefix in SITE_DROP_PREFIXES):
            continue
        dst = dst_site / item.name
        if dst.exists() or dst.is_symlink():
            shutil.rmtree(dst) if dst.is_dir() and not dst.is_symlink() else dst.unlink()
        if item.is_dir() and not item.is_symlink():
            shutil.copytree(item, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif item.is_symlink():
            dst.symlink_to(os.readlink(item))
        else:
            shutil.copy2(item, dst)


def fill(appdir: Path, work: Path) -> None:
    """The content of the image: Python 3.12, native q27 runtime, and Qwen Station."""
    with tarfile.open(fetch(PYTHON_URL, PYTHON_SHA256)) as archive:
        archive.extractall(appdir, filter="tar")  # unpacks into python/
    for pattern in PYTHON_DROP:
        for path in (appdir / "python").glob(pattern):
            shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
    install_q27_into(appdir, work)
    subprocess.run([sys.executable, str(ROOT / "packaging/bundle-runtimes.py"), "linux"], check=True)
    shutil.copytree(ROOT / ".build/bundles/linux", appdir / "station/qwen_station/bundles")
    for name, data, mode in app_files():
        path = appdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)
    (appdir / ".DirIcon").symlink_to("qwen-station-q27.png")

    # Verify the bundled Python loads all qwen_station modules AND q27's Python deps + libq27.so!
    modules = sorted(path.stem for path in (appdir / "station" / "qwen_station").glob("*.py") if path.stem != "__init__")
    code = (
        "import os, sys; "
        "sys.path[:0] = [sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]]; "
        "import ssl, ctypes, sqlite3, lzma, bz2, zlib; "
        "import tokenizers, jinja2, llguidance, markupsafe, PIL; "
        "import q27lib; q27lib.lib(); "
        f"from qwen_station import {', '.join(modules)}; "
        "print('APPDIR_VERIFY_OK')"
    )
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(appdir / "q27" / "lib"),
        "Q27_LIB": str(appdir / "q27" / "lib" / "libq27.so"),
    }
    subprocess.run(
        [
            str(appdir / "python" / "bin" / "python3"), "-I", "-B", "-c", code,
            str(appdir / "station"),
            str(appdir / "q27" / "app" / "frontend"),
            str(appdir / "q27" / "app" / "engine" / "python"),
            str(appdir / "q27" / "app" / "reference"),
        ],
        check=True,
        env=env,
    )


def build() -> Path:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise SystemExit("The AppImage is built on Linux x86_64 (WSL works).")
    if not shutil.which("mksquashfs"):
        raise SystemExit("mksquashfs is missing. Install the package squashfs-tools.")
    from qwen_station import __version__

    runtime = fetch(RUNTIME_URL, RUNTIME_SHA256)
    target = ROOT / "dist" / f"Qwen-Station-{__version__}-x86_64.AppImage"
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qwen-station-q27-build-") as work_str:
        work = Path(work_str)
        appdir = work / "AppDir"
        appdir.mkdir()
        fill(appdir, work)
        squashfs = work / "image.squashfs"
        subprocess.run(
            ["mksquashfs", str(appdir), str(squashfs), "-root-owned", "-noappend", "-comp", "zstd",
             "-Xcompression-level", "19", "-quiet", "-no-progress"],
            check=True,
        )
        image = work / target.name
        with open(image, "wb") as output:
            for part in (runtime, squashfs):
                with open(part, "rb") as source:
                    shutil.copyfileobj(source, output)
        image.chmod(0o755)
        check = subprocess.run(
            [str(image), "--appimage-extract-and-run", "--version"],
            capture_output=True, text=True, timeout=120, env={**os.environ, "TMPDIR": str(work)},
        )
        if check.returncode != 0 or __version__ not in check.stdout:
            raise SystemExit(f"The built image does not start: {check.stdout}{check.stderr}")
        shutil.copyfile(image, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    Path(f"{target}.sha256").write_text(f"{digest}  {target.name}\n", encoding="ascii", newline="\n")
    print(f"Release: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    print(f"SHA256:  {digest}")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    if not args.skip_tests:
        if subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=ROOT).returncode != 0:
            raise SystemExit("Tests failed; nothing built.")
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
