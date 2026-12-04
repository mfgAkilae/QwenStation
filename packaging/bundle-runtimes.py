"""Prepare desktop Qwen4 runtimes or a standalone Basalt release archive."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qwen_station import basalt, qwen4

BASALT_RELEASE = "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.13"
BASALT_HASHES = {"windows": "2f9583c4425b96caf7f8220aefca25f4e4e10634b264654c88c94a49bbb8fdf3",
                 "linux": "23169d3995aa0c3906a9bd3c1bf9ee1e445bfaf2c535af265c49c18d9913f917"}


def asset(url, expected):
    name = url.rsplit("/", 1)[1]
    cache = ROOT / ".build" / "downloads" / name
    source = ROOT / "dist" / name
    if not source.exists():
        source = cache
    if not source.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as output:
            part = Path(output.name)
        try:
            print(f"Downloading {name}", flush=True)
            with urllib.request.urlopen(url, timeout=180) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out, length=4 << 20)
            part.replace(cache)
        finally:
            part.unlink(missing_ok=True)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Incorrect SHA256 for {source}")
    return source


def install_wheel(requirement, vendor, platform, minor):
    name, version = requirement.split("==")
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=60) as response:
        files = json.load(response)["urls"]
    for entry in files:
        filename = entry["filename"]
        if not filename.endswith(".whl"):
            continue
        _, py, abi, platforms = filename[:-4].rsplit("-", 3)
        tags = platforms.split(".")
        native = ("win_amd64" in tags if platform == "windows" else
                  any(re.fullmatch(r"manylinux(?:_2_(?:17|24|27|28)|2014)_x86_64", tag) for tag in tags))
        stable = re.fullmatch(r"cp3(\d+)", py)
        if not (("py3" in py.split(".") and abi == "none" and platforms == "any")
                or (native and (py == abi == f"cp3{minor}"
                                or (abi == "abi3" and stable and int(stable[1]) <= minor)))):
            continue
        source = asset(entry["url"], entry["digests"]["sha256"])
        with zipfile.ZipFile(source) as wheel:
            for info in wheel.infolist():
                if info.is_dir():
                    continue
                path = Path(info.filename)
                if path.parts[0].endswith(".data"):
                    if len(path.parts) < 3 or path.parts[1] not in ("purelib", "platlib"):
                        continue
                    path = Path(*path.parts[2:])
                dest = vendor / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                with wheel.open(info) as inp, dest.open("wb") as out:
                    shutil.copyfileobj(inp, out)
        return
    raise RuntimeError(f"No supported CPython 3.{minor} wheel for {requirement} on {platform}")


def bundle(platform, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, digest in qwen4.ASSETS[platform].items():
        release = (f"https://github.com/ggml-org/llama.cpp/releases/download/{qwen4.BUILD}"
                   if name.startswith("cudart-") else qwen4.ENGINE_RELEASE)
        src = asset(f"{release}/{name}", digest)
        shutil.copyfile(src, output / name)


def build_basalt(platform, output):
    windows = platform == "windows"
    output.mkdir(parents=True, exist_ok=True)
    tag = "basalt-v0.6.2-4dbca9ce-" + platform + "-x64"
    archive = asset(f"{BASALT_RELEASE}/{tag}" + (".zip" if windows else ".tar.gz"), BASALT_HASHES[platform])
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        if windows:
            with zipfile.ZipFile(archive) as packed:
                packed.extractall(stage)
        else:
            with tarfile.open(archive) as packed:
                packed.extractall(stage, filter="data")
        runtime = stage / tag
        if windows:
            # Reuse the signed-off embedded interpreter from the existing q27 bundle.
            python = runtime / "python"
            python.mkdir()
            with zipfile.ZipFile(ROOT / ".build/downloads/q27-windows-x64.zip") as packed:
                for entry in packed.infolist():
                    name = Path(entry.filename)
                    if name.parent.name == "python" and not entry.is_dir():
                        (python / name.name).write_bytes(packed.read(entry))
        minor = 14 if windows else 12
        # Select the numpy pin for the *bundled* Python irrespective of the build host.
        req = (runtime / "requirements.txt").read_text().splitlines()
        deps = [s for s in req if s and not s.startswith(("#", "numpy"))]
        deps.append(next(s.split(";")[0] for s in req if s.startswith("numpy") and '>=' in s))
        if windows:
            deps.append("colorama==0.4.6")
        for dep in deps:
            install_wheel(dep, runtime / "vendor", platform, minor)
        part = stage / "basalt.zip"
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as packed:
            for path in sorted(runtime.rglob("*")):
                if path.is_file():
                    packed.write(path, path.relative_to(runtime))
        dest = output / f"{basalt.BUILD}-{platform}-x64.zip"
        shutil.copyfile(part, dest)
        print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=BASALT_HASHES)
    parser.add_argument("--basalt", action="store_true", help="Build the standalone Basalt release archive")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.basalt:
        build_basalt(args.platform, args.output or ROOT / "dist")
    else:
        bundle(args.platform, args.output or ROOT / ".build" / "bundles" / args.platform)
