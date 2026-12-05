"""Station-managed Basalt runtime, downloaded on first use."""
import os
from pathlib import Path
import sys
import tempfile
import zipfile

from .runtime_download import download_verified

KEY = "qwen4-basalt"
ENGINE = "Basalt 0.6.2"
BUILD = "basalt-0.6.2-4dbca9ce-station1"
RELEASE = "https://github.com/mfgAkilae/QwenStation/releases/download/runtime-basalt-0.6.2-station1"
ARCHIVE_HASHES = {
    "windows": "c6488183f17b23529495ddcce1ea836b0e1530385c7910fa0790c874e43e43ed",
    "linux": "33c5d555d2ae5449ae837894b0b9e72428c28c8caf8e114fab568d61be4c1493",
}
PACK = "Qwen4-35B-A3B-NVFP4.basalt"
PACK_SIZE = 45_371_275_429
MEMORY_MODES = ("auto", "ram", "ssd")


def runtime(prefix):
    return prefix / "engine" / BUILD


def binary(root):
    return root / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")


def _complete(root):
    return (binary(root).is_file() and (root / "serve/server.py").is_file()
            and (root / "vendor/numpy/__init__.py").is_file()
            and (os.name != "nt" or (root / "python/python.exe").is_file()))


def ready(prefix):
    return _complete(runtime(prefix))


def install(prefix, progress, cancelled, log):
    if ready(prefix):
        return
    target = runtime(prefix)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "runtime"
        platform = "windows" if os.name == "nt" else "linux"
        archive = Path(temp) / f"{BUILD}-{platform}-x64.zip"
        log(f"Downloading Basalt runtime for {platform} ({ENGINE})")
        download_verified(f"{RELEASE}/{archive.name}", archive, ARCHIVE_HASHES[platform], progress, cancelled)
        log("Installing verified Basalt runtime")
        with zipfile.ZipFile(archive) as packed:
            for entry in packed.infolist():
                if cancelled():
                    raise InterruptedError("Cancelled")
                packed.extract(entry, stage)
        if not _complete(stage):
            raise RuntimeError("The Basalt runtime archive is incomplete.")
        if os.name != "nt":
            for tool in (stage / "bin").iterdir():
                tool.chmod(0o755)
        if cancelled():
            raise InterruptedError("Cancelled")
        try:
            stage.rename(target)
        except OSError:
            if not ready(prefix):
                raise


def command(config, folder, bootstrap, free_mib=None):
    root = runtime(Path(config.prefix or config.engine_location)).resolve()
    python = root / "python/python.exe" if os.name == "nt" else Path(sys.executable)
    args = [str(python), "-I", "-B", "-u", str(bootstrap), str(root), config.basalt_memory,
            "--engine-bin", str(binary(root)), "--model", str((folder / PACK).resolve()),
            "--alias", config.model_id, "--host", config.bind_host, "--port", str(config.api_port),
            "--gpu", "0", "--max-running", str(config.active_slots), "--max-context", "1048576",
            "--spec", "0" if config.effective_spec == "none" else "8", "--kv", "nvfp4",
            "--vision", "dynamic" if config.vision else "off", "--vram-reserve-mib", "1024"]

    # This pack has 10,240 expert blobs of 1.6875 MiB. WDDM can report pageable
    # allocations as available to CUDA while other desktop apps occupy physical VRAM.
    # Leave room for non-expert weights, the draft head, graphs and initial KV pages.
    if free_mib is not None:
        cache_slots = max(1, (int(free_mib) - 6144) * 16 // 27)
        if cache_slots < 10240:
            # With partial residency the hybrid decode path returned repeated token 0
            # on this NVFP4 pack. Fixed expert execution preserves greedy output.
            args.extend(["--expert-cache", str(cache_slots), "--diag-fixed-experts"])
    return args
