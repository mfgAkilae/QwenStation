"""Station-managed Basalt runtime, shipped with both desktop packages."""
import os
from pathlib import Path
import sys
import tempfile
import zipfile

KEY = "qwen4-basalt"
ENGINE = "Basalt 0.6.2"
BUILD = "basalt-0.6.2-4dbca9ce-station1"
PACK = "Qwen4-35B-A3B-NVFP4.basalt"
PACK_SIZE = 45_371_275_429
MEMORY_MODES = ("auto", "ram", "ssd")


def runtime(prefix):
    return prefix / "engine" / BUILD


def binary(root):
    return root / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")


def ready(prefix):
    root = runtime(prefix)
    return (binary(root).is_file() and (root / "serve/server.py").is_file()
            and (root / "vendor/numpy/__init__.py").is_file()
            and (os.name != "nt" or (root / "python/python.exe").is_file()))


def install(prefix, bundle, cancelled):
    if ready(prefix):
        return
    target = runtime(prefix)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "runtime"
        with zipfile.ZipFile(bundle / "basalt.zip") as packed:
            for entry in packed.infolist():
                if cancelled():
                    raise InterruptedError("Cancelled")
                packed.extract(entry, stage)
        if os.name != "nt":
            for tool in (stage / "bin").iterdir():
                tool.chmod(0o755)
        if not binary(stage).is_file():
            raise RuntimeError("The bundled Basalt executable is missing.")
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
