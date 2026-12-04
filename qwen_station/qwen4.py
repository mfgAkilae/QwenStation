"""Pinned llama.cpp CUDA runtime and GGUF profiles for Qwen4 on the RTX 5090."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

from . import basalt

KEY = "qwen4"
MODEL_ID = "qwen4-35b-a3b"
TITLE = "Qwen4 35B A3B"
BUILD = "b12977"
RUNTIME = f"{BUILD}-nvfp4kv"
ENGINE = f"llama.cpp {BUILD} (NVFP4 KV)"
ENGINE_RELEASE = "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.10"
NATIVE_CONTEXT = 1_048_576
CODING_TIMEOUT_SECONDS = 21_600
EXPERT_LAYERS = 40
MODES = ("coding", "coding-ram", "coding-agents", "throughput")
BASE = "Qwen4-35B-A3B-Q4_K_M.gguf"
MTP = "mtp-" + BASE
VISION = "mmproj-Qwen4-35B-A3B-BF16.gguf"
Q8_MTP = "mtp-Qwen4-35B-A3B-Q8_0.gguf"
NV_BASE = "Qwen4-35B-A3B-NVFP4.gguf"
NV_PLE = "ple-" + NV_BASE
NV_VISION = "mmproj-Qwen4-35B-A3B-NVFP4-BF16.gguf"
SIZES = {
    NV_BASE: 22_113_368_640, NV_PLE: 20_480_462_080, NV_VISION: 902_822_368,
    BASE: 36_007_915_136, MTP: 1_288_913_120, VISION: 902_822_368,
    "Qwen4-35B-A3B-Q6_K.gguf": 51_009_596_832,
    "Qwen4-35B-A3B-Q8_0.gguf": 59_402_710_432, Q8_MTP: 2_018_664_448,
}


@dataclass(frozen=True)
class Tuning:
    pool_tokens: int
    max_slots: int
    cpu_layers: int
    min_free_mib: int
    threads: int
    draft_tokens: int
    cpu_vision: bool
    cache_k: str = "nvfp4"
    cache_v: str = "nvfp4"
    ubatch: int = 0

    shared_pool: bool = False

    def slot_context(self, slots: int) -> int:
        return self.pool_tokens if self.shared_pool else self.pool_tokens // slots

    @property
    def kv_label(self) -> str:
        if self.cache_k == self.cache_v:
            return self.cache_k.upper()
        return f"{self.cache_k.upper()} K / {self.cache_v.upper()} V"


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    folder: str
    vision: str
    ple: str | None = None


GGUF = Source("ggml-org/Qwen4-35B-A3B-GGUF-old", "139730111990ae9f6dee8c4660d15a3b7a127c95",
              "Qwen4-35B-A3B-GGUF", VISION)
NVFP4 = Source("noctem-alveare/Qwen4-35B-A3B-NVFP4-GGUF", "7be71327d21bf4fbcf41d3dd3f917768d56d7565",
               "Qwen4-35B-A3B-NVFP4-GGUF", NV_VISION, NV_PLE)


def _profile(quant: str, suffix: str, head: str | None, *, coding_layers: int, expert_layer_mib: int,
             throughput: Tuning, coding_ubatch: int = 128, source: Source = GGUF, ram_layers: int | None = None) -> dict:
    base = f"Qwen4-35B-A3B-{quant}.gguf"
    files = {name: SIZES[name] for name in (base, head, source.ple, source.vision) if name}
    coding = Tuning(pool_tokens=NATIVE_CONTEXT, max_slots=1, cpu_layers=coding_layers,
                    min_free_mib=28672, threads=12, draft_tokens=0, cpu_vision=True,
                    ubatch=coding_ubatch)
    ram_layers = coding_layers if ram_layers is None else ram_layers
    coding_ram = replace(coding, cpu_layers=ram_layers,
                         min_free_mib=coding.min_free_mib + (coding_layers - ram_layers) * expert_layer_mib)
    return {
        "label": f"{TITLE} ({quant})", "short": f"{TITLE} {quant}", "category": "standard",
        "badge": "MoE", "tone": "accent", "quant": quant, "model_id": MODEL_ID + suffix,
        "repo": source.repo, "rev": source.revision,
        "dir": source.folder, "bytes": sum(files.values()), "vram_gib": coding.min_free_mib / 1024,
        "files": files, "base": base, "mtp": head, "vision": source.vision, "ple": source.ple,
        "modes": {"coding": coding, "coding-ram": coding_ram,
                  "coding-agents": replace(coding_ram, max_slots=4, shared_pool=True), "throughput": throughput},
        "expert_layer_mib": expert_layer_mib,
        "summary": "Qwen4 mixture of experts with 3B active parameters. Serves text, tool calls and optional images.",
        "tradeoff": f"Coding gives one request the full 1,048,576-token window. Experts from at least {coding_layers} "
                    "layers run in system RAM. The n-gram embedding table is mapped from SSD.",
        "note": f"{quant}, MTP head and vision projector ({sum(files.values()) / 1e9:.1f} GB).",
    }


GGUF_PROFILES = {
    KEY: _profile("Q4_K_M", "", MTP, coding_layers=18, coding_ubatch=2048, expert_layer_mib=432,
                  throughput=Tuning(131072, 2, 0, 26624, threads=0, draft_tokens=2, cpu_vision=False)),
    "qwen4-q6": _profile("Q6_K", "-q6-k", Q8_MTP, coding_layers=24, coding_ubatch=2048, expert_layer_mib=630,
                         throughput=Tuning(65536, 2, 7, 27136, threads=8, draft_tokens=1, cpu_vision=True)),
    "qwen4-q8": _profile("Q8_0", "-q8-0", Q8_MTP, coding_layers=31, coding_ubatch=2048, expert_layer_mib=816,
                         throughput=Tuning(65536, 2, 15, 26624, threads=8, draft_tokens=1, cpu_vision=True)),
    "qwen4-nvfp4": _profile("NVFP4", "-nvfp4", None, source=NVFP4, coding_layers=17, ram_layers=14, expert_layer_mib=432,
                            coding_ubatch=2048, throughput=Tuning(131072, 2, 0, 26624, threads=0,
                                                               draft_tokens=2, cpu_vision=True)),
}
BASALT_TUNING = Tuning(NATIVE_CONTEXT, 4, 0, 0, 0, 8, False, shared_pool=True)
PROFILES = {
    **GGUF_PROFILES,
    basalt.KEY: {
        "label": f"{TITLE} (Basalt NVFP4)", "short": "Qwen4 Basalt NVFP4", "category": "standard",
        "quant": "NVFP4", "model_id": MODEL_ID + "-nvfp4", "repo": "kaushikvira/Qwen4-35B-A3B-nvfp4-basalt",
        "rev": "82f9c4ad6810cf1fea32dc97f7853e3412e8e187", "dir": "Qwen4-35B-A3B-NVFP4-Basalt",
        "files": {basalt.PACK: basalt.PACK_SIZE}, "bytes": basalt.PACK_SIZE, "vram_gib": 32,
        "modes": dict.fromkeys(MODES, BASALT_TUNING),
        "summary": "Bundled Basalt runtime with speculative decoding and NVFP4 KV.",
        "tradeoff": "Up to four agent slots with an elastic KV pool. Exact code retrieval can vary at full context.",
        "note": "Station downloads the 45.4 GB model once and selects RAM or SSD placement.",
    },
}
QUANT_BY_ID = {profile["model_id"]: profile["quant"] for profile in PROFILES.values()}
ASSETS = {
    "windows": {
        f"llama-{RUNTIME}-win-x64.zip":
            "71e98d2e3598958c403c3f6fa590655360086daa9edc7766652a0b51523b09f5",
        "cudart-llama-bin-win-cuda-13.5-x64.zip":
            "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    },
    "linux": {
        f"llama-{RUNTIME}-linux-x64.tar.gz":
            "cc6e61014ff8730093fe91a8e224be54a2434fccfaf6b9f2ea15f53c86f30c88",
        f"cudart-llama-{BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz":
            "3be25df1d65371c4d7bba014ed12b8c4f2fcc557c3df2202b781503b6b876ba2",
    },
}


def weights_ready(folder: Path, key: str) -> bool:
    return all((folder / name).is_file() and (folder / name).stat().st_size == size
               for name, size in PROFILES[key]["files"].items())


def executable(prefix: Path) -> Path:
    name = "llama-server.exe" if os.name == "nt" else "llama-server"
    return prefix / "engine" / f"llama-{RUNTIME}" / name


def expert_placement(config, free_mib: int | None) -> tuple[int, int]:
    """CPU expert layers and minimum free VRAM. Keep the native window as other GPU users grow."""
    tuning = config.qwen4_tuning
    if config.qwen4_profile == "throughput":
        return tuning.cpu_layers, tuning.min_free_mib
    layer_mib = PROFILES[config.weights]["expert_layer_mib"]
    # For mixed Q4_K_M tensors use the smallest layer, so additional offload frees enough VRAM.
    available = tuning.min_free_mib if free_mib is None else free_mib
    extra = math.ceil(max(0, tuning.min_free_mib - available) / layer_mib)
    minimum = tuning.min_free_mib - (EXPERT_LAYERS - tuning.cpu_layers) * layer_mib
    layers = min(EXPERT_LAYERS, tuning.cpu_layers + extra)
    # With all experts on the host the smaller prefill microbatch fits alongside
    # the 7.03 GiB NVFP4 KV buffers and dense weights even on a busy desktop.
    return layers, 10752 if layers == EXPERT_LAYERS else minimum


def command(config, folder: Path, context: int, free_mib: int | None = None) -> list[str]:
    profile = PROFILES[config.weights]
    tuning = profile["modes"][config.qwen4_profile]
    ram = config.qwen4_profile in ("coding-ram", "coding-agents")
    args = [
        str(executable(Path(config.prefix or config.engine_location))),
        "--model", str(folder / profile["base"]), "--alias", config.model_id,
        "--host", config.bind_host, "--port", str(config.api_port),
        "--device", "CUDA0", "--gpu-layers", "all", "--flash-attn", "on",
        "--ctx-size", str(tuning.pool_tokens if tuning.shared_pool else context * config.active_slots), "--parallel", str(config.active_slots),
        "--kv-unified" if tuning.shared_pool else "--no-kv-unified", "--cache-type-k", tuning.cache_k, "--cache-type-v", tuning.cache_v,
        "--lazy-mode", "off" if ram else "on", "--metrics", "--jinja",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
    ]
    if profile["ple"]:
        args += ["--ple", str(folder / profile["ple"])]
    if ram or profile["ple"]:
        args += ["--load-mode", "none" if ram else "mmap", "-ot", "per_layer_token_embd=CPU"]
    if ram:
        args += ["--cache-ram", "24576"]
    cpu_layers, _ = expert_placement(config, free_mib)
    if tuning.ubatch:
        ubatch = min(tuning.ubatch, 128) if cpu_layers == EXPERT_LAYERS else tuning.ubatch
        args += ["--no-context-shift", "--ubatch-size", str(ubatch), "--ctx-checkpoints", "8",
                 "--timeout", str(CODING_TIMEOUT_SECONDS)]
    if cpu_layers:
        args += ["--n-cpu-moe", str(cpu_layers)]
    if tuning.threads:
        args += ["--threads", str(min(tuning.threads, os.cpu_count() or 1))]
    if config.effective_spec == "mtp":
        args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(tuning.draft_tokens),
                 "--spec-draft-type-k", tuning.cache_k, "--spec-draft-type-v", tuning.cache_v]
        if profile["mtp"]:
            args += ["-md", str(folder / profile["mtp"])]
    if config.vision:
        args += ["--mmproj", str(folder / profile["vision"])]
        if tuning.cpu_vision:
            args.append("--no-mmproj-offload")
    else:
        args.append("--no-mmproj")
    return args


def bundles() -> Path:
    from .config import resource_path
    bundled = resource_path("bundles")
    if bundled.is_dir() or getattr(sys, "frozen", False):
        return bundled
    return Path(__file__).resolve().parents[1] / ".build" / "bundles" / ("windows" if os.name == "nt" else "linux")


def runtime_ready(prefix, key):
    return executable(prefix).is_file() and (key != basalt.KEY or basalt.ready(prefix))


def install_runtime(prefix: Path, progress, cancelled, log) -> None:
    server = executable(prefix)
    if server.is_file():
        return
    server.parent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=server.parent.parent) as temp:
        work = Path(temp)
        stage = work / "runtime"
        stage.mkdir()
        for name, expected in ASSETS["windows" if os.name == "nt" else "linux"].items():
            packaged = bundles() / name
            if packaged.is_file():
                log(f"Unpacking bundled {name}")
                unpack(packaged, stage)
                continue
            if getattr(sys, "frozen", False) or (bundles() / "basalt.zip").is_file():
                raise RuntimeError(f"Missing packaged runtime {name}. Reinstall Qwen Station.")
            log(f"Downloading {name}")
            archive = work / name
            release = (f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}"
                       if name.startswith("cudart-") else ENGINE_RELEASE)
            url = f"{release}/{name}"
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as out:
                total = int(response.headers.get("Content-Length", 0))
                while chunk := response.read(4 << 20):
                    if cancelled():
                        raise InterruptedError("Cancelled")
                    digest.update(chunk)
                    out.write(chunk)
                    if total:
                        progress(out.tell(), total)
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA256 mismatch for {name}")
            unpack(archive, stage)
        if not (stage / server.name).is_file():
            raise RuntimeError(f"{server.name} missing from llama.cpp release")
        # Publish only a complete pair of verified archives.
        try:
            stage.rename(server.parent)
        except OSError:
            if not server.is_file():
                raise


def unpack(archive: Path, dest: Path) -> None:
    """Keep the server, its shared libraries and notices in one private directory."""
    def wanted(name: str) -> bool:
        return (name in ("llama-server", "llama-server.exe") or name.lower().startswith("license")
                or name.endswith(".dll") or ".so" in name)

    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as packed:
            for entry in packed.infolist():
                name = Path(entry.filename).name
                if not entry.is_dir() and wanted(name):
                    with packed.open(entry) as src, (dest / name).open("wb") as out:
                        shutil.copyfileobj(src, out)
    else:
        with tarfile.open(archive, "r:gz") as packed:
            for entry in packed:
                name = Path(entry.name).name
                if not wanted(name):
                    continue
                target = dest / name
                if entry.issym():
                    target.symlink_to(Path(entry.linkname).name)
                elif entry.isfile():
                    with packed.extractfile(entry) as src, target.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    target.chmod(entry.mode & 0o755)
