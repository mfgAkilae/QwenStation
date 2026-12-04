"""Pinned q27 engine metadata, model catalog, local reuse, and pure-Python resumable Hugging Face downloads."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from . import qwen4

Q27_VERSION = "0.8.1"
ENGINE_VERSION = f"q27-{Q27_VERSION}"

Q27_WIN_URL = f"https://github.com/mkyt/qwen3-27b-5090/releases/download/v{Q27_VERSION}/qwen3-27b-5090-v{Q27_VERSION}-windows-x64.zip"
Q27_WIN_SHA256 = "86da65cd3d880735efaa99567fe7902a40d3d41a68e860c0f0dd2e07ed9c0dbe"
Q27_WIN_ARCHIVE = "q27-windows-x64.zip"

WEIGHT_PROFILES = {
    **qwen4.PROFILES,
    "gittensor": {
        "label": "Gittensor NVFP4",
        "short": "NVFP4",
        "category": "standard",
        "badge": "Default",
        "tone": "accent",
        "repo": "gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090",
        "rev": "5b7a687fc8211a5d631c8ca6a593dd37eb26ce33",
        "dir": "Qwen3.8-27B-NVFP4-RTX5090-Gittensor",
        "bytes": 17_950_000_000,
        "vram_gib": 15.1,
        "reserve_gib": 17.5,
        "summary": "Official Qwen3.8 27B in full NVFP4. Fastest daily driver for coding, agents, and long-context work with lowest VRAM usage.",
        "tradeoff": "15.1 GiB weights · highest DSpine acceptance.",
        "note": "Default: same NVFP4 checkpoint as Qwen Station 2.x (18.0 GB)",
    },
    "gdnfp4": {
        "label": "mkyt gdnfp4 (NVFP4-GDN + FP8 Attn)",
        "short": "gdnfp4",
        "category": "standard",
        "badge": "Precision",
        "tone": "good",
        "repo": "juzbox/Qwen3.8-27B-NVFP4-GDN",
        "rev": "3e686408cf61c2b579c67ab21696c9fc94e41e25",
        "dir": "Qwen3.8-27B-NVFP4-GDN",
        "bytes": 19_200_000_000,
        "vram_gib": 16.2,
        "reserve_gib": 18.8,
        "summary": "Official Qwen3.8 27B with FP8 attention layers and GPTQ NVFP4 Gated DeltaNet projections for slightly higher recall fidelity.",
        "tradeoff": "16.2 GiB weights (+1.1 GiB VRAM vs default).",
        "note": "GPTQ NVFP4 GDN projections with FP8 attention (19.2 GB)",
    },
    "whitehat": {
        "label": "Whitehat Cybersecurity",
        "short": "Whitehat NVFP4",
        "category": "extra",
        "badge": "Cybersecurity · Red-Team",
        "tone": "warn",
        "repo": "QuaduxIT/Qwen3.8-27B-Whitehat-NVFP4",
        "rev": "ce586453ae55557d6e02ff627451fb0ee8738fdd",
        "dir": "Qwen3.8-27B-Whitehat-NVFP4",
        "bytes": 20_586_298_950,
        "vram_gib": 15.1,
        "reserve_gib": 17.5,
        "summary": "Specialized IT-security and red-team fine-tune by Quadux IT for authorized penetration testing, vulnerability analysis, exploit/defense review, and reverse engineering. Avoids false refusals on legitimate security work while keeping hard harm guardrails intact.",
        "tradeoff": "15.1 GiB VRAM & full NVFP4 speed (same footprint as default); vision & all reasoning levels preserved.",
        "note": "Authorized cybersecurity & red-team fine-tune (20.6 GB)",
    },
    "huihui": {
        "label": "Huihui Abliterated (Update 3)",
        "short": "Huihui Abliterated",
        "category": "extra",
        "badge": "Uncensored · Balanced",
        "tone": "accent",
        "repo": "sakamakismile/Huihui-Qwen3.8-27B-abliterated-NVFP4",
        "rev": "36276309d30211d9babf72f22d1605dc2dc6357c",
        "dir": "Huihui-Qwen3.8-27B-abliterated-NVFP4",
        "bytes": 20_586_268_654,
        "vram_gib": 15.1,
        "reserve_gib": 17.5,
        "summary": "Best all-round uncensored daily driver. Only middle layers (18–51) are surgically abliterated, removing refusals while keeping Qwen3.8's coding quality, stable xhigh reasoning, and fast DSpine speculative speed almost untouched.",
        "tradeoff": "15.1 GiB VRAM & full NVFP4 speed; minimal quality drift vs the base model.",
        "note": "Surgical layer 18–51 abliterated all-rounder (20.6 GB)",
    },
    "fleetml": {
        "label": "OrcaRouter Uncensored",
        "short": "OrcaRouter Uncensored",
        "category": "extra",
        "badge": "Uncensored · Direct",
        "tone": "sub",
        "repo": "fleetml/Qwen3.8-27B-Uncensored-NVFP4-RTX5090",
        "rev": "64f45f22a357b63f269e7d1745e13b078087b392",
        "dir": "Qwen3.8-27B-Uncensored-NVFP4-RTX5090",
        "bytes": 20_613_025_544,
        "vram_gib": 15.1,
        "reserve_gib": 17.5,
        "summary": "Direct, low-refusal RTX 5090 build of OrcaRouter's uncensored Qwen3.8 with full vision support. Ideal for unrestricted brainstorming, creative writing, and sensitive technical topics without preachy disclaimers.",
        "tradeoff": "15.1 GiB VRAM & full NVFP4 speed (same footprint as default).",
        "note": "OrcaRouter uncensored RTX 5090 NVFP4 build (20.6 GB)",
    },
    "aeon": {
        "label": "AEON Ultimate Mixed",
        "short": "AEON Mixed",
        "category": "extra",
        "badge": "Uncensored · High Precision",
        "tone": "good",
        "repo": "AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED",
        "rev": "32ec5067f15d30cbb6b2c30e172616d4e3ccffd2",
        "dir": "Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED",
        "bytes": 24_712_310_641,
        "vram_gib": 18.9,
        "reserve_gib": 21.4,
        "summary": "Highest-quality uncensored variant. Keeps softmax attention, GDN writers, and the final 8 MLP layers (56–63) in FP8 instead of 4-bit for sharper code, cleaner long prose, and noticeably less quantization drift.",
        "tradeoff": "18.9 GiB weights (+3.8 GiB VRAM vs default); full 262K NVFP4 KV still fits on RTX 5090.",
        "note": "Mixed FP8 + NVFP4 high-precision uncensored build (24.7 GB)",
    },
}

SPEC_PROFILES = {
    "dspine": {
        "label": "DSpine Block 16",
        "repo": "tencent/Qwen3.8-27B-DSpine-b16",
        "rev": "5f54174d301dbca65d9aa4448dc47e56732d9a12",
        "dir": "Qwen3.8-27B-DSpine-b16",
        "bytes": 4_050_000_000,
        "note": "Default: adaptive 4-16 token speculative blocks (fastest for code and JSON)",
    },
    "dflash2": {
        "label": "DFlash2 Block 8",
        "repo": "incoai/Qwen3.8-27B-DFlash2",
        "rev": "015e795645c74b1a0eeef3b570031fb62e769bc5",
        "dir": "Qwen3.8-27B-DFlash2",
        "bytes": 4_050_000_000,
        "note": "8-token speculative blocks (slightly faster with 4+ concurrent reasoning requests)",
    },
    "none": {
        "label": "Off",
        "repo": "",
        "rev": "",
        "dir": "",
        "bytes": 0,
        "note": "No speculative decoding",
    },
}

DEFAULT_WEIGHTS = "gittensor"
DEFAULT_SPEC = "dspine"

_SKIP_EXTENSIONS = (".md", ".txt", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf")
_KEEP_NAMES = {"LICENSE", "LICENSE.txt", "README.md", "chat_template.jinja"}
_CHUNK_BYTES = 1 << 20  # 1 MiB
_USER_AGENT = "QwenStation-q27/3.0"


def model_dir(prefix: Path, profile_key: str) -> Path:
    return prefix / "models" / WEIGHT_PROFILES[profile_key]["dir"]


def drafter_dir(prefix: Path, spec_key: str) -> Path | None:
    entry = SPEC_PROFILES.get(spec_key)
    if not entry or not entry["dir"]:
        return None
    return prefix / "models" / entry["dir"]


def is_checkpoint_complete(folder: Path) -> bool:
    """Quick structural check: config.json, tokenizer/vocab or safetensors index, and all shards present."""
    if not (folder / "config.json").is_file():
        return False
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        except (OSError, ValueError):
            return False
        shards = sorted(set(weight_map.values()))
        return bool(shards) and all((folder / shard).is_file() and (folder / shard).stat().st_size > 0 for shard in shards)
    single = folder / "model.safetensors"
    return single.is_file() and single.stat().st_size > 0


def find_existing_checkpoint(profile_key: str) -> Path | None:
    """Look for an existing complete local copy of the Gittensor target (e.g. from Qwen Station 2.x)."""
    if profile_key != "gittensor":
        return None
    folder_name = WEIGHT_PROFILES[profile_key]["dir"]
    candidates: list[Path] = []
    if os.name == "nt":
        candidates.extend([
            Path(r"E:\AI\llm\Qwen3.8-vLLM") / folder_name,
            Path(r"D:\AI\llm\Qwen3.8-vLLM") / folder_name,
            Path(r"C:\QwenStation\models") / folder_name,
            Path(r"D:\QwenStation\models") / folder_name,
            Path(r"E:\QwenStation\models") / folder_name,
            Path(r"\\wsl.localhost\QwenStation\opt\qwen-station\models") / folder_name,
        ])
    else:
        xdg = Path(os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share"))
        candidates.extend([
            xdg / "qwen-station" / "models" / folder_name,
            Path("/opt/qwen-station/models") / folder_name,
        ])
    for candidate in candidates:
        try:
            if is_checkpoint_complete(candidate):
                return candidate
        except OSError:
            continue
    return None


def import_local_checkpoint(
    source: Path,
    target: Path,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> None:
    """Reuse a complete local checkpoint: symlinks on Linux, buffered copy with progress on Windows."""
    target.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in source.iterdir() if p.is_file() and not p.name.startswith("."))
    total = sum(p.stat().st_size for p in files)
    done = 0
    if progress:
        progress(0, total)
    if os.name != "nt":
        for item in files:
            if cancelled and cancelled():
                raise InterruptedError("Cancelled")
            dst = target / item.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(item.resolve())
            done += item.stat().st_size
            if progress:
                progress(done, total)
        return
    for item in files:
        if cancelled and cancelled():
            raise InterruptedError("Cancelled")
        size = item.stat().st_size
        dst = target / item.name
        if dst.is_file() and dst.stat().st_size == size:
            done += size
            if progress:
                progress(done, total)
            continue
        part = dst.with_name(dst.name + ".part")
        with item.open("rb") as src_f, part.open("wb") as dst_f:
            while True:
                if cancelled and cancelled():
                    raise InterruptedError("Cancelled")
                chunk = src_f.read(_CHUNK_BYTES)
                if not chunk:
                    break
                dst_f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        os.replace(part, dst)


def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": _USER_AGENT}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def list_repo_files(repo: str, rev: str) -> list[dict]:
    """Return [{path, size, sha256}] of the files needed for inference at a pinned Hugging Face revision."""
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=60) as resp:
        entries = json.load(resp)
    files = []
    for entry in entries:
        if entry.get("type") != "file":
            continue
        rel = str(entry.get("path", ""))
        if not rel or rel.startswith(".") or "/." in rel:
            continue
        name = Path(rel).name
        if name not in _KEEP_NAMES and rel.lower().endswith(_SKIP_EXTENSIONS):
            continue
        lfs = entry.get("lfs") or {}
        files.append({
            "path": rel,
            "size": int(lfs.get("size") or entry.get("size") or 0),
            "sha256": str(lfs.get("oid") or ""),
        })
    return sorted(files, key=lambda item: item["path"])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def download_repo(
    repo: str,
    rev: str,
    target: Path,
    progress: Callable[[int, int], None] | None = None,
    log: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    retries: int = 5,
    include: dict[str, int] | None = None,
) -> None:
    """Resumable, SHA256-checked download of a pinned Hugging Face revision using stdlib HTTP only."""
    files = list_repo_files(repo, rev)
    if include is not None:
        files = [item for item in files if item["path"] in include]
        if {item["path"]: item["size"] for item in files} != include:
            raise RuntimeError(f"Incomplete file manifest for {repo}@{rev}")
        if any(len(item["sha256"]) != 64 for item in files):
            raise RuntimeError(f"Missing SHA256 in {repo}@{rev}")
    if not files:
        raise RuntimeError(f"No downloadable files found in {repo}@{rev}")
    target.mkdir(parents=True, exist_ok=True)
    total_bytes = sum(item["size"] for item in files)

    def current_done() -> int:
        acc = 0
        for item in files:
            dest = target / item["path"]
            part = dest.with_name(dest.name + ".part")
            if dest.is_file() and dest.stat().st_size == item["size"]:
                acc += item["size"]
            elif part.is_file():
                acc += min(part.stat().st_size, item["size"])
        return acc

    if progress:
        progress(current_done(), total_bytes)

    for item in files:
        if cancelled and cancelled():
            raise InterruptedError("Download cancelled")
        rel, expected_size, expected_sha = item["path"], item["size"], item["sha256"]
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size == expected_size:
            continue
        part = dest.with_name(dest.name + ".part")
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(rel)}"
        if log:
            size_mb = expected_size / 1e6
            log(f"Downloading {rel} ({size_mb:.1f} MB)")

        for attempt in range(1, retries + 1):
            if cancelled and cancelled():
                raise InterruptedError("Download cancelled")
            existing = part.stat().st_size if part.is_file() else 0
            if existing == expected_size and expected_sha and existing:
                if _sha256_file(part) == expected_sha:
                    os.replace(part, dest)
                    if progress:
                        progress(current_done(), total_bytes)
                    break
                part.unlink()
                existing = 0
            if existing > expected_size > 0:
                part.unlink(missing_ok=True)
                existing = 0
            headers = _hf_headers()
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (existing > 0 and status == 206) else "wb"
                    if mode == "wb":
                        existing = 0
                    last_tick = 0.0
                    with part.open(mode) as handle:
                        while True:
                            if cancelled and cancelled():
                                raise InterruptedError("Download cancelled")
                            chunk = resp.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            handle.write(chunk)
                            existing += len(chunk)
                            now = time.monotonic()
                            if progress and (now - last_tick >= 0.4 or existing >= expected_size):
                                last_tick = now
                                progress(current_done(), total_bytes)
                if expected_size > 0 and part.stat().st_size != expected_size:
                    raise OSError(f"Incomplete download of {rel}: got {part.stat().st_size} of {expected_size} bytes")
                if expected_sha and len(expected_sha) == 64:
                    actual_sha = _sha256_file(part)
                    if actual_sha != expected_sha:
                        part.unlink(missing_ok=True)
                        raise OSError(f"SHA256 mismatch for {rel}: expected {expected_sha[:12]}, got {actual_sha[:12]}")
                os.replace(part, dest)
                if progress:
                    progress(current_done(), total_bytes)
                break
            except InterruptedError:
                raise
            except (OSError, urllib.error.URLError) as exc:
                if attempt >= retries:
                    raise RuntimeError(f"Failed to download {rel} after {retries} attempts: {exc}") from exc
                wait = min(30, 2 ** attempt)
                if log:
                    log(f"Download interrupted ({exc}); retrying {rel} in {wait}s (attempt {attempt}/{retries})...")
                time.sleep(wait)


def find_q27_runtime(prefix: Path, bundled_root: Path | None = None) -> Path | None:
    """Locate the unpacked q27 runtime directory containing libq27.so / q27.dll and frontend/server.py."""
    candidates: list[Path] = []
    if os.name == "nt":
        candidates.append(prefix / "engine" / "q27")
    else:
        if bundled_root is not None:
            candidates.append(bundled_root / "q27")
        candidates.append(prefix / "engine" / "q27")
    env_dir = os.environ.get("QWEN_STATION_Q27_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir))
    for base in candidates:
        if q27_library_path(base).is_file() and q27_server_path(base).is_file():
            return base
    return None


def q27_library_path(runtime: Path) -> Path:
    if os.name == "nt":
        for rel in ("app/engine/build/q27.dll", "engine/build/q27.dll", "q27.dll"):
            p = runtime / rel
            if p.is_file():
                return p
        return runtime / "app" / "engine" / "build" / "q27.dll"
    for rel in ("lib/libq27.so", "libq27.so"):
        p = runtime / rel
        if p.is_file():
            return p
    return runtime / "lib" / "libq27.so"


def q27_app_root(runtime: Path) -> Path:
    return runtime / "app" if (runtime / "app" / "frontend" / "server.py").is_file() else runtime


def q27_server_path(runtime: Path) -> Path:
    return q27_app_root(runtime) / "frontend" / "server.py"


def q27_python_path(runtime: Path, fallback_python: str) -> Path:
    if os.name == "nt":
        bundled = runtime / "python" / "python.exe"
        if bundled.is_file():
            return bundled
    return Path(fallback_python)
