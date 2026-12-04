"""First-run native setup for Qwen Station q27 (Windows & Linux — no WSL, no Docker, no root rights).

- Windows: installs the app to %LOCALAPPDATA%\\Programs\\Qwen Station q27, unpacks the bundled q27 runtime
  into <location>\\engine\\q27, reuses or downloads the target model and DSpine drafter, and verifies.
- Linux: uses the q27 runtime bundled inside the AppImage / installed app, reuses (symlinks) or downloads
  the target model and DSpine drafter into <location>/models, and verifies.

Every step is idempotent and resumable, so a failed or cancelled setup simply continues where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import string
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

from . import basalt, gpu, installer, q27_engine, qwen4
from .config import Config, native_prefix, resource_path, save_settings
from .q27_engine import (
    ENGINE_VERSION,
    Q27_VERSION,
    Q27_WIN_ARCHIVE,
    Q27_WIN_SHA256,
    Q27_WIN_URL,
    SPEC_PROFILES,
    WEIGHT_PROFILES,
)

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MIN_FREE_GB = 28  # ~18 GB model + ~4 GB drafter + ~0.12 GB runtime + headroom
MIN_WINDOWS_BUILD = 19044  # Windows 10 21H2+
MIN_VRAM_MIB = 30000  # RTX 5090 (32 GB)

# id, label, share of total progress in percent
WINDOWS_STEPS = (
    ("app", "Install the app", 2),
    ("engine", "Prepare inference engine", 6),
    ("target", "Prepare model weights", 70),
    ("drafter", "Download speculative drafter", 18),
    ("verify", "Final check", 4),
)
LINUX_STEPS = tuple(step for step in WINDOWS_STEPS if step[0] != "app")


def bundled_engine_version() -> str:
    env_file = resource_path("engine") / "engine.env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("ENGINE_VERSION="):
                return line.split("=", 1)[1].strip()
    return ENGINE_VERSION


def is_local_drive(root: str) -> bool:
    """True for a built-in disk on Windows."""
    if os.name != "nt":
        return True
    import ctypes
    return ctypes.windll.kernel32.GetDriveTypeW(root) == 3  # DRIVE_FIXED


def suggest_location() -> str:
    """Windows: folder on the local drive with the most free space. Linux: XDG data folder."""
    if os.name != "nt":
        return native_prefix()
    best, free = "C", -1
    for letter in string.ascii_uppercase[2:]:
        if not is_local_drive(f"{letter}:\\"):
            continue
        try:
            usage = shutil.disk_usage(f"{letter}:\\")
        except OSError:
            continue
        if usage.free > free:
            best, free = letter, usage.free
    return f"{best}:\\QwenStation-q27"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_windows_q27(archive: Path, dest: Path, cancelled=None) -> None:
    """Extract qwen3-27b-5090-v*-windows-x64.zip into dest, stripping its single top-level folder."""
    staging = dest.with_name(dest.name + ".new")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    staging_root = staging.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        names = [n for n in zf.namelist() if n]
        for n in names:
            parts = n.replace("\\", "/").split("/")
            if n.startswith(("/", "\\")) or ".." in parts:
                shutil.rmtree(staging, ignore_errors=True)
                raise ValueError(f"Unsafe path in archive: {n}")
        roots = {n.split("/", 1)[0] for n in names}
        only_root = next(iter(roots)) if len(roots) == 1 else ""
        strip_prefix = f"{only_root}/" if only_root not in ("", ".", "..") else ""
        for info in zf.infolist():
            if cancelled and cancelled():
                shutil.rmtree(staging, ignore_errors=True)
                raise InterruptedError("Setup cancelled")
            rel = info.filename
            if strip_prefix and rel.startswith(strip_prefix):
                rel = rel[len(strip_prefix):]
            if not rel or rel.endswith("/"):
                continue
            target = (staging / rel).resolve()
            if not target.is_relative_to(staging_root):
                shutil.rmtree(staging, ignore_errors=True)
                raise ValueError(f"Unsafe path in archive: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
    (staging / ".engine_version").write_text(bundled_engine_version() + "\n", encoding="utf-8")
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    staging.rename(dest)


class Q27Setup:
    """Unified native first-run setup for Windows and Linux (zero WSL, zero Docker)."""

    @property
    def min_free_gb(self) -> int:
        return 2 if self.config.weights in qwen4.PROFILES else MIN_FREE_GB

    def __init__(self, config: Config, log) -> None:
        self.config = config
        self.log = log
        self.platform = "windows" if os.name == "nt" else "linux"
        self.steps = WINDOWS_STEPS if self.platform == "windows" else LINUX_STEPS
        self.state = "off"  # off | checking | needed | running | failed | done
        self.reason = ""  # install | update | models | app
        self.checks: list[dict] = []
        self.error = ""
        self.fresh = False
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.on_done = lambda: None
        self.external_model_ready = lambda weights: False
        self.labels = {key: label for key, label, _ in self.steps}
        self._steps = {key: {"status": "pending", "progress": None, "started": None, "seconds": None}
                       for key, _, _ in self.steps}
        self._cancelled = False
        self._lock = threading.Lock()

    # ---- state -----------------------------------------------------------------

    def default_location(self) -> str:
        return self.config.engine_location or self.config.prefix or suggest_location()

    def _prefix(self) -> Path:
        return Path(self.config.prefix or self.default_location())

    def _models_root(self, prefix: Path | None = None) -> Path:
        if self.config.model_base:
            return Path(self.config.model_base)
        return (prefix or self._prefix()) / "models"

    def gpu_check(self) -> dict:
        try:
            card = gpu.pick(gpu.query_once(), self.config.gpu_match)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            card = None
        if card is None or not card.get("mem_total"):
            return {"id": "gpu", "label": "Graphics card", "ok": False, "blocking": True,
                    "detail": "No NVIDIA graphics card found. Install the current NVIDIA driver "
                              "(nvidia.com/drivers), then check again."}
        name = card["name"].replace("NVIDIA GeForce ", "")
        size = f"{name}, {card['mem_total'] / 1024:.0f} GiB"
        if card["mem_total"] < MIN_VRAM_MIB:
            return {"id": "gpu", "label": "Graphics card", "ok": False, "blocking": True,
                    "detail": f"{size}. The model needs an RTX 5090 (Blackwell sm_120, 32 GB)."}
        known = self.config.gpu_match.lower() in card["name"].lower()
        return {"id": "gpu", "label": "Graphics card", "ok": True, "warn": not known, "blocking": False,
                "detail": size if known else f"{size}. The q27 engine targets RTX 5090 (sm_120)."}

    def prerequisites(self) -> list[dict]:
        checks: list[dict] = []
        if self.platform == "windows":
            build = sys.getwindowsversion().build if os.name == "nt" else MIN_WINDOWS_BUILD
            checks.append({
                "id": "system",
                "label": "Windows",
                "ok": build >= MIN_WINDOWS_BUILD,
                "blocking": True,
                "detail": f"Build {build} (native, no WSL required)" if build >= MIN_WINDOWS_BUILD else
                f"Build {build} is too old. Windows 11 or Windows 10 version 21H2 or later is required.",
            })
        else:
            machine = platform.machine()
            supported = sys.platform.startswith("linux") and machine in ("x86_64", "AMD64")
            system = f"{platform.system()} {platform.release()}, {machine}"
            checks.append({
                "id": "system",
                "label": "System",
                "ok": supported,
                "blocking": True,
                "detail": f"{system} (native, no Docker required)" if supported else
                f"{system}. The q27 engine needs Linux on x86_64.",
            })
        checks.append(self.gpu_check())
        return checks

    def installed(self) -> dict | None:
        try:
            info = json.loads((self._prefix() / "installed.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return info if isinstance(info, dict) else None

    def installed_weights(self, prefix: Path | None = None) -> set[str]:
        """Set of WEIGHT_PROFILES keys whose checkpoints are completely downloaded on disk."""
        models = self._models_root(prefix)
        if not models.is_dir():
            return set()
        found: set[str] = set()
        for key, info in WEIGHT_PROFILES.items():
            try:
                folder = models / info["dir"]
                if (qwen4.weights_ready(folder, key) if key in qwen4.PROFILES else
                        q27_engine.is_checkpoint_complete(folder)):
                    found.add(key)
            except OSError:
                continue
        return found

    def disk_check_for_weights(self, weights_key: str, prefix: Path | None = None) -> str:
        """Return '' if weights_key is already present or enough disk space is free, else an error message."""
        profile = WEIGHT_PROFILES[weights_key]
        models = self._models_root(prefix)
        if weights_key in qwen4.PROFILES:
            if qwen4.weights_ready(models / profile["dir"], weights_key):
                return ""
        elif weights_key in self.installed_weights(prefix):
            return ""
        if q27_engine.find_existing_checkpoint(weights_key) is not None:
            return ""
        probe = next((p for p in (models, *models.parents) if p.exists()), Path(models.anchor or "/"))
        try:
            free = shutil.disk_usage(probe).free
        except OSError:
            return f"The storage folder {probe} is not reachable."
        needed = int(profile["bytes"]) + (1 << 30)  # model download + 1 GiB headroom
        if weights_key in qwen4.PROFILES:
            target = models / profile["dir"]
            for name, size in profile["files"].items():
                dest = target / name
                part = target / (name + ".part")
                if dest.is_file() and dest.stat().st_size == size:
                    needed -= size
                elif part.is_file() and part.stat().st_size <= size:
                    needed -= part.stat().st_size
        if free < needed:
            return (f"Only {free / 1e9:.1f} GB free in {probe}. "
                    f"{profile['label']} needs {needed / 1e9:.1f} GB of additional space.")
        return ""

    def _models_ready(self, prefix: Path) -> bool:
        models = self._models_root(prefix)
        target = models / WEIGHT_PROFILES[self.config.weights]["dir"]
        if self.config.weights in qwen4.PROFILES:
            return qwen4.weights_ready(target, self.config.weights)
        if not q27_engine.is_checkpoint_complete(target):
            return False
        draft_entry = SPEC_PROFILES.get(self.config.spec)
        if draft_entry and draft_entry["dir"]:
            if not q27_engine.is_checkpoint_complete(models / draft_entry["dir"]):
                return False
        return True

    def check(self) -> str:
        """Decide whether a setup is needed. Cheap enough to run at every start."""
        if self.config.mock:
            self.state = "off"
            return self.state
        prefix = self._prefix()
        info = self.installed()
        engine_ok = qwen4.runtime_ready(prefix, self.config.weights) if self.config.weights in qwen4.PROFILES else (
            bool(info)
            and info.get("q27_engine", info.get("engine")) == bundled_engine_version()
            and q27_engine.find_q27_runtime(prefix, bundled_root=installer.installed_app_root()) is not None
        )
        models_ok = self._models_ready(prefix)
        all_ready = (engine_ok and models_ok) or self.external_model_ready(self.config.weights)
        checks = [] if all_ready else self.prerequisites()
        with self._lock:
            self.checks = checks
            if all_ready and not installer.install_needed():
                self.state = "done"
            elif all_ready:
                self.reason = "app"
                self.state = "needed"
            elif engine_ok:
                self.reason = "models"
                self.state = "needed"
            else:
                self.reason = "update" if info else "install"
                self.state = "needed"
        return self.state

    def install_app_only(self) -> None:
        """The model can be served and only the app needs installing."""
        try:
            self.log.add(f"--- App installed: {installer.install_app()}", "step")
        except OSError as exc:
            self.log.add(f"The app could not be installed: {exc}", "warn")
        with self._lock:
            self.state = "done"

    def snapshot(self) -> dict:
        now = time.time()
        with self._lock:
            steps = []
            for key, label, weight in self.steps:
                step = self._steps[key]
                seconds = step["seconds"]
                if step["status"] == "active" and step["started"]:
                    seconds = now - step["started"]
                steps.append({
                    "id": key,
                    "label": label,
                    "weight": weight,
                    "status": step["status"],
                    "progress": step["progress"],
                    "seconds": None if seconds is None else round(seconds, 1),
                })
            return {
                "state": self.state,
                "reason": self.reason,
                "error": self.error,
                "fresh": self.fresh,
                "checks": self.checks if self.state == "needed" else [],
                "steps": steps if self.state in ("running", "failed") else [],
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "location": self.default_location(),
                "platform": self.platform,
                "min_free_gb": self.min_free_gb,
            }

    def _mark(self, key: str, status: str) -> None:
        now = time.time()
        with self._lock:
            step = self._steps.get(key)
            if step is None:
                return
            if status == "active":
                step.update(status="active", started=now, seconds=None)
                return
            if step["started"]:
                step["seconds"] = now - step["started"]
            step["status"] = status
            if status == "done" and step["progress"]:
                step["progress"] = [step["progress"][1], step["progress"][1]]

    def _set_progress(self, key: str, done: int, total: int) -> None:
        with self._lock:
            if key in self._steps:
                self._steps[key]["progress"] = [int(done), int(total)]

    # ---- run -------------------------------------------------------------------

    def start(self, location: str = "") -> str:
        """Returns an error message, or '' when the setup started."""
        if self.config.mock:
            return "Mock mode does not run setup."
        blocked = [check for check in self.prerequisites() if check["blocking"] and not check["ok"]]
        if blocked:
            return "; ".join(f"{check['label']}: {check['detail']}" for check in blocked)
        location, error = self.resolve_location(location)
        if not error and self.config.weights in qwen4.PROFILES:
            error = self.disk_check_for_weights(self.config.weights, Path(location))
        if error:
            return error
        with self._lock:
            if self.state == "running":
                return "The setup is already running."
            self.state = "running"
            self.error = ""
            self.started_at = time.time()
            self.finished_at = None
            self._cancelled = False
            for step in self._steps.values():
                step.update(status="pending", progress=None, started=None, seconds=None)
        threading.Thread(target=self._run, args=(location,), name="setup", daemon=True).start()
        return ""

    def resolve_location(self, location: str, weights: str | None = None) -> tuple[str, str]:
        """(folder to use, error message). An existing installation stays where it is."""
        minimum = 2 if (weights or self.config.weights) in qwen4.PROFILES else MIN_FREE_GB
        already = self.installed() is not None
        if already and self.config.prefix:
            return self.config.prefix, ""
        location = (location or "").strip() or self.default_location()
        if self.platform == "windows":
            path = Path(location)
            if len(location) < 4 or location[1:3] != ":\\" or not path.is_absolute():
                return location, "The folder must be a full Windows path, for example D:\\QwenStation-q27."
            if not is_local_drive(path.anchor):
                return location, f"{path.anchor} is not a built-in drive. Choose a local SSD."
            try:
                free_gb = shutil.disk_usage(path.anchor).free / 2 ** 30
            except OSError:
                return location, f"The drive {path.anchor} is not reachable."
            if free_gb < minimum:
                return location, (f"Only {free_gb:.0f} GB free on {path.anchor}. The setup needs about "
                                  f"{minimum} GB. Choose another drive.")
            return str(path), ""

        location = os.path.expanduser(location)
        path = Path(location)
        if not path.is_absolute():
            return location, "The folder must be a full path, for example /data/qwen-station-q27."
        existing = next((parent for parent in (path, *path.parents) if parent.exists()), Path("/"))
        if not os.access(existing, os.W_OK):
            return location, f"No write access to {existing}. Choose a folder in your home directory or on a data disk."
        try:
            free_gb = shutil.disk_usage(existing).free / 2 ** 30
        except OSError:
            return location, f"{existing} is not reachable."
        if free_gb < minimum:
            return location, (f"Only {free_gb:.0f} GB free in {existing}. The setup needs about "
                              f"{minimum} GB. Choose another folder.")
        return str(path), ""

    def cancel(self) -> None:
        with self._lock:
            if self.state != "running":
                return
            self._cancelled = True

    def _is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def _fail(self, key: str, message: str) -> None:
        self._mark(key, "failed")
        self.log.add(f"Setup failed: {message}", "error")
        with self._lock:
            self.error = message
            self.finished_at = time.time()
            self.state = "failed"

    def _run(self, location: str) -> None:
        try:
            self._run_steps(location)
        except InterruptedError:
            with self._lock:
                active = next((k for k, s in self._steps.items() if s["status"] == "active"), "verify")
            self._fail(active, "The setup was cancelled. Next time it continues where it stopped.")
        except Exception as exc:
            with self._lock:
                active = next((k for k, s in self._steps.items() if s["status"] == "active"), "verify")
            self._fail(active, f"Unexpected error: {exc}")

    def _prepare_engine(self, prefix: Path) -> None:
        if self.config.weights in qwen4.PROFILES:
            qwen4.install_runtime(prefix, lambda n, total: self._set_progress("engine", n, total),
                                  self._is_cancelled, self.log.add)
            if self.config.weights == basalt.KEY:
                self.log.add("Preparing bundled Basalt runtime")
                basalt.install(prefix, qwen4.bundles(), self._is_cancelled)
            self._mark("engine", "done")
            return
        engine_dir = prefix / "engine"
        engine_dir.mkdir(parents=True, exist_ok=True)
        # Copy helper scripts (q27_runner.py, engine.env).
        bundled_engine = resource_path("engine")
        for name in ("q27_runner.py", "engine.env"):
            src = bundled_engine / name
            if src.is_file():
                data = src.read_bytes().replace(b"\r\n", b"\n")
                (engine_dir / name).write_bytes(data)

        if self.platform == "windows":
            q27_dir = engine_dir / "q27"
            marker = q27_dir / ".engine_version"
            current = marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""
            if current == bundled_engine_version() and q27_engine.q27_library_path(q27_dir).is_file():
                self._mark("engine", "skipped")
                return
            bundled_zip = bundled_engine / Q27_WIN_ARCHIVE
            if not bundled_zip.is_file():
                # Development fallback: fetch the pinned archive from GitHub and verify SHA256.
                bundled_zip = engine_dir / Q27_WIN_ARCHIVE
                if not bundled_zip.is_file() or _sha256_file(bundled_zip) != Q27_WIN_SHA256:
                    self.log.add(f"Downloading {Q27_WIN_URL} ...")
                    part = bundled_zip.with_name(bundled_zip.name + ".part")
                    with urllib.request.urlopen(Q27_WIN_URL, timeout=120) as resp, part.open("wb") as out:
                        total = int(resp.headers.get("Content-Length") or 0)
                        done = 0
                        while chunk := resp.read(1 << 20):
                            if self._is_cancelled():
                                raise InterruptedError("Cancelled")
                            out.write(chunk)
                            done += len(chunk)
                            if total:
                                self._set_progress("engine", done, total)
                    actual = _sha256_file(part)
                    if actual != Q27_WIN_SHA256:
                        part.unlink(missing_ok=True)
                        raise RuntimeError(f"q27 archive SHA256 mismatch: expected {Q27_WIN_SHA256[:12]}, got {actual[:12]}")
                    os.replace(part, bundled_zip)
            self.log.add(f"Unpacking q27 {Q27_VERSION} into {q27_dir} ...")
            _extract_windows_q27(bundled_zip, q27_dir, cancelled=self._is_cancelled)
            self._mark("engine", "done")
            return

        # Linux: q27 runtime is bundled inside the AppImage / installed app (or QWEN_STATION_Q27_DIR).
        runtime = q27_engine.find_q27_runtime(prefix, bundled_root=installer.installed_app_root())
        if runtime is None:
            raise RuntimeError(
                "Bundled Linux q27 runtime not found. Run from the Qwen Station q27 AppImage or set QWEN_STATION_Q27_DIR."
            )
        self.log.add(f"Using native Linux q27 runtime: {runtime}")
        self._mark("engine", "done")

    def _prepare_target(self, prefix: Path) -> None:
        profile_key = self.config.weights
        profile = WEIGHT_PROFILES[profile_key]
        target = self._models_root(prefix) / profile["dir"]
        if (qwen4.weights_ready(target, profile_key) if profile_key in qwen4.PROFILES else
                q27_engine.is_checkpoint_complete(target)):
            self.log.add(f"Model already present: {target}")
            self._mark("target", "skipped")
            return
        existing = q27_engine.find_existing_checkpoint(profile_key)
        if existing is not None and existing.resolve() != target.resolve():
            action = "Linking" if os.name != "nt" else "Copying"
            self.log.add(f"{action} existing local {profile['label']} weights from {existing} -> {target}")
            q27_engine.import_local_checkpoint(
                existing,
                target,
                progress=lambda done, total: self._set_progress("target", done, total),
                cancelled=self._is_cancelled,
            )
            self._mark("target", "done")
            return
        self.log.add(f"Downloading {profile['label']} ({profile['repo']}@{profile['rev'][:10]})...")
        q27_engine.download_repo(
            profile["repo"],
            profile["rev"],
            target,
            include=profile.get("files"),
            progress=lambda done, total: self._set_progress("target", done, total),
            log=lambda msg: self.log.add(msg),
            cancelled=self._is_cancelled,
        )
        self._mark("target", "done")

    def _prepare_drafter(self, prefix: Path) -> None:
        if self.config.weights in qwen4.PROFILES:
            self._mark("drafter", "skipped")  # MTP is part of the GGUF file set.
            return
        spec_key = self.config.spec
        profile = SPEC_PROFILES.get(spec_key)
        if not profile or not profile["dir"]:
            self._mark("drafter", "skipped")
            return
        target = self._models_root(prefix) / profile["dir"]
        if q27_engine.is_checkpoint_complete(target):
            self.log.add(f"Drafter already present: {target}")
            self._mark("drafter", "skipped")
            return
        self.log.add(f"Downloading {profile['label']} ({profile['repo']}@{profile['rev'][:10]})...")
        q27_engine.download_repo(
            profile["repo"],
            profile["rev"],
            target,
            progress=lambda done, total: self._set_progress("drafter", done, total),
            log=lambda msg: self.log.add(msg),
            cancelled=self._is_cancelled,
        )
        self._mark("drafter", "done")

    def _run_steps(self, location: str) -> None:
        config = self.config
        prefix = Path(location)
        prefix.mkdir(parents=True, exist_ok=True)
        config.prefix = location
        config.engine_location = location
        # Persist location early so an interrupted setup resumes cleanly in the same folder.
        settings_file = Path(config.config_path) if config.config_path else None
        save_settings({"mode": "native", "prefix": location, "engine_location": location}, settings_file)
        self.log.add(f"=== Setup ({config.engine_label}): folder {location}", "step")

        if self.platform == "windows":
            self._mark("app", "active")
            if installer.install_needed():
                try:
                    self.log.add(f"App installed: {installer.install_app()}")
                except OSError as exc:
                    return self._fail("app", f"The app could not be installed: {exc}")
                self._mark("app", "done")
            else:
                self._mark("app", "skipped")

        self._mark("engine", "active")
        self._prepare_engine(prefix)

        self._mark("target", "active")
        self._prepare_target(prefix)

        self._mark("drafter", "active")
        self._prepare_drafter(prefix)

        self._mark("verify", "active")
        runtime = (qwen4.executable(prefix) if config.weights in qwen4.PROFILES else
                   q27_engine.find_q27_runtime(prefix, bundled_root=installer.installed_app_root()))
        if config.weights == basalt.KEY:
            runtime = basalt.binary(basalt.runtime(prefix))
        if runtime is None or not runtime.exists():
            return self._fail("verify", "Engine runtime files are missing after extraction.")
        if not self._models_ready(prefix):
            return self._fail("verify", "Model or drafter weights are incomplete after download.")
        installed_info = {
            "engine": config.engine_label if config.weights in qwen4.PROFILES else bundled_engine_version(),
            "q27_version": None if config.weights in qwen4.PROFILES else Q27_VERSION,
            "platform": self.platform,
            "weights": config.weights,
            "spec": config.effective_spec,
            "runtime": str(runtime),
            "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if config.weights in qwen4.PROFILES:
            previous = self.installed() or {}
            installed_info["q27_engine"] = previous.get("q27_engine", previous.get("engine"))
        (prefix / "installed.json").write_text(
            json.dumps(installed_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        self._mark("verify", "done")

        self.log.add("=== Setup complete", "step")
        with self._lock:
            self.fresh = True
            self.finished_at = time.time()
            self.state = "done"
        self.on_done()


def make_setup(config: Config, log) -> Q27Setup:
    return Q27Setup(config, log)


def uninstall_message(config: Config) -> str:
    folder = config.prefix or config.engine_location or suggest_location()
    if os.name != "nt":
        return ("Qwen Station q27 is removed: the launcher, the menu entry and the app files. "
                f"Model data stays in {folder}.")
    return ("Qwen Station q27 is removed when you close this message. The engine and the models are kept.\n\n"
            f"The installation folder is {folder}.")
