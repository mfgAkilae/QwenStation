"""Starts, watches and stops the native q27 server (Windows & Linux)."""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

from . import basalt, clients, gpu, installer, q27_engine, qwen4
from .config import (ANY_HOST, KEY_FILE, LOCAL_HOST, MODEL_ID, PRESETS, SUBAGENT_MODEL_ID, Config, app_dir, data_dir,
                     resource_path)
from .q27_engine import Q27_VERSION, SPEC_PROFILES, WEIGHT_PROFILES

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
IS_WINDOWS = os.name == "nt"
READY_MARKERS = ("[api] engine ready:", "Application startup complete.")
LAN_SCRIPT = "setup-qwen-lan.ps1"
LAN_STATE = "setup-qwen-lan.state.json"
VRAM_TOLERANCE_MIB = 2048  # only used when fit_context is off

# Measured on RTX 5090 (q27 v0.8.1):
# - Standard NVFP4 weights (15.05 GiB) + sequence state (0.69 GiB) + activations (1.38 GiB) + CUDA margin ~= 17.5 GiB
# - gdnfp4 weights (16.2 GiB) + state + activations + margin ~= 18.8 GiB
# - AEON Mixed FP8+NVFP4 weights (18.87 GiB) + state + activations + margin ~= 21.4 GiB
# - Vision tower streams from pinned host RAM (VISION=host), costing 0.0 GiB VRAM.
# - KV cache capacity: ~58,000 tokens/GiB in NVFP4, ~33,000 tokens/GiB in FP8.
FIT_RESERVE_GIB = {key: float(info.get("reserve_gib", 17.5)) for key, info in WEIGHT_PROFILES.items()}
KV_CALIBRATION = {"nvfp4": (0.8, 58000), "fp8": (0.8, 33000)}
KV_MARGIN = 1.04
MIN_FIT_CONTEXT = 32768
# Main session first: subagents get at least this much context by default (auto mode). Where less fits beside a main
# session of the full context, they still get it and pause while the main session needs the room.
MIN_SUBAGENT_CONTEXT = 65536
PARK_GIB = 0.2  # measured q27 sequence state slot: 189.9 MiB (~11K NVFP4 / ~6.6K FP8 tokens)
KV_RESERVE_TOKENS = 4096
WDDM_MARGIN_GIB = 0.6
AUTO_BUDGET_CAP_GIB = 30.3
FIT_STEP = 32768


def kv_pool_bytes(context: int, kv_cache: str = "nvfp4") -> int:
    fixed, per_gib = KV_CALIBRATION[kv_cache]
    return int((fixed + context / per_gib) * KV_MARGIN * 2 ** 30)


def estimated_kv_pool_bytes(free_mib: float, total_mib: float, reserve_gib: float) -> int:
    """Estimated VRAM bytes q27 allocates to its shared KV pool (matches q27 launch.py auto_budget)."""
    free_gib = free_mib / 1024
    used_gib = max(0.0, (total_mib - free_mib) / 1024)
    budget_gib = max(0.0, min(free_gib - WDDM_MARGIN_GIB, AUTO_BUDGET_CAP_GIB - used_gib))
    return max(0, int((budget_gib - reserve_gib) * 2 ** 30))


def subagent_context(
    kv_bytes: int,
    context: int,
    kv_cache: str = "nvfp4",
    custom: int = 0,
) -> tuple[int, bool]:
    """Main session first: the context of the subagent model, and whether it fits beside a full main session."""
    per_gib = KV_CALIBRATION[kv_cache][1]
    pool_tokens = (kv_bytes / 2 ** 30) * per_gib
    left = pool_tokens - context - PARK_GIB * per_gib - KV_RESERVE_TOKENS
    available = max(0, int(left)) // 1024 * 1024
    if custom > 0:
        chosen = min(context, custom)
        return chosen, available >= chosen
    return min(context, max(MIN_SUBAGENT_CONTEXT, available)), available >= MIN_SUBAGENT_CONTEXT


def fit_context(
    free_mib: float,
    max_context: int,
    reserve_gib: float = FIT_RESERVE_GIB["gittensor"],
    kv_cache: str = "nvfp4",
) -> tuple[int, int] | None:
    """Largest context (and estimated KV pool bytes) that fits in free VRAM, or None if too little is free."""
    room = free_mib / 1024 - reserve_gib
    fixed, per_gib = KV_CALIBRATION[kv_cache]
    tokens = (room / KV_MARGIN - fixed) * per_gib
    context = min(max_context, int(tokens) // FIT_STEP * FIT_STEP)
    if context < MIN_FIT_CONTEXT:
        return None
    return context, kv_pool_bytes(context, kv_cache)


# The dashboard polls these once a second; without the filter they bury the log.
_POLL_NOISE = re.compile(r'"GET /(?:metrics|health|ping|ui/state) HTTP')
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_PREFIX = re.compile(r"^\[(?:api|q27|sched)\]\s*")

# key, label, log marker that opens the phase, typical seconds
PHASES = (
    ("prepare", "Prepare runtime", None, 1),
    ("boot", "Start API server", re.compile(r"\[api\] serving |=== Starting the mock server|llama_server: initializing"), 2),
    ("weights", "Load model & draft weights", re.compile(r"\[q27\] memory budget:|Loading model from scratch|load_model: loading model"), 12),
    ("kv", "Allocate KV cache & CUDA graphs", re.compile(r"\[q27\] loaded .* of weights|\[q27\] kv pool:|GPU KV cache size|load_model: initializing, n_slots"), 5),
    ("api", "Engine ready", re.compile(r"\[api\] engine ready:|Application startup complete\.|server_run_i: model loaded"), 1),
)
_FACTS = (
    ("kv_tokens", re.compile(r"(?:kv pool: \d+ pages \(|GPU KV cache size: )([\d,]+) tokens"),
     lambda text: int(text.replace(",", ""))),
    ("model_gib", re.compile(r"(?:weights\s+device\s+|Model loading took )([\d.]+) GiB"), float),
    ("max_model_len", re.compile(r"(?:max_tokens |Using max model len |n_ctx_slot = )(\d+)"), int),
    ("free_gib", re.compile(r"(?:free at start |Initial free memory )([\d.]+) GiB"), float),
)
_HINTS = (
    (re.compile(r"out of memory|cudaMalloc|not enough (?:free )?VRAM|budget .* too small", re.I),
     "Not enough free VRAM on the GPU. Close other GPU programs and start again."),
    (re.compile(r"address already in use|WinError 10048", re.I), "The API port is already in use."),
    (re.compile(r"no config\.json|FileNotFoundError", re.I),
     "Model or drafter weights are missing. Run Setup or switch back to an installed weight profile."),
)


def http_get(url: str, timeout: float = 2.0, key: str = "") -> tuple[int, bytes]:
    headers = {"Accept": "*/*", **({"Authorization": f"Bearer {key}"} if key else {})}
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route localhost via a proxy
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _dots(number: int) -> str:
    return f"{number:,}"


def _gib(mib: float) -> str:
    return f"{mib / 1024:.1f}"


def self_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, str(app_dir() / "run-station.py")]


class LogBuffer:
    def __init__(self, size: int = 3000) -> None:
        self._lines: deque[dict] = deque(maxlen=size)
        self._seq = 0
        self._lock = threading.Lock()

    @property
    def seq(self) -> int:
        return self._seq

    def add(self, text: str, level: str | None = None, progress: bool = False) -> None:
        text = _ANSI.sub("", text).rstrip()
        if not text:
            return
        if level is None:
            if re.search(r"\bERROR\b|Traceback|Error:|Exception", text):
                level = "error"
            elif "WARNING" in text or "[warn]" in text.lower():
                level = "warn"
            elif text.startswith(("===", "---")):
                level = "step"
            else:
                level = "info"
        with self._lock:
            if progress and self._lines and self._lines[-1].get("progress"):
                self._lines.pop()  # a progress bar redraws one line instead of filling the log
            self._seq += 1
            self._lines.append({"seq": self._seq, "t": round(time.time(), 3), "text": text[:2000],
                                "level": level, "progress": progress})

    def since(self, seq: int, limit: int = 400) -> list[dict]:
        with self._lock:
            lines = [line for line in self._lines if line["seq"] > seq]
        return lines[-limit:]

    def errors(self, count: int = 6) -> list[str]:
        with self._lock:
            return [line["text"] for line in self._lines if line["level"] == "error"][-count:]


class Q27Launcher:
    """Native q27 launcher on Windows and Linux (zero WSL, zero Docker)."""

    host_label = "System"
    gpu_index: int | None = None
    card: dict | None = None

    def __init__(self, config: Config) -> None:
        self.config = config

    def prefix_path(self) -> Path:
        return Path(self.config.prefix or self.config.engine_location)

    def models_root(self) -> Path:
        return Path(self.config.model_base) if self.config.model_base else self.prefix_path() / "models"

    def weights_path(self) -> Path:
        return self.models_root() / WEIGHT_PROFILES[self.config.weights]["dir"]

    def draft_path(self) -> Path | None:
        entry = SPEC_PROFILES.get(self.config.spec)
        if not entry or not entry["dir"]:
            return None
        return self.models_root() / entry["dir"]

    def runtime_path(self) -> Path | None:
        return q27_engine.find_q27_runtime(self.prefix_path(), bundled_root=installer.installed_app_root())

    def runner_path(self) -> Path:
        bundled = resource_path("engine") / "q27_runner.py"
        installed = self.prefix_path() / "engine" / "q27_runner.py"
        if bundled.is_file():
            try:
                data = bundled.read_bytes().replace(b"\r\n", b"\n")
                if installed.parent.is_dir():
                    if not installed.is_file() or installed.read_bytes() != data:
                        installed.write_bytes(data)
                    return installed
            except OSError:
                pass
            return bundled
        return installed

    def command(self, preset: dict) -> list[str]:
        if self.config.weights == basalt.KEY:
            return basalt.command(self.config, self.weights_path(), resource_path("engine") / "basalt_runner.py",
                                  (self.card or {}).get("mem_free"))
        if self.config.weights in qwen4.PROFILES:
            return qwen4.command(self.config, self.weights_path(), preset["context"], (self.card or {}).get("mem_free"))
        runtime = self.runtime_path() or (self.prefix_path() / "engine" / "q27")
        python = q27_engine.q27_python_path(runtime, sys.executable)
        args = [
            str(python),
            str(self.runner_path()),
            "--runtime-dir", str(runtime),
        ]
        draft = self.draft_path()
        if draft is not None:
            args.extend(["--draft-dir", str(draft)])
        args.extend([
            "--host", self.config.bind_host,
            "--port", str(self.config.api_port),
            "--max-tokens", str(preset["context"]),
            "--kv-dtype", self.config.kv_cache,
            "--spec", self.config.spec,
            "--weights", str(self.weights_path()),
            "--max-seqs", str(self.config.slots),
        ])
        if self.config.extra_args:
            args.extend(shlex.split(self.config.extra_args, posix=os.name != "nt"))
        return args

    def environment(self, preset: dict | None = None) -> dict[str, str]:
        env = dict(os.environ)
        if self.config.weights in qwen4.PROFILES:
            if self.gpu_index is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_index)
            if self.config.weights == basalt.KEY:
                lib = qwen4.executable(self.prefix_path()).parent.resolve()
                path = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
                env[path] = os.pathsep.join(filter(None, (str(lib), env.get(path))))
                env["QWEN_STATION_BASALT_API_KEY"] = self.config.api_key
                return env
            if self.config.api_key:
                env["LLAMA_API_KEY"] = self.config.api_key
            else:
                env.pop("LLAMA_API_KEY", None)
            if os.name != "nt":
                lib = qwen4.executable(self.prefix_path()).parent
                env["LD_LIBRARY_PATH"] = os.pathsep.join([str(lib), *filter(None, [env.get("LD_LIBRARY_PATH")])])
            return env
        env.pop("QWEN_STATION_API_KEY", None)
        env["SERVED_MODEL_NAME"] = MODEL_ID
        env["QWEN_STATION_SUBAGENT_MODEL"] = SUBAGENT_MODEL_ID
        sub_ctx = int(preset.get("subagent_context", 0)) if preset else 0
        if sub_ctx > 0:
            env["QWEN_STATION_MAIN_FIRST"] = "1"
            env["QWEN_STATION_SUBAGENT_CONTEXT"] = str(sub_ctx)
        else:
            env["QWEN_STATION_MAIN_FIRST"] = "0"
            env["QWEN_STATION_SUBAGENT_CONTEXT"] = "0"
        env["VISION"] = "host" if self.config.vision else "off"
        env["MAX_TOKENS_FIT"] = "1" if self.config.fit_context else "0"
        # Two-term NVFP4 activations in decode/verify nearly halve KL to BF16 with 0 prefill cost and ~5% decode cost.
        env["Q27_ACT_A4X2"] = "decode"
        env["PYTHONUNBUFFERED"] = "1"
        if self.config.api_key:
            env["QWEN_STATION_API_KEY"] = self.config.api_key
        if self.gpu_index is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_index)
        runtime = self.runtime_path()
        if runtime is not None and os.name != "nt":
            lib_dir = runtime / "lib"
            if lib_dir.is_dir():
                prev = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev}" if prev else str(lib_dir)
        for pair in self.config.extra_env.split():
            if "=" in pair:
                key, value = pair.split("=", 1)
                env[key] = value
        return env

    def stop(self, process: subprocess.Popen | None, log: LogBuffer) -> None:
        if process is None or process.poll() is not None:
            return
        if os.name == "nt":
            # Kill server.py and its spawned worker.py tree cleanly so VRAM is freed immediately.
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True,
                           creationflags=NO_WINDOW)
        else:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (OSError, AttributeError):
                process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (OSError, AttributeError):
                    process.kill()
            else:
                process.kill()

    def distro_check(self) -> tuple[bool, str]:
        return True, f"{platform.system()} {platform.release()} ({self.config.engine_label})"

    def file_checks(self, preset: dict | None = None) -> list[dict]:
        missing: list[str] = []
        if self.config.weights in qwen4.PROFILES:
            ready = qwen4.runtime_ready(self.prefix_path(), self.config.weights) and qwen4.weights_ready(self.weights_path(), self.config.weights)
            return [{"id": "files", "label": "Installation", "ok": ready, "blocking": True,
                     "detail": str(self.weights_path()) if ready else f"Run setup to prepare {self.config.engine_label} and its model."}]
        if self.runtime_path() is None:
            missing.append("The q27 engine runtime is not set up")
        weights = self.weights_path()
        if not q27_engine.is_checkpoint_complete(weights):
            label = WEIGHT_PROFILES[self.config.weights]["label"]
            missing.append(f"Model weights ({label}) are not installed in {weights}")
        draft = self.draft_path()
        if draft is not None and not q27_engine.is_checkpoint_complete(draft):
            label = SPEC_PROFILES[self.config.spec]["label"]
            missing.append(f"Drafter ({label}) is not installed in {draft}")
        return [{"id": "files", "label": "Installation", "ok": not missing, "blocking": True,
                 "detail": "; ".join(missing) if missing else str(self.prefix_path())}]


class MockLauncher:
    """A scripted fake server for tests and screenshots. No GPU required."""

    host_label = "System"

    def __init__(self, config: Config, speed: float = 1.0) -> None:
        self.config = config
        self.speed = speed

    def command(self, preset: dict) -> list[str]:
        return [*self_command(), "--mock-server", str(self.config.api_port), "--mock-speed", str(self.speed),
                "--mock-context", str(preset["context"])]

    def environment(self, preset: dict | None = None) -> dict[str, str]:
        env = dict(os.environ)
        env["QWEN_STATION_MOCK_MODEL"] = self.config.model_id
        env["QWEN_STATION_MOCK_WEIGHTS"] = self.config.weights
        env.pop("QWEN_STATION_API_KEY", None)
        env["QWEN_STATION_SUBAGENT_MODEL"] = SUBAGENT_MODEL_ID
        sub_ctx = int(preset.get("subagent_context", 0)) if preset else 0
        env["QWEN_STATION_SUBAGENT_CONTEXT"] = str(sub_ctx)
        if self.config.api_key:
            env["QWEN_STATION_API_KEY"] = self.config.api_key
        return env

    def stop(self, process: subprocess.Popen | None, log: LogBuffer) -> None:
        if process is not None and process.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True,
                               creationflags=NO_WINDOW)
            else:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

    def distro_check(self) -> tuple[bool, str]:
        return True, "Mock"

    def file_checks(self, preset: dict | None = None) -> list[dict]:
        return [{"id": "files", "label": "Installation", "ok": True, "blocking": True, "detail": "Mock"}]


class Supervisor:
    def __init__(self, config: Config, launcher=None) -> None:
        self.config = config
        self.launcher = launcher or (MockLauncher(config) if config.mock else Q27Launcher(config))
        self.log = LogBuffer()
        self.state = "idle"
        self.state_since = time.time()
        self.external = False
        self.message = ""
        self.error: dict | None = None
        self.warning = ""
        self.fitted: tuple[int, int | None] | None = None
        self._kv_pool_bytes: int | None = None
        self._external_subagent: int | None = None
        self.preset = config.preset
        self.preflight: list[dict] = []
        self.gpu_processes: list[dict] = []
        self.facts: dict = {}
        self.clients: dict = {}
        self.started_at: float | None = None
        self.ready_at: float | None = None
        self.generation = 0  # increments per start, so pollers can reset their baselines
        self._phase_index = 0
        self._phase_started: list[float | None] = [None] * len(PHASES)
        self._process: subprocess.Popen | None = None
        self._lock = threading.RLock()
        self._op_lock = threading.Lock()
        self._stopping = False
        self._closed = False
        self.before_start = None  # called before the checks of every start: the station applies saved settings

    # ---- state -----------------------------------------------------------------

    def _set_state(self, state: str, message: str = "") -> None:
        with self._lock:
            if state != self.state:
                self.state = state
                self.state_since = time.time()
            self.message = message

    def phases(self) -> list[dict]:
        now = time.time()
        rows = []
        with self._lock:
            for index, (key, label, _, typical) in enumerate(PHASES):
                started = self._phase_started[index]
                following = next((value for value in self._phase_started[index + 1:] if value), None)
                if started is None:
                    status, seconds = ("skipped" if following or self.ready_at else "pending"), None
                elif following or self.ready_at:
                    status, seconds = "done", (following or self.ready_at) - started
                elif self.state == "starting":
                    status, seconds = "active", now - started
                else:
                    status, seconds = "stopped", None
                rows.append({"key": key, "label": label, "status": status, "typical": typical,
                             "seconds": None if seconds is None else round(max(seconds, 0.0), 1)})
        return rows

    def snapshot(self) -> dict:
        with self._lock:
            preset = self.effective_preset()
            return {
                "state": self.state,
                "state_since": round(self.state_since, 3),
                "external": self.external,
                "message": self.message,
                "error": self.error,
                "warning": self.warning if self.state in ("starting", "ready") else "",
                "preset": self.preset,
                "context": preset["context"],
                "max_seqs": self.active_slots,
                "subagent_context": preset.get("subagent_context"),
                "subagent_fits": preset.get("subagent_fits"),
                "preflight": self.preflight,
                "gpu_processes": self.gpu_processes,
                "facts": dict(self.facts),
                "clients": self.clients,
                "started_at": self.started_at,
                "ready_at": self.ready_at,
                "startup_seconds": round(self.ready_at - self.started_at, 1)
                if self.ready_at and self.started_at and not self.external else None,
                "generation": self.generation,
            }

    # ---- preflight ---------------------------------------------------------------

    def probe_api(self, model_id: str | None = None, weights: str | None = None) -> tuple[str, dict | None]:
        """'free', 'ours' (this model already answers) or 'foreign' (something else owns the port)."""
        try:
            status, body = http_get(f"http://{self.config.local_host}:{self.config.api_port}/v1/models", timeout=2.0,
                                    key=self.config.api_key)
        except (OSError, urllib.error.URLError):
            return "free", None
        if status == 200:
            try:
                data = json.loads(body).get("data", [])
            except (ValueError, AttributeError):
                data = []
            cards = [card for card in data if isinstance(card, dict)] if isinstance(data, list) else []
            main_card = next((card for card in cards if card.get("id") == (model_id or self.config.model_id)), None)
            if main_card is not None:
                if (weights or self.config.weights) == basalt.KEY:
                    try:
                        code, raw = http_get(f"http://{self.config.local_host}:{self.config.api_port}/props",
                                             timeout=2, key=self.config.api_key)
                        if code != 200 or not isinstance(json.loads(raw).get("basalt"), dict):
                            return "foreign", None
                    except (OSError, ValueError, AttributeError):
                        return "foreign", None
                sub_card = next((card for card in cards if card.get("id") == SUBAGENT_MODEL_ID), None)
                if sub_card is not None and sub_card.get("max_model_len") != main_card.get("max_model_len"):
                    main_card = dict(main_card, _subagent_max_model_len=sub_card.get("max_model_len"))
                return "ours", main_card
        return "foreign", None

    def run_preflight(self, port_state: str) -> list[dict]:
        serving_qwen4 = port_state == "ours" and self.config.weights in qwen4.PROFILES
        checks = []
        if not serving_qwen4:
            checks.extend(self.launcher.file_checks(PRESETS[self.preset]))
            ok, detail = self.launcher.distro_check()
            checks.append({"id": "system", "label": getattr(self.launcher, "host_label", "System"), "ok": ok,
                           "blocking": True, "detail": detail})
        checks.append({"id": "port", "label": f"Port {self.config.api_port}", "ok": port_state != "foreign",
                       "blocking": True,
                       "detail": "free" if port_state == "free" else
                       ("The model is already running" if port_state == "ours" else "in use by another service")})
        processes: list[dict] = []
        warning = ""
        fitted: tuple[int, int] | None = None
        kv_pool_est: int | None = None
        if not self.config.mock and not serving_qwen4:
            try:
                row = gpu.pick(gpu.query_once(), self.config.gpu_match)
                if row and isinstance(self.launcher, Q27Launcher):
                    self.launcher.gpu_index = row.get("index")
                    self.launcher.card = row
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                row = None
                checks.append({"id": "vram", "label": "Free VRAM", "ok": False, "blocking": False,
                               "detail": f"Cannot read nvidia-smi: {exc}"})
            if row and self.config.weights == basalt.KEY:
                checks.append({"id": "vram", "label": "GPU", "blocking": True, "ok": "5090" in row["name"],
                               "detail": f"{row['name']}, {_gib(row.get('mem_free') or 0)} GiB free. Basalt fits the expert cache and KV pool."})
            elif row and self.config.weights in qwen4.PROFILES:
                free = row.get("mem_free")
                cpu_layers, required = qwen4.expert_placement(self.config, free)
                checks.append({"id": "vram", "label": "Free VRAM", "blocking": False,
                               "ok": free is not None and free >= required,
                               "detail": f"{free or 0} MiB free, at least {required} MiB needed. Experts from {cpu_layers} layers run on CPU."})
            elif row and row.get("mem_total") and row.get("mem_free") is not None:
                preset = PRESETS[self.preset]
                reserve = FIT_RESERVE_GIB.get(self.config.weights, 17.5)
                kv_cache = self.config.kv_cache
                kv_pool_est = estimated_kv_pool_bytes(row["mem_free"], row["mem_total"], reserve)
                need = math.ceil((reserve + kv_pool_bytes(preset["context"], kv_cache) / 2 ** 30) * 1024)
                enough = row["mem_free"] >= need
                if self.config.fit_context:
                    fitted = fit_context(row["mem_free"], preset["context"], reserve, kv_cache)
                reduced = fitted is not None and fitted[0] < preset["context"]
                tight = not enough and not self.config.fit_context and row["mem_free"] >= need - VRAM_TOLERANCE_MIB
                detail = (f"{_gib(row['mem_free'])} GiB free, {_dots(preset['context'])} tokens need about "
                          f"{_gib(need)} GiB")
                if reduced:
                    detail += f"; context reduced to {_dots(fitted[0])} tokens"
                checks.append({"id": "vram", "label": "Free VRAM", "ok": enough or tight or fitted is not None,
                               "warn": tight or reduced, "blocking": False,
                               "free_mib": row["mem_free"], "need_mib": need, "detail": detail})
                if reduced:
                    warning = (f"{_gib(row['mem_free'])} GiB of VRAM is free. For {_dots(preset['context'])} "
                               f"tokens q27 needs about {_gib(need)} GiB free, so the context is fitted to "
                               f"{_dots(fitted[0])} tokens. Close other GPU programs for the full context.")
                elif tight:
                    warning = (f"Only {_gib(row['mem_free'])} GiB of VRAM was free at the start, and q27 needs "
                               f"about {_gib(need)} GiB. Enable automatic context fitting or close other GPU programs.")
                if not enough:
                    processes = gpu.gpu_processes(max_mib=row["mem_total"])
        with self._lock:
            self.preflight = checks
            self.gpu_processes = processes
            self.warning = warning
            self.fitted = fitted
            self._kv_pool_bytes = kv_pool_est
        if warning:
            self.log.add(warning, "warn")
        return checks

    # ---- start -------------------------------------------------------------------

    def start(self, preset: str | None = None, force: bool = False) -> bool:
        """Returns False when a start or stop is already in progress."""
        if preset is not None and preset not in PRESETS:
            raise ValueError(f"Unknown preset: {preset}")
        with self._lock:
            if self.state in ("preflight", "starting", "ready", "stopping"):
                return False
            if preset:
                self.preset = preset
            self.state = "preflight"
            self.state_since = time.time()
            self.message = "Checking requirements"
            self.error = None
            self.external = False
        threading.Thread(target=self._start_worker, args=(force,), name="start", daemon=True).start()
        return True

    def _start_worker(self, force: bool) -> None:
        with self._op_lock:
            try:
                if self.before_start:
                    self.before_start()
                self._start(force)
            except Exception as exc:
                self.log.add(f"Start aborted: {exc!r}", "error")
                self._fail(f"Start aborted: {exc}")

    @property
    def active_slots(self) -> int:
        return self.facts.get("max_seqs", self.config.active_slots) if self.external else self.config.active_slots

    def main_first(self) -> bool:
        """The setting applies: it needs at least 2 concurrent slots."""
        return self.config.main_first and self.config.slots > 1

    def effective_preset(self) -> dict:
        """The preset, with context replaced when fitted to the free VRAM."""
        preset = dict(PRESETS[self.preset])
        if self.config.weights in qwen4.PROFILES:
            configured = self.config.qwen4_tuning.slot_context(self.config.active_slots)
            preset["context"] = self.facts.get("max_model_len", configured) if self.external else configured
            return preset
        preset["kv_bytes"] = kv_pool_bytes(preset["context"], self.config.kv_cache)
        if self.fitted:
            preset["context"] = self.fitted[0]
            if self.fitted[1]:
                preset["kv_bytes"] = self.fitted[1]
        if self.main_first() and not self.external:
            pool_bytes = max(preset["kv_bytes"], self._kv_pool_bytes or 0)
            preset["subagent_context"], preset["subagent_fits"] = subagent_context(
                pool_bytes, preset["context"], self.config.kv_cache, self.config.subagent_context,
            )
        elif self.external and self._external_subagent:
            preset["subagent_context"] = self._external_subagent
        return preset

    def _start(self, force: bool) -> None:
        port_state, card = self.probe_api()
        checks = self.run_preflight(port_state)
        preset = self.effective_preset()
        if port_state == "ours":
            self._adopt(card or {})
            return
        failed = [check for check in checks if not check["ok"]]
        blocking = [check for check in failed if check["blocking"]]
        registers = self.config.register_clients and not self.config.mock
        if registers and not blocking:
            self.refresh_clients(write=True)
        elif registers:
            self.refresh_clients(write=False)
        if blocking or (failed and not force):
            reason = "; ".join(f"{check['label']}: {check['detail']}" for check in (blocking or failed))
            self.log.add(f"Start not possible: {reason}", "error" if blocking else "warn")
            with self._lock:
                self.error = {"title": "Start blocked" if blocking else "Not enough free VRAM",
                              "detail": reason, "forceable": not blocking}
            self._set_state("blocked", reason)
            return
        if not self.config.mock:
            self._prepare_network()
        with self._lock:
            self.generation += 1
            self.facts = {"engine_version": self.config.engine_label}
            self.started_at = time.time()
            self.ready_at = None
            self._phase_index = 0
            self._phase_started = [None] * len(PHASES)
            self._phase_started[0] = self.started_at
            self._stopping = False
        if self._closed:
            self._set_state("stopped", "Stopped")
            return
        command = self.launcher.command(preset)
        if hasattr(self.launcher, "environment"):
            try:
                env = self.launcher.environment(preset)
            except TypeError:
                env = self.launcher.environment()
        else:
            env = dict(os.environ)
        sub_note = (f", main session first, subagents up to {preset['subagent_context']} tokens"
                    if preset.get("subagent_context") else "")
        self.log.add(
            f"=== Start {self.config.engine_label}: context {preset['context']}, "
            f"spec={self.config.effective_spec}, weights={self.config.weights}, "
            f"{self.config.active_slots} slot(s){sub_note}",
            "step",
        )
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
                                       start_new_session=os.name != "nt", env=env)
        except OSError as exc:
            self._fail(f"The start command could not be run: {exc}")
            return
        with self._lock:
            self._process = process
        self._set_state("starting", "Loading the model")
        threading.Thread(target=self._read_output, args=(process,), name="server-log", daemon=True).start()

    def _adopt(self, card: dict) -> None:
        context = card.get("max_model_len")
        slots = None
        external_facts = {}
        if self.config.qwen4_tuning and not self.config.mock:
            try:
                status, body = http_get(f"http://{self.config.local_host}:{self.config.api_port}/props",
                                        timeout=2.0, key=self.config.api_key)
                if status == 200:
                    props = json.loads(body)
                    context = props["default_generation_settings"]["n_ctx"]
                    slots = props["total_slots"]
                    if isinstance(props.get("basalt"), dict):
                        version = str(props["basalt"].get("version") or "")[:64]
                        external_facts["external_engine"] = f"Basalt {version}".strip()
                        external_facts["external_vision"] = bool((props.get("modalities") or {}).get("vision"))
                        status, body = http_get(f"http://{self.config.local_host}:{self.config.api_port}/metrics",
                                                timeout=2.0, key=self.config.api_key)
                        if status == 200:
                            metadata = json.loads(body)
                            engine = metadata.get("engine") if isinstance(metadata, dict) else None
                            engine = engine if isinstance(engine, dict) else {}
                            external_facts["external_kv"] = str(engine.get("kv") or "external").upper()
                            external_facts["external_spec"] = "engine" if int(engine.get("mtp_max") or 0) else "none"
            except (OSError, ValueError, TypeError, KeyError):
                pass
        sub_ctx = card.get("_subagent_max_model_len")
        with self._lock:
            self.generation += 1
            self.external = True
            self.started_at = None
            self.ready_at = time.time()
            self.facts = {"max_model_len": context, "engine_version": self.config.engine_label} if context else {}
            if external_facts:
                self.facts.update(external_facts, engine_version=external_facts["external_engine"])
            if isinstance(slots, int) and slots > 0:
                self.facts["max_seqs"] = slots
            self._external_subagent = int(sub_ctx) if isinstance(sub_ctx, int) and sub_ctx > 0 else None
            for name, values in PRESETS.items():
                if values["context"] == context:
                    self.preset = name
            self.fitted = (context, None) if context and context != PRESETS[self.preset]["context"] else None
        self.log.add("=== The model is already running on this port (started elsewhere). "
                     "Qwen Station only monitors it.", "step")
        if self.config.register_clients and not self.config.mock:
            self.refresh_clients(write=True)
        self._set_state("ready", "Already running, started elsewhere")

    def refresh_clients(self, write: bool) -> None:
        preset = self.effective_preset()
        variant = "" if self.config.weights == "gittensor" else WEIGHT_PROFILES.get(self.config.weights, {}).get("short", self.config.weights)
        result = clients.register_all(self.config.api_base_url, preset["context"], self.active_slots,
                                      dry_run=not write, variant=variant,
                                      api_key=self.config.api_key, key_file=data_dir() / KEY_FILE,
                                      vision=self.facts.get("external_vision", self.config.vision) if self.external else self.config.vision,
                                      agents=self.config.agents,
                                      kv_cache=self.config.kv_cache, spec=self.config.effective_spec, model_id=self.config.model_id,
                                      subagent=preset.get("subagent_context", 0))
        for entry in result.values():
            if entry.get("changed"):
                self.log.add(f"--- {entry['client']}: model {entry['model']} {entry['detail']} ({entry['path']})", "step")
            elif entry["status"] == "error":
                self.log.add(f"{entry['client']} registration failed: {entry['detail']}", "warn")
        with self._lock:
            self.clients = result

    def _prepare_network(self) -> None:
        """Before the server starts: open the Windows firewall for the chosen address, or take an earlier rule back."""
        config = self.config
        where = "all network interfaces" if config.bind_host == ANY_HOST else config.bind_host
        guard = ("Clients need the API key." if config.api_key
                 else "The API has no key: anyone who reaches it can use the model.")
        if not IS_WINDOWS:
            if config.shared:
                self.log.add(f"--- Network: the API listens on {where}, port {config.api_port}. {guard} "
                             "Opening the port in your firewall is up to you.", "step")
            return
        try:
            script = self._lan_script()
            state = Path(script).parent / "logs" / LAN_STATE
            if not config.shared:
                if state.is_file():
                    self.log.add("--- Network: the API is for this computer only again. Windows asks for "
                                 "administrator rights (UAC) to remove the firewall rule.", "step")
                    self._run_lan_script(script, ["-Remove"], elevated=True)
                    self.log.add("--- Network: firewall rule removed.", "step")
                return
            target = ["-ListenAddress", config.bind_host, "-Port8000", str(config.api_port)]
            if self._run_lan_script(script, ["-Check", *target], elevated=False) == 0:
                self.log.add(f"--- Network: the firewall is open for {where}, port {config.api_port}.", "step")
                return
            self.log.add(f"--- Network: sharing the API on {where}, port {config.api_port}. Windows asks for "
                         "administrator rights (UAC) once, for the firewall rule.", "step")
            self._run_lan_script(script, target, elevated=True)
            self.log.add(f"--- Network: the firewall rule is set up. {guard}", "step")
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            self.log.add(f"The firewall rule was not set up ({exc}). The model starts anyway; other devices may "
                         "not get through.", "warn")

    def _lan_script(self) -> str:
        source = resource_path(LAN_SCRIPT)
        target = data_dir() / LAN_SCRIPT
        if not target.is_file() or target.read_bytes() != source.read_bytes():
            shutil.copyfile(source, target)
        (data_dir() / "logs").mkdir(exist_ok=True)
        return str(target)

    def _run_lan_script(self, script: str, arguments: list[str], elevated: bool) -> int:
        base = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass"]
        if not elevated:
            return subprocess.run([*base, "-File", script, *arguments], capture_output=True, timeout=120,
                                  creationflags=NO_WINDOW).returncode
        quoted = " ".join('"' + part.replace("'", "''") + '"' for part in ("-NoProfile", "-ExecutionPolicy",
                                                                           "Bypass", "-File", script, *arguments))
        elevate = ("try { $p = Start-Process -FilePath powershell.exe -Verb RunAs -WindowStyle Hidden "
                   f"-ArgumentList '{quoted}' -Wait -PassThru; exit $p.ExitCode }} catch {{ exit 1223 }}")
        code = subprocess.run([*base, "-Command", elevate], capture_output=True, timeout=300,
                              creationflags=NO_WINDOW).returncode
        if code == 1223:
            raise RuntimeError("the administrator prompt was declined")
        if code != 0:
            raise RuntimeError(f"exit code {code}")
        return code

    # ---- output ------------------------------------------------------------------

    def _read_output(self, process: subprocess.Popen) -> None:
        assert process.stdout is not None
        descriptor = process.stdout.fileno()
        pending = b""
        while True:
            try:
                chunk = os.read(descriptor, 65536)
            except OSError:
                break
            if not chunk:
                break
            pending += chunk
            while True:
                positions = [position for position in (pending.find(b"\n"), pending.find(b"\r")) if position >= 0]
                if not positions:
                    break
                cut = min(positions)
                is_progress = pending[cut:cut + 1] == b"\r" and pending[cut:cut + 2] != b"\r\n"
                raw, pending = pending[:cut], pending[cut + (2 if pending[cut:cut + 2] == b"\r\n" else 1):]
                self._handle_line(raw, is_progress)
        if pending:
            self._handle_line(pending, False)
        code = process.wait()
        process.stdout.close()
        self._process_ended(process, code)

    def _handle_line(self, raw: bytes, progress: bool) -> None:
        text = raw.decode("utf-8", errors="replace").replace("\x00", "")
        if not text.strip() or _POLL_NOISE.search(text):
            return
        self.log.add(text, progress=progress)
        now = time.time()
        with self._lock:
            for index in range(self._phase_index + 1, len(PHASES)):
                marker = PHASES[index][2]
                if marker is not None and marker.search(text):
                    self._phase_index = index
                    self._phase_started[index] = now
                    break
            for key, pattern, convert in _FACTS:
                match = pattern.search(text)
                if match:
                    try:
                        self.facts[key] = convert(match.group(1))
                    except ValueError:
                        pass
        if self.config.weights != basalt.KEY and any(marker in text for marker in READY_MARKERS):
            threading.Thread(target=self._ready_when_reachable, name="ready", daemon=True).start()

    def _ready_when_reachable(self, patience: float = 10.0) -> None:
        url = f"http://{self.config.local_host}:{self.config.api_port}/health"
        deadline = time.time() + patience
        while time.time() < deadline and self.state == "starting":
            try:
                if http_get(url, timeout=1.0, key=self.config.api_key)[0] == 200:
                    break
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.2)
        self.mark_ready()

    def mark_ready(self) -> None:
        with self._lock:
            if self.state != "starting":
                return
            self.ready_at = time.time()
        self.log.add(f"=== Ready after {self.ready_at - (self.started_at or self.ready_at):.1f} s. "
                     f"API: {self.config.api_base_url}", "step")
        self._set_state("ready", "Ready")

    def _process_ended(self, process: subprocess.Popen, code: int) -> None:
        with self._lock:
            if self._process is process:
                self._process = None
            stopping = self._stopping
            was_ready = self.state == "ready"
        if stopping:
            self._set_state("stopped", "Stopped")
            return
        errors = self.log.errors()
        detail = _PREFIX.sub("", errors[-1]) if errors else f"The server process ended with exit code {code}."
        hint = next((text for pattern, text in _HINTS if any(pattern.search(line) for line in errors[-6:])), None)
        title = "The server crashed" if was_ready else "The start failed"
        self._fail(hint or detail, title=title, detail=detail if hint else None, code=code)

    def _fail(self, message: str, title: str = "The start failed",
              detail: str | None = None, code: int | None = None) -> None:
        with self._lock:
            self.error = {"title": title, "detail": message, "raw": detail, "code": code, "forceable": False}
        self._set_state("failed", message)

    # ---- stop --------------------------------------------------------------------

    def stop(self) -> bool:
        with self._lock:
            if self.state not in ("starting", "ready"):
                return False
            self._stopping = True
            process = self._process
            self.state = "stopping"
            self.state_since = time.time()
            self.message = "Stopping the model"
        self.log.add("=== Stopping the server", "step")
        with self._op_lock:
            self.launcher.stop(process, self.log)
            if process is None:
                self._set_state("stopped", "Stopped")
            else:
                deadline = time.time() + 20
                while self.state == "stopping" and time.time() < deadline:
                    time.sleep(0.1)
                if self.state == "stopping":
                    self._set_state("stopped", "Stopped")
        with self._lock:
            self.external = False
            self.ready_at = None
        return True

    def external_gone(self) -> None:
        with self._lock:
            self.external = False
            self.ready_at = None
        self._set_state("stopped", "The server started elsewhere has stopped")

    def shutdown(self) -> None:
        """Stop for good. Waits for a start that is still in its checks, so its server cannot outlive us."""
        self._closed = True
        with self._op_lock:
            pass
        if self.owns_server():
            self.stop()

    def owns_server(self) -> bool:
        with self._lock:
            return self.state in ("starting", "ready", "stopping") and not self.external
