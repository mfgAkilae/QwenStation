"""Settings, presets and path handling for Qwen Station (native q27 engine)."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import basalt, qwen4
from .q27_engine import DEFAULT_SPEC, DEFAULT_WEIGHTS, Q27_VERSION, SPEC_PROFILES, WEIGHT_PROFILES

MODEL_ID = "qwen38-gittensor-dflash"
# The same loaded model under a second name, for subagents. With "main session first" their requests yield to the main
# session and use their own context window; without, the alias works like the main model. Costs zero extra VRAM.
SUBAGENT_MODEL_ID = MODEL_ID + "-subagent"
MODEL_TITLE = "Qwen3.8 27B"
KV_CACHE_TYPES = {"nvfp4": "NVFP4", "fp8": "FP8"}
DEFAULT_KV_CACHE = "nvfp4"
MIN_SUBAGENT_CONTEXT_LIMIT = 32768
MAX_SUBAGENT_CONTEXT_LIMIT = 262144


def model_subtitle(
    kv_cache: str = DEFAULT_KV_CACHE,
    spec: str = DEFAULT_SPEC,
    weights: str = DEFAULT_WEIGHTS,
    qwen4_profile: str = "coding",
) -> str:
    if weights == basalt.KEY:
        return f"Basalt NVFP4, elastic GPU KV, {'MTP' if spec != 'none' else 'no spec'}"
    if weights in qwen4.PROFILES:
        tuning = qwen4.PROFILES[weights]["modes"][qwen4_profile]
        spec_label = "MTP" if tuning.draft_tokens and spec != "none" else "no spec"
        return f"{qwen4.PROFILES[weights]['quant']}, {qwen4_profile}, {tuning.kv_label} KV, {spec_label} ({qwen4.ENGINE})"
    kv = KV_CACHE_TYPES.get(kv_cache, kv_cache)
    spec_label = {"dspine": "DSpine", "dflash2": "DFlash2", "none": "no spec"}.get(spec, spec)
    weight_label = WEIGHT_PROFILES.get(weights, {}).get("short", "NVFP4")
    return f"{weight_label}, {kv} KV, {spec_label} (q27 {Q27_VERSION})"


MODEL_SUBTITLE = model_subtitle()
CONFIG_NAME = "qwen-station.json"
IS_WINDOWS = os.name == "nt"
OUTPUT_LIMIT = 32768
MAX_SLOTS = 8  # q27 supports 1..8 batched lanes
# The coding agents the model can be entered in, in the order the settings show them (labels in clients.py).
AGENT_IDS = ("t3code", "opencode", "pi", "deepseek", "copilot")
LOCAL_HOST = "127.0.0.1"  # the API answers this machine only
ANY_HOST = "0.0.0.0"      # the API listens on every network interface
API_KEY_PATTERN = re.compile(r"[A-Za-z0-9._~+/=-]{8,128}")  # what fits into an Authorization header as it is
KEY_FILE = "api-key"  # the key again, alone in a file of the data folder: OpenCode reads it from there

# "context" includes the generated output.
PRESETS = {
    "262k": {
        "label": "262K",
        "context": 262144,
        "note": "Default: full 262K context (fits comfortably in ~22 GiB free VRAM with NVFP4 KV)",
    },
    "196k": {
        "label": "196K",
        "context": 196608,
        "note": "Extra VRAM headroom while keeping ~200K context",
    },
    "131k": {
        "label": "131K",
        "context": 131072,
        "note": "More VRAM headroom for other GPU apps or high concurrency",
    },
}


@dataclass
class Config:
    mode: str = "native"  # native on both Windows and Linux (no WSL, no Docker)
    prefix: str = ""  # install folder holding engine/ and models/
    engine_location: str = ""  # persisted alias for prefix
    preset: str = "262k"
    weights: str = DEFAULT_WEIGHTS  # "gittensor" | "gdnfp4"
    qwen4_profile: str = "coding"
    basalt_memory: str = "auto"
    spec: str = DEFAULT_SPEC  # "dspine" | "dflash2" | "none"
    lan: bool = False  # older switch: the same as api_host "0.0.0.0"
    api_host: str = ""  # where the API listens: 127.0.0.1, 0.0.0.0 or one address of this machine. Empty: by `lan`
    api_key: str = ""  # clients must send it as "Authorization: Bearer <key>". Empty: the API is open
    api_port: int = 8000
    station_port: int = 8010
    autostart: bool = True
    check_updates: bool = True
    close_action: str = "stop"  # "stop": closing the window stops the model. "keep": only "Quit" does.
    gpu_match: str = "5090"
    register_clients: bool = True  # off: no agent config is touched at all (--no-register-clients)
    agents: list = field(default_factory=list)  # where the model is entered; only adds. None by default
    open_window: bool = True
    fit_context: bool = True  # let q27 shrink max context automatically when VRAM is tight (MAX_TOKENS_FIT=1)
    vision: bool = True  # host-streamed vision tower (VISION=host: 0 VRAM cost, ~1 GB host RAM)
    slots: int = 1  # requests the server works on at the same time (1..8)
    main_first: bool = False  # with slots > 1: main session keeps full context and goes first; subagents use SUBAGENT_MODEL_ID
    subagent_context: int = 0  # 0 = auto (room left beside main session); else explicit token limit for subagents
    kv_cache: str = DEFAULT_KV_CACHE  # "nvfp4" or "fp8"
    extra_args: str = ""  # appended to the q27 server command line, for experiments
    model_base: str = ""  # optional folder holding model directories; empty: <prefix>/models
    extra_env: str = ""  # "KEY=VALUE KEY2=VALUE2" for the q27 server, for experiments
    mock: bool = False
    config_path: str = ""
    agents_unset: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def model_id(self) -> str:
        return qwen4.PROFILES[self.weights]["model_id"] if self.weights in qwen4.PROFILES else MODEL_ID

    @property
    def engine_label(self) -> str:
        if self.weights == basalt.KEY:
            return basalt.ENGINE
        return qwen4.ENGINE if self.weights in qwen4.PROFILES else f"q27 {Q27_VERSION}"

    @property
    def qwen4_tuning(self) -> qwen4.Tuning | None:
        if self.weights in qwen4.PROFILES:
            return qwen4.PROFILES[self.weights]["modes"][self.qwen4_profile]
        return None

    @property
    def active_slots(self) -> int:
        tuning = self.qwen4_tuning
        return min(tuning.max_slots, self.slots) if tuning else self.slots

    @property
    def effective_spec(self) -> str:
        tuning = self.qwen4_tuning
        if tuning:
            return "mtp" if tuning.draft_tokens and self.spec != "none" else "none"
        return self.spec

    @property
    def bind_host(self) -> str:
        """The address the API listens on."""
        return self.api_host or (ANY_HOST if self.lan else LOCAL_HOST)

    @property
    def shared(self) -> bool:
        """True when other devices can reach the API."""
        return self.bind_host != LOCAL_HOST

    @property
    def local_host(self) -> str:
        """The address this machine itself reaches the API at."""
        host = self.bind_host
        return host if not self.mock and host != ANY_HOST else LOCAL_HOST

    @property
    def api_base_url(self) -> str:
        return f"http://{self.local_host}:{self.api_port}/v1"

    def validate(self) -> None:
        if self.preset not in PRESETS:
            raise ValueError(f"Unknown preset: {self.preset}")
        if self.mode != "native":
            raise ValueError("mode must be 'native'")
        if self.weights not in WEIGHT_PROFILES:
            raise ValueError(f"weights must be one of: {', '.join(WEIGHT_PROFILES)}")
        if self.basalt_memory not in basalt.MEMORY_MODES:
            raise ValueError("basalt_memory must be auto, ram or ssd")
        if self.qwen4_profile not in qwen4.MODES:
            raise ValueError(f"qwen4_profile must be one of: {', '.join(qwen4.MODES)}")
        if self.spec not in SPEC_PROFILES:
            raise ValueError(f"spec must be one of: {', '.join(SPEC_PROFILES)}")
        if isinstance(self.slots, bool) or not 1 <= self.slots <= MAX_SLOTS:
            raise ValueError(f"slots must be a number from 1 to {MAX_SLOTS}")
        if not isinstance(self.main_first, bool):
            raise ValueError("main_first must be true or false")
        if isinstance(self.subagent_context, bool) or not isinstance(self.subagent_context, int) \
                or (self.subagent_context != 0
                    and not MIN_SUBAGENT_CONTEXT_LIMIT <= self.subagent_context <= MAX_SUBAGENT_CONTEXT_LIMIT):
            raise ValueError(f"subagent_context must be 0 (auto) or between {MIN_SUBAGENT_CONTEXT_LIMIT} and {MAX_SUBAGENT_CONTEXT_LIMIT}")
        if self.close_action not in ("stop", "keep"):
            raise ValueError("close_action must be 'stop' or 'keep'")
        if self.kv_cache not in KV_CACHE_TYPES:
            raise ValueError(f"kv_cache must be one of: {', '.join(KV_CACHE_TYPES)}")
        if not isinstance(self.agents, list) or any(agent not in AGENT_IDS for agent in self.agents) \
                or len(set(self.agents)) != len(self.agents):
            raise ValueError(f"agents must be a list of: {', '.join(AGENT_IDS)}")
        if self.api_host:
            try:
                ipaddress.IPv4Address(self.api_host)
            except ValueError:
                raise ValueError("api_host must be an IPv4 address such as 127.0.0.1, 0.0.0.0 or 192.168.1.20") from None
        if self.api_key and not API_KEY_PATTERN.fullmatch(self.api_key):
            raise ValueError("api_key must be 8 to 128 characters: letters, digits and . _ ~ + / = -")
        for name in ("api_port", "station_port"):
            port = getattr(self, name)
            if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
                raise ValueError(f"{name} must be a port between 1 and 65535")


def app_dir() -> Path:
    """Folder of the .exe (frozen) or of the project (source checkout)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """Settings, the station's own log and the browser profile of the window.
    Separate from Qwen Station 2.x (vLLM) so both editions coexist cleanly."""
    if IS_WINDOWS:
        path = Path(os.environ.get("LOCALAPPDATA") or str(Path.home())) / "QwenStation-q27"
    else:
        path = Path(os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")) / "qwen-station-q27"
    path.mkdir(parents=True, exist_ok=True)
    return path


def native_prefix() -> str:
    """Default folder for engine files and model checkpoints."""
    if IS_WINDOWS:
        return str(Path(os.environ.get("LOCALAPPDATA") or str(Path.home())) / "QwenStation-q27")
    return str(Path(os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")) / "qwen-station-q27")


def resource_path(name: str) -> Path:
    """Bundled file: next to this module, or in the PyInstaller unpack folder."""
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        return Path(bundle) / "qwen_station" / name
    return Path(__file__).resolve().parent / name


_FILE_KEYS = {
    "mode": str,
    "prefix": str,
    "engine_location": str,
    "preset": str,
    "weights": str,
    "qwen4_profile": str,
    "basalt_memory": str,
    "spec": str,
    "lan": bool,
    "api_host": str,
    "api_key": str,
    "api_port": int,
    "station_port": int,
    "autostart": bool,
    "check_updates": bool,
    "close_action": str,
    "gpu_match": str,
    "register_clients": bool,
    "agents": list,
    "open_window": bool,
    "fit_context": bool,
    "vision": bool,
    "slots": int,
    "main_first": bool,
    "subagent_context": int,
    "kv_cache": str,
    "extra_args": str,
    "model_base": str,
    "extra_env": str,
}


def settings_path() -> Path:
    """Where the installed app keeps its settings (written by the setup)."""
    return data_dir() / CONFIG_NAME


def save_settings(values: dict, path: Path | None = None) -> Path:
    """Merge values into the settings file."""
    path = path or settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    current: dict = {}
    if path.is_file():
        with path.open("r", encoding="utf-8-sig") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            current = loaded
    current.update(values)
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_config(explicit_path: str | None = None, overrides: dict | None = None) -> Config:
    """Defaults < settings file < command line.

    The settings file is the explicit one, else qwen-station.json next to the exe (portable and
    development use), else the one the setup wrote below %LOCALAPPDATA% / ~/.config.
    """
    config = Config()
    path = Path(explicit_path) if explicit_path else app_dir() / CONFIG_NAME
    if not explicit_path and not path.is_file():
        path = settings_path()
    file_values: dict = {}
    if path.is_file():
        with path.open("r", encoding="utf-8-sig") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"{path}: The config must be a JSON object")
        file_values = loaded
        config.config_path = str(path)
    elif explicit_path:
        raise FileNotFoundError(explicit_path)
    for key, kind in _FILE_KEYS.items():
        if key not in file_values:
            continue
        value = file_values[key]
        if kind is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise ValueError(f"{path}: '{key}' has the wrong type")
        setattr(config, key, value)
    if file_values.get("register_clients") is False and "agents" not in file_values:
        config.agents, config.register_clients = [], True
    config.agents_unset = "agents" not in file_values and (overrides or {}).get("agents") is None \
        and file_values.get("register_clients") is not False
    for key, value in (overrides or {}).items():
        if value is not None:
            setattr(config, key, value)
    # Always native on q27 edition (ignore legacy "managed" / "legacy" strings from imported configs).
    config.mode = "native"
    if not config.prefix:
        config.prefix = config.engine_location or native_prefix()
    if not config.engine_location:
        config.engine_location = config.prefix
    config.validate()
    return config
