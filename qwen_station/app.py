"""The station process: HTTP API for the dashboard, pollers, window handling, entry point."""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import __version__, basalt, clients, installer, metrics, qwen4, settings, updater
from .config import (
    AGENT_IDS,
    MODEL_ID,
    MODEL_TITLE,
    PRESETS,
    SUBAGENT_MODEL_ID,
    Config,
    data_dir,
    load_config,
    model_subtitle,
    resource_path,
    save_settings,
    settings_path,
)
from .gpu import GpuMonitor
from .q27_engine import DEFAULT_WEIGHTS, Q27_VERSION, SPEC_PROFILES, WEIGHT_PROFILES
from .setup import make_setup, uninstall_message
from .supervisor import Supervisor, http_get

LOG = logging.getLogger("qwen-station-q27")
APP_PING_ID = "qwen-station-q27"
SAMPLE_SECONDS = 1.0
HISTORY = 1800  # 30 minutes
MAX_BODY = 64 * 1024


class Station:
    def __init__(self, config: Config, supervisor: Supervisor | None = None) -> None:
        self.config = config
        if config.agents_unset and config.register_clients and not config.mock:
            config.agents = clients.entered_agents()
        self.token = secrets.token_urlsafe(24)
        self.supervisor = supervisor or Supervisor(config)
        self.setup = make_setup(config, self.supervisor.log)
        self.setup.on_done = self._on_setup_done
        self.setup.external_model_ready = self._external_qwen4_ready
        self.updater = updater.Updater(config, self.supervisor.log)
        self.auto_setup = False  # --setup: start a needed setup without waiting for the click
        self.setup_location = ""
        self.console = False  # --console: print the log to the terminal
        self.gpu = GpuMonitor(config.gpu_match)
        self.tracker = metrics.Tracker()
        self.samples: deque[dict] = deque(maxlen=HISTORY)
        self.metrics_error: str | None = None
        self.quit_event = threading.Event()
        self.started = time.time()
        self.last_poll = 0.0
        self.bye_at = 0.0
        self.window_opened_at = 0.0
        self.browser: subprocess.Popen | None = None
        self.browser_tracked: bool | None = None
        self._generation = -1
        self._metric_failures = 0
        self._lock = threading.Lock()
        self.httpd: ThreadingHTTPServer | None = None
        self.settings_file = Path(config.config_path) if config.config_path else settings_path()
        self.pending: dict = {}
        self.after_restart: dict = {}
        self._settings_lock = threading.Lock()
        self._switch_lock = threading.Lock()
        self._switch_autostart = False
        self._switching_to = ""
        self._mock_installed = {config.weights, "gittensor", "gdnfp4"}
        self._models_cache: tuple[float, set[str]] = (0.0, set())
        self.supervisor.before_start = self.apply_pending

    # ---- polling -----------------------------------------------------------------

    def start_background(self) -> None:
        settings.local_addresses()
        self.gpu.start()
        threading.Thread(target=self._poll_loop, name="poller", daemon=True).start()
        if not self.config.mock:
            threading.Thread(target=self._update_loop, name="updater", daemon=True).start()

    def _update_loop(self) -> None:
        if self.quit_event.wait(updater.STARTUP_CHECK_DELAY_SECONDS):
            return
        while not self.quit_event.is_set():
            if self.config.check_updates:
                self.updater.check_sync(manual=False)
            if self.quit_event.wait(updater.CHECK_INTERVAL_SECONDS):
                return

    def _poll_loop(self) -> None:
        tick = 0
        while not self.quit_event.is_set():
            started = time.time()
            try:
                self.poll_once(tick)
            except Exception:
                LOG.exception("poll tick failed")
            tick += 1
            self.quit_event.wait(max(0.05, SAMPLE_SECONDS - (time.time() - started)))

    def poll_once(self, tick: int = 0) -> None:
        supervisor = self.supervisor
        state = supervisor.state
        base = f"http://{self.config.local_host}:{self.config.api_port}"
        key = self.config.api_key
        if supervisor.generation != self._generation:
            self._generation = supervisor.generation
            self.tracker.reset()
            self._metric_failures = 0
        live = None
        if state == "starting" and tick % 2 == 0:
            try:
                status, body = http_get(f"{base}/health", timeout=1.5, key=key)
                if status == 200 and (self.config.mock or self.config.weights != basalt.KEY or json.loads(body).get("loaded") is True):
                    supervisor.mark_ready()
            except (OSError, ValueError, AttributeError):
                pass
        elif state == "ready":
            try:
                is_basalt = self.config.weights == basalt.KEY or bool(supervisor.facts.get("external_engine"))
                path = "/metrics?format=prometheus" if is_basalt else "/metrics"
                status, body = http_get(base + path, timeout=2.0, key=key)
                if status != 200:
                    raise OSError(f"HTTP {status}")
                parsed = metrics.parse_prometheus(body.decode("utf-8", "replace"))
                ui_state = None
                if any(name.startswith("q27:") for name in parsed):
                    detail_path = "/ui/state"
                elif self.config.qwen4_tuning:
                    detail_path = "/slots"
                else:
                    detail_path = None
                if detail_path:
                    try:
                        ui_status, ui_body = http_get(base + detail_path, timeout=1.5, key=key)
                        if ui_status == 200:
                            ui_state = json.loads(ui_body)
                    except (OSError, urllib.error.URLError, ValueError):
                        pass
                capacity = None
                if self.config.qwen4_tuning and not supervisor.external and self.config.qwen4_tuning.shared_pool:
                    capacity = self.config.qwen4_tuning.pool_tokens
                if is_basalt and supervisor.active_slots > 1:
                    try:
                        status, body = http_get(base + "/v1/status", timeout=1.5, key=key)
                        if status == 200:
                            capacity = json.loads(body).get("context", {}).get("elastic_kv_ceiling")
                    except (OSError, ValueError):
                        pass
                live = self.tracker.update(metrics.extract(parsed, ui_state=ui_state, shared_capacity=capacity))
                self.metrics_error = None
                self._metric_failures = 0
            except (OSError, urllib.error.URLError, ValueError) as exc:
                self._metric_failures += 1
                self.metrics_error = f"/metrics does not respond: {exc}"
                if supervisor.external and self._metric_failures >= 5:
                    supervisor.log.add("The server started elsewhere no longer responds.", "warn")
                    supervisor.external_gone()
        card = self.gpu.latest
        fresh = card is not None and time.time() - card.get("t", 0) < 5
        kv_pool = live.get("kv_pool") if live else None
        sample = {
            "t": round(time.time(), 3),
            "tps": live["tps"] if live else None,
            "prefill_tps": live["prefill_tps"] if live else None,
            "running": live["running"] if live else None,
            "kv": live["kv"] if live else None,
            "kv_cache": kv_pool["cache_pct"] if kv_pool else None,
            "util": card["util"] if fresh else None,
            "vram": card["mem_used"] if fresh else None,
            "power": card["power"] if fresh else None,
            "temp": card["temp"] if fresh else None,
        }
        with self._lock:
            self.samples.append(sample)

    # ---- state for the dashboard ---------------------------------------------------

    def _installed_weights(self) -> set[str]:
        if self.config.mock:
            return set(self._mock_installed)
        now = time.monotonic()
        ts, cached = self._models_cache
        if now - ts < 2.0 and ts > 0:
            return set(cached)
        found = self.setup.installed_weights()
        self._models_cache = (now, found)
        return set(found)

    def models_catalog(self, setup_snap: dict) -> list[dict]:
        installed = self._installed_weights()
        downloading_active = setup_snap.get("state") == "running"
        target_step = next((st for st in setup_snap.get("steps", []) if st.get("id") == "target"), None)
        switching_to = self._switching_to
        out: list[dict] = []
        for key, info in WEIGHT_PROFILES.items():
            is_downloading = downloading_active and self.config.weights == key
            is_qwen4 = key in qwen4.PROFILES
            is_basalt = key == basalt.KEY
            out.append({
                "id": key,
                "label": info["label"],
                "short": info.get("short", info["label"]),
                "category": info.get("category", "standard"),
                "family": "qwen4" if is_qwen4 else "qwen38",
                "engine": basalt.ENGINE if is_basalt else ("llama.cpp" if is_qwen4 else f"q27 {Q27_VERSION}"),
                "quant": info.get("quant") or ("NVFP4 + FP8" if key in ("gdnfp4", "aeon") else "NVFP4"),
                "context_label": "1M ctx" if is_qwen4 else "262K ctx",
                "slots_label": "Up to 4 slots" if is_qwen4 else "Up to 8 slots",
                "badge": "Default" if key == DEFAULT_WEIGHTS else info.get("badge", ""),
                "tone": info.get("tone", "accent"),
                "repo": info["repo"],
                "bytes": int(info["bytes"]),
                "vram_gib": float(info.get("vram_gib", 15.1)),
                "summary": info.get("summary", info.get("note", "")),
                "tradeoff": info.get("tradeoff", ""),
                "installed": key in installed,
                "active": self.config.weights == key,
                "switching": switching_to == key,
                "downloading": is_downloading,
                "progress": target_step["progress"] if (is_downloading and target_step) else None,
            })
        return out

    def state_json(self, since: float = 0.0, log_seq: int = 0, request_seq: int = 0) -> dict:
        supervisor = self.supervisor
        snapshot = supervisor.snapshot()
        ready = snapshot["state"] == "ready"
        external = snapshot["facts"] if snapshot["external"] else {}
        reported_engine = external.get("external_engine")
        vision = external.get("external_vision", self.config.vision)
        setup_snap = self.setup.snapshot()
        with self._lock:
            samples = [sample for sample in self.samples if sample["t"] > since]
        card = self.gpu.latest
        return {
            "now": round(time.time(), 3),
            "station": {
                "version": __version__,
                "engine": reported_engine or self.config.engine_label,
                "mock": self.config.mock,
                "close_action": self.config.close_action,
                "mode": self.config.mode,
                "platform": self.setup.platform,
                "lan": self.config.lan,
                "window_poll_age": round(time.time() - self.last_poll, 1) if self.last_poll else None,
            },
            "model": {
                "id": self.config.model_id,
                "quant": qwen4.PROFILES.get(self.config.weights, {}).get("quant"),
                "title": qwen4.TITLE if self.config.weights in qwen4.PROFILES else MODEL_TITLE,
                "vision": vision,
                "weights": self.config.weights,
                "weights_label": WEIGHT_PROFILES.get(self.config.weights, {}).get("label", self.config.weights),
                "spec": external.get("external_spec", self.config.effective_spec),
                "qwen4_profile": self.config.qwen4_profile if self.config.qwen4_tuning else None,
                "subtitle": (f"External {reported_engine}" if reported_engine else
                             model_subtitle(self.config.kv_cache, self.config.spec, self.config.weights, self.config.qwen4_profile))
                + (", vision" if vision else ""),
                "kv_cache": (external.get("external_kv", "External") if reported_engine else
                             self.config.qwen4_tuning.kv_label if self.config.qwen4_tuning else self.config.kv_cache),
                "context": snapshot["context"],
                "max_seqs": snapshot["max_seqs"],
                "subagent_id": "" if self.config.weights in qwen4.PROFILES else SUBAGENT_MODEL_ID,
                "subagent_context": snapshot["subagent_context"],
                "subagent_fits": snapshot["subagent_fits"],
            },
            "models": self.models_catalog(setup_snap),
            "api": {
                "base_url": self.config.api_base_url,
                "network_url": settings.network_url(self.config),
                "host": self.config.bind_host,
                "key_hint": settings.key_hint(self.config.api_key),
                "model": self.config.model_id,
            },
            "settings_pending": sorted(self.pending),
            "presets": {name: {key: values[key] for key in ("label", "context", "note")}
                        for name, values in PRESETS.items()},
            **snapshot,
            "setup": setup_snap,
            "update": self.updater.snapshot(),
            "phases": supervisor.phases() if snapshot["state"] in ("starting", "preflight") else [],
            "live": self.tracker.latest if ready else None,
            "totals": self.tracker.totals() if ready else None,
            "metrics_error": self.metrics_error if ready else None,
            "gpu": card if card and time.time() - card.get("t", 0) < 5 else None,
            "gpu_error": self.gpu.error,
            "samples": samples,
            "requests": [row for row in self.tracker.requests if row["seq"] > request_seq] if ready else [],
            "request_seq": self.tracker.request_seq,
            "log": supervisor.log.since(log_seq),
            "log_seq": supervisor.log.seq,
        }

    # ---- settings ----------------------------------------------------------------

    def _model_busy(self) -> bool:
        return self.supervisor.state in ("preflight", "starting", "ready", "stopping")

    def settings_json(self) -> dict:
        with self._settings_lock:
            saved = {**settings.values(self.config), **self.after_restart, **self.pending}
            pending, after_restart = sorted(self.pending), sorted(self.after_restart)
        key = saved.pop("api_key")
        return {
            "values": saved,
            "key_hint": settings.key_hint(key),
            "pending": pending,
            "after_restart": after_restart,
            "addresses": settings.local_addresses(),
            "primary": settings.primary_address(),
            "running": self._model_busy(),
            "platform": self.setup.platform,
            "mode": self.config.mode,
            "model": self.config.model_id,
            "subagent_model": "" if self.config.weights in qwen4.PROFILES else SUBAGENT_MODEL_ID,
            "weights_options": [{"id": key, "label": info["label"], "short": info.get("short", info["label"]),
                                 "bytes": int(info["bytes"]), "quant": info.get("quant"),
                                 "modes": {mode: {"context": tune.pool_tokens, "slots": tune.max_slots, "shared": tune.shared_pool, "kv": tune.kv_label}
                                           for mode, tune in info.get("modes", {}).items()},
                                 "model_id": info.get("model_id", MODEL_ID), "note": info["note"]}
                                for key, info in WEIGHT_PROFILES.items()],
            "spec_options": [{"id": key, "label": info["label"], "note": info["note"]}
                             for key, info in SPEC_PROFILES.items()],
            "agents": [{"id": agent, "label": clients.AGENTS[agent]} for agent in clients.AGENT_IDS],
            "clients": self.supervisor.clients,
            "file": "" if self.config.mock else str(self.settings_file),
            "limits": {"slots": [1, settings.MAX_SLOTS], "port": [settings.MIN_PORT, 65535]},
        }

    def save_settings(self, changes: dict) -> dict:
        """Check and store changed settings. Returns what the dashboard needs to tell the user."""
        with self._settings_lock:
            saved = {**settings.values(self.config), **self.after_restart, **self.pending}
            merged, error, field_name = settings.validate(self.config, saved, changes)
            if error:
                return {"ok": False, "error": error, "field": field_name}
            changed = {key: value for key, value in merged.items() if saved[key] != value}
            if changed and not self.config.mock:
                try:
                    save_settings(changed, self.settings_file)
                except (OSError, ValueError) as exc:
                    return {"ok": False, "error": f"The settings file could not be written: {exc}", "field": ""}
            busy = self._model_busy()
            if not busy:
                for key, value in self.pending.items():
                    setattr(self.config, key, value)
                self.pending = {}
            for key, value in changed.items():
                if key in settings.RESTART_KEYS:
                    self.after_restart[key] = value
                elif key in settings.MODEL_KEYS and busy:
                    self.pending[key] = value
                else:
                    setattr(self.config, key, value)
            live = settings.values(self.config)
            self.pending = {key: value for key, value in self.pending.items() if live[key] != value}
            self.after_restart = {key: value for key, value in self.after_restart.items() if live[key] != value}
            if changed:
                self.supervisor.log.add("--- Settings saved: " + ", ".join(sorted(changed)), "step")
            if not busy and not self.config.mock and ({"weights", "spec"} & set(changed)):
                if self.setup.state == "done":
                    self.setup.check()
            return {
                "ok": True,
                "changed": sorted(changed),
                "pending": sorted(self.pending),
                "after_restart": sorted(self.after_restart),
                "clients": self._agents_changed(changed),
            }

    def _agents_changed(self, changed: dict) -> dict:
        if "agents" not in changed or self.config.mock or not self.config.register_clients:
            return self.supervisor.clients
        self.supervisor.refresh_clients(write=True)
        return self.supervisor.clients

    def apply_pending(self) -> None:
        with self._settings_lock:
            for key, value in self.pending.items():
                setattr(self.config, key, value)
            self.pending = {}

    def restart_model(self) -> None:
        self.supervisor.stop()
        self.quit_event.wait(2.0)
        if not self.quit_event.is_set():
            self.apply_pending()
            self._prepare_and_start()

    def _prepare_and_start(self) -> None:
        if self.config.mock or self.setup.check() != "needed":
            self.supervisor.start()
        elif self.setup.reason == "app":
            self.setup.install_app_only()
            self.supervisor.start()
        else:
            with self._switch_lock:
                self._switch_autostart = True
            error = self.setup.start(self.setup.default_location())
            if error:
                with self._switch_lock:
                    self._switch_autostart = False
                self.setup._fail("verify", error)

    def _on_setup_done(self) -> None:
        self._models_cache = (0.0, set())
        with self._switch_lock:
            autostart = self._switch_autostart
            self._switch_autostart = False
            self._switching_to = ""
        if autostart:
            if not self.quit_event.is_set():
                self.supervisor.start()
            return
        self._start_or_idle()

    def _external_qwen4_ready(self, weights: str) -> bool:
        profile = qwen4.PROFILES.get(weights)
        if not profile or (self.supervisor.state == "ready" and not self.supervisor.external):
            return False
        return self.supervisor.probe_api(profile["model_id"], weights)[0] == "ours"

    def switch_model(self, weights_key: str, location: str = "") -> dict:
        """One-click model switch: downloads the checkpoint if missing, then loads it automatically."""
        if weights_key not in WEIGHT_PROFILES:
            return {"ok": False, "error": f"Unknown model profile: {weights_key}"}
        profile = WEIGHT_PROFILES[weights_key]
        with self._switch_lock:
            if self.setup.state == "running":
                return {"ok": False, "error": "A model download is already running. Cancel it first."}
            if self._switching_to:
                return {"ok": False, "error": "A model switch is already in progress."}
            if self.supervisor.state in ("preflight", "stopping"):
                return {"ok": False, "error": "Wait for the current model operation to finish."}
            if self.config.mock:
                self._mock_installed.add(weights_key)
                with self._settings_lock:
                    self.config.weights = weights_key
                    self.pending.pop("weights", None)
                self.supervisor.log.add(f"--- Switching model to {profile['label']}", "step")
                threading.Thread(target=self.restart_model, name="model-switch", daemon=True).start()
                return {"ok": True, "action": "loading", "weights": weights_key}

            changes = {"weights": weights_key}
            prefix = None
            if location:
                location, error = self.setup.resolve_location(location, weights_key)
                if error:
                    return {"ok": False, "error": error}
                prefix = Path(location)
                changes.update(prefix=location, engine_location=location)
            installed = weights_key in self.setup.installed_weights(prefix) or self._external_qwen4_ready(weights_key)
            if not installed:
                disk_err = self.setup.disk_check_for_weights(weights_key, prefix)
                if disk_err:
                    return {"ok": False, "error": disk_err}
                blocked = [check for check in self.setup.prerequisites() if check["blocking"] and not check["ok"]]
                if blocked:
                    return {"ok": False, "error": "; ".join(f"{c['label']}: {c['detail']}" for c in blocked)}

            try:
                save_settings(changes, self.settings_file)
            except (OSError, ValueError) as exc:
                return {"ok": False, "error": f"The settings file could not be written: {exc}"}

            with self._settings_lock:
                if prefix:
                    self.config.prefix = self.config.engine_location = str(prefix)
                self.config.weights = weights_key
                self.pending.pop("weights", None)
            self._models_cache = (0.0, set())
            self._switching_to = weights_key
            self.supervisor.log.add(f"--- Switching model to {profile['label']} ({profile['repo']})", "step")

        def _worker() -> None:
            try:
                if self._model_busy():
                    self.supervisor.stop()
                    self.quit_event.wait(1.5)
                if self.quit_event.is_set():
                    return
                self.apply_pending()
                self._models_cache = (0.0, set())
                self._prepare_and_start()
            finally:
                with self._switch_lock:
                    if self._switching_to == weights_key:
                        self._switching_to = ""

        threading.Thread(target=_worker, name="model-switch", daemon=True).start()
        return {"ok": True, "action": "loading" if installed else "downloading", "weights": weights_key}

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.config.station_port}/"

    def open_window(self) -> None:
        self.window_opened_at = time.time()
        self.browser, self.browser_tracked = launch_window(self.url)
        if self.browser is not None:
            threading.Thread(target=self._classify_browser, daemon=True).start()

    def _classify_browser(self) -> None:
        try:
            self.browser.wait(timeout=8)
            self.browser_tracked = False
        except subprocess.TimeoutExpired:
            self.browser_tracked = True

    def note_poll(self) -> None:
        self.last_poll = time.time()

    def window_gone(self) -> bool:
        if not self.window_opened_at:
            return False
        now = time.time()
        browser_alive = self.browser is not None and self.browser.poll() is None
        if not self.last_poll:
            return now - self.window_opened_at > 120 and not browser_alive
        idle = now - self.last_poll
        if idle <= 6:
            return False
        if self.bye_at >= self.last_poll:
            return True
        if self.browser_tracked:
            return not browser_alive
        if self.browser_tracked is None:
            return False
        return idle > 150

    # ---- lifecycle -----------------------------------------------------------------

    def serve(self) -> None:
        handler = type("Handler", (_Handler,), {"station": self})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.config.station_port), handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, name="http", daemon=True).start()

    def apply_update(self) -> dict:
        if self.setup.state == "running":
            return {"ok": False, "error": "Finish or cancel the active model download first."}
        return self.updater.start_install(self._handoff_update)

    def _handoff_update(self, staged_path: Path) -> None:
        if self.config.mock:
            return
        relaunch_args: list[str] = []
        if not self.config.open_window:
            relaunch_args.append("--no-window")
        if self.console:
            relaunch_args.append("--console")
        portable_target = Path(sys.executable).resolve() if (os.name == "nt" and installer.is_portable()) else None
        updater.spawn_handoff(staged_path, os.getpid(), relaunch_args=relaunch_args, portable_target=portable_target)
        # Brief pause so the dashboard sees status="restarting" before the HTTP server shuts down.
        self.quit_event.wait(0.8)
        self.quit_event.set()

    def shutdown(self) -> None:
        self.quit_event.set()
        try:
            self.updater.cancel()
            self.setup.cancel()
            self.supervisor.shutdown()
        finally:
            self.gpu.stop()
            if self.httpd is not None:
                self.httpd.shutdown()
                self.httpd.server_close()

    def _boot(self) -> None:
        try:
            if not self.config.mock:
                updater.cleanup_old_updates()
            if self.setup.check() == "needed" and self.setup.reason == "app":
                self.setup.install_app_only()
            if self.setup.state == "needed" and (self.auto_setup or self.setup.reason == "update"):
                error = self.setup.start(self.setup_location)
                if error:
                    self.supervisor.log.add(f"The setup could not start: {error}", "error")
            if self.setup.state in ("off", "done"):
                self._start_or_idle()
        except Exception:
            LOG.exception("boot failed")
            self.supervisor.log.add("The installation check crashed. See station.log for details.", "error")
            self.setup.state = "needed"

    def _start_or_idle(self) -> None:
        if self.quit_event.is_set():
            return
        if self.config.autostart:
            self.supervisor.start()
        elif not self.config.mock:
            self.supervisor.refresh_clients(write=False)

    def _console_loop(self) -> None:
        seq, reported, state = 0, 0.0, ""
        while not self.quit_event.wait(1.0):
            for line in self.supervisor.log.since(seq):
                seq = line["seq"]
                if not line.get("progress"):
                    print(line["text"], flush=True)
            setup = self.setup.snapshot()
            active = next((step for step in setup["steps"] if step["status"] == "active" and step["progress"]), None)
            if active and time.time() - reported >= 15:
                reported = time.time()
                done, total = active["progress"]
                print(f"    {active['label']}: {done / 1e9:.1f} of {total / 1e9:.1f} GB", flush=True)
            current = setup["state"] if setup["state"] not in ("off", "done") else self.supervisor.state
            if current != state:
                state = current
                if state == "needed":
                    print(f"Setup needed. Open {self.url} and select a model, or start again with --setup.", flush=True)

    def run(self) -> int:
        self.serve()
        self.start_background()
        if not self.config.mock:
            self.setup.state = "checking"
        if self.config.open_window:
            self.open_window()
        if self.console:
            threading.Thread(target=self._console_loop, name="console", daemon=True).start()
        threading.Thread(target=self._boot, name="boot", daemon=True).start()
        try:
            while not self.quit_event.wait(1.0):
                if self.config.close_action == "stop" and self.window_gone():
                    LOG.info("window closed, shutting down")
                    break
        except KeyboardInterrupt:
            pass
        self.shutdown()
        return 0


OTHER_BROWSERS = ("firefox", "firefox-esr", "librewolf", "epiphany", "falkon", "konqueror", "vivaldi", "opera")


def can_show_window() -> bool:
    if os.name == "nt":
        return True
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    if any(path.is_file() for path in _app_browsers()) or any(shutil.which(name) for name in OTHER_BROWSERS):
        return True
    tool = shutil.which("xdg-mime")
    if not tool:
        return False
    try:
        handler = subprocess.run([tool, "query", "default", "x-scheme-handler/http"], capture_output=True,
                                 text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return bool(handler.strip())


def _app_browsers() -> list[Path]:
    if os.name != "nt":
        names = ("microsoft-edge", "microsoft-edge-stable", "google-chrome", "google-chrome-stable", "chromium",
                 "chromium-browser", "brave-browser")
        return [Path(found) for found in (shutil.which(name) for name in names) if found]
    roots = [os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")]
    relative = (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")
    return [Path(root) / tail for tail in relative for root in roots if root]


def launch_window(url: str) -> tuple[subprocess.Popen | None, bool | None]:
    if not can_show_window():
        return None, False
    for executable in _app_browsers():
        if not executable.is_file():
            continue
        profile = data_dir() / "window-profile"
        arguments = [str(executable), f"--app={url}", f"--user-data-dir={profile}", "--no-first-run",
                     "--no-default-browser-check", "--window-size=1340,920"]
        try:
            return subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL), None
        except OSError:
            LOG.exception("could not start %s", executable)
    webbrowser.open(url)
    return None, False


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"qwen-station-q27/{__version__}"
    station: Station

    def log_message(self, format: str, *args) -> None:
        pass

    def _host_ok(self) -> bool:
        port = self.station.config.station_port
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    def do_GET(self) -> None:
        if not self._host_ok():
            self._send(403, b"Forbidden", "text/plain")
            return
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if url.path == "/":
            page = resource_path("dashboard.html").read_text(encoding="utf-8").replace("__STATION_TOKEN__", self.station.token)
            self.send_response(200)
            body = page.encode("utf-8")
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                             "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/api/ping":
            self._json(200, {"app": APP_PING_ID, "version": __version__})
        elif url.path == "/api/state":
            if self.headers.get("X-Station-Token") == self.station.token:
                self.station.note_poll()

            def number(name: str) -> float:
                try:
                    return float(query.get(name, ["0"])[0])
                except ValueError:
                    return 0.0

            self._json(200, self.station.state_json(number("since"), int(number("log")), int(number("req"))))
        elif url.path == "/api/settings":
            if self.headers.get("X-Station-Token") != self.station.token:
                self._send(403, b"Forbidden", "text/plain")
                return
            self._json(200, self.station.settings_json())
        elif url.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send(404, b"Not found", "text/plain")

    def do_POST(self) -> None:
        if not self._host_ok():
            self._send(403, b"Forbidden", "text/plain")
            return
        url = urlsplit(self.path)
        station = self.station
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self._send(400, b"Bad request", "text/plain")
            return
        raw = self.rfile.read(length) if length else b""
        if url.path == "/api/bye":
            if parse_qs(url.query).get("token", [""])[0] == station.token:
                station.bye_at = time.time()
            self._send(204, b"")
            return
        if self.headers.get("X-Station-Token") != station.token:
            self._send(403, b"Forbidden", "text/plain")
            return
        try:
            payload = json.loads(raw) if raw else {}
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            self._json(400, {"error": "Body must be a JSON object"})
            return
        supervisor = station.supervisor
        if url.path == "/api/setup/start":
            error = station.setup.start(str(payload.get("location") or ""))
            self._json(200, {"ok": not error, "error": error})
        elif url.path == "/api/setup/check":
            if station.setup.state in ("needed", "failed"):
                station.setup.state = "checking"
                threading.Thread(target=station.setup.check, name="setup-check", daemon=True).start()
            self._json(200, {"ok": True})
        elif url.path == "/api/setup/cancel":
            threading.Thread(target=station.setup.cancel, name="setup-cancel", daemon=True).start()
            self._json(200, {"ok": True})
        elif url.path == "/api/start":
            if station.setup.state not in ("off", "done"):
                self._json(409, {"error": "Finish the setup first"})
                return
            preset = payload.get("preset")
            if preset is not None and preset not in PRESETS:
                self._json(400, {"error": "Unknown preset"})
                return
            self._json(200, {"ok": supervisor.start(preset, force=bool(payload.get("force")))})
        elif url.path == "/api/stop":
            threading.Thread(target=supervisor.stop, name="stop", daemon=True).start()
            self._json(200, {"ok": True})
        elif url.path == "/api/settings":
            changes = payload.get("values")
            if not isinstance(changes, dict):
                self._json(400, {"error": "values must be an object"})
                return
            self._json(200, station.save_settings(changes))
        elif url.path == "/api/restart":
            if station.setup.state not in ("off", "done"):
                self._json(409, {"error": "Finish the setup first"})
                return
            threading.Thread(target=station.restart_model, name="restart", daemon=True).start()
            self._json(200, {"ok": True})
        elif url.path == "/api/model/switch":
            weights_key = str(payload.get("weights") or "").strip()
            self._json(200, station.switch_model(weights_key, str(payload.get("location") or "")))
        elif url.path == "/api/update/check":
            started = station.updater.check_async(manual=True)
            self._json(200, {"ok": True, "started": started})
        elif url.path == "/api/update/install":
            self._json(200, station.apply_update())
        elif url.path == "/api/update/cancel":
            station.updater.cancel()
            self._json(200, {"ok": True})
        elif url.path == "/api/update/dismiss":
            station.updater.dismiss()
            self._json(200, {"ok": True})
        elif url.path == "/api/quit":
            self._json(200, {"ok": True})
            station.quit_event.set()
        else:
            self._send(404, b"Not found", "text/plain")


# ---- entry point -------------------------------------------------------------------


def _message_box(text: str, title: str = "Qwen Station q27", icon: int = 0x10) -> None:
    if os.name != "nt" or (sys.stdout is not None and sys.stdout.isatty()):
        print(text, file=sys.stdout if icon == 0x40 and sys.stdout is not None else sys.stderr)
        return
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, icon)
    except Exception:
        LOG.error(text)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _running_instance(port: int) -> bool:
    try:
        status, body = http_get(f"http://127.0.0.1:{port}/api/ping", timeout=1.5)
        return status == 200 and json.loads(body).get("app") == APP_PING_ID
    except (OSError, urllib.error.URLError, ValueError):
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="Qwen-Station-q27",
        description="Serves Qwen3.8 27B or Qwen4 35B A3B on Windows and Linux with a live monitor.",
    )
    parser.add_argument("--config", help="Path to a qwen-station.json")
    parser.add_argument("--preset", choices=sorted(PRESETS))
    parser.add_argument("--weights", choices=tuple(WEIGHT_PROFILES),
                        help=f"Weight profile (default: {DEFAULT_WEIGHTS})")
    parser.add_argument("--spec", choices=tuple(SPEC_PROFILES),
                        help="Speculative drafter: dspine (default), dflash2, or none")
    parser.add_argument("--api-host", dest="api_host",
                        help="Address the API listens on: 127.0.0.1 (default), 0.0.0.0 or one address of this machine")
    parser.add_argument("--lan", action="store_true", default=None, help="The same as --api-host 0.0.0.0")
    parser.add_argument("--port", type=int, dest="station_port", help="Port of the dashboard")
    parser.add_argument("--api-port", type=int, dest="api_port", help="Port of the q27 API")
    parser.add_argument("--no-autostart", action="store_false", dest="autostart", default=None)
    parser.add_argument("--no-window", action="store_false", dest="open_window", default=None)
    parser.add_argument("--no-register-clients", action="store_false", dest="register_clients", default=None,
                        help="Leave the configs of all coding agents alone")
    parser.add_argument("--agents", type=lambda text: [part for part in text.split(",") if part],
                        help="Coding agents to enter the model in, comma-separated: " + ",".join(AGENT_IDS))
    parser.add_argument("--no-fit-context", action="store_false", dest="fit_context", default=None,
                        help="Do not shrink the context automatically when VRAM is tight")
    parser.add_argument("--kv-cache", choices=("nvfp4", "fp8"), dest="kv_cache",
                        help="Qwen3.8 KV cache dtype (nvfp4 or fp8). Qwen4 uses NVFP4 keys and values.")
    parser.add_argument("--basalt-memory", choices=basalt.MEMORY_MODES, help="Basalt embedding placement (default: auto)")
    parser.add_argument("--qwen4-profile", choices=qwen4.MODES,
                        help="Qwen4 runtime profile: coding, coding-ram, coding-agents (shared 1M pool), or throughput")
    parser.add_argument("--slots", type=int, dest="slots",
                        help="Concurrent request slots (1..8, default 1)")
    parser.add_argument("--main-first", action=argparse.BooleanOptionalAction, default=None,
                        help="Prioritize the main session and give subagents their own model alias and context window")
    parser.add_argument("--subagent-context", type=int, dest="subagent_context",
                        help="Subagent context window in tokens (0 = auto, or 32768..262144)")
    parser.add_argument("--vision", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable or disable host-streamed vision support (default: enabled)")
    parser.add_argument("--keep", action="store_const", const="keep", dest="close_action", default=None,
                        help="Keep the model running when the window closes")
    parser.add_argument("--mock", action="store_true", default=None, help="Fake server instead of the GPU")
    parser.add_argument("--extra-args", dest="extra_args", help="Extra arguments for q27 server.py")
    parser.add_argument("--model-base", dest="model_base", help="Folder holding model and drafter directories")
    parser.add_argument("--extra-env", dest="extra_env", help="KEY=VALUE pairs for the q27 server")
    parser.add_argument("--check", action="store_true", help="Check requirements and client entries, then exit")
    parser.add_argument("--uninstall", action="store_true",
                        help="Remove the app and its shortcuts. The engine and models are kept")
    parser.add_argument("--setup", action="store_true",
                        help="Start a needed setup right away instead of waiting for a click in the window")
    parser.add_argument("--location", help="Folder for the engine and models, for --setup")
    parser.add_argument("--console", action="store_true", default=None,
                        help="Print the log to the terminal (default on Linux without a window)")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--mock-server", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--mock-speed", type=float, default=1.0, help=argparse.SUPPRESS)
    parser.add_argument("--mock-context", type=int, default=262144, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mock_server is not None:
        from . import mock
        return mock.serve(args.mock_server, args.mock_speed, args.mock_context)
    if args.version:
        _message_box(f"Qwen Station q27 {__version__} (q27 {Q27_VERSION}, {qwen4.ENGINE})", icon=0x40)
        return 0
    logging.basicConfig(filename=str(data_dir() / "station.log"), level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        overrides = {
            key: getattr(args, key)
            for key in (
                "preset", "weights", "qwen4_profile", "basalt_memory", "spec", "lan", "api_host", "station_port", "api_port",
                "autostart", "open_window", "close_action", "mock", "extra_args", "model_base",
                "extra_env", "fit_context", "vision", "slots", "main_first", "subagent_context",
                "kv_cache", "register_clients", "agents",
            )
        }
        config = load_config(args.config, overrides)
        if config.mock:
            if args.api_port is None:
                config.api_port = _free_port()
            if args.station_port is None:
                config.station_port = 8011
        if args.uninstall:
            _message_box(uninstall_message(config), icon=0x40)
            installer.uninstall_app()
            return 0
        if config.open_window and not can_show_window():
            config.open_window = False
        station = Station(config)
        station.auto_setup = bool(args.setup)
        station.setup_location = args.location or ""
        station.console = args.console if args.console is not None else (
            os.name != "nt" and not config.open_window and sys.stdout is not None)
        if args.check:
            supervisor = station.supervisor
            checks = supervisor.run_preflight(supervisor.probe_api()[0])
            supervisor.refresh_clients(write=False)
            report = {
                "mode": config.mode,
                "engine": config.engine_label,
                "prefix": config.prefix,
                "setup": station.setup.check(),
                "preflight": checks,
                "gpu_processes": supervisor.gpu_processes,
                "clients": supervisor.clients,
            }
            if sys.stdout is not None:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if all(check["ok"] for check in checks) else 1
        if _running_instance(config.station_port):
            if config.open_window:
                launch_window(f"http://127.0.0.1:{config.station_port}/")
            return 0
        if installer.image_dir() is not None and not config.mock:
            arguments = list(sys.argv[1:] if argv is None else argv)
            if not arguments and not can_show_window():
                arguments, station.auto_setup = ["--setup"], True
            problem = installer.linux_handover(arguments)
            LOG.warning("app not installed: %s", problem)
            print(f"The app could not be installed ({problem}). It runs from the image this time.", file=sys.stderr)

        def stop(signum, frame) -> None:
            station.quit_event.set()

        for name in ("SIGTERM", "SIGHUP"):
            if hasattr(signal, name):
                try:
                    signal.signal(getattr(signal, name), stop)
                except (ValueError, OSError):
                    pass
        if os.name != "nt" and sys.stdout is not None:
            print(f"Qwen Station q27 {__version__}: dashboard {station.url}, API {config.api_base_url}", flush=True)
        return station.run()
    except OSError as exc:
        LOG.exception("startup failed")
        _message_box(f"Qwen Station q27 could not start:\n{exc}\n\nIs the port of the dashboard already in use?")
        return 1
    except (ValueError, json.JSONDecodeError) as exc:
        LOG.exception("configuration error")
        _message_box(f"Error in the config:\n{exc}")
        return 2
    except Exception as exc:
        LOG.exception("fatal")
        _message_box(f"Qwen Station q27 crashed:\n{exc!r}\n\nDetails: {data_dir() / 'station.log'}")
        return 3
