"""End-to-end against the scripted q27 mock server: real subprocess, real HTTP, no GPU."""

import tests.isolation  # noqa: F401  first of all: no test may reach the real agent configs
import json
import os
import socket
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from qwen_station.app import APP_PING_ID, Station
from qwen_station.config import MODEL_ID, PRESETS, Config
from qwen_station.supervisor import FIT_RESERVE_GIB, LogBuffer, MockLauncher, Q27Launcher, Supervisor, fit_context, kv_pool_bytes


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_for(predicate, timeout=30.0, message="condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {message}")


def request(station, path, method="GET", body=None, token=True, host=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Station-Token"] = station.token
    if host:
        headers["Host"] = host
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{station.config.station_port}{path}", data=data,
                                 headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


class StationTests(unittest.TestCase):
    def make(self, **overrides):
        config = Config(mock=True, api_port=free_port(), station_port=free_port(), autostart=False,
                        open_window=False, register_clients=False, **overrides)
        supervisor = Supervisor(config, MockLauncher(config, speed=25.0))
        station = Station(config, supervisor)
        station.serve()
        self.addCleanup(station.shutdown)
        return station

    def pump(self, station, predicate, timeout=30.0, message="condition"):
        tick = 0
        deadline = time.time() + timeout
        while time.time() < deadline:
            station.poll_once(tick)
            tick += 1
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for {message}")

    def test_start_serves_q27_metrics_ui_state_and_stops_cleanly(self):
        station = self.make(weights="gittensor")
        supervisor = station.supervisor
        self.assertTrue(supervisor.start())
        self.assertFalse(supervisor.start())
        self.pump(station, lambda: supervisor.state == "ready", message="ready")
        self.assertEqual(supervisor.facts["kv_tokens"], 448640)
        self.assertEqual(supervisor.facts["model_gib"], 15.045)
        self.pump(station, lambda: len(station.tracker.requests) >= 1, message="a finished request")
        state = json.loads(request(station, "/api/state")[1])
        self.assertEqual(state["state"], "ready")
        self.assertGreater(state["totals"]["generation_tokens"], 0)
        self.assertGreater(state["totals"]["accept_length"], 1.0)
        self.assertEqual(state["requests"][0]["finish"].keys() <= {"stop", "length"}, True)
        self.assertTrue(any("Ready after" in line["text"] for line in state["log"]))
        newer = json.loads(request(station, f"/api/state?since={state['now']}&log={state['log_seq']}"
                                            f"&req={state['request_seq']}")[1])
        self.assertEqual((newer["samples"], newer["log"], newer["requests"]), ([], [], []))
        self.assertTrue(supervisor.stop())
        self.assertEqual(supervisor.state, "stopped")
        wait_for(lambda: supervisor.probe_api()[0] == "free", message="port released")

    def test_failed_start_reports_the_vram_hint(self):
        os.environ["QWEN_STATION_MOCK_FAIL"] = "oom"
        self.addCleanup(os.environ.pop, "QWEN_STATION_MOCK_FAIL", None)
        station = self.make()
        station.supervisor.start()
        wait_for(lambda: station.supervisor.state == "failed", message="failure")
        error = station.supervisor.error
        self.assertIn("Not enough free VRAM", error["detail"])
        self.assertIn("out of memory", error["raw"])
        self.assertEqual(error["code"], 1)
        self.assertTrue(station.supervisor.start())

    def test_shutdown_during_the_checks_leaves_no_server_behind(self):
        station = self.make()
        supervisor = station.supervisor
        original = supervisor.run_preflight

        def slow_preflight(port_state):
            time.sleep(0.8)
            return original(port_state)

        supervisor.run_preflight = slow_preflight
        supervisor.start()
        time.sleep(0.2)
        station.shutdown()
        self.assertEqual(supervisor.state, "stopped")
        self.assertIsNone(supervisor._process)
        self.assertEqual(supervisor.probe_api()[0], "free")

    def test_running_server_is_adopted_and_port_conflict_blocks(self):
        first = self.make()
        first.supervisor.start()
        self.pump(first, lambda: first.supervisor.state == "ready", message="ready")
        second_config = Config(mock=True, api_port=first.config.api_port, station_port=free_port(),
                               autostart=False, open_window=False, register_clients=False)
        second = Supervisor(second_config, MockLauncher(second_config))
        second.start()
        wait_for(lambda: second.state == "ready", message="adoption")
        self.assertTrue(second.external)
        self.assertFalse(second.owns_server())
        self.assertEqual(second.preset, "262k")

        foreign = socket.socket()
        foreign.bind(("127.0.0.1", 0))
        foreign.listen(1)
        self.addCleanup(foreign.close)
        blocked_config = Config(mock=True, api_port=foreign.getsockname()[1], station_port=free_port())
        blocked = Supervisor(blocked_config, MockLauncher(blocked_config))
        blocked.probe_api = lambda: ("foreign", None)
        blocked.start()
        wait_for(lambda: blocked.state == "blocked", message="blocked")
        self.assertFalse(blocked.error["forceable"])

    def test_api_requires_token_and_loopback_host(self):
        station = self.make()
        self.assertEqual(request(station, "/api/start", "POST", {}, token=False)[0], 403)
        self.assertEqual(request(station, "/api/quit", "POST", {}, token=False)[0], 403)
        self.assertFalse(station.quit_event.is_set())
        self.assertEqual(request(station, "/api/state", host="evil.example:80")[0], 403)
        self.assertEqual(request(station, "/api/start", "POST", {"preset": "nope"})[0], 400)
        status, body = request(station, "/")
        self.assertEqual(status, 200)
        self.assertIn(station.token.encode(), body)
        self.assertNotIn(b"__STATION_TOKEN__", body)
        self.assertEqual(json.loads(request(station, "/api/ping", token=False)[1])["app"], APP_PING_ID)
        self.assertEqual(request(station, "/api/quit", "POST", {})[0], 200)
        self.assertTrue(station.quit_event.wait(timeout=2))

    def test_window_close_detection(self):
        station = self.make()
        self.assertFalse(station.window_gone())
        station.window_opened_at = time.time()
        station.browser_tracked = False
        station.last_poll = time.time()
        self.assertFalse(station.window_gone())
        station.last_poll = time.time() - 30
        self.assertFalse(station.window_gone())
        station.bye_at = time.time() - 20
        self.assertTrue(station.window_gone())
        station.last_poll = time.time()
        self.assertFalse(station.window_gone())
        self.assertEqual(request(station, "/api/bye?token=wrong", "POST", token=False)[0], 204)
        self.assertLess(station.bye_at, station.last_poll)
        request(station, f"/api/bye?token={station.token}", "POST", token=False)
        self.assertGreaterEqual(station.bye_at, station.last_poll)


class LauncherTests(unittest.TestCase):
    def test_q27_launcher_builds_native_command_and_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder)
            cfg = Config(prefix=str(prefix), api_host="0.0.0.0", api_port=8005, kv_cache="nvfp4",
                         spec="dspine", weights="gittensor", slots=4, vision=True,
                         api_key="qs-0123456789abcdef", extra_args="--prefill-chunk 4096",
                         extra_env="Q27_ACT_A4X2=decode")
            launcher = Q27Launcher(cfg)
            cmd = launcher.command(PRESETS["262k"])
            self.assertIn("--host", cmd)
            self.assertEqual(cmd[cmd.index("--host") + 1], "0.0.0.0")
            self.assertEqual(cmd[cmd.index("--port") + 1], "8005")
            self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "262144")
            self.assertEqual(cmd[cmd.index("--kv-dtype") + 1], "nvfp4")
            self.assertEqual(cmd[cmd.index("--spec") + 1], "dspine")
            self.assertEqual(cmd[cmd.index("--max-seqs") + 1], "4")
            self.assertIn("--draft-dir", cmd)
            self.assertIn("--prefill-chunk", cmd)
            self.assertNotIn("qs-0123456789abcdef", " ".join(cmd))

            env = launcher.environment()
            self.assertEqual(env["SERVED_MODEL_NAME"], MODEL_ID)
            self.assertEqual(env["VISION"], "host")
            self.assertEqual(env["MAX_TOKENS_FIT"], "1")
            self.assertEqual(env["QWEN_STATION_API_KEY"], "qs-0123456789abcdef")
            self.assertEqual(env["Q27_ACT_A4X2"], "decode")

            no_spec = Q27Launcher(Config(prefix=str(prefix), weights="gittensor", spec="none", vision=False, fit_context=False))
            self.assertNotIn("--draft-dir", no_spec.command(PRESETS["262k"]))
            self.assertEqual(no_spec.environment()["VISION"], "off")
            self.assertEqual(no_spec.environment()["MAX_TOKENS_FIT"], "0")
            self.assertEqual(no_spec.environment()["Q27_ACT_A4X2"], "decode")

            a4x2_off = Q27Launcher(Config(prefix=str(prefix), weights="gittensor", extra_env="Q27_ACT_A4X2=off"))
            self.assertEqual(a4x2_off.environment()["Q27_ACT_A4X2"], "off")

    def test_context_is_fitted_to_the_free_vram_for_q27(self):
        # Full 262K fits comfortably at 24 GiB free on q27 NVFP4!
        self.assertEqual(fit_context(24.0 * 1024, 262144, FIT_RESERVE_GIB["gittensor"], "nvfp4")[0], 262144)
        # Tight VRAM shrinks cleanly in 32K steps.
        self.assertEqual(fit_context(21.0 * 1024, 262144, FIT_RESERVE_GIB["gittensor"], "nvfp4")[0], 131072)
        # FP8 uses more VRAM per token than NVFP4.
        self.assertGreater(kv_pool_bytes(262144, "fp8"), kv_pool_bytes(262144, "nvfp4"))
        # Another model occupies the card: None.
        self.assertIsNone(fit_context(8000, 262144))

    def test_log_buffer_levels_progress_and_cursor(self):
        log = LogBuffer(size=5)
        log.add("[q27] ERROR boom")
        log.add("\x1b[32m[api] WARNING careful\x1b[0m")
        log.add("=== step")
        log.add("10%", progress=True)
        log.add("20%", progress=True)
        lines = log.since(0)
        self.assertEqual([line["level"] for line in lines], ["error", "warn", "step", "info"])
        self.assertEqual(lines[1]["text"], "[api] WARNING careful")
        self.assertEqual(lines[-1]["text"], "20%")
        self.assertEqual(log.since(lines[-1]["seq"]), [])
        self.assertEqual(log.errors(), ["[q27] ERROR boom"])


if __name__ == "__main__":
    unittest.main()
