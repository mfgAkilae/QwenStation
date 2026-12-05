"""The settings menu: validation, when a change takes effect, API key handling, and networking."""

import tests.isolation  # noqa: F401  first of all: no test may reach the real agent configs
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qwen_station import clients, settings  # noqa: E402
from qwen_station import config as config_module  # noqa: E402
from qwen_station import supervisor as supervisor_module  # noqa: E402
from qwen_station.app import Station  # noqa: E402
from qwen_station.config import PRESETS, Config, load_config  # noqa: E402
from qwen_station.supervisor import LAN_STATE, MockLauncher, Q27Launcher, Supervisor  # noqa: E402
from tests.test_station import free_port, request  # noqa: E402

ADDRESSES = [{"address": "192.168.1.20", "name": "Ethernet"}, {"address": "100.64.0.7", "name": "VPN"}]


class ValidationTests(unittest.TestCase):
    def check(self, **changes):
        config = Config()
        return settings.validate(config, settings.values(config), changes, ADDRESSES)

    def test_the_three_kinds_of_address_are_accepted(self):
        for host in ("127.0.0.1", "0.0.0.0", "192.168.1.20", "100.64.0.7"):
            merged, error, _ = self.check(api_host=host)
            self.assertEqual((merged.get("api_host"), error), (host, ""))

    def test_a_wrong_address_names_its_field(self):
        for host in ("10.9.9", "localhost", "::1", "", "127.0.0.2", "192.168.1.99"):
            merged, error, field = self.check(api_host=host)
            self.assertEqual((merged, field), ({}, "api_host"), host)
            self.assertTrue(error)
        self.assertIn("no network address 192.168.1.99", self.check(api_host="192.168.1.99")[1])

    def test_an_address_that_is_already_set_is_not_checked_against_the_machine_again(self):
        config = Config(api_host="10.1.2.3")
        merged, error, _ = settings.validate(config, settings.values(config), {"slots": 4}, ADDRESSES)
        self.assertEqual((merged["api_host"], merged["slots"], error), ("10.1.2.3", 4, ""))

    def test_ports_slots_weights_spec_and_environment_have_limits(self):
        self.assertEqual(self.check(api_port=80)[2], "api_port")
        self.assertEqual(self.check(station_port=70000)[2], "station_port")
        self.assertEqual(self.check(api_port=8010)[2], "api_port")
        self.assertEqual(self.check(slots=0)[2], "slots")
        self.assertEqual(self.check(slots=9)[2], "slots")
        self.assertEqual(self.check(slots=8)[1], "")
        self.assertEqual(self.check(weights="other")[2], "weights")
        self.assertEqual(self.check(weights="gdnfp4")[1], "")
        self.assertEqual(self.check(spec="eagle")[2], "spec")
        self.assertEqual(self.check(spec="dflash2")[1], "")
        self.assertEqual(self.check(spec="none")[1], "")
        self.assertEqual(self.check(kv_cache="int4")[2], "kv_cache")
        self.assertEqual(self.check(close_action="hide")[2], "close_action")
        self.assertEqual(self.check(extra_env="KV_DTYPE=nvfp4 broken")[2], "extra_env")
        self.assertEqual(self.check(extra_env="Q27_ACT_A4X2=decode STATE_HOST_CACHE=4")[1], "")
        self.assertEqual(self.check(extra_args="--a\n--b")[2], "extra_args")

    def test_unknown_settings_and_wrong_types_are_refused(self):
        self.assertEqual(self.check(root="C:\\x")[2], "root")
        self.assertEqual(self.check(api_port="8000")[2], "api_port")
        self.assertEqual(self.check(api_port=True)[2], "api_port")
        self.assertEqual(self.check(autostart="yes")[2], "autostart")


class AddressTests(unittest.TestCase):
    def test_lan_and_direct_host_binding(self):
        self.assertEqual(Config().bind_host, "127.0.0.1")
        self.assertFalse(Config().shared)
        self.assertEqual(Config(lan=True).bind_host, "0.0.0.0")
        self.assertEqual(Config(lan=True, api_host="127.0.0.1").bind_host, "127.0.0.1")
        self.assertTrue(Config(api_host="192.168.1.20").shared)
        self.assertEqual(Config(api_host="192.168.1.20").api_base_url, "http://192.168.1.20:8000/v1")
        self.assertEqual(Config(api_host="0.0.0.0").api_base_url, "http://127.0.0.1:8000/v1")
        self.assertEqual(Config(api_host="192.168.1.20", mock=True).local_host, "127.0.0.1")
        with self.assertRaises(ValueError):
            Config(api_host="nas.local").validate()

    def test_other_devices_get_the_main_address_for_all_interfaces_and_the_chosen_one_otherwise(self):
        with mock.patch.object(settings, "primary_address", return_value="192.168.1.20"):
            self.assertEqual(settings.network_url(Config()), "")
            self.assertEqual(settings.network_url(Config(api_host="0.0.0.0", api_port=9000)), "http://192.168.1.20:9000/v1")
            self.assertEqual(settings.network_url(Config(api_host="100.64.0.7")), "http://100.64.0.7:8000/v1")

    def test_the_settings_file_and_the_command_line_set_the_address(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "qwen-station.json"
            path.write_text(json.dumps({"api_host": "0.0.0.0"}), encoding="utf-8")
            self.assertEqual(load_config(str(path)).bind_host, "0.0.0.0")
            self.assertEqual(load_config(str(path), {"api_host": "127.0.0.1"}).bind_host, "127.0.0.1")


class TempData(unittest.TestCase):
    """The app's data folder points into a temp folder, on either platform."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        patcher = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.home), "XDG_CONFIG_HOME": str(self.home)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def station(self, **overrides):
        config = Config(**{"autostart": False, "open_window": False, "register_clients": False, **overrides})
        return Station(config, Supervisor(config, MockLauncher(config)))

    def saved(self):
        return json.loads(config_module.settings_path().read_text(encoding="utf-8"))


class SavingTests(TempData):
    def test_with_the_model_stopped_a_change_applies_at_once_and_is_written(self):
        station = self.station()
        result = station.save_settings({"api_host": "0.0.0.0", "slots": 4, "close_action": "keep"})
        self.assertEqual(result, {"ok": True, "changed": ["api_host", "close_action", "slots"], "pending": [],
                                  "after_restart": [], "clients": {}})
        self.assertEqual((station.config.api_host, station.config.slots, station.config.close_action),
                         ("0.0.0.0", 4, "keep"))
        self.assertEqual(self.saved(), {"api_host": "0.0.0.0", "slots": 4, "close_action": "keep"})

    def test_while_the_model_runs_its_settings_wait_for_the_next_start(self):
        station = self.station()
        station.supervisor.state = "ready"
        result = station.save_settings({"api_host": "0.0.0.0", "api_port": 8003, "spec": "dflash2", "autostart": False})
        self.assertEqual(result["pending"], ["api_host", "api_port", "spec"])
        self.assertEqual((station.config.bind_host, station.config.api_port, station.config.spec),
                         ("127.0.0.1", 8000, "dspine"))
        self.assertFalse(station.config.autostart)
        self.assertEqual(self.saved()["api_port"], 8003)
        self.assertEqual(station.settings_json()["values"]["api_port"], 8003)
        self.assertEqual(station.state_json()["settings_pending"], ["api_host", "api_port", "spec"])
        station.supervisor.before_start()
        self.assertEqual((station.config.bind_host, station.config.api_port, station.config.spec, station.pending),
                         ("0.0.0.0", 8003, "dflash2", {}))

    def test_a_change_taken_back_before_the_restart_leaves_nothing_waiting(self):
        station = self.station()
        station.supervisor.state = "ready"
        station.save_settings({"slots": 4})
        self.assertEqual(station.save_settings({"slots": 1})["pending"], [])

    def test_the_dashboard_port_waits_for_the_next_start_of_the_app(self):
        station = self.station()
        result = station.save_settings({"station_port": 8020})
        self.assertEqual(result["after_restart"], ["station_port"])
        self.assertEqual(station.config.station_port, 8010)
        self.assertEqual(self.saved(), {"station_port": 8020})

    def test_an_invalid_value_changes_nothing(self):
        station = self.station()
        result = station.save_settings({"api_host": "10.9.9", "slots": 4})
        self.assertEqual((result["ok"], result["field"]), (False, "api_host"))
        self.assertEqual(station.config.slots, 1)
        self.assertFalse(config_module.settings_path().exists())

    def test_the_mock_writes_no_file(self):
        station = self.station(mock=True, api_port=free_port(), station_port=free_port())
        self.assertTrue(station.save_settings({"slots": 4})["ok"])
        self.assertEqual(station.config.slots, 4)
        self.assertFalse(config_module.settings_path().exists())

    def test_the_endpoints_need_the_token_of_the_page(self):
        station = self.station(mock=True, api_port=free_port(), station_port=free_port())
        station.serve()
        self.addCleanup(station.shutdown)
        self.assertEqual(request(station, "/api/settings", token=False)[0], 403)
        self.assertEqual(request(station, "/api/settings", method="POST", body={"values": {}}, token=False)[0], 403)
        status, body = request(station, "/api/settings")
        loaded = json.loads(body)
        self.assertEqual((status, loaded["values"]["api_host"], loaded["file"]), (200, "127.0.0.1", ""))
        status, body = request(station, "/api/settings", method="POST", body={"values": {"api_port": 80}})
        self.assertEqual((status, json.loads(body)["field"]), (200, "api_port"))
        self.assertEqual(request(station, "/api/settings", method="POST", body={"values": []})[0], 400)


class NetworkTests(TempData):
    """Firewall rule on Windows; plain log notice on Linux."""

    def run_prepare(self, check_code=0, state=False, platform_name="nt", **overrides):
        config = Config(**overrides)
        supervisor = Supervisor(config, MockLauncher(config))
        calls = []

        def fake(script, arguments, elevated):
            calls.append((arguments, elevated))
            return check_code if not elevated else 0

        if state:
            folder = config_module.data_dir() / "logs"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / LAN_STATE).write_text("{}", encoding="utf-8")
        with mock.patch.object(supervisor_module, "IS_WINDOWS", platform_name == "nt"), \
                mock.patch.object(supervisor, "_run_lan_script", side_effect=fake):
            supervisor._prepare_network()
        return calls, [line["text"] for line in supervisor.log.since(0)]

    def test_local_api_needs_no_firewall_rule(self):
        self.assertEqual(self.run_prepare()[0], [])

    def test_windows_checks_and_adds_firewall_rule_for_shared_api(self):
        calls, log = self.run_prepare(api_host="192.168.1.20", api_port=8003)
        self.assertEqual(calls, [(["-Check", "-ListenAddress", "192.168.1.20", "-Port8000", "8003"], False)])
        self.assertIn("open for 192.168.1.20, port 8003", log[-1])

        calls2, _ = self.run_prepare(check_code=2, api_host="0.0.0.0")
        self.assertEqual([elevated for _, elevated in calls2], [False, True])
        self.assertEqual(calls2[1][0], ["-ListenAddress", "0.0.0.0", "-Port8000", "8000"])

    def test_windows_removes_firewall_rule_when_returning_to_local(self):
        calls, _ = self.run_prepare(state=True)
        self.assertEqual(calls, [(["-Remove"], True)])

    def test_linux_logs_where_the_api_listens_without_running_powershell(self):
        calls, log = self.run_prepare(platform_name="posix", api_host="0.0.0.0")
        self.assertEqual(calls, [])
        self.assertIn("all network interfaces", log[-1])


class ApiKeyTests(TempData):
    KEY = "qs-0123456789abcdefghijklmnopqrstuv"

    def test_a_key_must_fit_into_a_header(self):
        config = Config()
        for key in ("short", "has a space in it", "quote\"inside-the-key", "x" * 129):
            self.assertEqual(settings.validate(config, settings.values(config), {"api_key": key}, [])[2], "api_key", key)
            with self.assertRaises(ValueError):
                Config(api_key=key).validate()
        for key in ("", self.KEY, "sk-proj_ABC.def~ghi+jkl/mno="):
            self.assertEqual(settings.validate(config, settings.values(config), {"api_key": key}, [])[1], "", key)

    def test_the_server_gets_the_key_through_its_environment_not_its_command_line(self):
        config = Config(prefix=str(self.home), weights="gittensor", api_key=self.KEY)
        launcher = Q27Launcher(config)
        with mock.patch.dict(os.environ, {"QWEN_STATION_API_KEY": "from-desktop"}):
            env = launcher.environment()
            self.assertEqual(env["QWEN_STATION_API_KEY"], self.KEY)
            self.assertNotIn(self.KEY, " ".join(launcher.command(PRESETS["262k"])))
            config.api_key = ""
            self.assertNotIn("QWEN_STATION_API_KEY", launcher.environment())

    def test_the_check_for_a_running_model_sends_the_key(self):
        config = Config(api_key=self.KEY)
        supervisor = Supervisor(config, MockLauncher(config))
        with mock.patch.object(supervisor_module, "http_get", return_value=(401, b"")) as get:
            supervisor.probe_api()
        self.assertEqual(get.call_args.kwargs["key"], self.KEY)

    def test_a_saved_key_is_never_shown_again_only_a_hint(self):
        station = self.station(api_key=self.KEY)
        state, menu = station.state_json(), station.settings_json()
        self.assertEqual((state["api"]["key_hint"], menu["key_hint"]), ("qs-01…tuv", "qs-01…tuv"))
        self.assertNotIn("api_key", menu["values"])
        for answer in (state, menu):
            self.assertNotIn(self.KEY, json.dumps(answer))
        self.assertEqual(self.station().settings_json()["key_hint"], "")

    def test_other_settings_can_be_saved_without_touching_the_key(self):
        station = self.station(api_key=self.KEY)
        self.assertEqual(station.save_settings({"slots": 4})["changed"], ["slots"])
        self.assertEqual(station.config.api_key, self.KEY)
        self.assertEqual(station.save_settings({"api_key": ""})["changed"], ["api_key"])
        self.assertEqual(station.config.api_key, "")

    def test_opencode_gets_key_file_reference_and_pi_gets_key(self):
        key_file = self.home / "api-key"
        opencode, pi = self.home / "opencode.json", self.home / "pi" / "models.json"
        pi.parent.mkdir()
        result = clients.register_all("http://127.0.0.1:8000/v1", 262144, 1, opencode_file=opencode, pi_file=pi,
                                      api_key=self.KEY, key_file=key_file, agents=["opencode", "pi"])
        self.assertEqual([result["opencode"]["status"], result["pi"]["status"]], ["ok", "ok"])
        self.assertEqual(key_file.read_text(encoding="ascii"), self.KEY)
        written = opencode.read_text(encoding="utf-8")
        self.assertNotIn(self.KEY, written)
        reference = clients.key_reference(key_file)
        self.assertEqual(json.loads(written)["provider"]["vllm"]["options"]["apiKey"], reference)
        self.assertEqual(json.loads(pi.read_text(encoding="utf-8"))["providers"]["vllm"]["apiKey"], self.KEY)


class MainSessionFirstTests(TempData):
    """Main session first: full context and priority for main, dedicated context window for subagents."""

    def preflight(self, free_gib, total_gib=31.84, **overrides):
        config = Config(weights="gittensor", autostart=False, open_window=False, register_clients=False, **overrides)
        supervisor = Supervisor(config, MockLauncher(config))
        row = {"index": 0, "name": "NVIDIA GeForce RTX 5090",
               "mem_total": int(total_gib * 1024), "mem_free": int(free_gib * 1024)}
        with mock.patch.object(supervisor_module.gpu, "query_once", return_value=[row]), \
                mock.patch.object(supervisor_module.gpu, "gpu_processes", return_value=[]):
            supervisor.run_preflight("free")
        return supervisor.effective_preset()

    def test_main_first_and_subagent_context_settings_validate_and_persist(self):
        self.assertFalse(Config().main_first)
        self.assertEqual(Config().subagent_context, 0)
        self.assertIn("main_first", settings.MODEL_KEYS)
        self.assertIn("subagent_context", settings.MODEL_KEYS)
        station = self.station()
        station.supervisor.state = "ready"
        result = station.save_settings({"slots": 2, "main_first": True, "subagent_context": 131072})
        self.assertEqual(result["pending"], ["main_first", "slots", "subagent_context"])
        self.assertEqual(settings.validate(Config(), settings.values(Config()), {"main_first": "yes"}, [])[2],
                         "main_first")
        self.assertEqual(settings.validate(Config(), settings.values(Config()), {"subagent_context": 1000}, [])[2],
                         "subagent_context")
        self.assertEqual(settings.validate(Config(), settings.values(Config()), {"subagent_context": 98304}, [])[1], "")

    def test_subagents_get_room_beside_main_or_explicit_cap(self):
        # Desktop RTX 5090 (~26.6 GiB free of 31.84 GiB, NVFP4 KV): ~160K fits cleanly beside full 262K main.
        desktop = self.preflight(26.6, slots=2, main_first=True)
        self.assertTrue(150000 < desktop["subagent_context"] < 175000, desktop["subagent_context"])
        self.assertEqual(desktop["subagent_context"] % 1024, 0)
        self.assertTrue(desktop["subagent_fits"])

        # Explicit cap of 98K fits comfortably on desktop NVFP4.
        capped = self.preflight(26.6, slots=2, main_first=True, subagent_context=98304)
        self.assertEqual((capped["subagent_context"], capped["subagent_fits"]), (98304, True))

        # Tight FP8 KV on desktop: subagent clamps to 65K minimum and reports fits=False.
        fp8 = self.preflight(26.6, slots=2, main_first=True, kv_cache="fp8")
        self.assertEqual((fp8["subagent_context"], fp8["subagent_fits"]), (65536, False))

        # Inactive with 1 slot or when main_first is off.
        self.assertNotIn("subagent_context", self.preflight(26.6, slots=1, main_first=True))
        self.assertNotIn("subagent_context", self.preflight(26.6, slots=2, main_first=False))

    def test_launcher_environment_and_dashboard_expose_subagent_config(self):
        preset = self.preflight(26.6, slots=2, main_first=True, subagent_context=131072)
        launcher = Q27Launcher(Config(prefix=str(self.home), weights="gittensor", slots=2, main_first=True, subagent_context=131072))
        env = launcher.environment(preset)
        self.assertEqual(env["QWEN_STATION_SUBAGENT_MODEL"], config_module.SUBAGENT_MODEL_ID)
        self.assertEqual(env["QWEN_STATION_MAIN_FIRST"], "1")
        self.assertEqual(env["QWEN_STATION_SUBAGENT_CONTEXT"], "131072")

        env_off = launcher.environment({"context": 262144})
        self.assertEqual(env_off["QWEN_STATION_SUBAGENT_MODEL"], config_module.SUBAGENT_MODEL_ID)
        self.assertEqual(env_off["QWEN_STATION_MAIN_FIRST"], "0")
        self.assertEqual(env_off["QWEN_STATION_SUBAGENT_CONTEXT"], "0")

        station = self.station(weights="gittensor", slots=2, main_first=True, subagent_context=98304)
        model = station.state_json()["model"]
        self.assertEqual((model["subagent_id"], model["subagent_context"]),
                         (config_module.SUBAGENT_MODEL_ID, 98304))
        self.assertEqual(station.settings_json()["subagent_model"], config_module.SUBAGENT_MODEL_ID)
        self.assertIsNone(self.station(weights="gittensor", slots=2).state_json()["model"]["subagent_context"])

    def test_runner_path_syncs_updated_bundled_runner(self):
        engine_dir = self.home / "engine"
        engine_dir.mkdir()
        installed = engine_dir / "q27_runner.py"
        installed.write_text("# stale v3.0.0-q27.1 runner\n", encoding="utf-8")
        launcher = Q27Launcher(Config(prefix=str(self.home)))
        resolved = launcher.runner_path()
        self.assertEqual(resolved, installed)
        self.assertIn("_install_subagent", installed.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
