import hashlib
import io
import tempfile
import json
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from qwen_station import clients, metrics, q27_engine, qwen4
from qwen_station.config import Config, MODEL_ID, load_config
from qwen_station.setup import Q27Setup
from qwen_station.supervisor import LogBuffer, Q27Launcher, Supervisor


class Qwen4Tests(unittest.TestCase):
    def test_first_launch_and_saved_or_cli_model_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = root / "settings.json"
            with patch("qwen_station.config.app_dir", return_value=root), \
                    patch("qwen_station.config.settings_path", return_value=settings):
                fresh = load_config()
                self.assertEqual((fresh.weights, fresh.model_id, fresh.engine_label),
                                 ("qwen4-basalt", "qwen4-35b-a3b-nvfp4", "Basalt 0.6.2"))
                self.assertEqual(fresh.qwen4_tuning.pool_tokens, 1048576)
                settings.write_text('{"slots": 2}', encoding="utf-8")
                self.assertEqual(load_config().weights, fresh.weights)
                saved = '{"weights": "gittensor", "slots": 2}'
                settings.write_text(saved, encoding="utf-8")
                restored = load_config()
                self.assertEqual((restored.weights, restored.slots), ("gittensor", 2))
                self.assertEqual(load_config(overrides={"weights": "qwen4-q8"}).weights, "qwen4-q8")
                self.assertEqual(settings.read_text(encoding="utf-8"), saved)

    def test_basalt_owns_its_model_and_respects_settings(self):
        config = Config(prefix="station", weights="qwen4-basalt", slots=6, basalt_memory="ssd",
                        spec="none", vision=False, api_key="test-key", api_port=9999)
        launcher = Q27Launcher(config)
        server = Supervisor(config, launcher=launcher)
        args = launcher.command(server.effective_preset())
        self.assertEqual(config.engine_label, "Basalt 0.6.2")
        self.assertEqual(config.active_slots, 4)
        self.assertIn("ssd", args)
        self.assertEqual(args[args.index("--max-context") + 1], "1048576")
        self.assertEqual(args[args.index("--port") + 1], "9999")
        self.assertEqual(args[args.index("--vision") + 1], "off")
        self.assertEqual(args[args.index("--spec") + 1], "0")
        self.assertNotIn(config.api_key, args)
        self.assertNotIn("--expert-cache", args)
        launcher.card = {"mem_free": 12288}
        limited = launcher.command(server.effective_preset())
        self.assertEqual(limited[limited.index("--expert-cache") + 1], "3640")
        self.assertIn("--diag-fixed-experts", limited)
        self.assertEqual(limited[limited.index("--max-context") + 1], "1048576")
        launcher.card = {"mem_free": 30000}
        self.assertNotIn("--expert-cache", launcher.command(server.effective_preset()))
        self.assertEqual(launcher.environment()["QWEN_STATION_BASALT_API_KEY"], config.api_key)
        with patch("qwen_station.supervisor.http_get", side_effect=[
                (200, json.dumps({"data": [{"id": config.model_id}]}).encode()), (200, b"{}")]):
            self.assertEqual(server.probe_api()[0], "foreign")

    def test_selecting_and_leaving_qwen4_in_the_same_launcher(self):
        config = Config(prefix="station", weights=qwen4.KEY, slots=2, main_first=True)
        launcher = Q27Launcher(config)
        supervisor = Supervisor(config, launcher=launcher)
        preset = supervisor.effective_preset()
        self.assertNotIn("subagent_context", preset)
        self.assertEqual(preset["context"] * config.active_slots, qwen4.NATIVE_CONTEXT)
        args = launcher.command(preset)
        self.assertIn(qwen4.MODEL_ID, args)
        self.assertIn(str(launcher.weights_path() / qwen4.BASE), args)
        self.assertNotIn("--draft-dir", args)
        self.assertIn("--mmproj", args)
        config.vision = False
        config.spec = "none"
        args = launcher.command(preset)
        self.assertNotIn("-md", args)
        self.assertNotIn("--mmproj", args)
        config.weights = "gittensor"
        self.assertEqual(config.model_id, MODEL_ID)
        self.assertIn("--runtime-dir", launcher.command(supervisor.effective_preset()))

    def test_default_coding_window_never_splits_across_agents(self):
        for key in qwen4.GGUF_PROFILES:
            config = Config(prefix="station", weights=key, slots=8, main_first=True)
            server = Supervisor(config, launcher=Q27Launcher(config))
            preset = server.effective_preset()
            args = server.launcher.command(preset)
            self.assertEqual(config.active_slots, 1)
            self.assertEqual(preset["context"], 1048576)
            self.assertEqual(args[args.index("--ctx-size") + 1], "1048576")
            self.assertEqual(args[args.index("--parallel") + 1], "1")
            self.assertEqual(args[args.index("--cache-type-k") + 1], "nvfp4")
            self.assertEqual(args[args.index("--cache-type-v") + 1], "nvfp4")
            self.assertIn("--no-context-shift", args)
            self.assertNotIn("-md", args)
            model = clients.apply_opencode({}, config.api_base_url, preset["context"], 1,
                                           model_id=config.model_id)["provider"][clients.PROVIDER_ID]["models"][config.model_id]
            self.assertEqual(model["limit"], {"context": 1048576, "output": 32768})
            config.qwen4_profile = "throughput"
            self.assertEqual(config.active_slots, 2)
            self.assertEqual(server.effective_preset()["context"], qwen4.PROFILES[key]["modes"]["throughput"].pool_tokens // 2)
            self.assertEqual(config.effective_spec, "mtp")

    def test_coding_offloads_more_experts_under_vram_pressure(self):
        for key, profile in qwen4.GGUF_PROFILES.items():
            config = Config(prefix="station", weights=key, slots=2)
            launcher = Q27Launcher(config)
            tuning = config.qwen4_tuning
            launcher.card = {"mem_free": tuning.min_free_mib - profile["expert_layer_mib"] - 1}
            args = launcher.command(Supervisor(config, launcher=launcher).effective_preset())
            self.assertEqual(int(args[args.index("--n-cpu-moe") + 1]), tuning.cpu_layers + 2)
            self.assertEqual(args[args.index("--ctx-size") + 1], "1048576")
            layers, minimum = qwen4.expert_placement(config, 0)
            self.assertEqual(layers, 40)
            self.assertGreater(minimum, 0)
            launcher.card = {"mem_free": 11500}
            args = launcher.command(Supervisor(config, launcher=launcher).effective_preset())
            self.assertEqual(args[args.index("--ubatch-size") + 1], "128")
            self.assertEqual(args[args.index("--ctx-size") + 1], "1048576")
            self.assertLessEqual(minimum, 11500)
            self.assertEqual(qwen4.expert_placement(config, None)[0], tuning.cpu_layers)

    def test_ram_coding_keeps_host_weights_and_full_nvfp4_gpu_cache(self):
        for key, profile in qwen4.GGUF_PROFILES.items():
            config = Config(prefix="station", weights=key, slots=8, qwen4_profile="coding-ram")
            config.validate()
            launcher = Q27Launcher(config)
            tuning = config.qwen4_tuning
            launcher.card = {"mem_free": tuning.min_free_mib - 1}
            args = launcher.command(Supervisor(config, launcher=launcher).effective_preset())
            for flag, value in (("--device", "CUDA0"), ("--ctx-size", "1048576"), ("--parallel", "1"),
                                ("--cache-type-k", "nvfp4"), ("--cache-type-v", "nvfp4"),
                                ("--load-mode", "none"), ("--lazy-mode", "off"), ("--cache-ram", "24576"),
                                ("-ot", "per_layer_token_embd=CPU"), ("--n-cpu-moe", str(tuning.cpu_layers + 1))):
                self.assertEqual(args[args.index(flag) + 1], value, key)
            self.assertEqual("--ple" in args, bool(profile["ple"]))
            self.assertNotIn("--no-kv-offload", args)
            self.assertEqual(config.effective_spec, "none")

    def test_matching_external_qwen4_satisfies_setup_without_native_weights(self):
        from qwen_station.app import Station
        with tempfile.TemporaryDirectory() as folder:
            config = Config(prefix=folder, weights="qwen4-nvfp4", register_clients=False)
            station = Station(config)
            cards = {"data": [{"id": config.model_id}]}
            with patch("qwen_station.supervisor.http_get", return_value=(200, json.dumps(cards).encode())), \
                 patch("qwen_station.setup.installer.install_needed", return_value=False):
                self.assertEqual(station.setup.check(), "done")
                self.assertFalse(station._external_qwen4_ready("qwen4-q8"))
                config.weights = "qwen4-q8"
                with patch.object(station.setup, "prerequisites", return_value=[]):
                    self.assertEqual(station.setup.check(), "needed")

    def test_agent_slots_share_one_full_context_for_every_quant(self):
        for key in qwen4.GGUF_PROFILES:
            config = Config(prefix="station", weights=key, slots=4, qwen4_profile="coding-agents")
            launcher = Q27Launcher(config)
            server = Supervisor(config, launcher=launcher)
            config.validate()
            preset = server.effective_preset()
            args = launcher.command(preset)
            self.assertEqual(preset["context"], 1048576)
            self.assertEqual(args[args.index("--ctx-size") + 1], "1048576")
            self.assertEqual(args[args.index("--parallel") + 1], "4")
            self.assertIn("--kv-unified", args)
            self.assertEqual(args[args.index("--load-mode") + 1], "none")
            self.assertEqual(config.effective_spec, "none")
            self.assertNotIn("subagent_context", preset)

    def test_agent_slot_metrics_use_engine_capacity_and_active_ids(self):
        slots = [{"id": i, "n_ctx": 1048576, "ctx_used": 6000, "is_processing": i < 2,
                  "state": "decoding", "generated": 11, "prompt_tokens": 5989} for i in range(4)]
        snap = metrics.extract({"basalt_generation_tokens_total": [({}, 100)]}, slots, shared_capacity=2000000)
        self.assertEqual(snap["kv_pool"]["pool_tokens"], 2000000)
        self.assertEqual(snap["kv_pool"]["free_tokens"], 1976000)
        self.assertEqual([(r["rid"], r["role"], r["out"]) for r in snap["seqs"]],
                         [("Slot 1", "agent", 11), ("Slot 2", "agent", 11)])

    def test_adopted_server_reports_its_actual_context_to_clients(self):
        config = Config(prefix="station", weights="qwen4-q6", register_clients=False)
        server = Supervisor(config, launcher=Q27Launcher(config))
        props = b'{"total_slots": 2, "default_generation_settings": {"n_ctx": 32768}}'
        with patch("qwen_station.supervisor.http_get", return_value=(200, props)):
            server._adopt({"id": config.model_id, "meta": {"n_ctx_train": 1048576}})
        self.assertEqual(server.snapshot()["context"], 32768)
        self.assertEqual(server.snapshot()["max_seqs"], 2)

    def test_adopt_basalt_reports_the_external_runtime_and_metrics(self):
        config = Config(prefix="station", weights="qwen4-nvfp4", register_clients=False)
        server = Supervisor(config, launcher=Q27Launcher(config))
        props = {"basalt": {"version": "0.6.2"}, "modalities": {"vision": False}, "total_slots": 1,
                 "default_generation_settings": {"n_ctx": 1048576}}
        info = {"engine": {"kv": "nvfp4", "mtp_max": 8}}
        with patch("qwen_station.supervisor.http_get", side_effect=[(200, json.dumps(p).encode()) for p in (props, info)]):
            server._adopt({"id": config.model_id})
        state = server.snapshot()
        self.assertEqual((state["context"], state["max_seqs"]), (1048576, 1))
        self.assertEqual(state["facts"]["external_engine"], "Basalt 0.6.2")
        self.assertEqual(state["facts"]["external_kv"], "NVFP4")
        self.assertEqual(state["facts"]["external_spec"], "engine")
        self.assertFalse(state["facts"]["external_vision"])
        body = """basalt_generation_tokens_total{model_name="qwen4"} 60
basalt_prompt_tokens_total{model_name="qwen4"} 1000
basalt_requests_running{model_name="qwen4"} 1
basalt_decode_tokens_per_second{model_name="qwen4"} 305
basalt_prefix_cache_hit_tokens_total{model_name="qwen4"} 400
basalt_draft_tokens_total{model_name="qwen4"} 80
basalt_draft_tokens_accepted_total{model_name="qwen4"} 55
basalt_requests_finished_total{model_name="qwen4",finished_reason="stop"} 2
"""
        snap = metrics.extract(metrics.parse_prometheus(body), [{"n_ctx": 1048576, "ctx_used": 1060}])
        self.assertEqual((snap["engine"], snap["requests"], snap["prefill_tokens"]), ("Basalt", 2, 600))
        self.assertEqual((snap["generation_tokens"], snap["accepted_tokens"], snap["draft_tokens"]), (60, 55, 80))
        self.assertEqual(snap["kv_pool"]["cache_tokens"], 1060)
        self.assertEqual(metrics.Tracker().update(snap)["tps"], 305)

    def test_runtime_requires_both_verified_archives_even_with_an_upstream_server(self):
        def zipped(name):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as archive:
                archive.writestr(name, b"runtime")
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            server = qwen4.executable(prefix)
            previous = server.parent.parent / f"llama-{qwen4.BUILD}" / server.name
            previous.parent.mkdir(parents=True)
            previous.write_bytes(b"stock runtime")
            native = zipped(server.name)
            cuda = zipped("cudart.dll")
            assets = {"native.zip": hashlib.sha256(native).hexdigest(),
                      "cudart-test.zip": hashlib.sha256(cuda).hexdigest()}
            urls = []

            def response(url, timeout):
                urls.append(url)
                body = io.BytesIO(cuda if "cudart-test" in url else native)
                body.headers = {"Content-Length": str(len(body.getvalue()))}
                return body

            def install():
                qwen4.install_runtime(prefix, lambda *_: None, lambda: False, lambda *_: None)

            with patch.dict(qwen4.ASSETS, windows=assets, linux=assets), patch("urllib.request.urlopen", response):
                with patch.dict(assets, {"cudart-test.zip": "0" * 64}), self.assertRaisesRegex(ValueError, "SHA256"):
                    install()
                self.assertFalse(server.parent.exists())
                with self.assertRaises(InterruptedError):
                    qwen4.install_runtime(prefix, lambda *_: None, lambda: True, lambda *_: None)
                self.assertFalse(server.parent.exists())
                install()
                self.assertEqual(server.read_bytes(), b"runtime")
                self.assertTrue((server.parent / "cudart.dll").is_file())
                self.assertEqual(previous.read_bytes(), b"stock runtime")
                install()
            self.assertEqual(len(urls), 4)
            self.assertEqual(urls[0], qwen4.ENGINE_RELEASE + "/native.zip")
            self.assertIn(f"/ggml-org/llama.cpp/releases/download/{qwen4.BUILD}/", urls[1])

    def test_setup_requires_the_selected_files_and_skips_q27_drafter(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(prefix=tmp, weights=qwen4.KEY)
            setup = Q27Setup(config, LogBuffer())
            root = Path(tmp)
            target = root / "models" / qwen4.PROFILES[qwen4.KEY]["dir"]
            target.mkdir(parents=True)
            sizes = {name: 4 for name in qwen4.PROFILES[qwen4.KEY]["files"]}
            with patch.dict(qwen4.PROFILES[qwen4.KEY], files=sizes):
                for name in sizes:
                    (target / name).write_bytes(b"GGUF")
                self.assertEqual(setup.installed_weights(), {qwen4.KEY})
                self.assertTrue(setup._models_ready(root))
                (target / qwen4.BASE).write_bytes(b"G")
                self.assertFalse(setup._models_ready(root))
                with patch("qwen_station.setup.q27_engine.download_repo") as download:
                    setup._prepare_target(root)
                    setup._prepare_drafter(root)
                    self.assertEqual(download.call_count, 1)
                    self.assertEqual(download.call_args.kwargs["include"], sizes)

    def test_each_quant_uses_its_own_alias_weights_and_cpu_experts(self):
        for key, profile in qwen4.GGUF_PROFILES.items():
            with self.subTest(key=key):
                config = Config(prefix="station", weights=key, qwen4_profile="throughput")
                launcher = Q27Launcher(config)
                args = launcher.command({"context": 8192})
                self.assertEqual(args[args.index("--alias") + 1], profile["model_id"])
                self.assertEqual(args[args.index("--cache-type-k") + 1], "nvfp4")
                self.assertEqual(args[args.index("--cache-type-v") + 1], "nvfp4")
                self.assertEqual(Path(args[args.index("--model") + 1]).name, profile["base"])
                self.assertEqual(args[args.index("--spec-draft-type-k") + 1], "nvfp4")
                self.assertEqual(args[args.index("--spec-draft-type-v") + 1], "nvfp4")
                if profile["mtp"]:
                    self.assertEqual(Path(args[args.index("-md") + 1]).name, profile["mtp"])
                else:
                    self.assertEqual(key, "qwen4-nvfp4")
                    self.assertIn("draft-mtp", args)
                    self.assertNotIn("-md", args)
                    self.assertEqual(Path(args[args.index("--ple") + 1]).name, qwen4.NV_PLE)
                self.assertEqual(Path(args[args.index("--mmproj") + 1]).name, profile["vision"])
                self.assertEqual(int(args[args.index("--n-cpu-moe") + 1]) if "--n-cpu-moe" in args else 0,
                                 config.qwen4_tuning.cpu_layers)
                self.assertEqual(profile["bytes"], sum(profile["files"].values()))

    def test_shared_files_do_not_mark_other_quantizations_as_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(prefix=tmp, weights="qwen4-q6")
            setup = Q27Setup(config, LogBuffer())
            q6 = qwen4.PROFILES["qwen4-q6"]
            q8 = qwen4.PROFILES["qwen4-q8"]
            self.assertEqual(q6["dir"], q8["dir"])
            self.assertEqual(q6["mtp"], q8["mtp"])
            folder = Path(tmp) / "models" / q6["dir"]
            folder.mkdir(parents=True)
            sizes = {name: 4 for name in qwen4.SIZES}
            with patch.dict(q6, files={name: sizes[name] for name in q6["files"]}), \
                 patch.dict(q8, files={name: sizes[name] for name in q8["files"]}):
                for name in q6["files"]:
                    (folder / name).write_bytes(b"GGUF")
                self.assertEqual(setup.installed_weights(), {"qwen4-q6"})
                (folder / q8["base"]).write_bytes(b"GGUF")
                self.assertEqual(setup.installed_weights(), {"qwen4-q6", "qwen4-q8"})

    def test_clients_use_the_served_id_and_keep_previous_model_entry(self):
        existing = clients.apply_opencode({}, "http://localhost/v1", 262144, 1)
        result = clients.apply_opencode(existing, "http://localhost/v1", 65536, 1, model_id=qwen4.MODEL_ID)
        models = result["provider"][clients.PROVIDER_ID]["models"]
        self.assertEqual(models[MODEL_ID], existing["provider"][clients.PROVIDER_ID]["models"][MODEL_ID])
        self.assertEqual(models[qwen4.MODEL_ID]["options"]["reasoningEffort"], "high")
        self.assertEqual(models[qwen4.MODEL_ID]["limit"]["context"], 65536)

    def test_queued_coding_requests_keep_custom_opencode_header_timeouts(self):
        def register(config):
            return clients.apply_opencode(config, "http://localhost/v1", qwen4.NATIVE_CONTEXT, 1, model_id=qwen4.MODEL_ID)

        cfg = register({})
        options = cfg["provider"][clients.PROVIDER_ID]["options"]
        self.assertEqual(options["headerTimeout"], qwen4.CODING_TIMEOUT_SECONDS * 1000)
        options["headerTimeout"] = 90000
        self.assertEqual(register(cfg)["provider"][clients.PROVIDER_ID]["options"]["headerTimeout"], 90000)

    def test_completed_partial_file_is_verified_and_only_selected_quant_is_fetched(self):
        blob = b"GGUF-small-fixture"
        selected = {"path": qwen4.BASE, "size": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
        other = dict(selected, path="Qwen4-35B-A3B-BF16.gguf")
        with tempfile.TemporaryDirectory() as tmp, patch.object(q27_engine, "list_repo_files", return_value=[selected, other]):
            root = Path(tmp)
            (root / (qwen4.BASE + ".part")).write_bytes(blob)
            with patch("urllib.request.urlopen", side_effect=AssertionError("Unexpected download")):
                q27_engine.download_repo("org/model", "revision", root, include={qwen4.BASE: len(blob)})
            self.assertEqual((root / qwen4.BASE).read_bytes(), blob)
            self.assertFalse((root / other["path"]).exists())

    def test_dashboard_kv_counts_active_and_retained_tokens_across_slots(self):
        slots = [{"n_ctx": 65536, "n_prompt_tokens": 32768, "is_processing": True},
                 {"n_ctx": 65536, "n_prompt_tokens": 16384, "is_processing": False}]
        snapshot = metrics.extract({"llamacpp:requests_processing": [({}, 1)]}, slots)
        pool = metrics.Tracker().update(snapshot)["kv_pool"]
        self.assertEqual((pool["pool_tokens"], pool["active_tokens"], pool["cache_tokens"], pool["free_tokens"]),
                         (131072, 32768, 16384, 81920))

    def test_llama_metrics_reach_the_tracker(self):
        samples = metrics.parse_prometheus("llamacpp:tokens_predicted_total 144\nllamacpp:requests_processing 1\n")
        snapshot = metrics.extract(samples)
        self.assertEqual(snapshot["engine"], "llama.cpp")
        tracker = metrics.Tracker()
        self.assertEqual(tracker.update(snapshot)["running"], 1)
        self.assertEqual(tracker.totals()["generation_tokens"], 144)
