"""Dedicated tests for q27_engine.py (resumable SHA256 downloads, completeness) and q27_runner.py (API auth)."""

import tests.isolation  # noqa: F401
import hashlib
import importlib.util
import json
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from qwen_station import q27_engine

PROJECT = Path(__file__).resolve().parent.parent


def _load_runner():
    spec = importlib.util.spec_from_file_location("q27_runner_mod", PROJECT / "qwen_station" / "engine" / "q27_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CheckpointTests(unittest.TestCase):
    def test_single_and_sharded_checkpoint_completeness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(q27_engine.is_checkpoint_complete(root))
            (root / "config.json").write_text("{}", encoding="utf-8")
            self.assertFalse(q27_engine.is_checkpoint_complete(root))
            (root / "model.safetensors").write_bytes(b"ok")
            self.assertTrue(q27_engine.is_checkpoint_complete(root))

            sharded = root / "sharded"
            sharded.mkdir()
            (sharded / "config.json").write_text("{}", encoding="utf-8")
            (sharded / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "part-1.safetensors", "b": "part-2.safetensors"}}),
                encoding="utf-8",
            )
            (sharded / "part-1.safetensors").write_bytes(b"1")
            self.assertFalse(q27_engine.is_checkpoint_complete(sharded))
            (sharded / "part-2.safetensors").write_bytes(b"2")
            self.assertTrue(q27_engine.is_checkpoint_complete(sharded))


class ResumableDownloadTests(unittest.TestCase):
    def test_download_repo_resumes_part_file_and_verifies_sha256(self):
        payload = b"0123456789abcdef" * 1024
        sha = hashlib.sha256(payload).hexdigest()
        range_headers = []

        class FakeHF(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if "/api/models/" in self.path:
                    body = json.dumps([
                        {"type": "file", "path": "model.safetensors", "size": len(payload),
                         "lfs": {"size": len(payload), "oid": sha}},
                        {"type": "file", "path": "notes.png", "size": 10},
                    ]).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                rng = self.headers.get("Range", "")
                range_headers.append(rng)
                if rng.startswith("bytes="):
                    start = int(rng.split("=", 1)[1].split("-", 1)[0])
                    chunk = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = HTTPServer(("127.0.0.1", 0), FakeHF)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        real_urlopen = q27_engine.urllib.request.urlopen

        def redirect_urlopen(req, timeout=60):
            url = req.full_url.replace("https://huggingface.co", f"http://127.0.0.1:{port}")
            new_req = q27_engine.urllib.request.Request(url, headers=dict(req.header_items()))
            return real_urlopen(new_req, timeout=timeout)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "ckpt"
            dest.mkdir()
            # Pre-seed first 512 bytes as an interrupted .part download.
            (dest / "model.safetensors.part").write_bytes(payload[:512])
            ticks = []
            with mock.patch.object(q27_engine.urllib.request, "urlopen", side_effect=redirect_urlopen):
                q27_engine.download_repo("org/model", "abc123", dest, progress=lambda d, t: ticks.append((d, t)))
            self.assertEqual(range_headers, ["bytes=512-"])
            self.assertEqual((dest / "model.safetensors").read_bytes(), payload)
            self.assertFalse((dest / "notes.png").exists())  # skipped extension
            self.assertEqual(ticks[-1], (len(payload), len(payload)))


class RunnerAuthTests(unittest.TestCase):
    def test_auth_enforces_bearer_or_x_api_key_and_exempts_loopback_health(self):
        runner = _load_runner()
        calls = []

        class FakeHandler:
            def __init__(self, path, headers=None, client_ip="127.0.0.1"):
                self.path = path
                self.headers = headers or {}
                self.client_address = (client_ip, 12345)
                self.errors = []

            def _error(self, code, msg, kind="invalid_request_error"):
                self.errors.append((code, msg, kind))

            def do_GET(self):
                calls.append(("GET", self.path))

            def do_POST(self):
                calls.append(("POST", self.path))

        mod = types.SimpleNamespace(Handler=FakeHandler)
        runner._install_auth(mod, "qs-secret-token-1234")

        # Loopback /health & /metrics allowed without key
        h1 = FakeHandler("/health", {}, "127.0.0.1")
        h1.do_GET()
        self.assertEqual(calls[-1], ("GET", "/health"))
        self.assertEqual(h1.errors, [])

        # Non-loopback /health denied without key
        h2 = FakeHandler("/health", {}, "192.168.1.50")
        h2.do_GET()
        self.assertEqual(h2.errors[0][0], 401)

        # /v1/models denied without key even on loopback
        h3 = FakeHandler("/v1/models", {}, "127.0.0.1")
        h3.do_GET()
        self.assertEqual(h3.errors[0][0], 401)

        # Bearer token succeeds on POST
        h4 = FakeHandler("/v1/chat/completions", {"Authorization": "Bearer qs-secret-token-1234"}, "192.168.1.50")
        h4.do_POST()
        self.assertEqual(calls[-1], ("POST", "/v1/chat/completions"))
        self.assertEqual(h4.errors, [])

        # x-api-key succeeds on POST (Anthropic clients)
        h5 = FakeHandler("/v1/messages", {"x-api-key": "qs-secret-token-1234"}, "192.168.1.50")
        h5.do_POST()
        self.assertEqual(calls[-1], ("POST", "/v1/messages"))
        self.assertEqual(h5.errors, [])

        # Wrong key rejected
        h6 = FakeHandler("/v1/chat/completions", {"Authorization": "Bearer wrong"}, "127.0.0.1")
        h6.do_POST()
        self.assertEqual(h6.errors[0][0], 401)


class RunnerSubagentTests(unittest.TestCase):
    def _fake_server_module(self):
        class FakeApiError(Exception):
            def __init__(self, code, msg, kind="invalid_request_error"):
                super().__init__(msg)
                self.code, self.kind = code, kind

        class FakeServer:
            def __init__(self, max_tokens=262144):
                self.max_tokens = max_tokens

            def limit(self, n_prompt, anthropic=False):
                left = self.max_tokens - n_prompt - 16
                if left <= 0:
                    raise FakeApiError(400, "too long")
                return left

        class FakeEngineClient:
            def __init__(self):
                self.submitted = []

            def submit(self, req):
                self.submitted.append(req)
                return "req-1", None

        class FakeHandler:
            srv = FakeServer(262144)

            def __init__(self, path="/v1/models", headers=None, client_ip="127.0.0.1", engine=None):
                self.path = path
                self.headers = headers or {}
                self.client_address = (client_ip, 12345)
                self.responses = []
                self.errors = []
                self.engine = engine or FakeEngineClient()

            def _json(self, code, obj):
                self.responses.append((code, obj))

            def _error(self, code, msg, kind="invalid_request_error"):
                self.errors.append((code, msg, kind))

            def _model(self, body):
                m = body.get("model")
                return m if isinstance(m, str) and m else "qwen38-gittensor-dflash"

            def do_GET(self):
                self.responses.append((200, {"fallback": self.path}))

            def do_POST(self):
                self.responses.append((200, {"post": self.path}))

            def chat(self, body):
                left = self.srv.limit(body["prompt_len"])
                self.engine.submit({"ids": [1, 2], "max_new": left})
                self._json(200, {"left": left, "model": self._model(body)})

            def messages(self, body):
                left = self.srv.limit(body["prompt_len"], anthropic=True)
                self.engine.submit({"ids": [1, 2], "max_new": left})
                self._json(200, {"left": left, "model": self._model(body)})

            def tokenize(self, body):
                self._json(200, {"tokens": [1, 2], "count": 2, "max_model_len": self.srv.max_tokens})

        return types.SimpleNamespace(
            MODEL_NAME="qwen38-gittensor-dflash",
            SPEC_MARGIN=16,
            START_TIME=1700000000.0,
            ApiError=FakeApiError,
            Server=FakeServer,
            EngineClient=FakeEngineClient,
            Handler=FakeHandler,
        )

    def test_subagent_alias_lists_both_models_enforces_limit_and_tags_priority(self):
        runner = _load_runner()
        mod = self._fake_server_module()
        sub_id = "qwen38-gittensor-dflash-subagent"
        runner._install_subagent(mod, sub_id, subagent_context=131072, main_first=True)
        runner._install_auth(mod, "qs-secret-token-1234")

        auth = {"Authorization": "Bearer qs-secret-token-1234"}

        # Auth still protects /v1/models and /v1/models/<subagent>
        h_unauth = mod.Handler(f"/v1/models/{sub_id}", {}, "127.0.0.1")
        h_unauth.do_GET()
        self.assertEqual(h_unauth.errors[0][0], 401)

        # /v1/models lists both main (262144) and subagent (131072)
        h_list = mod.Handler("/v1/models", auth)
        h_list.do_GET()
        code, body = h_list.responses[-1]
        self.assertEqual(code, 200)
        by_id = {c["id"]: c["max_model_len"] for c in body["data"]}
        self.assertEqual(by_id, {"qwen38-gittensor-dflash": 262144, sub_id: 131072})

        # Individual card for subagent
        h_card = mod.Handler(f"/v1/models/{sub_id}", auth)
        h_card.do_GET()
        self.assertEqual(h_card.responses[-1][1]["max_model_len"], 131072)

        # Main request of 200K succeeds and gets priority 0
        eng = mod.EngineClient()
        h_main = mod.Handler("/v1/chat/completions", auth, engine=eng)
        h_main.chat({"model": "qwen38-gittensor-dflash", "prompt_len": 200000})
        self.assertEqual(eng.submitted[-1]["priority"], 0)
        self.assertEqual(h_main.responses[-1][1]["left"], 262144 - 200000 - 16)

        # Subagent request of 100K succeeds and gets priority 1
        h_sub_ok = mod.Handler("/v1/chat/completions", auth, engine=eng)
        h_sub_ok.chat({"model": sub_id, "prompt_len": 100000})
        self.assertEqual(eng.submitted[-1]["priority"], 1)
        self.assertEqual(h_sub_ok.responses[-1][1]["left"], 131072 - 100000 - 16)

        # Subagent request over 131K fails with OpenAI context-length error naming 131072
        h_sub_big = mod.Handler("/v1/chat/completions", auth, engine=eng)
        with self.assertRaises(mod.ApiError) as ctx:
            h_sub_big.chat({"model": sub_id, "prompt_len": 140000})
        self.assertEqual(ctx.exception.code, 400)
        self.assertIn("131072", str(ctx.exception))

        # Anthropic endpoint reports Anthropic format error
        h_anth = mod.Handler("/v1/messages", auth, engine=eng)
        with self.assertRaises(mod.ApiError) as ctx:
            h_anth.messages({"model": sub_id, "prompt_len": 140000})
        self.assertIn("prompt is too long", str(ctx.exception))
        self.assertIn(str(131072 - 16 - 1), str(ctx.exception))

        # /tokenize reports subagent max_model_len
        h_tok = mod.Handler("/tokenize", auth, engine=eng)
        h_tok.tokenize({"model": sub_id})
        self.assertEqual(h_tok.responses[-1][1]["max_model_len"], 131072)

    def test_subagent_alias_without_main_first_uses_full_context(self):
        runner = _load_runner()
        mod = self._fake_server_module()
        sub_id = "qwen38-gittensor-dflash-subagent"
        runner._install_subagent(mod, sub_id, subagent_context=0, main_first=False)
        h = mod.Handler(f"/v1/models/{sub_id}")
        h.do_GET()
        self.assertEqual(h.responses[-1][1]["max_model_len"], 262144)

    def test_worker_main_first_preempts_subagents_and_prioritizes_main(self):
        import collections

        runner = _load_runner()

        class FakeKvFull(Exception):
            pass

        class FakeImageError(Exception):
            pass

        class FakeSeq:
            def __init__(self, rid, req, now):
                self.rid = rid
                self.prompt = list(req["ids"])
                self.max_new = req.get("max_new", 64)
                self.arrival = now
                self.out = []
                self.eng_ids = list(self.prompt)
                self.started = False
                self.area = None
                self.phase = "prefill"
                self.fed = 0
                self.est_cached = 0
                self.at = []
                self.cached = None
                self.reusable = 0
                self.last_run = 0.0
                self.preempted = 0
                self.dead = False
                self.share_with = None
                self.share_len = 0
                self.held = False

            def rest(self):
                return len(self.eng_ids) - (self.fed if self.started else self.est_cached)

        class FakeEngine:
            pos = 100
            def checkpoint(self): pass
            def reset(self): pass
            def seq_suspend(self, area): pass

        class FakeScheduler:
            KvFull = FakeKvFull

            def __init__(self, max_seqs=2, kv_capacity=200):
                self.max_seqs = max_seqs
                self.kv_capacity = kv_capacity
                self.admit_kv = True
                self.min_tps = 0.0
                self.batch = True
                self.credit = 0.0
                self.waiting = collections.deque()
                self.alive = []
                self.by_id = {}
                self.cur = None
                self.held_until = (None, 0.0)
                self.blocked = None
                self.engine = FakeEngine()
                self.m = collections.Counter()
                self.suspended = []
                self.finished = []
                self._t = 1.0

            def send(self, *msg):
                pass

            def reusable(self, prompt):
                return 0

            def checkpoints(self, prompt, reusable):
                return []

            def submit(self, rid, req):
                self._t += 1.0
                s = FakeSeq(rid, req, self._t)
                # Simulate upstream prefix sharing with an existing waiting request
                if self.waiting:
                    s.share_with, s.share_len = self.waiting[0], 64
                self.by_id[rid] = s
                self.waiting.append(s)

            def can_prefill(self, s):
                o = s.share_with
                if not s.started and o is not None and not o.dead and o.phase == "prefill":
                    return False
                return True

            def kv_room(self, s):
                used = sum(len(o.eng_ids) for o in self.alive)
                return used + len(s.eng_ids) <= self.kv_capacity

            def admit(self, s):
                if self.alive and self.admit_kv and not self.kv_room(s):
                    self.blocked = "kv"
                    return False
                self.blocked = None
                return True

            def suspend(self, v):
                self.suspended.append(v.rid)
                v.started = False
                v.phase = "prefill"
                v.preempted += 1
                self.alive.remove(v)
                self.waiting.appendleft(v)
                v.held = False

            def finish(self, s, reason, save=True, notify=True):
                s.dead = True
                if s in self.alive:
                    self.alive.remove(s)
                self.finished.append((s.rid, reason))

            def prefill_turn(self, s):
                raise FakeKvFull()

            def decode_turn(self, s):
                return None

            def batch_turn(self, seqs):
                return None

        fake_worker = types.SimpleNamespace(
            PREFILL="prefill",
            DECODE="decode",
            ImageError=FakeImageError,
            Seq=FakeSeq,
            Scheduler=FakeScheduler,
            log=lambda msg: None,
        )
        runner._install_worker_main_first(fake_worker)

        # 1. Slot preemption: 2 subagents running -> main arrives -> latest subagent is suspended
        sched = FakeScheduler(max_seqs=2, kv_capacity=500)
        sched.submit("sub-1", {"ids": [1] * 50, "priority": 1})
        sched.submit("sub-2", {"ids": [1] * 50, "priority": 1})
        sched._admit_main_first()
        for s in sched.alive:
            s.started = True
            s.phase = "decode"
        self.assertEqual([s.rid for s in sched.alive], ["sub-1", "sub-2"])

        sched.submit("main-1", {"ids": [1] * 100, "priority": 0})
        sched._admit_main_first()
        self.assertEqual(sched.suspended, ["sub-2"])
        self.assertEqual([s.rid for s in sched.alive], ["sub-1", "main-1"])
        self.assertEqual([s.rid for s in sched.waiting], ["sub-2"])
        # Main prefill goes immediately even though sub-1 is decoding
        self.assertEqual(sched.pick()[0], "prefill")
        self.assertEqual(sched.pick()[1].rid, "main-1")

        # 2. KV preemption: 1 subagent holding KV, main needs more than remaining -> subagent suspended, no thrash
        sched2 = FakeScheduler(max_seqs=2, kv_capacity=200)
        sched2.submit("sub-a", {"ids": [1] * 120, "priority": 1})
        sched2._admit_main_first()
        sched2.alive[0].started = True
        sched2.submit("main-a", {"ids": [1] * 150, "priority": 0})
        sched2._admit_main_first()
        self.assertEqual(sched2.suspended, ["sub-a"])
        self.assertEqual([s.rid for s in sched2.alive], ["main-a"])
        self.assertEqual([s.rid for s in sched2.waiting], ["sub-a"])

        # 3. KvFull during execution always evicts subagent before main even when main arrived later
        sched3 = FakeScheduler(max_seqs=2, kv_capacity=500)
        sched3.submit("sub-old", {"ids": [1] * 50, "priority": 1})
        sched3.submit("main-new", {"ids": [1] * 50, "priority": 0})
        sched3._admit_main_first()
        for s in sched3.alive:
            s.started = True
        main_seq = next(s for s in sched3.alive if s.rid == "main-new")
        calls = {"n": 0}

        def fail_once(seq):
            calls["n"] += 1
            if calls["n"] == 1:
                raise FakeKvFull()
            return "ok"

        sched3.prefill_turn = fail_once
        self.assertEqual(sched3._guarded("prefill", main_seq), "ok")
        self.assertEqual(sched3.suspended, ["sub-old"])
        self.assertEqual([s.rid for s in sched3.alive], ["main-new"])

        # 4. Priority inversion guard: main arriving while subagent waits clears share_with
        sched4 = FakeScheduler(max_seqs=1, kv_capacity=500)
        sched4.submit("sub-wait", {"ids": [1] * 50, "priority": 1})
        sched4.submit("main-urgent", {"ids": [1] * 50, "priority": 0})
        self.assertEqual([s.rid for s in sched4.waiting], ["main-urgent", "sub-wait"])
        self.assertIsNone(sched4.waiting[0].share_with)

    def test_run_worker_imports_cleanly_across_spawn_subprocess(self):
        import multiprocessing as mp
        import os

        with tempfile.TemporaryDirectory() as tmp:
            # Create a minimal fake worker.py that verifies _install_worker_main_first ran and reports back.
            (Path(tmp) / "worker.py").write_text(
                "PREFILL, DECODE = 'prefill', 'decode'\n"
                "class ImageError(Exception): pass\n"
                "def log(m): pass\n"
                "class Seq:\n"
                "    def __init__(self, rid, req, now): self.rid = rid\n"
                "class Scheduler:\n"
                "    def submit(self, r, q): pass\n"
                "    def can_prefill(self, s): return True\n"
                "    def suspend(self, v): pass\n"
                "    def run(self): pass\n"
                "def run(conn, cfg):\n"
                "    s = Seq('r1', {'priority': 1}, 0.0)\n"
                "    conn.send(('ok', bool(getattr(sys.modules[__name__], '_qwen_station_main_first', False)), s.priority))\n"
                "import sys\n",
                encoding="utf-8",
            )
            runner_dir = str(PROJECT / "qwen_station" / "engine")
            env_pypath = os.pathsep.join([tmp, runner_dir, os.environ.get("PYTHONPATH", "")])
            with mock.patch.dict(os.environ, {"PYTHONPATH": env_pypath}):
                if runner_dir not in sys.path:
                    sys.path.insert(0, runner_dir)
                import q27_runner as runner_mod

                ctx = mp.get_context("spawn")
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=runner_mod.run_worker, args=(child, {}))
                proc.start()
                child.close()
                try:
                    self.assertTrue(parent.poll(15), "spawned worker did not reply in time")
                    msg = parent.recv()
                    self.assertEqual(msg, ("ok", True, 1))
                finally:
                    proc.join(timeout=10)
                    parent.close()
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=5)
                self.assertEqual(proc.exitcode, 0)

    def test_reasoning_compat_normalizes_all_endpoints_and_off_spellings(self):
        runner = _load_runner()
        srv = types.SimpleNamespace()
        runner._install_reasoning_compat(srv)

        # OpenAI /v1/chat/completions
        self.assertEqual(srv.template_kwargs({"reasoning_effort": "none"}), {"enable_thinking": False})
        self.assertEqual(srv.template_kwargs({"reasoning_effort": "off"}), {"enable_thinking": False})
        self.assertEqual(srv.template_kwargs({"reasoning_effort": "low"}), {"reasoning_effort": "low", "enable_thinking": True})
        self.assertEqual(srv.template_kwargs({"reasoning_effort": "minimal"}), {"reasoning_effort": "low", "enable_thinking": True})
        self.assertEqual(srv.template_kwargs({"reasoning_effort": "medium"}), {"reasoning_effort": "medium", "enable_thinking": True})
        self.assertEqual(srv.template_kwargs({"reasoning_effort": "high"}), {"reasoning_effort": "xhigh", "enable_thinking": True})
        self.assertEqual(srv.template_kwargs({"reasoning_effort": "xhigh"}), {"reasoning_effort": "xhigh", "enable_thinking": True})
        self.assertEqual(srv.template_kwargs({"reasoning_effort": "max"}), {"reasoning_effort": "xhigh", "enable_thinking": True})
        # Nested reasoning.effort, top-level enable_thinking, and chat_template_kwargs.reasoning_effort="none"
        self.assertEqual(srv.template_kwargs({"reasoning": {"effort": "off"}}), {"enable_thinking": False})
        self.assertEqual(srv.template_kwargs({"reasoning": {"effort": "low"}}), {"reasoning_effort": "low", "enable_thinking": True})
        self.assertEqual(srv.template_kwargs({"enable_thinking": False}), {"enable_thinking": False})
        self.assertEqual(srv.template_kwargs({"chat_template_kwargs": {"reasoning_effort": "none"}}), {"enable_thinking": False})

        # OpenAI /v1/responses
        self.assertEqual(srv.responses_template_kwargs({"reasoning": {"effort": "off"}}), {"enable_thinking": False})
        self.assertEqual(srv.responses_template_kwargs({"reasoning": {"effort": "none"}}), {"enable_thinking": False})
        self.assertEqual(srv.responses_template_kwargs({"reasoning": {"effort": "xhigh"}}), {"reasoning_effort": "xhigh", "enable_thinking": True})

        # Anthropic /v1/messages
        self.assertEqual(srv.anthropic_template_kwargs({"thinking": {"type": "disabled"}}), {"enable_thinking": False})
        self.assertEqual(srv.anthropic_template_kwargs({"output_config": {"effort": "none"}}), {"enable_thinking": False})
        self.assertEqual(srv.anthropic_template_kwargs({"output_config": {"effort": "high"}}), {"reasoning_effort": "xhigh", "enable_thinking": True})

    def test_sampling_defaults_apply_presence_penalty_without_breaking_greedy_or_overrides(self):
        import os

        runner = _load_runner()

        def base_sampling_of(body, top_k_key="top_k"):
            return {
                "temperature": 1.0 if body.get("temperature") is None else float(body["temperature"]),
                "top_p": 0.95 if body.get("top_p") is None else float(body["top_p"]),
                "top_k": 20 if body.get(top_k_key) is None else int(body[top_k_key]),
                "presence_penalty": 0.0 if body.get("presence_penalty") is None else float(body["presence_penalty"]),
                "frequency_penalty": 0.0,
                "min_p": 0.0,
                "seed": body.get("seed"),
            }

        srv = types.SimpleNamespace(sampling_of=base_sampling_of)
        runner._install_reasoning_compat(srv)

        # Thinking mode (default / medium): gentle 0.2 presence_penalty applied when client omits it.
        body_think = {"reasoning_effort": "medium"}
        srv.template_kwargs(body_think)
        s_think = srv.sampling_of(body_think)
        self.assertEqual((s_think["temperature"], s_think["top_p"], s_think["presence_penalty"]), (1.0, 0.95, 0.2))

        # Non-thinking mode (off/none): Qwen3.8 model-card defaults (temp=0.7, top_p=0.8, presence_penalty=1.5).
        body_off = {"reasoning_effort": "none"}
        srv.template_kwargs(body_off)
        s_off = srv.sampling_of(body_off)
        self.assertEqual((s_off["temperature"], s_off["top_p"], s_off["presence_penalty"]), (0.7, 0.8, 1.5))

        # Explicit client overrides (including presence_penalty=0) always win.
        body_override = {"reasoning_effort": "none", "temperature": 0.9, "top_p": 0.92, "presence_penalty": 0.0}
        srv.template_kwargs(body_override)
        s_ov = srv.sampling_of(body_override)
        self.assertEqual((s_ov["temperature"], s_ov["top_p"], s_ov["presence_penalty"]), (0.9, 0.92, 0.0))

        # Greedy (temperature == 0) is never altered.
        body_greedy = {"reasoning_effort": "xhigh", "temperature": 0.0}
        srv.template_kwargs(body_greedy)
        s_greedy = srv.sampling_of(body_greedy)
        self.assertEqual((s_greedy["temperature"], s_greedy["presence_penalty"]), (0.0, 0.0))

        # Env override QWEN_STATION_PRESENCE_PENALTY=0 disables the automatic thinking penalty.
        with mock.patch.dict(os.environ, {"QWEN_STATION_PRESENCE_PENALTY": "0"}):
            body_env = {"reasoning_effort": "low"}
            srv.template_kwargs(body_env)
            self.assertEqual(srv.sampling_of(body_env)["presence_penalty"], 0.0)

        # Keep-alive isolation: a prior /tokenize or count_tokens call must not leak into /v1/completions.
        srv.template_kwargs({"reasoning_effort": "none"})
        s_comp = srv.sampling_of({"prompt": "Hello"})
        self.assertEqual((s_comp["temperature"], s_comp["top_p"], s_comp["presence_penalty"]), (1.0, 0.95, 0.0))


class SpecializedModelsTests(unittest.TestCase):
    def test_extra_weight_profiles_metadata_and_validation(self):
        import re
        from qwen_station import config, q27_engine, settings, supervisor

        expected = {"whitehat", "huihui", "fleetml", "aeon"}
        extra_keys = {k for k, v in q27_engine.WEIGHT_PROFILES.items() if v.get("category") == "extra"}
        self.assertEqual(extra_keys, expected)
        for key in expected:
            info = q27_engine.WEIGHT_PROFILES[key]
            self.assertRegex(info["rev"], re.compile(r"^[0-9a-f]{40}$"))
            self.assertTrue(info["summary"])
            self.assertTrue(info["tradeoff"])
            self.assertIn(key, supervisor.FIT_RESERVE_GIB)
            merged, err, field = settings.validate(config.Config(mock=True), settings.values(config.Config(mock=True)), {"weights": key})
            self.assertEqual((err, field), ("", ""))
            self.assertEqual(merged["weights"], key)
            self.assertIn(info["short"], config.model_subtitle("nvfp4", "dspine", key))
        self.assertEqual(supervisor.FIT_RESERVE_GIB["aeon"], 21.4)
        self.assertEqual(supervisor.FIT_RESERVE_GIB["whitehat"], 17.5)

    def test_switch_model_downloads_and_autostarts_or_blocks_on_low_disk(self):
        import shutil
        from qwen_station.app import Station
        from qwen_station.config import Config
        from qwen_station.q27_engine import WEIGHT_PROFILES

        with tempfile.TemporaryDirectory() as folder:
            cfg = Config(prefix=folder, config_path=str(Path(folder) / "qwen-station.json"),
                         autostart=False, register_clients=False, open_window=False)
            sup = mock.MagicMock()
            sup.state = "ready"
            sup.generation = 1
            sup.log = mock.MagicMock()
            sup.snapshot.return_value = {
                "state": "ready", "detail": "", "preset": "262k", "context": 262144,
                "subagent_context": 0, "subagent_fits": True, "started_at": 0.0, "ready_at": 1.0,
                "external": False, "warning": "", "error": "", "preflight": [], "gpu_processes": [],
                "facts": {}, "clients": {},
            }
            station = Station(cfg, supervisor=sup)

            # 1. Low disk blocks BEFORE stopping current model or changing config.weights.
            tiny = shutil._ntuple_diskusage(100_000_000_000, 95_000_000_000, 5_000_000_000)
            with mock.patch("shutil.disk_usage", return_value=tiny):
                res = station.switch_model("whitehat")
            self.assertFalse(res["ok"])
            self.assertIn("free", res["error"])
            self.assertEqual(cfg.weights, "gittensor")
            sup.stop.assert_not_called()

            # 2. With sufficient disk space, missing model triggers setup download + autostart on completion.
            plenty = shutil._ntuple_diskusage(1_000_000_000_000, 100_000_000_000, 900_000_000_000)
            started_setup = threading.Event()
            with mock.patch("shutil.disk_usage", return_value=plenty), \
                 mock.patch.object(station.setup, "prerequisites", return_value=[]), \
                 mock.patch.object(station.setup, "check", return_value="needed"), \
                 mock.patch.object(station.setup, "start", side_effect=lambda loc="": (started_setup.set(), "")[1]) as start_setup:
                res = station.switch_model("whitehat")
                self.assertTrue(res["ok"])
                self.assertEqual(res["action"], "downloading")
                self.assertEqual(cfg.weights, "whitehat")
                self.assertTrue(started_setup.wait(5.0))
                start_setup.assert_called_once()
                self.assertTrue(station._switch_autostart)

            # Completing setup starts the supervisor even though config.autostart is False.
            station._on_setup_done()
            sup.start.assert_called_once()
            self.assertFalse(station._switch_autostart)

            # 3. Already installed model loads directly without starting setup.
            sup.reset_mock()
            sup.state = "stopped"
            huihui_dir = Path(folder) / "models" / WEIGHT_PROFILES["huihui"]["dir"]
            huihui_dir.mkdir(parents=True, exist_ok=True)
            (huihui_dir / "config.json").write_text("{}", encoding="utf-8")
            (huihui_dir / "model.safetensors").write_bytes(b"1234")
            started_direct = threading.Event()
            sup.start.side_effect = lambda *a, **kw: started_direct.set()
            with mock.patch.object(station.setup, "check", return_value="done"):
                res2 = station.switch_model("huihui")
                self.assertTrue(res2["ok"])
                self.assertEqual(res2["action"], "loading")
                self.assertTrue(started_direct.wait(5.0))

            # state_json().models reports installed + active accurately.
            models = {m["id"]: m for m in station.state_json()["models"]}
            self.assertEqual(len(models), 6)
            self.assertTrue(models["huihui"]["installed"])
            self.assertTrue(models["huihui"]["active"])
            self.assertFalse(models["aeon"]["installed"])

            # settings_json().weights_options exposes all 6 models with bytes + short so Settings dropdown stays valid.
            sjson = station.settings_json()
            self.assertEqual(sjson["values"]["weights"], "huihui")
            opts = {o["id"]: o for o in sjson["weights_options"]}
            self.assertEqual(set(opts), {"gittensor", "gdnfp4", "whitehat", "huihui", "fleetml", "aeon"})
            self.assertGreater(opts["huihui"]["bytes"], 10_000_000_000)
            self.assertEqual(opts["huihui"]["short"], "Huihui Abliterated")


class AutoUpdaterTests(unittest.TestCase):
    def test_version_parsing_and_release_selection(self):
        from qwen_station import updater

        self.assertTrue(updater.is_newer("v3.0.0-q27.10", "3.0.0-q27.9"))
        self.assertTrue(updater.is_newer("v3.0.0", "3.0.0-q27.99"))
        self.assertFalse(updater.is_newer("v3.0.0-q27.9", "3.0.0-q27.9"))
        self.assertFalse(updater.is_newer("v2.2.0", "3.0.0-q27.9"))
        self.assertFalse(updater.is_newer("v3.0.0-q27.8", "3.0.0-q27.9"))

        sha = "a" * 64
        self.assertEqual(updater.parse_sha256_file(f"{sha}  Qwen-Station-Setup-3.0.0-q27.10.exe\n", "Qwen-Station-Setup-3.0.0-q27.10.exe"), sha)

        releases = [
            # Draft: must be ignored
            {"tag_name": "v3.0.0-q27.99", "draft": True, "assets": []},
            # Missing .sha256: must be ignored
            {
                "tag_name": "v3.0.0-q27.12",
                "draft": False,
                "assets": [{"name": "Qwen-Station-Setup-3.0.0-q27.12.exe", "size": 100,
                            "browser_download_url": "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.12/Qwen-Station-Setup-3.0.0-q27.12.exe"}],
            },
            # Untrusted host: must be ignored
            {
                "tag_name": "v3.0.0-q27.11",
                "draft": False,
                "assets": [
                    {"name": "Qwen-Station-Setup-3.0.0-q27.11.exe", "size": 100, "browser_download_url": "https://evil.example/a.exe"},
                    {"name": "Qwen-Station-Setup-3.0.0-q27.11.exe.sha256", "size": 90, "browser_download_url": "https://evil.example/a.sha256"},
                ],
            },
            # Valid release for both Windows and Linux
            {
                "tag_name": "v3.0.0-q27.10",
                "name": "Qwen Station 3.0.0-q27.10",
                "html_url": "https://github.com/mfgAkilae/QwenStation/releases/tag/v3.0.0-q27.10",
                "body": "# Title\n**Awesome update summary**\n",
                "draft": False,
                "assets": [
                    {"name": "Qwen-Station-Setup-3.0.0-q27.10.exe", "size": 40_000_000,
                     "browser_download_url": "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.10/Qwen-Station-Setup-3.0.0-q27.10.exe"},
                    {"name": "Qwen-Station-Setup-3.0.0-q27.10.exe.sha256", "size": 100,
                     "browser_download_url": "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.10/Qwen-Station-Setup-3.0.0-q27.10.exe.sha256"},
                    {"name": "Qwen-Station-3.0.0-q27.10-x86_64.AppImage", "size": 34_000_000,
                     "browser_download_url": "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.10/Qwen-Station-3.0.0-q27.10-x86_64.AppImage"},
                    {"name": "Qwen-Station-3.0.0-q27.10-x86_64.AppImage.sha256", "size": 100,
                     "browser_download_url": "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.10/Qwen-Station-3.0.0-q27.10-x86_64.AppImage.sha256"},
                ],
            },
        ]
        win = updater.pick_release(releases, current_version="3.0.0-q27.9", platform_name="windows")
        lin = updater.pick_release(releases, current_version="3.0.0-q27.9", platform_name="linux")
        self.assertIsNotNone(win)
        self.assertEqual(win["version"], "3.0.0-q27.10")
        self.assertEqual(win["asset_name"], "Qwen-Station-Setup-3.0.0-q27.10.exe")
        self.assertEqual(win["summary"], "Awesome update summary")
        self.assertIsNotNone(lin)
        self.assertEqual(lin["asset_name"], "Qwen-Station-3.0.0-q27.10-x86_64.AppImage")
        self.assertIsNone(updater.pick_release(releases, current_version="3.0.0-q27.10", platform_name="windows"))

    def test_updater_verifies_sha256_and_rejects_tampered_binary(self):
        import io
        from qwen_station import updater
        from qwen_station.config import Config

        payload = b"fake-qwen-station-binary-payload-v3.0.0-q27.10"
        good_sha = hashlib.sha256(payload).hexdigest()
        bad_sha = "0" * 64

        class _Resp(io.BytesIO):
            def __init__(self, data: bytes):
                super().__init__(data)
                self.headers = {"Content-Length": str(len(data))}
            def __enter__(self): return self
            def __exit__(self, *a): self.close()

        with tempfile.TemporaryDirectory() as tmp:
            upd_dir = Path(tmp) / "updates"
            upd_dir.mkdir()
            log = mock.MagicMock()
            u = updater.Updater(Config(mock=False), log, current_version="3.0.0-q27.9", allow_self_update=True)
            u.release = {
                "version": "3.0.0-q27.10",
                "tag": "v3.0.0-q27.10",
                "title": "v3.0.0-q27.10",
                "url": "https://github.com/mfgAkilae/QwenStation/releases/tag/v3.0.0-q27.10",
                "asset_name": "Qwen-Station-Setup-3.0.0-q27.10.exe",
                "asset_url": "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.10/Qwen-Station-Setup-3.0.0-q27.10.exe",
                "asset_size": len(payload),
                "sha256_url": "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.10/Qwen-Station-Setup-3.0.0-q27.10.exe.sha256",
                "summary": "",
            }
            u.status = "available"

            # 1. Tampered SHA256 must fail and NEVER call on_ready.
            called = []
            def fake_open_bad(url, headers=None, timeout=30):
                return _Resp(f"{bad_sha}  Qwen-Station-Setup-3.0.0-q27.10.exe\n".encode() if url.endswith(".sha256") else payload)

            with mock.patch.object(updater, "updates_dir", return_value=upd_dir), \
                 mock.patch.object(updater, "_http_open", side_effect=fake_open_bad):
                u._run_install(dict(u.release), lambda p: called.append(p))
            self.assertEqual(called, [])
            self.assertEqual(u.status, "error")
            self.assertIn("SHA-256", u.error)
            self.assertFalse((upd_dir / "Qwen-Station-Setup-3.0.0-q27.10.exe").exists())

            # 2. Valid SHA256 writes verified staged binary and calls on_ready.
            u.status = "available"
            u.error = ""
            def fake_open_ok(url, headers=None, timeout=30):
                return _Resp(f"{good_sha}  Qwen-Station-Setup-3.0.0-q27.10.exe\n".encode() if url.endswith(".sha256") else payload)

            with mock.patch.object(updater, "updates_dir", return_value=upd_dir), \
                 mock.patch.object(updater, "_http_open", side_effect=fake_open_ok):
                u._run_install(dict(u.release), lambda p: called.append(p))
            self.assertEqual(len(called), 1)
            self.assertEqual(called[0].read_bytes(), payload)
            self.assertEqual(u.status, "restarting")

            # 3. cleanup_old_updates removes staged files safely.
            updater.cleanup_old_updates(upd_dir)
            self.assertEqual(list(upd_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
