"""Dedicated tests for q27_engine.py (resumable SHA256 downloads, completeness) and q27_runner.py (API auth)."""

import tests.isolation  # noqa: F401
import hashlib
import importlib.util
import json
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


if __name__ == "__main__":
    unittest.main()
