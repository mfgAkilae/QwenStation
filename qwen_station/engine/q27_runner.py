#!/usr/bin/env python3
"""Native q27 launcher wrapper for Qwen Station (Windows & Linux).

Starts mkyt/qwen3-27b-5090's frontend/server.py without modifying upstream files, adding:
- Automatic Q27_LIB and Q27_DRAFT_VOCAB resolution (avoids Windows MAX_PATH issues)
- Explicit --draft-dir binding so Qwen Station's models/ folder is used directly
- Optional API key enforcement via QWEN_STATION_API_KEY (Bearer token or x-api-key)
"""

from __future__ import annotations

import hmac
import ipaddress
import os
import pathlib
import sys


def _pop_opt(argv: list[str], flag: str) -> str:
    if flag not in argv:
        return ""
    idx = argv.index(flag)
    if idx + 1 >= len(argv):
        raise SystemExit(f"{flag} requires a value")
    value = argv[idx + 1]
    del argv[idx : idx + 2]
    return value


def _install_auth(server_module, api_key: str) -> None:
    """Require Authorization: Bearer <key> or x-api-key: <key> on API routes when configured."""
    if not api_key:
        return
    handler_cls = server_module.Handler
    orig_get = handler_cls.do_GET
    orig_post = handler_cls.do_POST
    exempt_get = {"/health", "/metrics", "/ui/state", "/version"}

    def _authorized(handler) -> bool:
        auth = (handler.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            if hmac.compare_digest(token, api_key):
                return True
        xkey = (handler.headers.get("x-api-key") or "").strip()
        if xkey and hmac.compare_digest(xkey, api_key):
            return True
        return False

    def _is_loopback(handler) -> bool:
        try:
            return ipaddress.ip_address(handler.client_address[0]).is_loopback
        except ValueError:
            return False

    def checked_get(self):
        path = self.path.split("?")[0].rstrip("/")
        if path in exempt_get and _is_loopback(self):
            return orig_get(self)
        if not _authorized(self):
            return self._error(401, "Invalid or missing API key.", "authentication_error")
        return orig_get(self)

    def checked_post(self):
        if not _authorized(self):
            return self._error(401, "Invalid or missing API key.", "authentication_error")
        return orig_post(self)

    handler_cls.do_GET = checked_get
    handler_cls.do_POST = checked_post


def main() -> int:
    argv = list(sys.argv[1:])
    runtime_dir = pathlib.Path(_pop_opt(argv, "--runtime-dir") or ".").resolve()
    draft_dir = _pop_opt(argv, "--draft-dir")
    app_root = runtime_dir / "app" if (runtime_dir / "app" / "frontend" / "server.py").is_file() else runtime_dir

    # Set library and draft vocab before q27lib / server import.
    if os.name == "nt":
        lib = app_root / "engine" / "build" / "q27.dll"
    else:
        lib = runtime_dir / "lib" / "libq27.so"
    if lib.is_file():
        os.environ["Q27_LIB"] = str(lib)
    vocab = app_root / "bench" / "draft-vocab" / "vocab-128k.txt"
    if vocab.is_file():
        os.environ.setdefault("Q27_DRAFT_VOCAB", str(vocab))

    # Add bundled Linux site-packages and upstream source roots to sys.path and PYTHONPATH.
    added: list[str] = []
    for extra in (
        runtime_dir / "site-packages",
        app_root / "frontend",
        app_root / "engine" / "python",
        app_root / "reference",
    ):
        if extra.is_dir():
            s = str(extra)
            if s not in sys.path:
                sys.path.insert(0, s)
            added.append(s)
    if added:
        prev = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = os.pathsep.join([*added, *([prev] if prev else [])])

    if draft_dir:
        import qwen27b.paths as q27_paths

        draft_path = pathlib.Path(draft_dir)
        draft_pins = set(q27_paths.DRAFTS.values())
        orig_snapshot = q27_paths.snapshot

        def _patched_snapshot(repo: str, rev: str) -> pathlib.Path:
            if (repo, rev) in draft_pins:
                return draft_path
            return orig_snapshot(repo, rev)

        q27_paths.snapshot = _patched_snapshot
        q27_paths.draft_snapshot = lambda spec=None, _p=draft_path: _p

    import server as q27_server

    _install_auth(q27_server, os.environ.get("QWEN_STATION_API_KEY", "").strip())

    # Restore argv for q27 server.py's argparse.
    sys.argv = [str(app_root / "frontend" / "server.py"), *argv]
    q27_server.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
