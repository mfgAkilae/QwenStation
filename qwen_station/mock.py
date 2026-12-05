"""A scripted stand-in for the native q27 server: same log markers, /metrics, /ui/state, no GPU.

Used by the tests, by `--mock` for trying the dashboard, and to check what coding agents send.
"""

from __future__ import annotations

import collections
import hmac
import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import basalt
from .config import MODEL_ID, SUBAGENT_MODEL_ID

POOL_PAGES = 7010  # 448,640 tokens (64 tokens/page)

STARTUP = (
    (0.0, "=== Starting the mock server (q27)"),
    (0.2, "[api] serving {model} on 127.0.0.1:{port} (the engine is loading)"),
    (0.4, "[q27] memory budget: free at start 29.80 GiB, budget 26.80 GiB (device 31.84 GiB)"),
    (0.5, "[q27]   weights      device   15.045 GiB"),
    (1.2, "[q27] loaded 16.99 GB of weights in 6.2 s"),
    (0.4, "[q27] loaded the draft (4.05 GB) in 1.1 s"),
    (0.4, "[q27] kv pool: 7010 pages (448640 tokens), max_tokens {context}"),
    (0.3, "[api] engine ready: {{'max_tokens': {context}, 'kv_pages': 7010}}"),
)


class MockState:
    def __init__(self, context: int, api_key: str = "", subagent_context: int = 0) -> None:
        self.context = context
        self.subagent_context = subagent_context
        self.api_key = api_key
        self.lock = threading.Lock()
        self.ready = False
        self.running = 0
        self.waiting = 0
        self.active_pages = 0
        self.ckpt_pages = 0
        self.checkpoints = 0
        self.evicted = 0
        self.busy_s = 0.0
        self.target_seqs = 2 if subagent_context > 0 else 1
        self.active_seqs: list[dict] = []
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.reusable_tokens = 0
        self.generation_tokens = 0
        self.prefill_tokens = 0
        self.verify_calls = 0
        self.preemptions = 0
        self.finished = {"stop": 0, "length": 0}
        self.log_n = 0
        self.log: collections.deque[dict] = collections.deque(maxlen=200)
        self.last_request: dict | None = None

    def generate(self, tokens: int) -> tuple[int, int, int]:
        """Simulate DSpine speculative steps (avg ~8 tokens/step). Returns (steps, drafted, accepted)."""
        with self.lock:
            done = 0
            steps = 0
            drafted = 0
            accepted_total = 0
            while done < tokens:
                block = 15 if random.random() < 0.55 else 7
                accepted = min(block, max(2, int(random.gauss(block * 0.65, 2.0))))
                steps += 1
                drafted += block
                accepted_total += accepted
                done += accepted + 1
            self.verify_calls += steps
            self.generation_tokens += done
            return steps, drafted, accepted_total

    def finish(
        self,
        prompt: int,
        cached: int,
        output: int,
        ttft: float,
        prefill: float,
        decode: float,
        steps: int,
        drafted: int,
        accepted: int,
        reason: str = "stop",
        count_prefill: bool = True,
    ) -> None:
        with self.lock:
            self.cached_tokens += cached
            self.reusable_tokens += prompt
            if count_prefill:
                self.prefill_tokens += max(0, prompt - cached)
            self.finished[reason] = self.finished.get(reason, 0) + 1
            self.log_n += 1
            total = ttft + decode
            rec = {
                "prompt_tokens": prompt,
                "cached_tokens": cached,
                "reusable_tokens": prompt,
                "computed_tokens": max(0, prompt - cached),
                "completion_tokens": output,
                "ttft": round(ttft, 4),
                "prefill_s": round(prefill, 4),
                "decode_s": round(decode, 4),
                "queued": 0.0,
                "total": round(total, 4),
                "steps": steps,
                "drafted": drafted,
                "draft_accepted": accepted,
                "reason": reason,
                "decode_tps": round(output / decode, 1) if decode > 0 else None,
                "prefill_tps": round(max(0, prompt - cached) / prefill, 1) if prefill > 0 else None,
                "accept": round(output / steps, 2) if steps > 0 else None,
            }
            self.log.append({"n": self.log_n, "t": time.time(), "kind": "done", "rid": f"mock-{self.log_n}",
                             "text": reason, "level": "info", "rec": rec})

    def metrics(self) -> str:
        with self.lock:
            free_pages = max(0, POOL_PAGES - self.active_pages - self.ckpt_pages)
            lines = [
                f"q27:num_requests_running {self.running}",
                f"q27:num_requests_waiting {self.waiting}",
                f"q27:prompt_tokens_total {self.prompt_tokens}",
                f"q27:cached_tokens_total {self.cached_tokens}",
                f"q27:reusable_tokens_total {self.reusable_tokens}",
                f"q27:generation_tokens_total {self.generation_tokens}",
                f"q27:prefill_tokens_total {self.prefill_tokens}",
                f"q27:spec_verify_calls_total {self.verify_calls}",
                f"q27:preemptions_total {self.preemptions}",
                f"q27:kv_free_pages {free_pages}",
                f"q27:kv_checkpoint_only_pages {self.ckpt_pages}",
                f"q27:target_seqs {self.target_seqs}",
            ]
            for reason, value in self.finished.items():
                lines.append(f'q27:requests_finished_total{{reason="{reason}"}} {value}')
        return "\n".join(lines) + "\n"

    def ui_state(self) -> dict:
        with self.lock:
            free_pages = max(0, POOL_PAGES - self.active_pages - self.ckpt_pages)
            return {
                "info": {"max_tokens": self.context, "kv_dtype": "nvfp4", "draft": True},
                "log": list(self.log),
                "tick": {
                    "t": time.time(),
                    "engine": "ready" if self.ready else "loading",
                    "running": self.running,
                    "waiting": self.waiting,
                    "target_seqs": self.target_seqs,
                    "busy_s": round(self.busy_s, 2),
                    "blocked": None,
                    "seqs": [dict(seq) for seq in self.active_seqs],
                    "cache": {
                        "pool_pages": POOL_PAGES,
                        "free_pages": free_pages,
                        "checkpoint_only_pages": self.ckpt_pages,
                        "park_pages": 0,
                        "checkpoints": self.checkpoints,
                        "evicted": self.evicted,
                    },
                },
            }


def _workload(state: MockState, speed: float) -> None:
    """Endless fake traffic: a pause, fast prefill, then high-speed q27+DSpine decode."""
    history = 0
    seq_no = 0
    while True:
        time.sleep(random.uniform(2.5, 5.0) / speed)
        seq_no += 1
        fresh = random.randint(2400, 14000)
        prompt = history + fresh
        cached = history
        prefill = max(fresh / 11000.0, 0.35)
        role = "subagent" if state.subagent_context > 0 and seq_no % 3 == 0 else "main"
        rid = f"{'sub' if role == 'subagent' else 'req'}-{seq_no}"
        req_started = time.time()
        output = random.randint(450, 2600)
        # Animate prefill in incremental chunks so live prefill progress and prefill tok/s are visible
        prefill_steps = max(2, min(6, int(prefill / 0.2)))
        prefill_added = 0
        with state.lock:
            state.running = 1
            state.active_pages = min(POOL_PAGES, prompt // 64)
            state.active_seqs = [{
                "rid": rid, "state": "running", "phase": "prefill", "role": role,
                "prompt": prompt, "cached": cached, "fed": cached, "out": 0, "max_new": output,
                "age": 0.0, "ttft": None, "decode_wall": 0.0, "preempted": 0, "held": False, "images": 0,
            }]
        for idx in range(1, prefill_steps + 1):
            time.sleep((prefill / prefill_steps) / speed)
            target_fresh = fresh if idx == prefill_steps else int(fresh * idx / prefill_steps)
            delta_fresh = max(0, target_fresh - prefill_added)
            prefill_added += delta_fresh
            fed = cached + prefill_added
            with state.lock:
                state.busy_s += prefill / prefill_steps
                state.prefill_tokens += delta_fresh
                if state.active_seqs:
                    state.active_seqs[0]["fed"] = fed
                    state.active_seqs[0]["age"] = round((time.time() - req_started) * speed, 1)
        with state.lock:
            state.prompt_tokens += prompt
            if state.active_seqs:
                state.active_seqs[0]["phase"] = "decode"
                state.active_seqs[0]["fed"] = prompt
                state.active_seqs[0]["ttft"] = round(prefill + 0.04, 2)
        rate = random.uniform(380.0, 560.0)
        started = time.time()
        produced = 0
        steps_total = drafted_total = accepted_total = 0
        while produced < output:
            time.sleep(0.15 / speed)
            step = min(int(rate * 0.15), output - produced)
            s, d, a = state.generate(step)
            steps_total += s
            drafted_total += d
            accepted_total += a
            produced += step
            with state.lock:
                state.busy_s += 0.15
                state.active_pages = min(POOL_PAGES, (prompt + produced) // 64)
                if state.active_seqs:
                    state.active_seqs[0]["out"] = produced
                    state.active_seqs[0]["age"] = round((time.time() - req_started) * speed, 1)
                    state.active_seqs[0]["decode_wall"] = round((time.time() - started) * speed, 2)
        decode = max((time.time() - started) * speed, 0.05)
        state.finish(
            prompt, cached, produced,
            ttft=prefill + 0.04, prefill=prefill, decode=decode,
            steps=steps_total, drafted=drafted_total, accepted=accepted_total,
            reason="length" if random.random() < 0.05 else "stop",
            count_prefill=False,
        )
        with state.lock:
            state.running = 0
            state.active_seqs = []
            prev_ckpt = state.ckpt_pages
            state.ckpt_pages = min(POOL_PAGES // 2, (prompt + produced) // 64)
            state.checkpoints = min(12, max(1, state.checkpoints + 1)) if state.ckpt_pages else 0
            if prev_ckpt > state.ckpt_pages and state.ckpt_pages > 0:
                state.evicted += 1
            state.active_pages = 0
        history = min(prompt + produced, state.context - 40000)
        if random.random() < 0.15:
            history = 0


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: MockState

    def log_message(self, format: str, *args) -> None:
        pass

    def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        key = self.state.api_key
        if not key:
            return True
        auth = (self.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer ") and hmac.compare_digest(auth[7:].strip(), key):
            return True
        xkey = (self.headers.get("x-api-key") or "").strip()
        return bool(xkey and hmac.compare_digest(xkey, key))

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/ping"):
            self._send(200 if self.state.ready else 503, b'{"status":"ok"}' if self.state.ready else b'{"status":"loading"}')
        elif path == "/metrics":
            self._send(200, self.state.metrics().encode(), "text/plain; version=0.0.4")
        elif path == "/ui/state":
            self._send(200, json.dumps(self.state.ui_state()).encode())
        elif path == "/props" and os.environ.get("QWEN_STATION_MOCK_WEIGHTS") == basalt.KEY:
            if not self._authorized():
                self._send(401, b'{"error":{"message":"Invalid or missing API key."}}')
                return
            self._send(200, json.dumps({"basalt": {}, "default_generation_settings": {"n_ctx": self.state.context}}).encode())
        elif path == "/v1/models":
            if not self._authorized():
                self._send(401, b'{"error":{"message":"Invalid or missing API key."}}')
                return
            sub_ctx = min(self.state.subagent_context, self.state.context) if self.state.subagent_context > 0 else self.state.context
            model_id = os.environ.get("QWEN_STATION_MOCK_MODEL", MODEL_ID)
            cards = [{"id": model_id, "object": "model", "owned_by": "local", "max_model_len": self.state.context}]
            if model_id == MODEL_ID:
                cards.append({"id": SUBAGENT_MODEL_ID, "object": "model", "owned_by": "local", "max_model_len": sub_ctx})
            self._send(200, json.dumps({"object": "list", "data": cards}).encode())
        elif path == "/mock/last-request":
            self._send(200, json.dumps(self.state.last_request).encode())
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self) -> None:
        if not self._authorized():
            self._send(401, b'{"error":{"message":"Invalid or missing API key."}}')
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._send(400, b'{"error":"invalid json"}')
            return
        if not self.path.split("?", 1)[0].endswith("/chat/completions"):
            self._send(404, b'{"error":"not found"}')
            return
        self.state.last_request = payload
        text = "MOCK_OK"
        prompt = sum(len(str(message.get("content", ""))) for message in payload.get("messages", [])) // 4 + 8
        with self.state.lock:
            self.state.prompt_tokens += prompt
        steps, drafted, accepted = self.state.generate(3)
        self.state.finish(prompt, 0, 3, ttft=0.03, prefill=0.02, decode=0.01,
                          steps=steps, drafted=drafted, accepted=accepted)
        req_model = payload.get("model") if isinstance(payload.get("model"), str) and payload.get("model") else MODEL_ID
        usage = {"prompt_tokens": prompt, "completion_tokens": 3, "total_tokens": prompt + 3}
        base = {"id": "chatcmpl-mock", "created": int(time.time()), "model": req_model}
        if payload.get("stream"):
            chunks = [
                {**base, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
                {**base, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {**base, "object": "chat.completion.chunk", "choices": [], "usage": usage},
            ]
            body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            self._send(200, body.encode(), "text/event-stream")
        else:
            message = {"role": "assistant", "content": text}
            body = {**base, "object": "chat.completion", "usage": usage,
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
            self._send(200, json.dumps(body).encode())


def serve(port: int, speed: float = 1.0, context: int = 262144, traffic: bool = True) -> int:
    def say(text: str) -> None:
        if sys.stdout is not None:
            print(text, flush=True)
        else:
            try:
                os.write(1, (text + "\n").encode("utf-8"))
            except OSError:
                pass

    try:
        sub_ctx = max(0, int(os.environ.get("QWEN_STATION_SUBAGENT_CONTEXT", "0") or "0"))
    except ValueError:
        sub_ctx = 0
    state = MockState(context, api_key=os.environ.get("QWEN_STATION_API_KEY", "").strip(), subagent_context=sub_ctx)
    failure = os.environ.get("QWEN_STATION_MOCK_FAIL", "")
    handler = type("Handler", (_Handler,), {"state": state})
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as exc:
        say(f"ERROR: [Errno 98] error while attempting to bind on address ('127.0.0.1', {port}): address already in use ({exc})")
        return 1
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for delay, line in STARTUP:
        time.sleep(delay / speed)
        if failure == "oom" and "memory budget:" in line:
            say("[q27] ERROR: out of memory — budget 15.10 GiB too small for weights")
            return 1
        say(line.format(context=context, port=port, model=MODEL_ID))
    state.ready = True
    if traffic:
        threading.Thread(target=_workload, args=(state, speed), daemon=True).start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8000))
