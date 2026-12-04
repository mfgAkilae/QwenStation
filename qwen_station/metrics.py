"""q27 (/metrics + /ui/state) and vLLM (/metrics) -> live speed, per-request rows, spec-decode stats.

No proxy sits in the request path: live speed comes from counter deltas and q27 per-request stats
come directly from /ui/state.
"""

from __future__ import annotations

import re
import time
from collections import deque

_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?$")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    samples: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if not match:
            continue
        name, label_text, value_text = match.groups()
        try:
            value = float(value_text)
        except ValueError:
            continue
        if value != value:  # NaN
            continue
        labels = {key: val.replace('\\"', '"') for key, val in _LABEL.findall(label_text or "")}
        samples.setdefault(name, []).append((labels, value))
    return samples


def _total(samples, *names: str) -> float | None:
    """Sum over all label sets of the first metric name that exists."""
    for name in names:
        rows = samples.get(name)
        if rows:
            return sum(value for _, value in rows)
    return None


def _by_label(samples, label: str, *names: str) -> dict[str, float]:
    for name in names:
        rows = samples.get(name)
        if rows:
            out: dict[str, float] = {}
            for labels, value in rows:
                key = labels.get(label, "")
                out[key] = out.get(key, 0.0) + value
            return out
    return {}


COUNTER_KEYS = (
    "prompt_tokens", "generation_tokens", "cached_tokens", "prefix_queries", "prefix_hits",
    "preemptions", "requests", "ttft_sum", "ttft_count", "e2e_sum", "e2e_count",
    "prefill_sum", "decode_sum", "queue_sum", "drafts", "draft_tokens", "accepted_tokens",
)


PAGE_TOKENS = 64


def _q27_kv_pool(ui_state: dict | None) -> dict | None:
    """Detailed KV pool breakdown (active, warm prefix cache, free) from q27 /ui/state tick.cache."""
    if not isinstance(ui_state, dict):
        return None
    tick = ui_state.get("tick")
    cache = tick.get("cache") if isinstance(tick, dict) else None
    if not isinstance(cache, dict):
        return None
    pool_pages = int(cache.get("pool_pages") or 0)
    if pool_pages <= 0:
        return None
    free_pages = max(0, int(cache.get("free_pages") or 0))
    ckpt_pages = max(0, int(cache.get("checkpoint_only_pages") or 0))
    active_pages = max(0, pool_pages - free_pages - ckpt_pages)
    return {
        "pool_tokens": pool_pages * PAGE_TOKENS,
        "active_tokens": active_pages * PAGE_TOKENS,
        "cache_tokens": ckpt_pages * PAGE_TOKENS,
        "free_tokens": free_pages * PAGE_TOKENS,
        "active_pct": round(min(1.0, active_pages / pool_pages), 4),
        "cache_pct": round(min(1.0, ckpt_pages / pool_pages), 4),
        "checkpoints": int(cache.get("checkpoints") or 0),
        "evicted": int(cache.get("evicted") or 0),
    }


def _q27_seqs(ui_state: dict | None) -> list[dict]:
    """Live active and waiting sequences reported by q27 /ui/state tick.seqs."""
    if not isinstance(ui_state, dict):
        return []
    tick = ui_state.get("tick")
    raw = tick.get("seqs") if isinstance(tick, dict) else None
    if not isinstance(raw, list):
        return []
    out: list[dict] = []
    for item in raw[:8]:
        if not isinstance(item, dict):
            continue
        out.append({
            "rid": str(item.get("rid") or ""),
            "state": str(item.get("state") or "running"),
            "phase": str(item.get("phase") or "prefill"),
            "role": str(item.get("role") or "main"),
            "prompt": int(item.get("prompt") or 0),
            "cached": int(item.get("cached") or 0),
            "fed": int(item.get("fed") or 0),
            "out": int(item.get("out") or 0),
            "max_new": int(item.get("max_new") or 0),
            "age": _round(float(item["age"]), 1) if item.get("age") is not None else 0.0,
            "ttft": _round(float(item["ttft"]), 2) if item.get("ttft") is not None else None,
            "decode_wall": _round(float(item["decode_wall"]), 2) if item.get("decode_wall") is not None else 0.0,
            "preempted": int(item.get("preempted") or 0),
            "held": bool(item.get("held")),
            "images": int(item.get("images") or 0),
        })
    return out


def _q27_kv_usage(ui_state: dict | None) -> float:
    """Active KV pool occupancy (0..1) from q27 /ui/state tick.cache."""
    pool = _q27_kv_pool(ui_state)
    return pool["active_pct"] if pool is not None else 0.0


def extract_q27(samples, ui_state: dict | None = None) -> dict:
    """Flatten q27 /metrics (and optional /ui/state JSON) into the shared snapshot shape."""
    def number(*names: str) -> float:
        return _total(samples, *names) or 0.0

    finish = {key: value for key, value in _by_label(samples, "reason", "q27:requests_finished_total").items()}
    prompt = number("q27:prompt_tokens_total")
    cached = _total(samples, "q27:cached_tokens_total")
    reusable = _total(samples, "q27:reusable_tokens_total")
    prefix_queries = reusable if reusable is not None and reusable > 0 else prompt
    prefix_hits = cached if cached is not None else 0.0
    generation = number("q27:generation_tokens_total")
    prefill = number("q27:prefill_tokens_total")
    verify_calls = number("q27:spec_verify_calls_total")
    kv_pool = _q27_kv_pool(ui_state)
    tick = ui_state.get("tick") if isinstance(ui_state, dict) and isinstance(ui_state.get("tick"), dict) else {}

    snapshot: dict = {
        "engine": "q27",
        "running": number("q27:num_requests_running"),
        "waiting": number("q27:num_requests_waiting"),
        "kv_usage": kv_pool["active_pct"] if kv_pool else 0.0,
        "kv_pool": kv_pool,
        "seqs": _q27_seqs(ui_state),
        "blocked": tick.get("blocked"),
        "busy_s": float(tick.get("busy_s") or 0.0),
        "target_seqs": int(tick.get("target_seqs") or number("q27:target_seqs") or 0),
        "prompt_tokens": prompt,
        "prefill_tokens": prefill,
        "generation_tokens": generation,
        "cached_tokens": cached,
        "prefix_queries": prefix_queries,
        "prefix_hits": prefix_hits,
        "preemptions": number("q27:preemptions_total"),
        "requests": sum(finish.values()),
        "finish": finish,
        "ttft_sum": 0.0,
        "ttft_count": 0.0,
        "e2e_sum": 0.0,
        "e2e_count": 0.0,
        "prefill_sum": 0.0,
        "decode_sum": 0.0,
        "queue_sum": 0.0,
        "drafts": verify_calls,
        "draft_tokens": 0.0,
        "accepted_tokens": max(0.0, generation - verify_calls) if verify_calls > 0 else 0.0,
        "accepted_per_pos": {},
    }
    if isinstance(ui_state, dict):
        log_entries = ui_state.get("log")
        if isinstance(log_entries, list):
            snapshot["ui_done"] = [
                entry for entry in log_entries
                if isinstance(entry, dict) and entry.get("kind") == "done" and isinstance(entry.get("rec"), dict)
            ]
    return snapshot


def _active_slots(slots, basalt: bool) -> list[dict]:
    rows = []
    for index, slot in enumerate(slots if isinstance(slots, list) else ()):
        if not isinstance(slot, dict) or not slot.get("is_processing"):
            continue
        if basalt:
            out = slot.get("generated") or 0
            phase = "decode" if slot.get("state") == "decoding" else "prefill"
            prompt = slot.get("prompt_tokens") or 0
            cached = slot.get("reused") or 0
            fed = slot.get("prefill_done") or 0
            limit = slot.get("max_tokens") or 0
        else:
            token = next(iter(slot.get("next_token") or [{}]))
            out = token.get("n_decoded") or 0
            phase = "decode" if out else "prefill"
            cached = slot.get("n_prompt_tokens_cache") or 0
            fed = cached + (slot.get("n_prompt_tokens_processed") or 0)
            prompt = max(fed, (slot.get("n_prompt_tokens") or 0) - out)
            limit = (slot.get("params") or {}).get("n_predict") or 0
        rows.append({"rid": f"Slot {int(slot.get('id', index)) + 1}", "role": "agent", "phase": phase,
                     "state": "parked" if slot.get("state") == "preempted" else "running",
                     "prompt": prompt, "cached": cached, "fed": fed, "out": out, "max_new": max(0, limit),
                     "ttft": slot.get("ttft_s"), "tok_s": slot.get("tok_s"), "age": None})
    return rows


def _slot_kv_pool(slots, used_field: str, shared_capacity: int | None = None) -> dict | None:
    """Count occupied tokens across API slots, including the prefix retained by idle slots."""
    if not isinstance(slots, list):
        return None
    capacity = active = cached = 0
    for slot in slots:
        if not isinstance(slot, dict):
            continue
        limit = int(slot.get("n_ctx") or 0)
        used = min(limit, max(0, int(slot.get(used_field) or 0)))
        capacity += limit
        if slot.get("is_processing"):
            active += used
        else:
            cached += used
    if shared_capacity is not None:
        capacity = min(capacity, shared_capacity)
    if not capacity:
        return None
    active = min(active, capacity)
    cached = min(cached, capacity - active)
    return {"pool_tokens": capacity, "active_tokens": active, "cache_tokens": cached,
            "free_tokens": capacity - active - cached, "active_pct": active / capacity,
            "cache_pct": cached / capacity}


def extract(samples, ui_state: dict | list | None = None, shared_capacity: int | None = None) -> dict:
    """Flatten q27 or vLLM metric families this tool uses. Missing families become 0."""
    if any(name.startswith("q27:") for name in samples):
        return extract_q27(samples, ui_state=ui_state)

    llama = any(name.startswith("llamacpp:") for name in samples)
    basalt = "basalt_generation_tokens_total" in samples
    pool = _slot_kv_pool(ui_state, "ctx_used" if basalt else "n_prompt_tokens", shared_capacity) if llama or basalt else None
    if llama:
        # Both engines expose cumulative counters. Convert names once for the shared tracker.
        names = {
            "requests_processing": "num_requests_running",
            "requests_deferred": "num_requests_waiting",
            "tokens_predicted_total": "generation_tokens_total",
            "tokens_predicted_seconds_total": "request_decode_time_seconds_sum",
            "prompt_seconds_total": "request_prefill_time_seconds_sum",
            "prompt_tokens_cached_total": "prompt_tokens_cached_total",
            "prompt_tokens_total": "prompt_tokens_total",
        }
        samples = {"vllm:" + names.get(key[9:], key[9:]): rows
                   for key, rows in samples.items() if key.startswith("llamacpp:")}

    live_decode = _total(samples, "basalt_decode_tokens_per_second")
    live_prefill = _total(samples, "basalt_prefill_tokens_per_second")
    if basalt:
        names = {
            "requests_running": "num_requests_running", "requests_waiting": "num_requests_waiting",
            "requests_finished_total": "request_success_total",
            "prompt_tokens_total": "prompt_tokens_total", "generation_tokens_total": "generation_tokens_total",
            "prefix_cache_hit_tokens_total": "prompt_tokens_cached_total",
            "prefix_cache_query_tokens_total": "prefix_cache_queries_total",
            "draft_tokens_total": "spec_decode_num_draft_tokens_total",
            "draft_tokens_accepted_total": "spec_decode_num_accepted_tokens_total",
            "prompt_seconds_total": "request_prefill_time_seconds_sum",
            "decode_seconds_total": "request_decode_time_seconds_sum",
            "time_to_first_token_seconds_sum": "time_to_first_token_seconds_sum",
            "time_to_first_token_seconds_count": "time_to_first_token_seconds_count",
            "request_duration_seconds_sum": "e2e_request_latency_seconds_sum",
            "request_duration_seconds_count": "e2e_request_latency_seconds_count",
        }
        samples = {"vllm:" + dest: samples["basalt_" + src] for src, dest in names.items()
                   if "basalt_" + src in samples}
        if "vllm:prompt_tokens_cached_total" in samples:
            samples["vllm:prefix_cache_hits_total"] = samples["vllm:prompt_tokens_cached_total"]

    finish = {key: value for key, value in _by_label(samples, "finished_reason", "vllm:request_success_total").items()}
    cached = _total(samples, "vllm:prompt_tokens_cached_total")
    if cached is None:
        by_source = _by_label(samples, "source", "vllm:prompt_tokens_by_source_total")
        cached = sum(value for key, value in by_source.items() if "cache" in key and "hit" in key) if by_source else None
    per_pos_raw = _by_label(samples, "position", "vllm:spec_decode_num_accepted_tokens_per_pos_total")
    per_pos: dict[int, float] = {}
    for key, value in per_pos_raw.items():
        try:
            per_pos[int(key)] = value
        except ValueError:
            continue

    def number(*names: str) -> float:
        return _total(samples, *names) or 0.0

    prompt = number("vllm:prompt_tokens_total")
    prefill = max(0.0, prompt - (cached or 0.0)) if basalt else (prompt if llama else 0.0)
    return {
        "engine": "Basalt" if basalt else ("llama.cpp" if llama else "vllm"),
        "seqs": _active_slots(ui_state, basalt) if llama or basalt else [],
        "live_decode_tps": live_decode, "live_prefill_tps": live_prefill,
        "running": number("vllm:num_requests_running"),
        "waiting": number("vllm:num_requests_waiting"),
        "kv_usage": pool["active_pct"] if pool else number("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
        "kv_pool": pool,
        "prompt_tokens": prompt,
        "prefill_tokens": prefill,
        "generation_tokens": number("vllm:generation_tokens_total"),
        "cached_tokens": cached,
        "prefix_queries": number("vllm:prefix_cache_queries_total"),
        "prefix_hits": number("vllm:prefix_cache_hits_total"),
        "preemptions": number("vllm:num_preemptions_total"),
        "requests": sum(finish.values()),
        "finish": finish,
        "ttft_sum": number("vllm:time_to_first_token_seconds_sum"),
        "ttft_count": number("vllm:time_to_first_token_seconds_count"),
        "e2e_sum": number("vllm:e2e_request_latency_seconds_sum"),
        "e2e_count": number("vllm:e2e_request_latency_seconds_count"),
        "prefill_sum": number("vllm:request_prefill_time_seconds_sum"),
        "decode_sum": number("vllm:request_decode_time_seconds_sum"),
        "queue_sum": number("vllm:request_queue_time_seconds_sum"),
        "drafts": number("vllm:spec_decode_num_drafts_total"),
        "draft_tokens": number("vllm:spec_decode_num_draft_tokens_total"),
        "accepted_tokens": number("vllm:spec_decode_num_accepted_tokens_total"),
        "accepted_per_pos": per_pos,
    }


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator and denominator > 0 else None


def _empty_q27_totals() -> dict:
    return {
        "requests": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "computed_tokens": 0,
        "output_tokens": 0,
        "ttft_sum": 0.0,
        "ttft_count": 0,
        "prefill_sum": 0.0,
        "decode_sum": 0.0,
        "queue_sum": 0.0,
        "queue_count": 0,
        "e2e_sum": 0.0,
        "e2e_count": 0,
        "steps": 0,
        "drafted": 0,
        "draft_accepted": 0,
    }


class Tracker:
    """Turns successive snapshots into live rates and one row per finished request."""

    SPEED_WINDOW_SECONDS = 3.0

    def __init__(self, max_requests: int = 60) -> None:
        self.requests: deque[dict] = deque(maxlen=max_requests)
        self.request_seq = 0
        self._previous: dict | None = None
        self._mark: dict | None = None  # counters at the last finished request
        self._window: deque[tuple[float, float]] = deque()
        self._prefill_window: deque[tuple[float, float]] = deque()
        self._activity = "idle"
        self._activity_since = time.time()
        self.latest: dict | None = None
        self._q27_seen_n = 0
        self._q27_totals = _empty_q27_totals()

    def reset(self) -> None:
        self._previous = None
        self._mark = None
        self._window.clear()
        self._prefill_window.clear()
        self.latest = None
        self._q27_seen_n = 0
        self._q27_totals = _empty_q27_totals()
        self._set_activity("idle", time.time())

    def _set_activity(self, activity: str, now: float) -> None:
        if activity != self._activity:
            self._activity = activity
            self._activity_since = now

    def _ingest_q27_done(self, entries: list[dict]) -> None:
        """Turn q27 /ui/state 'done' log records into exact per-request rows and totals."""
        for entry in entries:
            n = int(entry.get("n") or 0)
            if n <= self._q27_seen_n:
                continue
            self._q27_seen_n = n
            rec = entry.get("rec") or {}
            prompt = int(rec.get("prompt_tokens") or 0)
            cached = int(rec.get("cached_tokens") or 0)
            computed = int(rec.get("computed_tokens") or max(0, prompt - cached))
            output = int(rec.get("completion_tokens") or 0)
            ttft = rec.get("ttft")
            prefill_s = float(rec.get("prefill_s") or 0.0)
            decode_s = float(rec.get("decode_s") or 0.0)
            total_s = float(rec.get("total") or 0.0)
            if decode_s <= 0.0 and ttft is not None and total_s > float(ttft):
                decode_s = total_s - float(ttft)
            steps = int(rec.get("steps") or 0)
            drafted = int(rec.get("drafted") or 0)
            accepted = int(rec.get("draft_accepted") or 0)
            reason = str(rec.get("reason") or "stop")
            decode_tps = rec.get("decode_tps")
            if decode_tps is None and decode_s > 0 and output > 0:
                decode_tps = output / decode_s
            prefill_tps = rec.get("prefill_tps")
            if prefill_tps is None and prefill_s > 0 and computed > 0:
                prefill_tps = computed / prefill_s
            queued = rec.get("queued")

            self.request_seq += 1
            self.requests.appendleft({
                "seq": self.request_seq,
                "t": round(float(entry.get("t") or time.time()), 3),
                "count": 1,
                "prompt_tokens": prompt,
                "cached_tokens": cached,
                "output_tokens": output,
                "ttft_s": _round(float(ttft)) if ttft is not None else None,
                "prefill_s": _round(prefill_s) if prefill_s > 0 else None,
                "decode_s": _round(decode_s) if decode_s > 0 else None,
                "e2e_s": _round(total_s) if total_s > 0 else None,
                "decode_tps": _round(float(decode_tps), 1) if decode_tps is not None else None,
                "prefill_tps": _round(float(prefill_tps), 0) if prefill_tps is not None else None,
                "accept_rate": _round(_ratio(accepted, drafted), 4),
                "finish": {reason: 1},
            })
            acc = self._q27_totals
            acc["requests"] += 1
            acc["prompt_tokens"] += prompt
            acc["cached_tokens"] += cached
            acc["computed_tokens"] += computed
            acc["output_tokens"] += output
            if ttft is not None:
                acc["ttft_sum"] += float(ttft)
                acc["ttft_count"] += 1
            acc["prefill_sum"] += prefill_s
            acc["decode_sum"] += decode_s
            if queued is not None:
                acc["queue_sum"] += max(0.0, float(queued))
                acc["queue_count"] += 1
            if total_s > 0:
                acc["e2e_sum"] += total_s
                acc["e2e_count"] += 1
            acc["steps"] += steps
            acc["drafted"] += drafted
            acc["draft_accepted"] += accepted

    def update(self, snapshot: dict, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        previous = self._previous
        if previous is not None and any(snapshot[key] is not None and previous.get(key) is not None
                                        and snapshot[key] < previous[key] for key in COUNTER_KEYS):
            previous = None  # the server restarted: counters began again at zero
            self._window.clear()
            self._prefill_window.clear()
            self._q27_seen_n = 0
            self._q27_totals = _empty_q27_totals()
        if previous is None or self._mark is None:
            self._mark = dict(snapshot)
        self._window.append((now, snapshot["generation_tokens"]))
        while len(self._window) > 2 and now - self._window[0][0] > self.SPEED_WINDOW_SECONDS:
            self._window.popleft()
        oldest_time, oldest_tokens = self._window[0]
        span = now - oldest_time
        speed = (snapshot["generation_tokens"] - oldest_tokens) / span if span > 0 else 0.0
        generated = snapshot["generation_tokens"] - previous["generation_tokens"] if previous else 0.0

        prefill_counter = float(snapshot.get("prefill_tokens") or 0.0)
        self._prefill_window.append((now, prefill_counter))
        while len(self._prefill_window) > 2 and now - self._prefill_window[0][0] > self.SPEED_WINDOW_SECONDS:
            self._prefill_window.popleft()
        p_t0, p_tok0 = self._prefill_window[0]
        p_span = now - p_t0
        prefill_speed = (prefill_counter - p_tok0) / p_span if p_span > 0 else 0.0

        if snapshot.get("live_decode_tps") is not None:
            speed = snapshot["live_decode_tps"] if snapshot["running"] else 0.0
        if snapshot.get("live_prefill_tps") is not None:
            prefill_speed = snapshot["live_prefill_tps"] if snapshot["running"] else 0.0

        if snapshot["running"] > 0:
            # No new token in this tick but some in the last seconds: a pause inside decode, not a prefill.
            self._set_activity("decode" if generated > 0 or speed > 0 else "prefill", now)
        else:
            self._set_activity("idle", now)

        if snapshot.get("engine") == "q27" and "ui_done" in snapshot:
            self._ingest_q27_done(snapshot["ui_done"])
            self._mark = dict(snapshot)
        elif previous is not None:
            finished = snapshot["requests"] - self._mark["requests"]
            if finished > 0:
                self._record(snapshot, now, int(finished), aborted=False)
            elif snapshot.get("engine") != "llama.cpp" and snapshot["running"] == 0 and previous["running"] > 0:
                moved = (snapshot["generation_tokens"] - self._mark["generation_tokens"]
                         + snapshot["prompt_tokens"] - self._mark["prompt_tokens"])
                if moved > 0:
                    self._record(snapshot, now, 1, aborted=True)

        self._previous = dict(snapshot)
        self.latest = {
            "t": round(now, 3),
            "tps": round(max(speed, 0.0), 1) if snapshot["running"] > 0 or speed > 0 else 0.0,
            "prefill_tps": round(max(prefill_speed, 0.0), 0) if snapshot["running"] > 0 or prefill_speed > 0 else 0.0,
            "running": int(snapshot["running"]),
            "waiting": int(snapshot["waiting"]),
            "kv": round(snapshot["kv_usage"], 4),
            "kv_pool": snapshot.get("kv_pool"),
            "seqs": snapshot.get("seqs") or [],
            "blocked": snapshot.get("blocked"),
            "busy_s": round(float(snapshot.get("busy_s") or 0.0), 1),
            "target_seqs": int(snapshot.get("target_seqs") or 0),
            "activity": self._activity,
            "activity_since": round(self._activity_since, 3),
        }
        return self.latest

    def _record(self, snapshot: dict, now: float, count: int, aborted: bool) -> None:
        mark = self._mark or snapshot

        def delta(key: str) -> float:
            if snapshot.get(key) is None or mark.get(key) is None:
                return 0.0
            return snapshot[key] - mark[key]

        output_tokens = delta("generation_tokens")
        decode_seconds = delta("decode_sum")
        finish = {key: int(value - mark.get("finish", {}).get(key, 0.0))
                  for key, value in snapshot.get("finish", {}).items()
                  if value - mark.get("finish", {}).get(key, 0.0) > 0}
        if aborted:
            finish = {"abort": 1}
        self.request_seq += 1
        self.requests.appendleft({
            "seq": self.request_seq,
            "t": round(now, 3),
            "count": count,
            "prompt_tokens": int(delta("prompt_tokens")),
            "cached_tokens": int(delta("cached_tokens")) if snapshot.get("cached_tokens") is not None else None,
            "output_tokens": int(output_tokens),
            "ttft_s": _round(_ratio(delta("ttft_sum"), delta("ttft_count"))),
            "prefill_s": _round(delta("prefill_sum") / count) if delta("prefill_sum") > 0 else None,
            "decode_s": _round(decode_seconds / count) if decode_seconds > 0 else None,
            "e2e_s": _round(_ratio(delta("e2e_sum"), delta("e2e_count"))),
            "decode_tps": _round(_ratio(output_tokens, decode_seconds), 1),
            "accept_rate": _round(_ratio(delta("accepted_tokens"), delta("draft_tokens")), 4),
            "finish": finish,
        })
        self._mark = dict(snapshot)

    def totals(self) -> dict | None:
        snapshot = self._previous
        if snapshot is None:
            return None
        if snapshot.get("engine") == "q27" and self._q27_totals["requests"] > 0:
            acc = self._q27_totals
            accept_length = _round(_ratio(acc["output_tokens"], acc["steps"]), 2) if acc["steps"] else None
            return {
                "requests": max(int(snapshot["requests"]), acc["requests"]),
                "prompt_tokens": max(int(snapshot["prompt_tokens"]), acc["prompt_tokens"]),
                "generation_tokens": max(int(snapshot["generation_tokens"]), acc["output_tokens"]),
                "preemptions": int(snapshot["preemptions"]),
                "prefix_hit_rate": _round(_ratio(snapshot["prefix_hits"], snapshot["prefix_queries"]), 4),
                "ttft_avg_s": _round(_ratio(acc["ttft_sum"], acc["ttft_count"])),
                "accept_rate": _round(_ratio(acc["draft_accepted"], acc["drafted"]), 4),
                "accept_length": accept_length,
                "accept_per_pos": [],
                "finish": {key: int(value) for key, value in snapshot.get("finish", {}).items()},
                "averages": self._averages(),
            }
        drafts = snapshot["drafts"]
        positions = snapshot.get("accepted_per_pos") or {}
        per_pos = [_round(_ratio(positions[index], drafts), 4) for index in sorted(positions)] if drafts else []
        accept_length = None
        if drafts:
            if snapshot.get("engine") == "q27":
                accept_length = _round(_ratio(snapshot["generation_tokens"], drafts), 2)
            else:
                accept_length = _round(1 + snapshot["accepted_tokens"] / drafts, 2)
        return {
            "requests": int(snapshot["requests"]),
            "prompt_tokens": int(snapshot["prompt_tokens"]),
            "generation_tokens": int(snapshot["generation_tokens"]),
            "preemptions": int(snapshot["preemptions"]),
            "prefix_hit_rate": _round(_ratio(snapshot["prefix_hits"], snapshot["prefix_queries"]), 4),
            "ttft_avg_s": _round(_ratio(snapshot["ttft_sum"], snapshot["ttft_count"])),
            "accept_rate": _round(_ratio(snapshot["accepted_tokens"], snapshot["draft_tokens"]), 4),
            "accept_length": accept_length,
            "accept_per_pos": per_pos,
            "finish": {key: int(value) for key, value in snapshot.get("finish", {}).items()},
            "averages": self._averages(),
        }

    def _averages(self) -> dict | None:
        """Means over the finished requests since the server started."""
        if self._previous and self._previous.get("engine") == "q27" and self._q27_totals["requests"] > 0:
            acc = self._q27_totals
            requests = acc["requests"]
            prompt, output, cached = acc["prompt_tokens"], acc["output_tokens"], acc["cached_tokens"]
            read = acc["computed_tokens"]
            prefill_tps = _ratio(read, acc["prefill_sum"]) if read > 0 else None
            return {
                "requests": requests,
                "prompt_tokens": round(prompt / requests),
                "output_tokens": round(output / requests),
                "decode_tps": _round(_ratio(output, acc["decode_sum"]), 1),
                "prefill_tps": _round(prefill_tps, 0),
                "queue_s": _round(_ratio(acc["queue_sum"], acc["queue_count"]), 2) if acc["queue_count"] else None,
                "request_s": _round(_ratio(acc["e2e_sum"], acc["e2e_count"]), 2),
                "prompt_total": prompt,
                "output_total": output,
                "cached_total": cached,
                "cache_saved_s": _round(cached / prefill_tps, 1) if cached and prefill_tps else None,
            }
        done = self._mark
        if not done or not done["requests"]:
            return None
        requests = done["requests"]
        prompt, output = done["prompt_tokens"], done["generation_tokens"]
        cached = done.get("cached_tokens")
        read = prompt - (cached or 0)
        prefill_tps = _ratio(read, done["prefill_sum"]) if read > 0 else None
        return {
            "requests": int(requests),
            "prompt_tokens": round(prompt / requests),
            "output_tokens": round(output / requests),
            "decode_tps": _round(_ratio(output, done["decode_sum"]), 1),
            "prefill_tps": _round(prefill_tps, 0),
            "queue_s": _round(_ratio(done["queue_sum"], requests)),
            "request_s": _round(_ratio(done["e2e_sum"], done["e2e_count"]), 2),
            "prompt_total": int(prompt),
            "output_total": int(output),
            "cached_total": int(cached) if cached is not None else None,
            "cache_saved_s": _round(cached / prefill_tps, 1) if cached and prefill_tps else None,
        }


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)
