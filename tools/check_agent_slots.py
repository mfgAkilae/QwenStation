"""Check parallel Qwen4 requests against a running Qwen Station model API."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import threading
import time
import urllib.request
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="model API origin")
    parser.add_argument("--slots", type=int, choices=range(2, 5), default=4)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("QWEN_STATION_API_KEY"):
        headers["Authorization"] = "Bearer " + key

    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(base + path, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=600) as response:
            return json.load(response)

    props = request("/props")
    available = props["total_slots"]
    if available != args.slots:
        parser.exit(1, f"Expected {args.slots} slots, engine reports {available}.\n")
    model = request("/v1/models")["data"][0]["id"]
    request_count = available + 1
    start = threading.Barrier(request_count)

    def complete(code):
        prompt = (f"Print the literal ID {code} on the first line. Then list every integer "
                  "from 1 through 200, one per line.")
        start.wait()
        result = request("/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "reasoning_effort": "none", "max_tokens": 512,
        })
        return code in (result["choices"][0]["message"]["content"] or "")

    peak = 0
    with ThreadPoolExecutor(max_workers=request_count) as workers:
        futures = [workers.submit(complete, uuid4().hex[:12]) for _ in range(request_count)]
        while not all(job.done() for job in futures):
            rows = request("/slots")
            peak = max(peak, sum(bool(row.get("is_processing")) for row in rows))
            time.sleep(0.1)
        matched = sum(job.result() for job in futures)
    context = props["default_generation_settings"]["n_ctx"]
    print(f"{model}: {context:,} tokens per request, {peak}/{available} simultaneously active, "
          f"{matched}/{request_count} distinct IDs returned.")
    return 0 if peak == available and matched == request_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
