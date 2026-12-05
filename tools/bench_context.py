#!/usr/bin/env python3
"""Check repository-scale retrieval through a running llama.cpp chat endpoint."""

import argparse
import ast
import json
import os
import random
import re
import time
import urllib.request


def measure(base, model, input_tokens, seed, api_key, timeout, *, file_path=False):
    def post(path, body):
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        request = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    if input_tokens < 4096:
        raise ValueError("Use at least 4096 input tokens")
    rng = random.Random(seed)
    names = ("PARSER_REVISION", "CACHE_REVISION", "ROUTER_REVISION")
    revisions = [f"rev-{rng.getrandbits(52):013x}" for _ in names]
    modules = []

    def prompt(count):
        while len(modules) < count:
            index = len(modules)
            modules.append(
                f"# src/handlers/part_{index}.py\n"
                f"def normalize_{index}(value: int) -> int:\n"
                f"    adjusted = (value - {rng.randrange(65536)}) * {rng.randrange(1, 1000)}\n"
                f"    return (adjusted ^ {rng.randrange(65536)}) % 65521\n"
            )
        blocks = modules[:count]
        for name, value, percent in zip(names, revisions, (7, 51, 93)):
            blocks[count * percent // 100] += f'{name} = "{value}"\n'
        return ("Inspect this repository snapshot.\n" + "\n".join(blocks)
                + "\nReturn a Python tuple containing the exact values of PARSER_REVISION, CACHE_REVISION "
                  "and ROUTER_REVISION, in that order. Copy the strings from their definitions.")

    count = max(10, input_tokens // 55)
    for _ in range(6):
        content = prompt(count)
        tokens = len(post("/tokenize", {"content": content, "add_special": False})["tokens"])
        if 0 <= input_tokens - tokens < 160:
            break
        count = max(3, count + round((input_tokens - 70 - tokens) * count / tokens))
    if abs(tokens - input_tokens) > 200:
        raise RuntimeError(f"Could not size the input: requested {input_tokens}, tokenized {tokens}")
    print(f"Sending {tokens:,} input tokens with three identifiers at 7%, 51% and 93%.", flush=True)
    start = time.monotonic()
    messages = [{"role": "user", "content": content}]
    answer = post("/v1/chat/completions", {
        "model": model, "messages": messages,
        "temperature": 0, "reasoning_effort": "none", "max_tokens": 32768,
    })
    message = answer["choices"][0]["message"].get("content") or ""
    used = answer["usage"]["prompt_tokens"]
    if not tokens <= used < tokens + 256:
        raise RuntimeError(f"Prompt accounting mismatch: tokenized {tokens}, server reported {used}")
    positions = [message.find(value) for value in revisions]
    success = all(p >= 0 for p in positions) and positions == sorted(positions)
    result = {
        "model": model, "input_tokens": used, "output_tokens": answer["usage"]["completion_tokens"],
        "reserved_output_tokens": 32768, "correct_identifiers": sum(p >= 0 for p in positions),
        "ordered_retrieval": success, "seconds": round(time.monotonic() - start, 2),
        "prefill_tps": round(answer["timings"]["prompt_per_second"], 1),
        "decode_tps": round(answer["timings"]["predicted_per_second"], 1),
    }
    if not success:
        result.update(answer=message, expected=revisions)
        return result
    print(f"Retrieved all three identifiers in {result['seconds']} seconds. Checking prefix reuse.", flush=True)
    index = count * 34 // 100
    location = f"src/handlers/part_{index}.py in the snapshot" if file_path else "the snapshot"
    messages.extend([{"role": "assistant", "content": message},
                     {"role": "user", "content": f"Copy the complete definition of normalize_{index} from {location} "
                      "into one Python code block. Preserve all constants and operations."}])
    start = time.monotonic()
    follow_up = post("/v1/chat/completions", {
        "model": model, "messages": messages, "temperature": 0, "reasoning_effort": "none", "max_tokens": 192,
    })
    content = (follow_up["choices"][0]["message"].get("content") or "").strip()
    block = re.search(r"```(?:python)?\s*\n(.*?)```", content, re.DOTALL)
    code = block.group(1) if block else content
    try:
        code_matches = ast.dump(ast.parse(code.strip())) == ast.dump(ast.parse(modules[index]))
    except SyntaxError:
        code_matches = False
    result["follow_up_seconds"] = round(time.monotonic() - start, 2)
    result["follow_up_cached_tokens"] = follow_up["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
    result["follow_up_code_matches"] = code_matches
    if not code_matches:
        result.update(follow_up_answer=code, follow_up_expected=modules[index])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000", help="Server root without /v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--input-tokens", type=int, default=1015500)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--timeout", type=int, default=21600, help="HTTP timeout in seconds")
    parser.add_argument("--file-path", action="store_true", help="Include the source path in the follow-up prompt")
    options = parser.parse_args()
    result = measure(options.base, options.model, options.input_tokens, options.seed,
                     os.environ.get("QWEN_API_KEY", ""), options.timeout, file_path=options.file_path)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["ordered_retrieval"] and result.get("follow_up_code_matches") else 1)
