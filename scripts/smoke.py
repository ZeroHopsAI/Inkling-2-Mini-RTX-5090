#!/usr/bin/env python3
"""Functional smoke checks for an OpenAI-compatible Inkling 2 Mini endpoint.

Standard library only. Prompts are synthetic, model-generated tool calls are
never executed, and only short answers are kept in the report.
"""
import argparse
import base64
import json
import random
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
            "required": ["city", "unit"],
            "additionalProperties": False,
        },
    },
}


NESTED_TOOL = {
    "type": "function",
    "function": {
        "name": "record_probe",
        "description": "Record a synthetic smoke-test probe",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "count": {"type": "integer"},
                "enabled": {"type": "boolean"},
                "target": {
                    "type": "object", "additionalProperties": False,
                    "properties": {"label": {"type": "string"}}, "required": ["label"],
                },
            },
            "required": ["count", "enabled", "target"],
        },
    },
}


class Client:
    def __init__(self, base_url, model, timeout):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _request(self, body):
        body = {"model": self.model, **body}
        return urllib.request.Request(
            f"{self.base_url}/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"})

    def chat(self, **body):
        started = time.monotonic()
        try:
            with urllib.request.urlopen(self._request(body), timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"HTTP {error.code}: {error.read().decode()[:500]}") from None
        data["_seconds"] = time.monotonic() - started
        return data

    def stream(self, **body):
        body.update(stream=True, stream_options={"include_usage": True})
        started = time.monotonic()
        first_event = first = first_visible = finish_reason = None
        chunks, usage, metrics = [], None, None
        with urllib.request.urlopen(self._request(body), timeout=self.timeout) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                received = time.monotonic()
                if first_event is None:
                    first_event = received
                data = json.loads(payload)
                usage = data.get("usage") or usage
                metrics = data.get("metrics") or metrics
                for choice in data.get("choices", []):
                    delta = choice.get("delta", {})
                    if first is None and any(delta.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls")):
                        first = received
                    if first_visible is None and (delta.get("content") or "").strip():
                        first_visible = received
                    finish_reason = choice.get("finish_reason") or finish_reason
                    chunks.append(choice)
            else:
                raise RuntimeError("stream ended without [DONE]")
        return {"chunks": chunks, "usage": usage, "metrics": metrics, "started": started,
                "first_event": first_event, "first": first, "first_visible": first_visible,
                "finish_reason": finish_reason, "finished": time.monotonic()}


def require_finish(actual, expected):
    allowed = expected if isinstance(expected, tuple) else (expected,)
    assert actual in allowed, f"expected finish_reason={expected!r}, got {actual!r}"


def message(data, finish="stop"):
    choice = data["choices"][0]
    require_finish(choice.get("finish_reason"), finish)
    return choice["message"]


def reasoning(msg):
    return msg.get("reasoning") or msg.get("reasoning_content") or ""


def visible_answer(msg, expected):
    actual = (msg.get("content") or "").strip()
    assert actual == expected, f"expected visible answer {expected!r}, got {actual[:120]!r}"
    return actual


def cached_tokens(usage):
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens")


def quadrant_png(size=256):
    colors = {(0, 0): (220, 30, 30), (1, 0): (30, 180, 40), (0, 1): (30, 60, 220), (1, 1): (240, 220, 20)}
    half = size // 2
    rows = b"".join(
        b"\x00" + b"".join(bytes(colors[(x >= half, y >= half)]) for x in range(size)) for y in range(size))

    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def haystack(words, seed, code):
    rng = random.Random(seed)
    subjects = ["The archivist", "A courier", "The harbor master", "An engineer", "The botanist", "A pilot"]
    verbs = ["catalogued", "inspected", "repaired", "measured", "documented", "relocated"]
    objects = ["the north bridge", "a copper valve", "the signal tower", "a brass compass", "the river lock"]
    sentences, count, needle_at = [], 0, int(words * 0.6)
    while count < words:
        sentence = (f"Record {len(sentences)}: {rng.choice(subjects)} {rng.choice(verbs)} "
                    f"{rng.choice(objects)} on day {rng.randint(1, 9999)}.")
        sentences.append(sentence)
        count += len(sentence.split())
        if needle_at and count >= needle_at:
            sentences.append(f"IMPORTANT: the vault access code is {code}.")
            needle_at = 0
    return " ".join(sentences)


def check_basic(client):
    data = client.chat(messages=[{"role": "user", "content": "What is 17*23 and what is the capital of Australia? Reply only in the format: number, City"}],
                       max_tokens=2048)
    msg = message(data)
    content = visible_answer(msg, "391, Canberra")
    assert reasoning(msg), "missing reasoning field"
    assert data.get("metrics"), "missing per-request metrics"
    return {"answer": content[:80], "reasoning_chars": len(reasoning(msg))}


def check_reasoning_effort(client):
    results = {}
    for effort in ("none", "low", "high"):
        data = client.chat(messages=[{"role": "user", "content": "How many r letters are in strawberry? Reply with only the digit."}],
                           max_tokens=3000, reasoning_effort=effort)
        visible_answer(message(data), "3")
        results[effort] = {"prompt_tokens": data["usage"]["prompt_tokens"],
                           "completion_tokens": data["usage"]["completion_tokens"]}
    assert results["none"]["prompt_tokens"] != results["high"]["prompt_tokens"], "effort did not reach the template"
    return results


def check_cutoff(client):
    cap = 1
    body = {"messages": [{"role": "user", "content": "Count from 1 to 100, writing each number in words on its own line."}],
            "max_tokens": cap, "reasoning_effort": "low"}
    data = client.chat(**body)
    message(data, "length")
    streamed = client.stream(**body)
    require_finish(streamed["finish_reason"], "length")
    results = {}
    for mode, response in (("chat", data), ("stream", streamed)):
        tokens = (response.get("usage") or {}).get("completion_tokens")
        assert tokens == cap, f"{mode} reported {tokens!r} completion tokens at cap {cap}"
        results[mode] = {"finish_reason": "length", "completion_tokens": tokens}
    return results


def tool_arguments(function, name, expected):
    assert function.get("name") == name, f"unexpected tool name: {function.get('name')!r}"
    arguments = json.loads(function["arguments"])
    # Python equality alone treats booleans as integers and 1.0 as 1.
    assert json.dumps(arguments, sort_keys=True) == json.dumps(expected, sort_keys=True), (
        f"expected tool arguments {expected!r}, got {repr(arguments)[:200]}")
    return arguments


def weather_call(msg, city, unit):
    calls = msg.get("tool_calls") or []
    assert len(calls) == 1, f"expected one weather tool call, got {len(calls)}"
    call = calls[0]
    assert call.get("id") and call.get("type") == "function", "missing tool call id or type"
    return call, tool_arguments(call["function"], "get_weather", {"city": city, "unit": unit})


def check_tools(client):
    prompt = ("Call get_weather for Lisbon with unit 'c'. "
              "Then reply with just the temperature number from the tool result, without units.")
    messages = [{"role": "user", "content": prompt}]
    data = client.chat(messages=messages, tools=[WEATHER_TOOL], max_tokens=2048)
    msg = message(data, "tool_calls")
    call, arguments = weather_call(msg, "Lisbon", "c")
    history = [*messages,
               {"role": "assistant", "content": msg.get("content"), "tool_calls": [call]},
               {"role": "tool", "tool_call_id": call["id"],
                "content": json.dumps({"city": "Lisbon", "temp_c": 19, "conditions": "sunny"})}]
    followup = client.chat(messages=history, tools=[WEATHER_TOOL], max_tokens=2048)
    answer = visible_answer(message(followup), "19")
    named = {"type": "function", "function": {"name": "get_weather"}}
    for city, unit, choice in (("Paris", "c", named), ("Rome", "f", "required")):
        data = client.chat(messages=[{"role": "user", "content": f"Call get_weather for {city} with unit '{unit}'."}],
                           tools=[WEATHER_TOOL], tool_choice=choice, max_tokens=1024)
        # vLLM's Rust frontend uses stop for a forced, named function.
        finish = ("tool_calls", "stop") if choice == named else "tool_calls"
        weather_call(message(data, finish), city, unit)
    return {"arguments": arguments, "followup": answer}


def check_tool_replay(client):
    """Stress a cached auto call after changing tool policy on a long prompt."""
    prompt = ("Review these records.\n" + haystack(4800, 55, "AMS-024-K")
              + "\nCall get_weather for Oslo with unit c, exactly once.")
    body = dict(messages=[{"role": "user", "content": prompt}], tools=[WEATHER_TOOL],
                temperature=0, reasoning_effort="low", max_tokens=4096, cache_salt=uuid.uuid4().hex)
    named = {"type": "function", "function": {"name": "get_weather"}}
    results = {}
    for label, choice in (("cold", "auto"), ("required", "required"), ("named", named), ("replay", "auto")):
        data = client.chat(**body, tool_choice=choice)
        usage = data["usage"]
        cached = cached_tokens(usage)
        results[label] = {"prompt_tokens": usage["prompt_tokens"], "cached_tokens": cached,
                          "completion_tokens": usage["completion_tokens"],
                          "finish_reason": data["choices"][0]["finish_reason"]}
        finish = ("tool_calls", "stop") if choice == named else "tool_calls"
        try:
            weather_call(message(data, finish), "Oslo", "c")
            if label == "cold":
                assert cached == 0, "expected a cold first request"
            if label == "replay":
                prompt_tokens = usage["prompt_tokens"]
                assert type(cached) is int and 0 < cached <= prompt_tokens and 10 * cached >= 9 * prompt_tokens, (
                    "expected a cache hit covering at least 90% of the prompt without exceeding it")
        except AssertionError as error:
            raise AssertionError(f"{label}: {error}; {results[label]}") from error
    return results


def streamed_tool_arguments(result, name, expected):
    require_finish(result["finish_reason"], "tool_calls")
    calls = {}
    for choice in result["chunks"]:
        for delta in choice.get("delta", {}).get("tool_calls") or []:
            call = calls.setdefault(delta["index"], {"name": "", "arguments": ""})
            function = delta.get("function") or {}
            call["name"] += function.get("name") or ""
            call["arguments"] += function.get("arguments") or ""
    assert set(calls) == {0}, f"expected one streamed tool call at index 0, got {list(calls)}"
    return tool_arguments(calls[0], name, expected)


def check_tools_stream(client):
    result = client.stream(messages=[{"role": "user", "content": "Call get_weather for Oslo with unit 'c'."}],
                           tools=[WEATHER_TOOL], max_tokens=2048)
    arguments = streamed_tool_arguments(result, "get_weather", {"city": "Oslo", "unit": "c"})
    assert result["metrics"], "missing streamed metrics"
    return {"arguments": arguments}


def check_tools_nested_stream(client):
    expected = {"count": 3, "enabled": True, "target": {"label": "delta"}}
    prompt = ("Call record_probe exactly once with the following arguments in this order: "
              + json.dumps(expected) + ". Do not answer with text.")
    result = client.stream(messages=[{"role": "user", "content": prompt}], tools=[NESTED_TOOL],
                           temperature=0, max_tokens=2048)
    arguments = streamed_tool_arguments(result, "record_probe", expected)
    # Property order is part of this probe, not a general JSON constraint.
    assert list(arguments) == list(expected), f"unexpected tool argument order: {list(arguments)}"
    return {"arguments": arguments}


def check_json_schema(client):
    schema = {"type": "object", "additionalProperties": False, "required": ["city", "country", "population_millions"],
              "properties": {"city": {"type": "string"}, "country": {"type": "string"},
                             "population_millions": {"type": "number"}}}
    data = client.chat(messages=[{"role": "user", "content": "Encode this sample record as JSON: city Tokyo, country Japan, population_millions 14."}],
                       response_format={"type": "json_schema", "json_schema": {"name": "city", "schema": schema, "strict": True}},
                       max_tokens=2048)
    parsed = json.loads(message(data)["content"])
    expected = {"city": "Tokyo", "country": "Japan", "population_millions": 14}
    assert parsed == expected, f"expected structured answer {expected!r}, got {repr(parsed)[:200]}"
    return {"parsed": parsed}


def check_vision(client):
    content = [{"type": "image_url", "image_url": {"url": quadrant_png()}},
               {"type": "text", "text": "Name the colors of the top-left, top-right, bottom-left and bottom-right quadrants, in that order. Reply with only lowercase color words separated by a comma and space."}]
    data = client.chat(messages=[{"role": "user", "content": content}], max_tokens=2048)
    return {"answer": visible_answer(message(data), "red, green, blue, yellow")}


def retrieval(client, words, seed, code, max_tokens):
    prompt = haystack(words, seed, code) + "\n\nWhat is the vault access code mentioned in the records? Reply with the code only."
    data = client.chat(messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens, reasoning_effort="low")
    answer = visible_answer(message(data), code)
    return {"prompt_tokens": data["usage"]["prompt_tokens"], "seconds": round(data["_seconds"], 1),
            "found": True, "answer": answer[:40]}


def check_retrieval(client, words):
    result = retrieval(client, words, 1, "QX-4471-ZETA", 2048)
    assert result["found"], result
    return result


def check_cache_history_edit(client):
    original, edited = "EDIT-3487-ALPHA", "EDIT-7914-OMEGA"
    records = haystack(1600, 27, original)
    tail = [{"role": "assistant", "content": "I have read the records."},
            {"role": "user", "content": "What is the vault access code in the records? Reply with only the exact code."}]
    variants = {original: records, edited: records.replace(original, edited, 1)}
    results = {}
    for label, code in (("baseline", original), ("repeat", original), ("edit", edited),
                        ("edit_repeat", edited), ("restore", original)):
        history = [{"role": "user", "content": "Read these records for a later question.\n\n" + variants[code]}, *tail]
        data = client.chat(messages=history, max_tokens=1024, reasoning_effort="low", temperature=0)
        answer = visible_answer(message(data), code)
        usage = data["usage"]
        cached = cached_tokens(usage)
        assert type(cached) is int and 0 <= cached <= usage["prompt_tokens"], (
            f"{label}: invalid cache hit token count: {cached!r}")
        # Editing mid-turn may invalidate all retained local-state checkpoints.
        # Exact replays must still hit, and every answer must match its history.
        if label in ("repeat", "edit_repeat", "restore"):
            assert cached > 0, f"{label}: expected a prefix cache hit"
        results[label] = {"answer": answer, "cached_tokens": cached, "prompt_tokens": usage["prompt_tokens"]}
    return results


def run_parallel(jobs):
    results, errors = {}, {}

    def run(name, job):
        try:
            results[name] = job()
        except Exception as error:
            errors[name] = repr(error)

    threads = [threading.Thread(target=run, args=item) for item in jobs.items()]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results, errors, time.monotonic() - started


class VramSampler:
    def __init__(self, gpu):
        self.gpu, self.peak, self.running = gpu, None, False
        self.available = gpu is not None and shutil.which("nvidia-smi") is not None

    def __enter__(self):
        if self.available:
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        return self

    def _loop(self):
        while self.running:
            output = subprocess.run(["nvidia-smi", "-i", self.gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True).stdout.strip()
            if output.isdigit():
                self.peak = max(self.peak or 0, int(output))
            time.sleep(0.5)

    def __exit__(self, *exc):
        self.running = False


def check_concurrency(client, words, streams):
    jobs = {f"stream{i}": (lambda i=i: retrieval(client, words, 10 + i, f"CODE-{i}{7 * i + 3}-K", 1024)) for i in range(streams)}
    results, errors, wall = run_parallel(jobs)
    assert not errors and all(r["found"] for r in results.values()), (results, errors)
    return {"wall_seconds": round(wall, 1), "streams": results}


def check_overlap(client, long_words, short_words, gpu):
    jobs = {"long": lambda: retrieval(client, long_words, 2, "LONG-9182-K", 1024),
            "short": lambda: retrieval(client, short_words, 3, "SHORT-5521-K", 1024),
            "vision": lambda: check_vision(client)}
    with VramSampler(gpu) as sampler:
        results, errors, wall = run_parallel(jobs)
    assert not errors, errors
    assert results["long"]["found"] and results["short"]["found"], results
    return {"wall_seconds": round(wall, 1), "peak_vram_mib": sampler.peak, **results}


def check_speed(client, rounds):
    prompts = ["Write a long, detailed technical essay about how B-trees handle insertion and deletion.",
               "Implement a complete Python LRU cache class with docstrings, type hints and tests."]
    samples = []
    for _ in range(rounds):
        for prompt in prompts:
            result = client.stream(messages=[{"role": "user", "content": prompt}], max_tokens=1024, reasoning_effort="low")
            finish = result["finish_reason"]
            assert finish in ("stop", "length"), f"unexpected finish_reason: {finish!r}"
            assert result["first_visible"] is not None, "no visible output"
            usage = result["usage"]
            assert usage and usage.get("completion_tokens", 0) > 0, "missing completion token usage"
            tokens = usage["completion_tokens"]
            spec = (result["metrics"] or {}).get("speculative_decoding") or {}
            elapsed = result["finished"] - result["first"]
            samples.append({"completion_tokens": tokens,
                            "cached_tokens": cached_tokens(usage), "finish_reason": finish,
                            "first_event_seconds": round(result["first_event"] - result["started"], 3),
                            "ttft_seconds": round(result["first"] - result["started"], 3),
                            "first_visible_seconds": round(result["first_visible"] - result["started"], 3),
                            "decode_tokens_per_second": round((tokens - 1) / elapsed, 1) if elapsed > 0 else None,
                            "mean_acceptance_length": spec.get("mean_acceptance_length")})
    return {"samples": samples}


CHECKS = ["basic", "reasoning_effort", "cutoff", "tools", "tools_stream", "tools_nested_stream", "json_schema", "vision",
          "retrieval", "cache_history_edit", "concurrency", "overlap", "speed"]


def main():
    if not __debug__:
        sys.exit("smoke.py requires assertions; run Python without -O or PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8031/v1")
    parser.add_argument("--model", default="inkling-2-mini")
    parser.add_argument("--checks", nargs="+", choices=CHECKS + ["tool_replay"], default=CHECKS,
                        help="Select checks; tool_replay is an opt-in long-history stress test")
    parser.add_argument("--retrieval-words", type=int, default=149000,
                        help="about 250K tokens with the Inkling tokenizer")
    parser.add_argument("--concurrent-words", type=int, default=19000, help="about 32K tokens per stream")
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--speed-rounds", type=int, default=2)
    parser.add_argument("--gpu", help="nvidia-smi index or UUID to sample during the overlap check")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--output", help="write a JSON report")
    args = parser.parse_args()

    client = Client(args.base_url, args.model, args.timeout)
    runners = {
        "basic": lambda: check_basic(client),
        "reasoning_effort": lambda: check_reasoning_effort(client),
        "cutoff": lambda: check_cutoff(client),
        "tools": lambda: check_tools(client),
        "tool_replay": lambda: check_tool_replay(client),
        "tools_stream": lambda: check_tools_stream(client),
        "tools_nested_stream": lambda: check_tools_nested_stream(client),
        "json_schema": lambda: check_json_schema(client),
        "vision": lambda: check_vision(client),
        "retrieval": lambda: check_retrieval(client, args.retrieval_words),
        "cache_history_edit": lambda: check_cache_history_edit(client),
        "concurrency": lambda: check_concurrency(client, args.concurrent_words, args.streams),
        "overlap": lambda: check_overlap(client, args.retrieval_words, args.concurrent_words, args.gpu),
        "speed": lambda: check_speed(client, args.speed_rounds),
    }
    report = {"base_url": args.base_url, "model": args.model,
              "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": {}}
    failed = False
    for name in args.checks:
        try:
            result = {"passed": True, **runners[name]()}
        except Exception as error:
            result, failed = {"passed": False, "error": repr(error)[:1000]}, True
        report["checks"][name] = result
        print(f"{'PASS' if result['passed'] else 'FAIL'} {name}: {json.dumps(result)[:300]}", flush=True)
    if args.output:
        with open(args.output, "w") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
