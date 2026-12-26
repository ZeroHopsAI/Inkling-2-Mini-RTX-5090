#!/usr/bin/env python3
"""Functional smoke checks for an OpenAI-compatible Inkling 2 Mini endpoint.

Standard library only. Prompts are synthetic, model-generated tool calls are
never executed, and only short answers are kept in the report.
"""
import argparse
import base64
import json
import math
import random
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Union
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


def parse_json(data, label):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            assert key not in result, f"{label}: duplicate JSON key {key!r}"
            result[key] = value
        return result

    try:
        return json.loads(data, object_pairs_hook=unique_keys)
    except (ValueError, TypeError) as error:
        raise AssertionError(f"{label}: invalid JSON: {error}") from error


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
                data = parse_json(response.read(), "chat response")
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"HTTP {error.code}: {error.read().decode()[:500]}") from None
        data["_seconds"] = time.monotonic() - started
        return data

    def stream(self, *, on_delta=None, **body):
        body.update(stream=True, stream_options={"include_usage": True})
        started = time.monotonic()
        first_event = first = last_generated = first_visible = finish_reason = None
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
                data = parse_json(payload, "stream event")
                if data.get("error"):
                    raise RuntimeError("server reported a streaming error")
                usage = data.get("usage") or usage
                metrics = data.get("metrics") or metrics
                choices = data.get("choices", [])
                assert isinstance(choices, list) and len(choices) <= 1, "expected at most one streamed choice"
                for choice in choices:
                    assert finish_reason is None, "received a choice after finish_reason"
                    index = choice.get("index")
                    assert type(index) is int and index == 0, f"unexpected streamed choice index: {index!r}"
                    delta = choice.get("delta", {})
                    if any(delta.get(key) for key in ("content", "reasoning", "reasoning_content", "tool_calls")):
                        if first is None:
                            first = received
                        last_generated = received
                    if first_visible is None and (delta.get("content") or "").strip():
                        first_visible = received
                    if on_delta is not None:
                        on_delta(delta)
                    finish_reason = choice.get("finish_reason")
                    if delta.get("tool_calls"):
                        choice["_received"] = received
                    chunks.append(choice)
            else:
                raise RuntimeError("stream ended without [DONE]")
        return {"chunks": chunks, "usage": usage, "metrics": metrics, "started": started,
                "first_event": first_event, "first": first, "last_generated": last_generated,
                "first_visible": first_visible,
                "finish_reason": finish_reason, "finished": time.monotonic()}


def require_finish(actual, expected):
    allowed = expected if isinstance(expected, tuple) else (expected,)
    assert actual in allowed, f"expected finish_reason={expected!r}, got {actual!r}"


def message(data, finish: Union[str, tuple[str, ...]] = "stop"):
    choices = data["choices"]
    assert len(choices) == 1, f"expected one choice, got {len(choices)}"
    choice = choices[0]
    index = choice.get("index", 0)
    assert type(index) is int and index == 0, f"unexpected choice index: {index!r}"
    require_finish(choice.get("finish_reason"), finish)
    return choice["message"]


def reasoning(msg):
    return msg.get("reasoning") or msg.get("reasoning_content") or ""


def visible_answer(msg, expected):
    actual = (msg.get("content") or "").strip()
    assert actual == expected, f"expected visible answer {expected!r}, got {actual[:120]!r}"
    return actual


def token_count(usage, field, minimum, maximum=None):
    value = (usage or {}).get(field)
    assert type(value) is int and value >= minimum and (maximum is None or value <= maximum), (
        f"invalid {field.replace('_', ' ')}: {value!r}")
    return value


def cached_tokens(usage, *, required=False):
    details = usage.get("prompt_tokens_details") or {}
    if not required and "cached_tokens" not in details:
        return None
    cached = details.get("cached_tokens")
    prompt = token_count(usage, "prompt_tokens", 1)
    assert type(cached) is int and 0 <= cached <= prompt, f"invalid cache hit (cached tokens): {cached!r}"
    return cached


def require_reuse(cached, prompt):
    assert cached is not None and 10 * cached >= 9 * prompt, "expected a cache hit covering at least 90% of the prompt"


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
    sentences, count, needle_at = [], 0, max(1, int(words * 0.6))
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
    cap = 3000
    for effort in ("none", "low", "high"):
        data = client.chat(messages=[{"role": "user", "content": "How many r letters are in strawberry? Reply with only the digit."}],
                           max_tokens=cap, reasoning_effort=effort)
        visible_answer(message(data), "3")
        usage = data["usage"]
        results[effort] = {"prompt_tokens": token_count(usage, "prompt_tokens", 1),
                           "completion_tokens": token_count(usage, "completion_tokens", 1, cap)}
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
        tokens = token_count(response.get("usage"), "completion_tokens", cap, cap)
        results[mode] = {"finish_reason": "length", "completion_tokens": tokens}
    return results


def tool_arguments(function, name, expected):
    assert isinstance(function, dict), "expected a tool function object"
    assert function.get("name") == name, f"unexpected tool name: {function.get('name')!r}"
    raw = function.get("arguments")
    assert isinstance(raw, str), "expected tool arguments as a JSON string"
    arguments = parse_json(raw, "tool arguments")
    # Python equality alone treats booleans as integers and 1.0 as 1.
    assert json.dumps(arguments, sort_keys=True) == json.dumps(expected, sort_keys=True), (
        f"expected tool arguments {expected!r}, got {repr(arguments)[:200]}")
    return arguments


def tool_identity(call):
    assert isinstance(call, dict), "expected a tool call object"
    call_id = call.get("id")
    assert isinstance(call_id, str) and call_id.strip(), "missing or invalid tool call id"
    assert call.get("type") == "function", "missing or invalid tool call type"
    return call_id


def weather_call(msg, city, unit):
    calls = msg.get("tool_calls")
    assert isinstance(calls, list) and len(calls) == 1, "expected one weather tool call"
    call = calls[0]
    tool_identity(call)
    return call, tool_arguments(call.get("function"), "get_weather", {"city": city, "unit": unit})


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


def replay_sequence(client, seed=55, *, immediate=False, prefix_cache=True, choice="auto", effort="low"):
    """Keep the original prompt stable and use a private cache namespace per sequence."""
    prompt = ("Review these records.\n" + haystack(4800, seed, "AMS-024-K")
              + "\nCall get_weather for Oslo with unit c, exactly once.")
    cap = 4096
    body = dict(messages=[{"role": "user", "content": prompt}], tools=[WEATHER_TOOL],
                temperature=0, reasoning_effort=effort, max_tokens=cap, cache_salt=uuid.uuid4().hex)
    named = {"type": "function", "function": {"name": "get_weather"}}
    middle = [] if immediate else [("required", "required"), ("named", "named")]
    results = {}
    initial = b""
    for label, policy in [("cold", choice), *middle, ("replay", choice)]:
        turn = results[label] = {}
        try:
            data = client.chat(**body, tool_choice=named if policy == "named" else policy)
            usage = data["usage"]
            choice_data = data["choices"][0]
            status = choice_data["finish_reason"]
            turn["finish_reason"] = status if status in (
                "tool_calls", "stop", "length", "content_filter", "function_call", None) else "unknown"
            # The pinned 4,800-word histories are about 7,900 tokens. A short hit is not a long replay.
            turn["prompt_tokens"] = token_count(usage, "prompt_tokens", 7000)
            turn["completion_tokens"] = token_count(usage, "completion_tokens", 1, cap)
            cached = turn["cached_tokens"] = cached_tokens(usage, required=label in ("cold", "replay") or not prefix_cache)
            # Keep the byte offset where reasoning diverged, even on a cutoff, without saving text.
            trace = reasoning(choice_data["message"]).encode()
            turn["reasoning_bytes"] = len(trace)
            if label == "cold":
                initial = trace
            elif label == "replay":
                turn["common_reasoning_bytes"] = next(
                    (i for i, (a, b) in enumerate(zip(initial, trace)) if a != b),
                    min(len(initial), len(trace)))
            finish = ("tool_calls", "stop") if policy == "named" else "tool_calls"
            require_finish(turn["finish_reason"], finish)
            try:
                weather_call(message(data, finish), "Oslo", "c")
            except AssertionError:
                raise AssertionError("expected exactly one valid Oslo weather tool call") from None
            if label == "cold" or not prefix_cache:
                assert cached == 0, "expected an uncached request"
            if label == "replay":
                assert turn["prompt_tokens"] == results["cold"]["prompt_tokens"], "replay prompt token count changed"
                if prefix_cache:
                    require_reuse(cached, turn["prompt_tokens"])
        except Exception as error:
            turn["error"] = str(error) if isinstance(error, AssertionError) else type(error).__name__
            break
    return results


def check_tool_replay(client):
    def verified(seed, immediate):
        turns = replay_sequence(client, seed, immediate=immediate)
        for label, turn in turns.items():
            assert "error" not in turn, f"history {seed} {label}: {turn}"
        return turns

    # Seed 55 catches a cached cutoff at 2,048 prefill. Seed 56 also caught a cold
    # cutoff with native MXFP8 on SM120 when the entire first sequence passed.
    return {**verified(55, False), "second_history": verified(56, True)}


def streamed_tool_arguments(result, name, expected):
    require_finish(result["finish_reason"], "tool_calls")
    call_id = None
    complete = None
    function = {"name": "", "arguments": ""}
    for choice in result["chunks"]:
        calls = choice.get("delta", {}).get("tool_calls")
        if calls is None or calls == []:
            continue
        assert isinstance(calls, list) and len(calls) == 1, "expected one tool call per tool delta"
        call = calls[0]
        assert isinstance(call, dict), "expected a tool call object"
        index = call.get("index")
        assert type(index) is int and index == 0, f"unexpected streamed tool call index: {index!r}"
        if call_id is None:
            call_id = tool_identity(call)
        else:
            assert call.get("id") in (None, call_id), "streamed tool call id changed"
            assert call.get("type") in (None, "function"), "streamed tool call type changed"
        fragment = call.get("function")
        if fragment is None:
            continue
        assert isinstance(fragment, dict), "expected a tool function object"
        for key in function:
            value = fragment.get(key)
            if value is not None:
                assert isinstance(value, str), f"invalid streamed tool {key}"
                function[key] += value
                # The last non-space fragment completes a validated JSON object.
                if value.strip():
                    complete = choice["_received"]
    assert call_id is not None, "expected one streamed tool call"
    arguments = tool_arguments(function, name, expected)
    return {"arguments": arguments, "complete_call_seconds": round(complete - result["started"], 3),
            "total_seconds": round(result["finished"] - result["started"], 3)}


def check_tools_stream(client):
    result = client.stream(messages=[{"role": "user", "content": "Call get_weather for Oslo with unit 'c'."}],
                           tools=[WEATHER_TOOL], max_tokens=2048)
    assert result["metrics"], "missing streamed metrics"
    return streamed_tool_arguments(result, "get_weather", {"city": "Oslo", "unit": "c"})


def check_tools_nested_stream(client):
    expected = {"count": 3, "enabled": True, "target": {"label": "delta"}}
    prompt = ("Call record_probe exactly once with the following arguments in this order: "
              + json.dumps(expected) + ". Do not answer with text.")
    result = client.stream(messages=[{"role": "user", "content": prompt}], tools=[NESTED_TOOL],
                           temperature=0, max_tokens=2048)
    assert result["first_visible"] is None, "unexpected visible text in nested tool stream"
    report = streamed_tool_arguments(result, "record_probe", expected)
    arguments = report["arguments"]
    # Property order is part of this probe, not a general JSON constraint.
    assert list(arguments) == list(expected), f"unexpected tool argument order: {list(arguments)}"
    return report


def check_json_schema(client):
    schema = {"type": "object", "additionalProperties": False, "required": ["city", "country", "population_millions"],
              "properties": {"city": {"type": "string"}, "country": {"type": "string"},
                             "population_millions": {"type": "number"}}}
    data = client.chat(messages=[{"role": "user", "content": "Encode this sample record as JSON: city Tokyo, country Japan, population_millions 14."}],
                       response_format={"type": "json_schema", "json_schema": {"name": "city", "schema": schema, "strict": True}},
                       max_tokens=2048)
    parsed = parse_json(message(data)["content"], "structured answer")
    expected = {"city": "Tokyo", "country": "Japan", "population_millions": 14}
    assert parsed == expected, f"expected structured answer {expected!r}, got {repr(parsed)[:200]}"
    return {"parsed": parsed}


def vision_messages():
    return [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": quadrant_png()}},
        {"type": "text", "text": "Name the colors of the top-left, top-right, bottom-left and bottom-right quadrants, in that order. Reply with only lowercase color words separated by a comma and space."},
    ]}]


def check_vision(client, messages=None):
    data = client.chat(messages=messages or vision_messages(), max_tokens=2048)
    return {"answer": visible_answer(message(data), "red, green, blue, yellow")}


def retrieval_prompt(words, seed, code):
    return haystack(words, seed, code) + "\n\nWhat is the vault access code mentioned in the records? Reply with the code only."


def retrieval_job(client, words, seed, code, max_tokens):
    prompt = retrieval_prompt(words, seed, code)
    salt = uuid.uuid4().hex

    def run():
        data = client.chat(messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens,
                           reasoning_effort="low", cache_salt=salt)
        answer = visible_answer(message(data), code)
        cached = cached_tokens(data["usage"], required=True)
        assert cached == 0, "expected an uncached retrieval"
        # The default 250K and 32K probes must exercise those context lengths.
        minimum = {149000: 250000, 19000: 30000}.get(words, 1)
        tokens = token_count(data["usage"], "prompt_tokens", minimum)
        return {"prompt_tokens": tokens, "cached_tokens": cached,
                "seconds": round(data["_seconds"], 1), "found": True, "answer": answer[:40]}

    return run


def check_retrieval(client, words):
    return retrieval_job(client, words, 1, "QX-4471-ZETA", 2048)()


def check_cache_history_edit(client):
    original, edited = "EDIT-3487-ALPHA", "EDIT-7914-OMEGA"
    records = haystack(1600, 27, original)
    tail = [{"role": "assistant", "content": "I have read the records."},
            {"role": "user", "content": "What is the vault access code in the records? Reply with only the exact code."}]
    variants = {original: records, edited: records.replace(original, edited, 1)}
    salt = uuid.uuid4().hex
    results = {}
    for label, code in (("baseline", original), ("repeat", original), ("edit", edited),
                        ("edit_repeat", edited), ("restore", original)):
        history = [{"role": "user", "content": "Read these records for a later question.\n\n" + variants[code]}, *tail]
        data = client.chat(messages=history, max_tokens=1024, reasoning_effort="low", temperature=0, cache_salt=salt)
        answer = visible_answer(message(data), code)
        usage = data["usage"]
        tokens = token_count(usage, "prompt_tokens", 2000)
        cached = cached_tokens(usage, required=True)
        # Editing mid-turn may invalidate all retained local-state checkpoints.
        # Exact replays must still hit, and every answer must match its history.
        if label == "baseline":
            assert cached == 0, "expected an uncached history"
        elif label != "edit":
            reference = "edit" if label == "edit_repeat" else "baseline"
            assert tokens == results[reference]["prompt_tokens"], f"{label}: prompt token count changed"
            require_reuse(cached, tokens)
        results[label] = {"answer": answer, "cached_tokens": cached, "prompt_tokens": tokens}
    return results


def run_parallel(jobs):
    results, errors = {}, {}
    barrier = threading.Barrier(len(jobs))

    def run(name, job):
        try:
            barrier.wait(timeout=10)
            begin = time.monotonic()
            result = job()
            results[name] = {**result, "start_seconds": round(begin - started, 6),
                             "end_seconds": round(time.monotonic() - started, 6)}
        except Exception as error:
            errors[name] = repr(error)

    threads = [threading.Thread(target=run, args=item) for item in jobs.items()]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
    overlap = min(r["end_seconds"] for r in results.values()) - max(r["start_seconds"] for r in results.values())
    assert len(jobs) == 1 or overlap > 0, "client requests did not overlap"
    return results, {"wall_seconds": round(time.monotonic() - started, 3),
                     "client_overlap_seconds": round(max(0, overlap), 6)}


class VramSampler:
    def __init__(self, gpu):
        self.gpu, self.peak = gpu, None
        self.samples = self.errors = 0
        self.stop = threading.Event()
        self.available = gpu is not None and shutil.which("nvidia-smi") is not None
        if gpu is not None and not self.available:
            self.errors = 1

    def __enter__(self):
        if self.available:
            self.thread = threading.Thread(target=self._loop)
            self.thread.start()
        return self

    def _loop(self):
        while not self.stop.is_set():
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "-i", self.gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, text=True, timeout=3).strip()
                if not output.isdigit():
                    raise ValueError("invalid memory reading")
                self.peak = max(self.peak or 0, int(output))
                self.samples += 1
            except (subprocess.SubprocessError, OSError, ValueError):
                self.errors += 1
            self.stop.wait(0.5)

    def __exit__(self, *exc):
        self.stop.set()
        if self.available:
            self.thread.join()


def check_concurrency(client, words, streams):
    assert type(streams) is int and streams > 0, "expected at least one stream"
    jobs = {f"stream{i}": retrieval_job(client, words, 10 + i, f"CODE-{i}{7 * i + 3}-K", 1024) for i in range(streams)}
    results, timing = run_parallel(jobs)
    return {**timing, "streams": results}


def check_overlap(client, long_words, short_words, gpu):
    image = vision_messages()
    jobs = {"long": retrieval_job(client, long_words, 2, "LONG-9182-K", 1024),
            "short": retrieval_job(client, short_words, 3, "SHORT-5521-K", 1024),
            "vision": lambda: check_vision(client, image)}
    with VramSampler(gpu) as sampler:
        results, timing = run_parallel(jobs)
    return {**timing, "peak_vram_mib": sampler.peak, "vram_samples": sampler.samples,
            "vram_sample_errors": sampler.errors, **results}


def check_speed(client, rounds):
    assert type(rounds) is int and rounds > 0, "expected at least one speed round"
    prompts = ["Write a long, detailed technical essay about how B-trees handle insertion and deletion.",
               "Implement a complete Python LRU cache class with docstrings, type hints and tests."]
    cap = 1024
    samples = []
    for _ in range(rounds):
        for prompt in prompts:
            result = client.stream(messages=[{"role": "user", "content": prompt}], max_tokens=cap, reasoning_effort="low")
            finish = result["finish_reason"]
            assert finish in ("stop", "length"), f"unexpected finish_reason: {finish!r}"
            assert result["first_visible"] is not None, "no visible output"
            usage = result["usage"]
            tokens = token_count(usage, "completion_tokens", 1, cap)
            metrics = result["metrics"]
            spec = (metrics or {}).get("speculative_decoding") or {}
            elapsed = result["last_generated"] - result["first"]
            started = result["started"]
            samples.append({"completion_tokens": tokens,
                            "cached_tokens": cached_tokens(usage), "finish_reason": finish,
                            "first_event_seconds": round(result["first_event"] - started, 3),
                            "ttft_seconds": round(result["first"] - started, 3),
                            "first_visible_seconds": round(result["first_visible"] - started, 3),
                            "generation_seconds": round(elapsed, 3),
                            "total_seconds": round(result["finished"] - started, 3),
                            # The client estimate assumes one token in the first chunk.
                            "decode_tokens_per_second": round((tokens - 1) / elapsed, 1) if elapsed > 0 else None,
                            "server_metrics": metrics,
                            "mean_acceptance_length": spec.get("mean_acceptance_length")})
    return {"samples": samples}


CHECKS = ["basic", "reasoning_effort", "cutoff", "tools", "tool_replay", "tools_stream", "tools_nested_stream",
          "json_schema", "vision", "retrieval", "cache_history_edit", "concurrency", "overlap", "speed"]


def main():
    if not __debug__:
        sys.exit("smoke.py requires assertions; run Python without -O or PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8031/v1")
    parser.add_argument("--model", default="inkling-2-mini")
    parser.add_argument("--checks", nargs="+", choices=CHECKS, default=CHECKS, help="Select checks (default: all)")
    parser.add_argument("--retrieval-words", type=int, default=149000,
                        help="about 250K tokens with the Inkling tokenizer")
    parser.add_argument("--concurrent-words", type=int, default=19000, help="about 32K tokens per stream")
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--speed-rounds", type=int, default=2)
    parser.add_argument("--gpu", help="nvidia-smi index or UUID to sample during the overlap check")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--output", help="write a JSON report")
    args = parser.parse_args()
    for option in ("retrieval_words", "concurrent_words", "streams", "speed_rounds"):
        if getattr(args, option) <= 0:
            parser.error(f"--{option.replace('_', '-')} must be a positive integer")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")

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
