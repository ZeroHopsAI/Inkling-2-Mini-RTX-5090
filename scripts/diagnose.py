#!/usr/bin/env python3
"""Measure reasoning effort, long-history tool replay or first-use prefill stalls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import uuid

if __package__:
    from . import smoke
else:
    import smoke


TASKS = (
    ("invoice", "A team buys 37 boxes at $18 each. A discount of $36 applies to the whole order. "
                "Add 10% tax after the discount. Reply with the final cost in dollars as digits only.", "693"),
    ("python", "What does this Python expression evaluate to? Give just the integer.\n"
               "sum(i * i for i in range(1, 21) if i % 3 == 0)", "819"),
    ("schedule", "A job starts Monday at 22:45 UTC. It runs for 27 hours and 50 minutes. "
                 "Reply only with the end day and UTC time in the format Friday 17:05.", "Wednesday 02:35"),
    ("ordering", "Sort these version numbers by numeric major, minor and patch in ascending order. "
                 "2.10.0, 2.9.9, 2.10.1, 2.9.11. Reply with only the second version.", "2.9.11"),
    ("records", "Return only the ID of the latest successful run, using the UTC times below.\n"
                "08:40 run-C failed\n08:19 run-D passed\n08:23 run-B passed\n08:02 run-A passed", "run-B"),
)
CAP = 4096
HISTORY_SEEDS = (55, 56, 57, 100, 101, 102, 103, 104)
SHAPES = (128, 129, 160, 197, 245, 286, 340, 384, 385, 421, 493, 563, 632, 705, 768, 769, 823, 901, 980, 1024)
PREFILL_MIN_TOKENS = {2400: 3500, 19000: 30000}
PREFILL_CAP = 1024


def uncached_chat(client, prompt, max_tokens):
    return client.chat(messages=[{"role": "user", "content": prompt}], temperature=0,
                       reasoning_effort="low", max_tokens=max_tokens, cache_salt=uuid.uuid4().hex)


def positive_timing(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def effort_trials(client):
    for index, (task, prompt, answer) in enumerate(TASKS):
        for effort in (("low", "high") if index % 2 == 0 else ("high", "low")):
            row = {"task": task, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                   "effort": effort, "temperature": 0, "max_tokens": CAP, "passed": False}
            try:
                result = client.stream(messages=[{"role": "user", "content": prompt}], temperature=0,
                                       max_tokens=CAP, reasoning_effort=effort, cache_salt=uuid.uuid4().hex)
                usage = result["usage"]
                output = "".join(c["delta"].get("content") or "" for c in result["chunks"])
                row.update(finish_reason=result["finish_reason"], correct=output.strip() == answer,
                           prompt_tokens=smoke.token_count(usage, "prompt_tokens", 1),
                           cached_tokens=smoke.cached_tokens(usage, required=True),
                           completion_tokens=smoke.token_count(usage, "completion_tokens", 1, CAP))
                for field in ("first_event", "first", "first_visible", "finished"):
                    stamp = result[field]
                    row[field + "_seconds"] = None if stamp is None else round(stamp - result["started"], 4)
                row["passed"] = (row["correct"] and result["finish_reason"] == "stop"
                                 and row["cached_tokens"] == 0 and result["first_visible"] is not None
                                 and not any(c["delta"].get("tool_calls") for c in result["chunks"]))
            except Exception as error:
                row["error"] = type(error).__name__
            yield row


def _replay_trials(client, seeds, immediates, *, prefix_cache, choice=None, effort="low"):
    for seed in seeds:
        for immediate in immediates:
            row = {"history_seed": seed, "immediate": immediate, "expect_prefix_cache": prefix_cache,
                   "effort": effort, "temperature": 0, "max_tokens": CAP, "passed": False}
            if choice is not None:
                row["choice"] = choice
            try:
                turns = smoke.replay_sequence(client, seed, immediate=immediate, prefix_cache=prefix_cache,
                                              choice=choice or "auto", effort=effort)
                row.update(turns=turns, passed=all("error" not in turn for turn in turns.values()))
            except Exception as error:
                row["error"] = type(error).__name__
            yield row


def replay_trials(client, *, prefix_cache=True):
    yield from _replay_trials(client, (55, 56, 57), (True, False), prefix_cache=prefix_cache)


def history_trials(client, *, choice="auto", effort="low", prefix_cache=True, seeds=HISTORY_SEEDS):
    yield from _replay_trials(client, seeds, (True,), prefix_cache=prefix_cache, choice=choice, effort=effort)


def shape_trials(client):
    """Measure two identical sweeps. Use new cache salts even on the second pass."""
    def request(repeats):
        prompt = "Reply with OK." + " x" * repeats
        data = uncached_chat(client, prompt, 1)
        usage = data["usage"]
        row = {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
               "prompt_tokens": smoke.token_count(usage, "prompt_tokens", 1),
               "cached_tokens": smoke.cached_tokens(usage, required=True),
               "completion_tokens": smoke.token_count(usage, "completion_tokens", 1, 1),
               "finish_reason": data["choices"][0]["finish_reason"], "seconds": data["_seconds"],
               "ttft_ms": data["metrics"]["time_to_first_token_ms"]}
        row["passed"] = (len(data["choices"]) == 1 and row["cached_tokens"] == 0 and row["finish_reason"] == "length"
                         and all(positive_timing(v) for v in (row["ttft_ms"], row["seconds"])))
        return row

    try:
        calibration = request(32)
    except Exception as error:
        yield {"sweep": 0, "passed": False, "error": type(error).__name__}
        return
    overhead = calibration["prompt_tokens"] - 32
    calibration["passed"] &= 0 < overhead < min(SHAPES)
    yield {"sweep": 0, **calibration}
    if not calibration["passed"]:
        return
    for sweep in (1, 2):
        for size in SHAPES:
            row: dict = {"sweep": sweep, "target_tokens": size}
            try:
                row.update(request(size - overhead))
                row["passed"] &= row["prompt_tokens"] == size
            except Exception as error:
                row.update(passed=False, error=type(error).__name__)
            yield row


def shape_summary(rows):
    """Keep calibration and incomplete or invalid pairs out of the comparison."""
    if not rows or rows[0]["sweep"] != 0 or not all(row["passed"] for row in rows):
        return []
    summary = []
    for sweep in (1, 2):
        samples = [row for row in rows if row["sweep"] == sweep]
        if tuple(row["target_tokens"] for row in samples) != SHAPES:
            return []
        timings = sorted(row["ttft_ms"] for row in samples)
        summary.append({"sweep": sweep, "seconds": round(sum(row["seconds"] for row in samples), 3),
                        "p95_ttft_ms": round(timings[math.ceil(0.95 * len(timings)) - 1], 3)})
    return summary


def prefill_trials(client):
    """Run the two warm-ups followed by five alternating pairs of scored retrievals."""
    sizes = tuple(PREFILL_MIN_TOKENS)
    for seed in (444, *range(500, 505)):
        for words in (sizes if seed % 2 == 0 else sizes[::-1]):
            row = {"seed": seed, "words": words, "warmup": seed == 444, "prompt_sha256": None,
                   "effort": "low", "temperature": 0, "max_tokens": PREFILL_CAP, "prompt_tokens": None,
                   "completion_tokens": None, "cached_tokens": None, "finish_reason": None,
                   "seconds": None, "ttft_ms": None, "passed": False}
            try:
                answer = f"LINK-{seed}-RSS"
                prompt = smoke.retrieval_prompt(words, seed, answer)
                row["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
                data = uncached_chat(client, prompt, PREFILL_CAP)
                seconds = data.get("_seconds")
                ttft_ms = (data.get("metrics") or {}).get("time_to_first_token_ms")
                row["seconds"] = seconds if positive_timing(seconds) else None
                row["ttft_ms"] = ttft_ms if positive_timing(ttft_ms) else None
                choices = data["choices"]
                finish = choices[0].get("finish_reason") if choices else None
                if finish in ("stop", "length", "tool_calls", "content_filter", "function_call"):
                    row["finish_reason"] = finish
                usage = data["usage"]
                row["prompt_tokens"] = smoke.token_count(usage, "prompt_tokens", 1)
                row["completion_tokens"] = smoke.token_count(usage, "completion_tokens", 1, PREFILL_CAP)
                row["cached_tokens"] = smoke.cached_tokens(usage, required=True)
                smoke.visible_answer(smoke.message(data), answer)
                row["passed"] = (row["prompt_tokens"] >= PREFILL_MIN_TOKENS[words]
                                 and row["cached_tokens"] == 0 and row["seconds"] is not None
                                 and row["ttft_ms"] is not None)
            except Exception as error:
                row["error"] = type(error).__name__
            yield row


def main():
    if not __debug__:
        sys.exit("Run without -O or PYTHONOPTIMIZE to enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=("effort", "replay", "history", "shapes", "prefill"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8031/v1")
    parser.add_argument("--model", default="inkling-2-mini")
    parser.add_argument("--expect-no-cache", action="store_true",
                        help="Require zero cache hits on a server launched with prefix caching disabled")
    parser.add_argument("--choice", choices=("auto", "required", "named"), help="History tool choice (default: auto)")
    parser.add_argument("--effort", choices=("none", "minimal", "low"), help="History reasoning effort (default: low)")
    parser.add_argument("--seeds", nargs="+", type=int, help="Override the eight history seeds, in request order")
    parser.add_argument("--output", type=Path, help="Save per-trial results as JSON")
    args = parser.parse_args()
    if args.expect_no_cache and args.probe not in ("replay", "history"):
        parser.error("--expect-no-cache applies only to replay and history")
    if args.probe != "history" and (args.choice or args.effort or args.seeds):
        parser.error("--choice, --effort and --seeds apply only to history")
    if args.seeds and (min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)):
        parser.error("--seeds requires distinct nonnegative integers")
    client = smoke.Client(args.base_url, args.model, 900)
    if args.probe == "replay":
        trials = replay_trials(client, prefix_cache=not args.expect_no_cache)
    elif args.probe == "history":
        trials = history_trials(client, choice=args.choice or "auto", effort=args.effort or "low",
                                prefix_cache=not args.expect_no_cache, seeds=args.seeds or HISTORY_SEEDS)
    elif args.probe == "shapes":
        trials = shape_trials(client)
    elif args.probe == "prefill":
        trials = prefill_trials(client)
    else:
        trials = effort_trials(client)
    rows = []
    for row in trials:
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {"model": args.model, "probe": args.probe, "trials": rows}
    if args.probe == "shapes":
        report["sweeps"] = shape_summary(rows)
        for sweep in report["sweeps"]:
            print(f"Sweep {sweep['sweep']} took {sweep['seconds']:.3f} s, "
                  f"p95 TTFT {sweep['p95_ttft_ms']:.3f} ms", file=sys.stderr)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
