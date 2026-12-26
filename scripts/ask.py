#!/usr/bin/env python3
"""Stream a single low-effort answer. Never invoke tools or print reasoning."""
import argparse
import sys

if __package__:
    from . import smoke
else:
    import smoke


def answer(client, prompt):
    def write(delta):
        if delta.get("tool_calls") or delta.get("function_call"):
            raise RuntimeError("Unexpected tool call. No tool was executed.")
        if delta.get("content"):
            print(delta["content"], end="", flush=True)

    result = client.stream(messages=[{"role": "user", "content": prompt}], on_delta=write,
                           reasoning_effort="low", max_tokens=4096, temperature=0)
    if result["finish_reason"] != "stop" or result["first_visible"] is None:
        raise RuntimeError(f"Incomplete answer (finish_reason={result['finish_reason']!r})")
    print()


def main():
    if not __debug__:
        sys.exit("Run without -O or PYTHONOPTIMIZE to enable stream validation.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8031/v1")
    parser.add_argument("--model", default="inkling-2-mini")
    parser.add_argument("prompt")
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("Provide a nonempty prompt.")
    try:
        answer(smoke.Client(args.base_url, args.model, 900), args.prompt)
    except (AssertionError, OSError, RuntimeError, ValueError) as error:
        sys.exit(f"\n{error}")


if __name__ == "__main__":
    main()
