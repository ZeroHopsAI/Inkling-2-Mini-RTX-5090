# Validation

The [smoke suite](../scripts/smoke.py) and [diagnostic probes](../scripts/diagnose.py)
use the standalone API at `http://127.0.0.1:8031/v1` by default. Both use
synthetic prompts, run with Python assertions enabled and leave application
tool execution to the caller. Use `--base-url` and `--model` for a different
endpoint or model ID.

## Smoke checks

Run the [offline unit suite and live smoke suite](../README.md#validation)
from the repository root. Set `GPU_UUID` from `nvidia-smi -L` to sample VRAM
during the overlap check. The smoke harness uses the Python standard library.
PyYAML enables the optional YAML fixture test in the offline suite.

| Check | What passes |
| --- | --- |
| `basic` | Exact arithmetic and geography answer, reasoning field and per-request metrics |
| `reasoning_effort` | Correct answer at `none`, `low` and `high`, with evidence that the effort reached the template |
| `cutoff` | Both streaming and non-streaming requests report a length stop at one generated token |
| `tools` | Exact automatic, required and named calls, plus a correct answer using a synthetic tool result |
| `tool_replay` | Two uncached histories make the exact call again when replayed, with at least 90% prompt reuse |
| `tools_stream` | Complete streamed call with correct arguments and per-request metrics |
| `tools_nested_stream` | Complete streamed call with expected nested arguments, types and order |
| `json_schema` | Strict schema response with the expected record values |
| `vision` | Exact color and position for four quadrants of a base64 PNG |
| `retrieval` | Exact lookup from at least 250,000 prompt tokens with no cache hits |
| `cache_history_edit` | Correct answer for each history version, including after edit and restore, and at least 90% reuse on repeats |
| `concurrency` | Four overlapping uncached lookups, each at least 30,000 prompt tokens, with all codes correct |
| `overlap` | One long lookup, one short lookup and one image request overlap, with optional VRAM sampling |
| `speed` | Streamed prose and code produce visible output within the 1,024-token generation cap |

The release replay starts with an uncached automatic call, tests required and
named calls, then repeats the original automatic request. A second history
tests an uncached request and its immediate repeat. Each turn must return one
complete call with the expected function and arguments. A cutoff, missing
call or invalid payload fails the check. The pinned Rust frontend can report
`finish_reason: "stop"` for a forced named call.

At 2,048 prefill tokens, the original 7,879-token history passed cold and
failed [all five cached replays](../validation/2026-12-22/README.md#long-history-tool-replay).
The [expanded replay test](../validation/2026-12-26/README.md#prefill-and-tool-replay)
passed 9/11 sequences at 1,024 and 5/11 at 2,048. Disabling prefix caching
or DSpark at 2,048 cleared only some failures. At 1,024, automatic selection
with `reasoning_effort: "none"` passed all ten new single-tool histories
cold and on repeat, compared with six at low effort.
[Tool choice results](../validation/2026-12-26/README.md#tool-choice-and-effort)

## Diagnostic probes

Use an isolated test server for performance comparisons and retain compiler
caches across ordinary restarts. Use a separate volume for each runtime.

```bash
python3 scripts/smoke.py --checks tool_replay
python3 scripts/diagnose.py replay --output "$HOME/inkling-replay.json"
python3 scripts/diagnose.py history --choice auto --effort low --output "$HOME/inkling-history.json"
python3 scripts/diagnose.py history --choice auto --effort none --seeds {200..209}
python3 scripts/diagnose.py effort --output "$HOME/inkling-effort.json"
python3 scripts/diagnose.py shapes --output "$HOME/inkling-shapes.json"
python3 scripts/diagnose.py prefill --output "$HOME/inkling-prefill.json"
```

- **`replay`** tests immediate and policy-changing repeats across three
  histories, with a fresh salt per sequence. The report keeps reasoning byte
  counts and common prefix lengths.
- **`history`** runs eight cold and immediately repeated histories by default,
  including two known failures on v2 and v3. It exits nonzero on any failed
  sequence. Vary one of `--effort none|minimal|low` and
  `--choice auto|required|named` at a time. Force a tool only when the
  application requires one. Use `--seeds` with distinct nonnegative integers
  to select histories.
- **`effort`** pairs low and high effort on five short exact-answer tasks.
  Low effort produced visible text earlier in all 15 pairs across three
  launches, with every answer correct at both effort levels. The sample
  covers short answers. [Results](../validation/2026-12-26/README.md#short-answers)
- **`shapes`** calibrates the template, then sends the same 20 prompt sizes
  twice with one generated token and fresh salts. Use a fresh cache volume
  to measure first-use compilation. Compare summed client time and the
  nearest-rank p95 of server time to first token for each sweep.
- **`prefill`** scores exact retrieval at about 4K and 31K input tokens with
  one warmup per size and five measured pairs. Each request must report
  zero prefix hits. Record new input lengths separately from warmed repeats.

Use `--expect-no-cache` with `replay` or `history` only if prefix caching is
disabled on the server. It requires zero hits on all turns.

The [short-answer client](../scripts/ask.py) prints visible text and exits
nonzero on an empty answer, a tool call or a cutoff. It leaves tool calls
unexecuted. Discard partial text when the command fails.

## Reading reports

| Measurement | Definition |
| --- | --- |
| First SSE event | Time from request to the first data event, which may contain no output |
| First generated output | First event with reasoning, visible output or tool-call data |
| First visible text | First event with non-whitespace answer text |
| Complete tool call | Time to the last non-whitespace tool fragment of the assembled, validated call |
| End of response | Client time through stream completion |
| Smoke decode rate | Completion tokens minus one, divided by time from first to last generated event |
| Effective prefill | Prompt tokens divided by client wait for the first generated reasoning or answer text |
| Client overlap | Intersection of client request intervals |
| Peak VRAM | Highest sampled GPU memory usage during the overlap check, in MiB |

A stream chunk may contain several tokens, so the client rate is an estimate.
Capped speed samples measure throughput only. In the release benchmark, the
visible decode rate uses the retokenized answer and times from first visible
text to stream completion. Client overlap measures requests in flight. Review
the VRAM sample count and error count alongside the reported peak.

## Installation checks

`./install.sh --verify` reads and verifies the 14 pinned files, including
the tokenizer, configs and both weight files. It leaves the installation
marker untouched and works offline without Docker.

Stop the server before repairs. The regular installer serializes installs in
the same directory and checks available space. It clears the install marker
for a damaged snapshot and downloads only missing or corrupt files inside
the pinned image. It checks SHA-256 for LFS files and Git blob IDs for other
files, verifies all staged replacements before moving them into place, then
publishes `.installed-revision` atomically. Rerun the installer after an
interrupted repair. Startup checks the marker, config, index, weights and
image pin. The grouped build verifies the planner's source and result hashes.
The patched launcher checks the image labels and runs the inspected image ID.

## Background launcher lifecycle

Stop old background servers before upgrading. The launcher requires a
per-launch identity to verify ownership. A legacy PID alone is insufficient.

- `server-${PORT}.pid` records the Docker client PID, a launch identifier and
  the launch time. The launcher verifies the identifier on both the client
  and container. A pidfd pins the client process while cleanup uses the
  verified container ID, even if the client has already exited.
- `server-${PORT}-lock.pid` protects per-port state. Leave this lock file
  in place so concurrent invocations use the same lock.
- `server-${PORT}.log` holds the current startup log. The previous log is
  kept as `server-${PORT}.log.previous`.
- `./start.sh` checks the published address, health and served model ID. A
  matching repeat start reuses the running instance, and a matching orphan
  is cleaned up on the next start. Stop the instance before changing runtime
  settings. If Docker cannot confirm cleanup, resolve the error and retry
  `./stop.sh`.

For foreground operation, `serve.sh` execs the Docker client. Its PID becomes
the final component of `inkling-2-mini-${PORT}-${PID}`. The foreground stop
helper checks port and client PID labels, excludes background launches and
stops by immutable container ID. Set `DSPARK_TOKENS=0` on the next launch to
disable speculation. New request shapes can trigger compilation after
`/health` is ready.

See the dated [v3](../validation/2026-12-26/README.md),
[v2](../validation/2026-12-22/README.md) and
[v1](../validation/2026-11-21/README.md) reports for measured results.
