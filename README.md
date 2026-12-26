![Inkling 2 Mini: a pixel-art rabbit riding a GPU through neon rings](assets/banner.png)

# Inkling 2 Mini on a single RTX 5090

Serve [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
on one 32 GB RTX 5090 with a 262,144-token serving cap, DSpark speculative
decoding, tools, reasoning and image input.

The checkpoint uses its published NVFP4/MXFP8 weights. The serving cap
includes the prompt and generated tokens. Four requests share one KV pool.
The checkpoint itself supports up to 1,048,576 tokens.

**v3 is the default.** Its [grouped expert planner](#grouped-expert-planner)
reduced the first pass over 20 prompt sizes from **64.85 s to 19.42 s** on
an RTX 5090 with empty compiler caches. The repeat took about 1.4 s on both
versions. [All 14 gateway checks passed](validation/2026-12-26/README.md#gateway-validation)
with DSpark-7, FP8 target KV, BF16 draft KV and 1,024-token prefill chunks.

**Upgrading from v2?** Stop the previous server before updating, then run
`./install.sh` to build the v3 image and create its own compiler cache.
For llama-swap, set `INKLING_RUNTIME=v3` in the [model command](examples/llama-swap.yaml).
An explicit `v2` or `native` keeps [stock vLLM](#switching-runtimes).

**Keep the 1,024-token prefill budget for agents.** At 2,048, DSpark got a
7,879-token tool call right cold but failed [all five cached replays](validation/2026-12-22/README.md#long-history-tool-replay).
In the [expanded replay test](validation/2026-12-26/README.md#prefill-and-tool-replay),
1,024 passed 9/11 sequences and 2,048 passed 5/11. Disabling either caching
or DSpark fixed only some failures.
For simple, explicit tool requests with automatic selection, try
`reasoning_effort: "none"`. On [ten new histories](validation/2026-12-26/README.md#tool-choice-and-effort)
it completed all ten cold and repeated pairs, versus six at low effort.
This tests one tool. Validate the finish reason, function name, arguments
and permissions before executing a call. Discard incomplete calls.

## Requirements

- One NVIDIA GPU with at least 32 GB of VRAM and nothing else running on it.
  We tested v2 and v3 on an RTX 5090 (SM120) with driver 595.112.07.
- Docker with the NVIDIA Container Toolkit (`docker run --gpus` must work).
- Linux, Bash, Python 3.9+, `flock`, GNU coreutils and `nvidia-smi`. Background
  start/stop also require curl, Linux pidfd support and access to the client's
  `/proc` entry.
- About 20 GB for weights. Allow another 48 GiB for download and extraction
  of a missing Docker image. Check daemon storage separately when using
  remote Docker or a separate image store. The first install needs internet.

## Quick start

For llama-swap, run `./install.sh`, merge the [gateway entry](examples/llama-swap.yaml)
and send requests to the gateway (here `http://127.0.0.1:8000/v1`). Don't start
a separate copy on the same GPU. For a standalone host instead:

```bash
./install.sh  # verify the snapshot and build the grouped image
./start.sh    # serve on 127.0.0.1:8031 in the background
curl http://127.0.0.1:8031/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "Explain B-trees in two sentences."}],
  "max_tokens": 2048,
  "reasoning_effort": "low"
}'
./stop.sh
```

`./serve.sh` runs the same server in the foreground, for supervisors such as
llama-swap or systemd. The weights go to `~/models/thinkingmachines/Inkling-2-Mini`
unless `MODEL_DIR` is set; set `HF_TOKEN` if your Hugging Face access needs it.

Run `./install.sh --verify` to check all 14 pinned files offline, including
the tokenizer, configs and both weight files. This command checks file contents
without changing the installation marker or invoking Docker.

Stop the server before repairs. `./install.sh` serializes installs to the same
directory, checks storage, downloads missing or corrupt files inside the pinned
image, and verifies SHA-256 for LFS files and Git blob IDs for the others.
It clears the marker for a damaged snapshot, stages and verifies all replacements
before moving them into place, then publishes `.installed-revision` atomically.
Rerun it after an interrupted repair. Startup
uses quick checks of the marker, config, index, weights and runtime pin.

## Short answers

For a single interactive question, use the [streaming client](scripts/ask.py).
It requests low effort, temperature zero and at most 4,096 generated tokens,
including reasoning. It prints only visible text, never runs tools, and exits
nonzero on an empty answer, a tool call or a cutoff. Discard partial text
when the command fails.

```bash
python3 scripts/ask.py --base-url http://127.0.0.1:8000/v1 "What is 17 times 23?"
```

Omit `--base-url` for the standalone server on port 8031. The server's
default reasoning effort remains high. On [five short exact-answer tasks](validation/2026-12-26/README.md#short-answers),
low effort produced the first visible text earlier in all 15 pairs across
three launches. Both settings got every answer right.

## API notes

- **Reasoning.** Responses carry the chain of thought in `message.reasoning`.
  Set the top-level `reasoning_effort` to `none`, `minimal`, `low`, `medium`,
  `high`, `xhigh` or `max`; the default is `high`. `none` still reasons briefly,
  as the model card notes. Always set `max_tokens`: the card warns that the
  model can fall into repetitive reasoning loops.
- **Tools.** Standard OpenAI `tools`, including `tool_choice: "required"`, named
  tools and streaming. Assistant tool-call `arguments` may be JSON strings.
- **Structured output.** `response_format` with `json_schema` works.
- **Images.** `image_url` content parts (validated with base64 data URLs). The
  model does not take video or audio.
- **Sampling.** The checkpoint default is temperature 1.0.
- **Metrics.** Responses include a `metrics` object (TTFT, mean ITL,
  tokens/s, DSpark acceptance when enabled) and `usage.prompt_tokens_details.cached_tokens`.
  Streaming clients get them in the final chunk with
  `stream_options: {"include_usage": true}`.

## v3 compared with v2

With fresh compiler caches, the [first 20 requests at different prompt lengths](validation/2026-12-26/README.md#packaged-build)
took 70% less time in total. The number that waited over a second for the
first token fell from 19 to 3. Once those sizes were warm, both versions
finished the sweep in about 1.4 seconds.

In a [separate gateway benchmark](validation/2026-12-26/README.md#v3-release-benchmark)
with warm compiler caches, median decode changed by less than 0.1% in each
category. Each cell shows **v2 → v3**. We used one request at a time, five
tasks per category, one paired seed per task, temperature 1.0 and high
reasoning effort. Generated tokens include reasoning.

| Workload | All generated, tok/s | Visible answer, tok/s | First visible, s | Full response, s |
| --- | ---: | ---: | ---: | ---: |
| Prose | 292.9 → 293.0 | 448.9 → 449.3 | 7.39 → 7.39 | 8.83 → 8.82 |
| Structured JSON | 594.1 → 594.3 | 718.2 → 718.4 | 1.57 → 1.57 | 2.91 → 2.90 |
| Code | 437.3 → 437.4 | 573.8 → 574.1 | 3.82 → 3.82 | 5.31 → 5.31 |

All 15 pairs produced identical visible answers and stopped naturally.
Both builds retrieved all eight codes with zero cached prompt tokens,
including one request with 251,720 input tokens. Both still failed
[two additional tool histories](validation/2026-12-26/README.md#tool-replay)
outside the release checks. These tests cover a limited set of prompts.

## v2 compared with v1

The [v2 release benchmark](https://github.com/ZeroHopsAI/Inkling-2-Mini-RTX-5090/releases/tag/v2)
used one RTX 5090, one active request at a time, and
the model defaults (temperature 1.0, high reasoning effort). Each category had
five distinct tasks with one paired seed per task. All 15 responses per build
stopped naturally within the 50,000-token completion ceiling.

Medians across tasks. Decode counts all generated tokens, including reasoning.
First visible time is measured from the client request to the start of the answer.

| Workload | v1 decode (tok/s) | v2 decode (tok/s) | v1 first visible (s) | v2 first visible (s) | v1 total (s) | v2 total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose | 222.1 | 293.8 | 5.82 | 7.38 | 9.74 | 8.80 |
| Structured | 600.9 | 595.9 | 1.81 | 1.57 | 3.28 | 2.90 |
| Code | 402.1 | 438.7 | 6.20 | 3.81 | 7.86 | 5.29 |

Prose started showing text later on v2 despite a lower median total time.
The v2 creative-writing task took 40.97 s to show its first visible text.
Structured decode was slightly lower on v2.

Effective uncached prefill is prompt tokens divided by client time to the
first generated output (including reasoning output). All eight retrieval probes
returned the expected answer and reported zero cached prompt tokens.

| Prompt size | Repeats per build | v1 prompt tok/s | v2 prompt tok/s |
| --- | ---: | ---: | ---: |
| 4K | 3 | 14,193 | 13,978 |
| 31K | 3 | 13,319 | 13,411 |
| 128K | 1 | 8,198 | 8,185 |
| 252K | 1 | 5,400 | 5,366 |

The 4K and 31K rows are medians; the longer rows are single measurements.

In separate tests at the 1,024-token prefill budget, vLLM reported
312,838 shared KV tokens at startup on v1 and 391,393 on v2. This is the shared
pool, not a per-request context limit. v2 passed all 13 standard gateway checks
and the separate cached tool replay. See the
[earlier validation settings and limitations](validation/2026-12-22/README.md).

## Historical benchmarks (v1)

Measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash) on 2026-11-21,
directly against the server port with the v1 defaults (DSpark-7,
FP8 KV, four scheduler slots). Screenshots are in
[validation/2026-11-21/sparkdash](validation/2026-11-21/sparkdash).

Decode used 400 output tokens, temperature 0.7 and thinking on. Rates are tok/s.

| Streams | Prose TTFT | Prose aggregate | Prose per stream | Code TTFT | Code aggregate | Code per stream |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96 ms | 198.8 | 198.8 | 89 ms | 290.7 | 290.7 |
| 2 | 245 ms | 333.0 | 175.3 | 160 ms | 547.2 | 308.1 |
| 4 | 2.24 s | 555.6 | 143.3 | 160 ms | 708.2 | 217.2 |
| 8 | 5.56 s | 543.4 | 140.7 | 3.51 s | 777.7 | 212.5 |
| 16 | 4.72 s | 467.4 | 136.0 | 5.53 s | 766.1 | 209.8 |
| 32 | 12.24 s | 494.3 | 134.0 | 9.85 s | 703.2 | 196.2 |

Code decodes faster because DSpark accepts more of its draft tokens. The server
runs four requests at a time (`MAX_NUM_SEQS=4`). Above four streams, the extra
requests wait for a free slot, so TTFT grows and aggregate throughput stops rising.
A separate run with `DSPARK_TOKENS=0` decoded 174 tok/s on one stream.

Prefill uses the server's prompt timing, with cache hits excluded.

| Context | Prompt tokens | TTFT | Prefill tok/s |
| ---: | ---: | ---: | ---: |
| 1K | 1,059 | 104 ms | 20,464 (low confidence) |
| 2K | 2,081 | 168 ms | 18,129 (low confidence) |
| 4K | 4,133 | 295 ms | 17,089 |
| 8K | 8,227 | 537 ms | 16,982 |
| 16K | 16,422 | 1.06 s | 16,369 |
| 32K | 32,804 | 2.31 s | 14,516 |
| 64K | 65,570 | 5.67 s | 11,673 |
| 128K | 131,106 | 15.67 s | 8,396 |

sparkDash marks the 1K and 2K rows as low confidence. In the smoke tests, a
251,734-token retrieval request took 50 s end to end, about 5,000 tok/s.

## Configuration

Environment variables read by `serve.sh` and `start.sh`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` | `8031` | Host port |
| `BIND_ADDRESS` | `127.0.0.1` | IPv4 or IPv6 literal. `0.0.0.0` exposes it to the LAN |
| `GPU_UUID` / `GPU` | `0` | One GPU, by UUID or index |
| `MAX_MODEL_LEN` | `262144` | Context per request |
| `MAX_NUM_SEQS` | `4` | Scheduler slots |
| `MAX_NUM_BATCHED_TOKENS` | `1024` | Prefill budget; larger chunks leave less shared KV and can affect tool replay |
| `KV_CACHE_DTYPE` | `fp8` | Target cache; use a shorter context for `auto` (BF16) |
| `DSPARK_TOKENS` | `7` | Only `7` (bundled draft) or `0` (disabled) |
| `GPU_UTIL` | unset | Passed as `--gpu-memory-utilization` when set |
| `MIN_FREE_MIB` | `30000` | Free VRAM required before starting |
| `SERVED_MODEL_ID` | `inkling-2-mini` | Model name in the API |
| `INKLING_RUNTIME` | `v3` | Select `v2` or `native` for stock vLLM, or `v1` for the original SM120 patch. Match install and launch. |
| `MODEL_DIR`, `CACHE_VOLUME` | see `config.sh` | Weights path and runtime-specific JIT cache volume |
| `IMAGE` | see `config.sh` | Set a custom build tag only for `v1` |

Change memory settings only with fresh long-context checks (see below).

## llama-swap

[examples/llama-swap.yaml](examples/llama-swap.yaml) runs `serve.sh` in the
foreground. `serve.sh` execs `docker run`, so llama-swap's `${PID}` is the
Docker client and the container is named `inkling-2-mini-${PORT}-${PID}`; the
example's `cmdStop` checks the port and client PID labels, excludes background
launches, and stops by immutable container ID. Set the checkout path in
**both** commands. The example publishes on localhost. llama-swap's Activity view
then shows prefill and decode rates, cached tokens and DSpark draft acceptance
for each request.

To run without speculation, add `DSPARK_TOKENS=0` after `env` in the
gateway's `cmd`, remove `+ DSpark-7` from its display name, then reload
the configuration and restart that model. Setting the variable on a client
does not change an already running server.

## How it fits in 32 GB

Both v2 and v3 use vLLM `fc6955592`, which includes the SM120 cache operation.
The [v3 gateway tests](validation/2026-12-26/README.md#gateway-validation)
reported 389,879 shared KV tokens with DSpark-7, FP8 target KV and four slots.
In [earlier v2 tests](validation/2026-12-22/README.md#capacity-and-retrieval),
raising the prefill budget from 1,024 to 4,096 reduced the shared pool from
391,393 to 304,767 tokens. Capacity varies by launch. New request shapes can
trigger JIT compilation even after `/health` is ready. Keep the Docker cache
volume across restarts and use a separate volume for each runtime.

### Grouped expert planner

The [patch](image/patch_grouped.py) adapts [vLLM #69288](https://github.com/vllm-project/vllm/pull/69288)
to limit padding at the 1,024-token prefill budget. It groups similar
expert workloads so Triton can reuse compiled kernels. The weights, draft,
attention and sampling settings stay the same. [#69767](https://github.com/vllm-project/vllm/pull/69767)
uses a Hopper SM90 kernel. This 5090 runs SM120.

In a [sweep of 20 new prompt sizes](validation/2026-12-26/README.md#first-use-compilation),
19 sizes took over one second to return the first token on stock v2.
On v3, three did. In [ten four-request batches](validation/2026-12-26/README.md#four-concurrent-requests),
v3 also avoided three long waits seen on v2. The batch medians were close.

We found [no output differences on 25 test prompts](validation/2026-12-26/README.md#output-agreement).
The chosen tokens and top-five log probabilities matched v2 at all 2,400
positions. Both builds also failed the same two extra tool histories.
This comparison cannot establish general answer quality.

### Switching runtimes

To roll back to stock vLLM on a standalone host, stop the current instance
and select `v2` for both installation and launch.

```bash
./stop.sh
INKLING_RUNTIME=v2 ./install.sh
INKLING_RUNTIME=v2 ./start.sh
```

For llama-swap, install the desired profile and replace the `INKLING_RUNTIME`
assignment in Inkling's `cmd` with `INKLING_RUNTIME=v2` for stock or
`INKLING_RUNTIME=v3` for grouped. Reload the configuration and the
model. Keep `IMAGE` and `CACHE_VOLUME` unset so each runtime uses its own
defaults. The grouped build checks the planner's source and result hashes.
The launcher checks the image labels and runs the inspected image ID.

### v1 memory budget (historical)

Weights, the DSpark drafter and the vision tower take 19.1 GiB. vLLM's
extensible KV cache then reserves the measured transient activation peak
(1.8 GiB) and gives the rest, 8.07 GiB, to KV.

Inkling has 8 global-attention layer passes per token (4 global layers, two of
them inside the 3-pass loop) plus sliding-window layers with a 1,024-token
window. In BF16, one 262,144-token request needs 13.4 GiB of KV with DSpark,
so the recipe command fails to start on this card. FP8 KV halves that. With
2,048-token prefill chunks the sliding-window and activation reservations still
leave the cache 0.7 GiB short (225K maximum); 1,024-token chunks fit 262,144 with
room for 1.19 full-length requests. The full trial table is in
[validation/2026-11-21](validation/2026-11-21/README.md).

Differences from the vLLM recipe command:

- `--kv-cache-dtype fp8`, `--max-num-batched-tokens 1024`, `--max-num-seqs 4`
- `--enable-per-request-metrics --enable-prompt-tokens-details --per-request-spec-decode-metrics summary`
- no `--privileged`; the port is published on localhost only by default
- the SM120 patch below

## The SM120 patch (v1 only)

`vllm/vllm-openai:inkling-2-mini` compiles vLLM's CUDA ops for SM80, SM89,
SM90 and SM100 only. The Inkling target model avoids them on SM120 (it uses
Triton and CuTe DSL kernels), but the DSpark draft layers write their KV cache
through `reshape_and_cache_flash`, which then fails with
`no kernel image is available for execution on the device`.

[image/patch_sm120.py](image/patch_sm120.py) makes vLLM's FlashAttention
backend use its own Triton `reshape_and_cache_flash` on SM120. It touches one
import in `fa_utils.py`, and the build fails if that code has changed. The
patched image is tagged `inkling-2-mini-rtx5090:c2dc759f` and labelled with
the base digest. To use v1, run `INKLING_RUNTIME=v1 ./install.sh` and
launch with `INKLING_RUNTIME=v1 ./start.sh` or `INKLING_RUNTIME=v1 ./serve.sh`.
For llama-swap, replace the runtime assignment in `cmd` with `INKLING_RUNTIME=v1`.
Use `MAX_NUM_BATCHED_TOKENS=1024` and leave `IMAGE` and `CACHE_VOLUME` unset
to select the original defaults.

## Validation

`scripts/smoke.py` runs **14 checks** by default. They cover generation,
reasoning effort, one-token cutoffs, tools (including cached replay and
streamed nested arguments), JSON schema, vision, 250K-token
retrieval, cached history edits, four parallel 32K requests, a long+short+image
overlap with VRAM sampling, and decode speed. Use the actual API URL:

```bash
python3 -m unittest discover -s tests
python3 scripts/smoke.py --base-url http://127.0.0.1:8000/v1 --gpu "$GPU_UUID" --output "$HOME/inkling-report.json"
```

Set `GPU_UUID` from `nvidia-smi -L` first. The harness uses only the standard
library, requires assertions, sends synthetic prompts and never executes
model-generated tool calls. Install PyYAML to include the optional gateway
example test in the offline suite.

Reports distinguish the first SSE event, first generated output, visible
text, complete tool call and end of response. A streamed chunk can contain
multiple tokens, so the client decode rate is an estimate. Speed samples
that reach their limit count only as throughput probes. Overlap measures
intersecting client request intervals. The VRAM sample count and error
count indicate whether the peak estimate is usable.

To run only the replay check, or investigate a regression, select one of
these commands. Use an isolated test server for performance comparisons.

```bash
python3 scripts/smoke.py --base-url http://127.0.0.1:8000/v1 --checks tool_replay
python3 scripts/diagnose.py replay --output "$HOME/inkling-replay.json"
python3 scripts/diagnose.py history --choice auto --effort low --output "$HOME/inkling-history.json"
python3 scripts/diagnose.py history --choice auto --effort none --seeds {200..209}
python3 scripts/diagnose.py effort --output "$HOME/inkling-effort.json"
python3 scripts/diagnose.py shapes --output "$HOME/inkling-shapes.json"
python3 scripts/diagnose.py prefill --output "$HOME/inkling-prefill.json"
```

The default long and short retrievals require at least 250,000 and 30,000
observed prompt tokens, respectively, and zero cached tokens. Concurrent
checks require overlapping client request intervals. The history-edit check
requires the new answer after the edit and at least 90% reuse on repeats.

The release check requires an uncached first call, correct required and
named calls, then at least 90% reuse of the original long prompt and the
exact automatic call. A second history checks an uncached request and its
immediate repeat. A missing call, invalid payload or cutoff fails.

- `replay` tests immediate and policy-changing repeats across three histories.
  Each sequence gets a fresh salt. The report keeps reasoning byte counts and
  the common prefix length. Use `--expect-no-cache` only with prefix caching
  disabled on the server. It changes the expected hits to zero.
- `history` tests eight cold and immediately repeated histories, including
  two known failures on both v2 and v3. It exits nonzero on any failed
  sequence. Compare
  `--effort none|minimal|low` or `--choice auto|required|named` one at a time.
  Use a forced choice only when the application requires a call. This probe
  also supports `--expect-no-cache`. Use `--seeds` with distinct nonnegative
  integers to test a specific set of histories.
- `effort` pairs low and high effort on five short exact-answer tasks.
  This screen cannot establish general quality or long-form writing speed.
- `shapes` calibrates the template, then sends the same 20 sizes twice with
  one generated token and fresh salts. Use a fresh cache volume to measure
  first-use compilation. Valid pairs report summed client time and the
  nearest-rank p95 of server time to first token for each sweep.
- `prefill` scores exact retrieval at about 4K and 31K prompt tokens, with
  one warmup per size and five measured pairs. Each request must report
  zero prefix hits. Keep new input lengths separate from warmed repetitions.

See the [experiment plan](EXPERIMENTS.md) and [improvement list](IMPROVEMENTS.md).

## Files

| Path | Purpose |
| --- | --- |
| `config.sh` | Pinned model revision, base image digest, local image tag |
| `install.sh` | Pull and verify the snapshot. Build local images for `v1` and `v3`. |
| `serve.sh` | Foreground server (exec `docker run`) |
| `start.sh`, `stop.sh`, `lifecycle.py` | Background server with per-port locking, identity record and log |
| `image/` | Dockerfile, default grouped planner and v1 cache patch |
| `scripts/fetch_model.py` | Verified snapshot download, run inside the image |
| `scripts/ask.py` | Bounded, single-turn streaming client |
| `scripts/smoke.py`, `scripts/diagnose.py` | Release checks and focused comparisons |
| `examples/llama-swap.yaml` | Gateway entry |

Stop old background servers **before** upgrading. A legacy PID alone cannot
prove ownership. The new launcher checks a per-launch identifier on the
client and the Docker container. It pins the client with a pidfd and uses
the verified container ID for cleanup even if the client has already exited.
If Docker cannot confirm cleanup, resolve the error and retry `./stop.sh`.
`./start.sh` checks the published address, health and served model ID on
every start. Stop the instance before changing runtime settings. The previous
startup log is kept as `server-${PORT}.log.previous`.
`server-${PORT}.pid` is now an identity record, not a bare PID. Leave the
per-port lock file in place. A matching orphan is cleaned on the next start.

## License

The scripts and patch in this repository are MIT licensed; see [LICENSE](LICENSE).
The model is by Thinking Machines and the serving stack by the vLLM project, both
under Apache 2.0. Neither is redistributed here: `install.sh` downloads them.
