![Inkling 2 Mini: a pixel-art rabbit riding a GPU through neon rings](assets/inkling-2-mini.png)

# Inkling 2 Mini on a single RTX 5090

Serve [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
on one 32 GB RTX 5090 with a 262,144-token serving cap, DSpark speculative
decoding, tools, reasoning and image input.

The checkpoint runs as published: mixed NVFP4/MXFP8 weights, nothing requantized.
The serving cap includes the prompt and generated tokens. It is not the
checkpoint's 1,048,576-token limit. Four requests share one pool; each does
not get its own 262K allocation.

The default runtime, v2, uses unmodified vLLM pinned by digest, DSpark-7, FP8
target KV, BF16 draft KV and 1,024-token prefill chunks. The test machine
reported 391,393 shared KV tokens. The [v2 validation](validation/2026-12-22/README.md)
separates startup capacity, retrieval, latency and speed. The original
SM120-patched build remains available as `INKLING_RUNTIME=v1`.

**For agents with long tool histories:** keep the 1,024-token prefill budget.
At 2,048, DSpark got a 7,879-token tool call right cold but failed all five
cached replays. The 1,024 setting passed the same case with DSpark enabled.
At 2,048, disabling speculation (`DSPARK_TOKENS=0`) also passed all five.
See the [replay results](validation/2026-12-22/README.md#long-history-tool-replay).

## Requirements

- One NVIDIA GPU with at least 32 GB of VRAM and nothing else running on it.
  v2 was tested on an RTX 5090 (SM120) with driver 595.112.07.
- Docker with the NVIDIA Container Toolkit (`docker run --gpus` must work).
- Linux, Bash, curl and `nvidia-smi`. Background start/stop also require
  Python 3.9+ with Linux pidfd support and access to the client's `/proc` entry.
- About 20 GB for weights and 36 GB for the image. Install needs internet access.

## Quick start

For llama-swap, run `INKLING_RUNTIME=v2 ./install.sh`, merge the [gateway entry](examples/llama-swap.yaml)
and send requests to the gateway (here `http://127.0.0.1:8000/v1`). Don't start
a separate copy on the same GPU. For a standalone host instead:

```bash
INKLING_RUNTIME=v2 ./install.sh  # pull the pinned runtime and verify the snapshot
INKLING_RUNTIME=v2 ./start.sh    # serve on 127.0.0.1:8031 in the background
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

`install.sh` runs the download inside the pinned image, checks every file size,
the SHA256 of every LFS file and the config revision, and records
`.installed-revision`. It removes the previous marker before repairing files.
Stop the server before reinstalling. `serve.sh` checks the marker, config,
index, target and draft sizes and the runtime pin. These fast checks do not
replace install-time hashing: rerun `install.sh` if you suspect corruption.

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

## v2 compared with v1

The release benchmark used one RTX 5090, one active request at a time, and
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

**Separate diagnostics:** At the 1,024-token prefill budget, vLLM reported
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
| `BIND_ADDRESS` | `127.0.0.1` | Host address to publish on; `0.0.0.0` exposes it to the LAN |
| `GPU_UUID` / `GPU` | `0` | One GPU, by UUID or index |
| `MAX_MODEL_LEN` | `262144` | Context per request |
| `MAX_NUM_SEQS` | `4` | Scheduler slots |
| `MAX_NUM_BATCHED_TOKENS` | `1024` | Prefill budget; larger chunks leave less shared KV and can affect tool replay |
| `KV_CACHE_DTYPE` | `fp8` | Target cache; use a shorter context for `auto` (BF16) |
| `DSPARK_TOKENS` | `7` | Only `7` (bundled draft) or `0` (disabled) |
| `GPU_UTIL` | unset | Passed as `--gpu-memory-utilization` when set |
| `MIN_FREE_MIB` | `30000` | Free VRAM required before starting |
| `SERVED_MODEL_ID` | `inkling-2-mini` | Model name in the API |
| `INKLING_RUNTIME` | `v2` | Unmodified native vLLM; `v1` for the original SM120-patched image. Set the same value at install and launch. |
| `MODEL_DIR`, `CACHE_VOLUME` | see `config.sh` | Weights path and runtime-specific JIT cache volume |
| `IMAGE` | see `config.sh` | Local build tag for `v1` only; leave unset for `v2` |

Change memory settings only with fresh long-context checks (see below).

## llama-swap

[examples/llama-swap.yaml](examples/llama-swap.yaml) runs `serve.sh` in the
foreground. `serve.sh` execs `docker run`, so llama-swap's `${PID}` is the
Docker client and the container is named `inkling-2-mini-${PORT}-${PID}`; the
example's `cmdStop` stops exactly that container. The container only listens
on localhost, so the entry sets `proxy` explicitly. llama-swap's Activity view
then shows prefill and decode rates, cached tokens and DSpark draft acceptance
for each request.

To run without speculation, add `DSPARK_TOKENS=0` after `env` in the
gateway's `cmd`, remove `+ DSpark-7` from its display name, then reload
the configuration and restart that model. Setting the variable on a client
does not change an already running server.

## How it fits in 32 GB

The v2 runtime (`fc6955592`) includes the SM120 cache operation. It
does not use a custom build. In single-GPU launches with DSpark-7, FP8 target
KV and four slots, vLLM reported 391,393 / 363,350 / 304,767 shared tokens at
1,024 / 2,048 / 4,096 prefill tokens respectively. These are startup estimates,
not guarantees of how many requests can run together. New request shapes can
trigger JIT compilation even after `/health` is ready. Keep the Docker cache
volume across restarts and do not share it between the two runtime pins.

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
For llama-swap, add `INKLING_RUNTIME=v1` after `env` in the gateway's `cmd`.
Use `MAX_NUM_BATCHED_TOKENS=1024` and leave `IMAGE` and `CACHE_VOLUME` unset
to select the original defaults.

## Validation

`scripts/smoke.py` checks generation, reasoning effort, one-token cutoffs,
tools (including streamed nested arguments), JSON schema, vision, 250K-token
retrieval, cached history edits, four parallel 32K requests, a long+short+image
overlap with VRAM sampling, and decode speed. Use the actual API URL:

```bash
python3 -m unittest discover -s tests
python3 scripts/smoke.py --base-url http://127.0.0.1:8000/v1 --gpu "$GPU_UUID" --output "$HOME/inkling-report.json"
```

Set `GPU_UUID` from `nvidia-smi -L` first. The harness uses only the standard
library, requires assertions, sends synthetic prompts and never executes
model-generated tool calls. It reports first SSE event, first generated output
and first visible text separately. A length-limited speed sample is **not** a
completed task. The [v1 report](validation/2026-11-21/README.md) used the
older checks. These are smoke checks,
not proof of BF16 equivalence, FP8 KV accuracy, full-context quality or
long-agent reliability.

Run the separate, stricter tool replay check against both configurations:

```bash
python3 scripts/smoke.py --base-url http://127.0.0.1:8000/v1 --checks tool_replay
```

It uses a fresh cache salt, then repeats the same auto call after required
and named calls. A missing call, invalid payload, cutoff or cache hit covering
less than 90% of the replay prompt exits nonzero. A short common prefix alone
does not exercise the long history. This check is separate from the 13
standard checks.

## Files

| Path | Purpose |
| --- | --- |
| `config.sh` | Pinned model revision, base image digest, local image tag |
| `install.sh` | Pull, download and verify; build only for v1 |
| `serve.sh` | Foreground server (exec `docker run`) |
| `start.sh`, `stop.sh`, `lifecycle.py` | Background server with per-port locking, identity record and log |
| `image/` | Dockerfile and the SM120 patch |
| `scripts/fetch_model.py` | Verified snapshot download, run inside the image |
| `scripts/smoke.py` | Functional and speed checks |
| `examples/llama-swap.yaml` | Gateway entry |

Stop old background servers **before** upgrading. A legacy PID alone cannot
prove ownership. The new launcher checks a per-launch identifier on the
client and the Docker container. It pins the client with a pidfd and uses
the verified container ID for cleanup even if the client has already exited.
If Docker cannot confirm cleanup, resolve the error and retry `./stop.sh`.
`server-${PORT}.pid` is now an identity record, not a bare PID. Leave the
per-port lock file in place. A matching orphan is cleaned on the next start.

## License

The scripts and patch in this repository are MIT licensed; see [LICENSE](LICENSE).
The model is by Thinking Machines and the serving stack by the vLLM project, both
under Apache 2.0. Neither is redistributed here: `install.sh` downloads them.
