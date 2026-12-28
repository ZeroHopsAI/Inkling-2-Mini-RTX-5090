<p align="center">
  <img src="assets/banner.png" alt="Inkling 2 Mini: a pixel-art rabbit riding a GPU through neon rings" width="100%">
</p>

# Inkling 2 Mini on a single RTX 5090

Serve [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
on one 32 GB RTX 5090 using its published NVFP4/MXFP8 weights and DSpark-7
speculative decoding. The 262,144-token serving cap covers prompt and output,
with four scheduler slots sharing one KV cache. The checkpoint supports
1,048,576 tokens natively, and this setup serves tools, reasoning and vision.

**v3 is the default.** The grouped expert planner cut the cold-cache 20-size
sweep from **64.85 s to 19.42 s**. Repeat sweeps took about 1.4 s on both
builds, and v3 passed all 14 release checks.
See the [v3 results](validation/2026-12-26/README.md), [upgrade steps](#upgrading), and [changelog](CHANGELOG.md).

## At a glance

| | Default (`v3`) |
| --- | --- |
| Engine | vLLM `fc6955592` (grouped SM120 expert planner), Rust frontend |
| Checkpoint | `thinkingmachines/Inkling-2-Mini` (NVFP4/MXFP8 + bundled DSpark-7, ~20 GB) |
| Context & KV cache | **262,144** serving cap (1,048,576 native), **389,879** shared GPU KV tokens, FP8 target KV + BF16 draft KV, 1,024-token prefill chunks |
| Single-stream decode | **293 tok/s** prose, **594 tok/s** structured JSON, **437 tok/s** code (all generated, `T=1.0`, high effort, visible **449 / 718 / 574 tok/s**) |
| Cold prefill | **14.4K tok/s** at 4K, **13.4K** at 31K, **8.2K** at 128K, **5.4K** at 252K (client effective) |
| Concurrency | 4 scheduler slots (tested with 4 parallel 31K retrievals in **9.51 s** wall time) |
| Startup & VRAM | **~28.6 s** warm start (~141 s with an empty compiler cache), **28.7 GiB** peak sampled VRAM (29,370 MiB) |
| Features | Reasoning (`reasoning_effort`), OpenAI tools, `json_schema`, image vision, per-request `metrics` |

## Requirements

- One 32 GB RTX 5090 (SM120) with free VRAM. Tested with driver 595.112.07.
- Docker with the NVIDIA Container Toolkit and working `docker run --gpus` support.
- Linux, Bash, Python 3.9+, `flock`, GNU coreutils and `nvidia-smi`. Background
  start and stop also need curl, Linux pidfd support and access to the client's
  `/proc` entry.
- About 20 GB for weights and 48 GiB in Docker storage to download and unpack
  a missing image. Check daemon storage separately for a remote daemon or
  separate image store. The first install needs internet access.

## Quick start

```bash
./install.sh
./start.sh

curl http://127.0.0.1:8031/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Explain B-trees in two sentences."}],
    "max_tokens": 2048,
    "reasoning_effort": "low"
  }'

./stop.sh
```

Use `./serve.sh` to run in the foreground under a supervisor such as systemd.
Weights default to `~/models/thinkingmachines/Inkling-2-Mini`. Override the
path with `MODEL_DIR` and set `HF_TOKEN` if Hugging Face access requires it.

`./install.sh --verify` checks all 14 pinned files offline. For repairs,
stop the server and rerun `./install.sh`. It locks the snapshot directory,
stages and verifies replacements, then atomically publishes the install
marker. See [installation checks](docs/validation.md#installation-checks).

### Upgrading

Stop the previous v2 server before updating, then run `./install.sh` to build
v3. To roll back, stop the server and set `INKLING_RUNTIME=v2` or
`INKLING_RUNTIME=v1` for both installation and launch. Leave `IMAGE` and
`CACHE_VOLUME` unset to use each runtime's defaults.

## API notes

- **Reasoning.** Read `message.reasoning`. Set `reasoning_effort` to `none`,
  `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. The default is
  `high`, and `none` can still produce brief reasoning. Always set
  `max_tokens` to bound generation, including reasoning.
- **Sampling.** The checkpoint defaults to `temperature: 1.0`.
- **Tools and structured outputs.** OpenAI `tools` support required, named and
  streamed calls. Arguments may arrive as JSON strings. Use `response_format`
  with `json_schema` for structured output. Keep the 1,024-token prefill
  budget for agents. Consider `reasoning_effort: "none"` for simple single-tool
  requests with automatic selection. Validate the finish reason, function,
  arguments and permissions before execution. Discard incomplete calls.
  [Prefill and tool replay](validation/2026-12-26/README.md#prefill-and-tool-replay) ·
  [Tool choice and effort](validation/2026-12-26/README.md#tool-choice-and-effort)
- **Vision.** Pass base64 data URLs in `image_url` content parts. Video and
  audio inputs are unsupported.
- **Metrics.** The `metrics` object includes time to first token, mean
  inter-token latency, decode rate and DSpark acceptance when enabled.
  Cache hits appear in `usage.prompt_tokens_details.cached_tokens`.
  Request the final usage and metrics chunk with
  `stream_options: {"include_usage": true}`.

For a short answer, run `python3 scripts/ask.py "What is 17 times 23?"` on
the default port. The client uses low effort, temperature zero and a
4,096-token cap. Discard partial text if it exits nonzero.

## Configuration

See [config.sh](config.sh) and [serve.sh](serve.sh) for defaults and launch flags.

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` | `8031` | Host port |
| `BIND_ADDRESS` | `127.0.0.1` | IPv4 or IPv6 literal. `0.0.0.0` binds all IPv4 interfaces. |
| `GPU_UUID` / `GPU` | `0` | One GPU by UUID or index. `GPU_UUID` takes precedence. |
| `MAX_MODEL_LEN` | `262144` | Context per request |
| `MAX_NUM_SEQS` | `4` | Scheduler slots |
| `MAX_NUM_BATCHED_TOKENS` | `1024` | Prefill budget. Larger chunks reduce shared KV capacity and can affect tool replay. |
| `KV_CACHE_DTYPE` | `fp8` | Target cache. Use a shorter context with `auto` (BF16). |
| `DSPARK_TOKENS` | `7` | Bundled draft width. Use `0` to disable speculation. |
| `GPU_UTIL` | unset | Overrides vLLM's GPU memory utilization factor |
| `MIN_FREE_MIB` | `30000` | Minimum free VRAM at startup |
| `SERVED_MODEL_ID` | `inkling-2-mini` | API model name |
| `INKLING_RUNTIME` | `v3` | Runtime used by both installer and launcher. |
| `MODEL_DIR` / `CACHE_VOLUME` / `IMAGE` | see [config.sh](config.sh) | Weights path, runtime-specific compiler cache and image tag. Custom image tags are supported for v1. |

## Benchmarks

v3 gateway medians on one RTX 5090 with warm compiler caches, one request
at a time, five tasks per workload, temperature 1.0 and high reasoning effort.

| Workload | All generated (tok/s) | Visible (tok/s) | First visible (s) | Full response (s) |
| --- | ---: | ---: | ---: | ---: |
| Prose | 293.0 | 449.3 | 7.39 | 8.82 |
| Structured JSON | 594.3 | 718.4 | 1.57 | 2.90 |
| Code | 437.4 | 574.1 | 3.82 | 5.31 |

With empty compiler caches, the grouped planner cut the first 20-size sweep
from **64.85 s to 19.42 s**, with first-token waits over 1 s falling from
**19/20 to 3/20**. All eight uncached prefill lookups returned the correct
codes, including at 251,720 input tokens, and two additional tool histories
failed outside the release suite.

See the [full v3 results](validation/2026-12-26/README.md) and
[v2 and v1 benchmark history](CHANGELOG.md).

## How it fits in 32 GB

The NVFP4/MXFP8 checkpoint and FP8 target KV leave room for the BF16 DSpark
draft KV on one card. The four slots draw from the same pool.

- vLLM `fc6955592` includes the native SM120 cache operation.
- With a 1,024-token prefill budget, v3 reported 389,879 shared KV tokens.
  Larger batches reserve more activation memory and leave less for KV.
- The [grouped expert planner](image/patch_grouped.py) adapts
  [vLLM #69288](https://github.com/vllm-project/vllm/pull/69288) to reuse
  compiled kernels across expert workloads. Chosen tokens and top-five log
  probabilities agreed exactly with v2 at 2,400 sampled positions.

See [experiments](EXPERIMENTS.md) and [improvements](IMPROVEMENTS.md).

## Validation

Run unit tests offline. With the standalone server running on port 8031, the
smoke suite runs 14 default checks. Set `GPU_UUID` to the GPU UUID for VRAM
sampling.

```bash
python3 -m unittest discover -s tests
python3 scripts/smoke.py --gpu "$GPU_UUID" --output "$HOME/inkling-report.json"
```

See the [validation guide](docs/validation.md) for check definitions,
`diagnose.py` probes and background launcher lifecycle details.

## Files and license

| Path | Purpose |
| --- | --- |
| [CHANGELOG.md](CHANGELOG.md) | Release history and historical benchmarks |
| [EXPERIMENTS.md](EXPERIMENTS.md), [IMPROVEMENTS.md](IMPROVEMENTS.md) | Experiment log and follow-up work |
| [docs/validation.md](docs/validation.md), [validation/](validation/) | Validation guide and dated results |
| [config.sh](config.sh), [install.sh](install.sh) | Runtime pins and verified installation |
| [serve.sh](serve.sh), [start.sh](start.sh), [stop.sh](stop.sh), [lifecycle.py](lifecycle.py) | Foreground and background launcher |
| [scripts/](scripts/) | Checkpoint downloader, short-answer client, smoke suite and diagnostics |
| [image/](image/) | Dockerfile and runtime patches |

This repository's scripts and patches are [MIT licensed](LICENSE).
`install.sh` downloads the model from Thinking Machines and the vLLM serving
stack. Both are licensed under Apache 2.0.
