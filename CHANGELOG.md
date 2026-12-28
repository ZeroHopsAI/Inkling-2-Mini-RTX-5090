# Changelog

## v3

The default runtime adapts [vLLM #69288](https://github.com/vllm-project/vllm/pull/69288)
to group expert work and limit padding at a 1,024-token prefill budget.
The [kernel in vLLM #69767](https://github.com/vllm-project/vllm/pull/69767)
targets Hopper SM90.
v3 passed all 14 release checks and matched v2's chosen tokens and top-five
log probabilities at 2,400 positions across 25 short synthetic prompts.
Weights, draft, attention and sampling settings stayed fixed. See the
[December 26 validation report](validation/2026-12-26/README.md) for the
agreement test and its limits.

With fresh compiler caches, the [first 20 requests at different prompt lengths](validation/2026-12-26/README.md#packaged-build)
took 70% less time in total. The number that waited over a second for the
first token fell from 19 to 3. Once those sizes were warm, both versions
finished the sweep in about 1.4 seconds. In
[ten four-request batches](validation/2026-12-26/README.md#four-concurrent-requests),
v3 avoided three long waits seen on v2. Batch medians were close.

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

The 4K and 31K rows are medians. The longer rows are single measurements.

In separate tests at the 1,024-token prefill budget, vLLM reported
312,838 shared KV tokens at startup on v1 and 391,393 on v2. v2 passed all
13 standard gateway checks and the separate cached tool replay. See the
[earlier validation settings and limitations](validation/2026-12-22/README.md).

Raising the prefill budget to 4,096 reduced v2 capacity to 304,767 tokens in the
[December 22 run](validation/2026-12-22/README.md#capacity-and-retrieval).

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

## v1 memory budget (historical)

Weights, the DSpark drafter and the vision tower take 19.1 GiB. vLLM's
extensible KV cache then reserves the measured transient activation peak
(1.8 GiB) and gives the rest, 8.07 GiB, to KV.

Inkling has 8 global-attention layer passes per token (4 global layers, two of
them inside the 3-pass loop) plus sliding-window layers with a 1,024-token
window. In BF16, one 262,144-token request needs 13.4 GiB of KV with DSpark,
so the recipe command fails to start on this card. FP8 KV halves that. With
2,048-token prefill chunks the sliding-window and activation reservations still
leave the cache 0.7 GiB short (225K maximum). With 1,024-token chunks, a
262,144-token context fits, with capacity for 1.19 full-length requests.
The full trial table is in
[validation/2026-11-21](validation/2026-11-21/README.md).

The v1 launch changed these parts of the vLLM recipe command.

- `--kv-cache-dtype fp8`, `--max-num-batched-tokens 1024`, `--max-num-seqs 4`
- `--enable-per-request-metrics --enable-prompt-tokens-details --per-request-spec-decode-metrics summary`
- localhost port publishing by default, with `--privileged` omitted
- the [SM120 patch](#the-sm120-patch-v1-only)

## The SM120 patch (v1 only)

`vllm/vllm-openai:inkling-2-mini` compiles vLLM's CUDA ops for SM80, SM89,
SM90 and SM100 only. The Inkling target model avoids them on SM120 (it uses
Triton and CuTe DSL kernels). The DSpark draft layers write their KV cache
through `reshape_and_cache_flash`, which fails with
`no kernel image is available for execution on the device`.

[image/patch_sm120.py](image/patch_sm120.py) makes vLLM's FlashAttention
backend use its own Triton `reshape_and_cache_flash` on SM120. It touches one
import in `fa_utils.py`, and the build fails if that code has changed. The
patched image is tagged `inkling-2-mini-rtx5090:c2dc759f` and labelled with
the base digest. To use v1, run `INKLING_RUNTIME=v1 ./install.sh` and
launch with `INKLING_RUNTIME=v1 ./start.sh` or `INKLING_RUNTIME=v1 ./serve.sh`.
Use `MAX_NUM_BATCHED_TOKENS=1024` and leave `IMAGE` and `CACHE_VOLUME` unset
to select the original defaults.
