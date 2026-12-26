# Inkling 2 Mini on one RTX 5090 | December 26, 2026

[v3](../../config.sh) is the default after [gateway validation](#gateway-validation). It groups expert launches on the same vLLM build used for stock v2. The [December 22 gateway result](../2026-12-22/README.md#gateway-result-1024-default) covers an earlier version of the checks.

## Conditions

One 32 GB RTX 5090, driver 595.112.07, TP/PP/DP 1. The installer matched all 14 files against [the pinned manifest](../../scripts/fetch_model.py) at checkpoint `ed40e7da625f594fc9c4990f5f66be24873c22d7`. The unmodified base was [vLLM fc6955592](https://github.com/vllm-project/vllm/commit/fc6955592016cc3ab267446c9613936ef35e7823), image `sha256:5b98bd1ff3a05d6769438a24fdf2b700a6a97fd34a2981379d49f8b28c65e903`. Each changed Python module in that image matched the pinned source before the experiment. Experimental modules were mounted read-only. Each profile started with its own empty compiler cache and kept it across restarts in the same run.

The serving process used the Rust frontend, a 262,144-token cap, four slots, FP8 target KV, automatic BF16 draft KV, probabilistic DSpark-7 and a 1,024-token prefill budget unless stated. Cases marked cold used a fresh cache salt and verified zero cached prompt tokens. Compiler-cache state is separate from prefix-cache hits. Timings are local to this host.

Two upstream changes landed after the v2 release. [DeepGEMM for NVFP4](https://github.com/vllm-project/vllm/commit/d95444f7220a250ee78872e4a5327c704fcc0e20) targets Hopper SM90. The RTX 5090 uses SM120. [Native MXFP8 for SM12x](https://github.com/vllm-project/vllm/commit/83ff6312c24392230655a55a87b9138b20649630) failed the [second tool history](#expert-operators) in our isolated test. Neither change is part of v3.

## Release checks

The first control passed all 14 checks including the original four-turn replay. It retrieved the exact code from 251,734 prompt tokens. The mixed test answered 251,697-token and 31,317-token lookups and identified the four image quadrants. Client requests overlapped for 3.54 seconds within a 49.68-second wall time. Peak sampled GPU usage was 30,096 MiB across 96 readings with zero sampling errors. Client interval overlap alone cannot establish simultaneous GPU execution.

The additional replay diagnostic exposed a cold failure that the original sequence missed. The release check now includes the immediate repeat for history 56.

Both the fresh v2 control and the packaged `v3` image then passed **14/14** with the expanded replay, minimum retrieval lengths, uncached retrievals and client overlap checks. Both retrieved the correct code at 251,734 input tokens with no hits. On the mixed test, the control reported 49.60 s wall time, 3.62 s of client overlap and 30,096 MiB peak sampled usage. The grouped build reported 49.88 s, 4.14 s and 29,360 MiB respectively. Each yielded 96 samples with no sampling errors. These are single mixed runs.

The [background launcher](../../start.sh) started the packaged image with its own warmed compiler cache in 28.65 s. A matching start reused the client and container. A second start requesting 2,048 prefill failed and left the running instance intact. Arithmetic and a five-turn edit and restore check passed. The baseline and edit used zero cached tokens. All three repeats reused 2,560 of 2,656. Two successive stops succeeded, the identity file disappeared and the test image was removed. The separate gateway run below also exercised the foreground stop helper.

## Short answers

The [one-turn client](../../scripts/ask.py) requests low effort, temperature zero and at most 4,096 generated tokens. The [paired screen](../../scripts/diagnose.py) used five fixed exact-answer tasks, one request at a time, alternating the first effort by task. Both settings got all answers right and stopped naturally. The client also returned the correct answer to a separate live arithmetic request.

| v2 launch | High effort, first visible | Low effort, first visible | Low effort earlier |
| --- | ---: | ---: | ---: |
| Initially empty compiler cache | 609 ms (331–1,339) | 361 ms (200–666) | 5/5 |
| Same compiler cache after restart | 489 ms (331–1,285) | 363 ms (200–668) | 5/5 |
| Second empty compiler cache | 610 ms (331–1,323) | 361 ms (199–666) | 5/5 |

Medians and ranges across the same five tasks. The effort probes followed prefill and decode warmups. The median completion used 125 tokens at low effort and 213 at high effort, including reasoning. These short tasks cannot establish long-form writing speed or general quality.

## Tool replay

Run `python3 scripts/diagnose.py replay` from the repository root. Each of three synthetic histories gets one sequence with immediate auto replay and another with required and named calls in between. The two sequences use separate cache salts. Temperature is zero with low reasoning effort and a 4,096-token cap per call. Every turn must return exactly one complete, correct Oslo weather call. Only a named call may finish with `stop`. The first request must be cold. The final auto request must reuse at least 90% of the same prompt. No generated calls are executed.

The first v2 launch passed 6/6 sequences. The histories contained 7,879, 7,910 and 7,895 tokens. Each exact replay reused 7,808. The cold and repeated reasoning shared only 13, 207 and 36 initial bytes respectively, yet the calls were correct. A change in the generated trace alone is insufficient to identify a cache defect.

**The larger screen found two failures on v2.** Run `python3 scripts/diagnose.py history` to test eight histories with an immediate repeat. Under the default low-effort auto probe, the first three passed. Only three of five additional histories passed. In history 102 the cold call was correct but the repeat hit 4,096 generated tokens after reusing 7,808 of 7,874 input tokens. History 104 ended its first request with `stop` instead of `tool_calls`, with 7,918 prompt tokens and zero cached. It never reached replay. The 14 release checks cover specific regressions. Passing them cannot certify arbitrary tool histories.

The grouped image reproduced both failures. The per-turn stop reasons, input and completion counts, cache hits and recorded reasoning lengths matched the control across all five new histories.

On all three policy-changing sequences, required and named requests reused 0 and 128 tokens respectively. The final auto turn recovered 7,808 tokens. [#71209](https://github.com/vllm-project/vllm/pull/71209) may help when policy changes are common. The Rust frontend would need a separate integration test.

### Prefill and tool replay

The 2,048-token configuration failed the original case on an **immediate** repeat. Switching tool choice between requests was unnecessary. Both versions of history 55 produced a valid 467-token cold call, reused 7,808 of 7,879 input tokens on repeat and stopped at the 4,096-token limit. The cold and repeated reasoning shared the first 226 bytes. On v2 at 1,024 prefill the same repeats finished correctly in 452 tokens.

All rows below use low effort with the same model, tools, histories and limits. Immediate repeats cover 55–57 and 100–104. The four-turn sequences cover 55–57 only. Each sequence stops at the first incorrect turn and counts as one failure. These are **11 sequences over eight distinct histories**.

| Prefill | DSpark | Prefix caching | Immediate | Four-turn | Total | Reported shared KV |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1,024 | 7 | On | 6/8 | 3/3 | 9/11 | 389,690 |
| 2,048 | 7 | On | 5/8 | 0/3 | 5/11 | 361,695 |
| 2,048 | 7 | Off | 7/8 | 2/3 | 9/11 | 361,695 |
| 2,048 | Off | On | 7/8 | 2/3 | 9/11 | 511,051 |

At 2,048, histories 55 and 57 hit the limit on both types of replay. History 56 hit it on the required turn, and 103 hit it on the first cold auto request. Both of those turns had zero cache hits. Histories 102 and 104 passed at 2,048 despite failing at 1,024. The budget affects which inputs fail. Keep the 1,024 default and check real application histories before a change.

Disabling prefix reuse at 2,048 cleared **all four replay cutoffs**. History 56 on the required turn and 103 on its cold turn still failed. The recorded first-turn metrics matched across all 11 sequences with caching on and off. Every cache-off turn reported zero cached tokens. All nine sequences that reached the last turn reproduced the cold reasoning byte for byte. This links four failures to reuse under this configuration. It does not identify a faulty kernel or establish that a cached state was corrupt.

Disabling DSpark at 2,048 while retaining prefix caching also cleared those four cutoffs. The repeat on 55 now reused **7,872** input tokens, up from 7,808. Turning off drafting changed the cache boundary as well. History 56 still failed on its required turn and 104 hit the limit cold. The larger reported pool did not change the 262,144 per-request cap. We did not qualify this configuration for decode speed, long retrieval or images.

To replicate the cache-off control, add `--no-enable-prefix-caching` to an isolated server at 2,048 and pass `--expect-no-cache` to the `replay` and `history` probes. Use `history --seeds {100..104}` for just the five additional pairs. A cache-off diagnosis trades away reuse and is unsuitable for measuring normal cached-agent latency.

### Tool choice and effort

For simple requests that explicitly ask for one tool, try automatic selection with `reasoning_effort="none"`. The server still returned reasoning on every turn in this sample. A named call also worked when the application had already chosen the function. Forcing a specific tool changes what the model can do.

Each cell counts histories where **both** the cold call and its exact repeat met the contract. The first eight histories were the same on both builds. The [selection rule](../../EXPERIMENTS.md#e7--additional-history-failures) advanced one alternative for each type of tool choice to ten new v2 histories. We rotated the order of the settings and never retried a failure.

| Choice and effort | v2, initial | Grouped, initial | v2, new |
| --- | ---: | ---: | ---: |
| Auto, low | 6/8 | 6/8 | 6/10 |
| Auto, minimal | 7/8 | 7/8 | Unmeasured |
| Auto, none | 8/8 | 8/8 | 10/10 |
| Required, low | 6/8 | 6/8 | Unmeasured |
| Named, low | 8/8 | 8/8 | 10/10 |

With minimal effort, history 102 reached the limit cold. With required calls, 56 and 102 reached it on replay. The recorded turn metrics matched between planners across all 40 initial pairs. On the ten new histories, every low-effort auto failure (204, 205, 208 and 209) exhausted the 4,096-token cap **before any cache hit**. The successful repeats reused 7,808 or 7,936 tokens. This test varies synthetic records around a single weather call. It does not measure whether the model can choose among tools or decline an unnecessary call.

To reproduce a single setting, run `python3 scripts/diagnose.py history --choice auto --effort none --seeds {200..209}` in Bash. Omit `--seeds` for the first eight. Keep the low-effort regression probes when evaluating the runtime.

## First-use compilation

The [grouped planner](../../image/patch_grouped.py) reduces the number of distinct expert launch sizes. For 128-row tiles, bounds of 129–192 round up to 192. Other fallback bounds round up to a power of two as in [#69288](https://github.com/vllm-project/vllm/pull/69288). The SM100 kernel path stays unchanged. Use this profile to reduce first encounters with new prompt lengths on the RTX 5090. A warm stock v2 installation can still perform similarly on familiar sizes.

| First screen | Ready | Shared KV tokens | First sweep | First p95 | Over 1 s | Repeat sweep | Repeat p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 | 157 s | 389,690 | 64.027 s | 6,628 ms | 19/20 | 1.325 s | 69 ms |
| #69288 | 140 s | 386,471 | 19.419 s | 5,264 ms | 3/20 | 1.352 s | 70 ms |
| 192-block variant | 140 s | 389,879 | 19.414 s | 5,279 ms | 3/20 | 1.365 s | 71 ms |
| v2 restarted with its compiler cache | 28 s | 389,690 | 1.610 s | 89 ms | 0/20 | 1.361 s | 71 ms |

Each sweep measures 20 independent requests. The time column sums client wall times. The p95 and count over one second use the server's time to first token. The 192-block variant still had stalls around tile and kernel boundaries. The 189-token difference from v2 is too small to treat as a capacity gain. Each new profile passed 6/6 replay sequences, 10/10 exact answers, 10/10 shorter smoke checks and all four concurrent retrievals. Full release qualification uses 14 checks.

### Packaged build

The [Dockerfile](../../image/Dockerfile) built the derived image with networking disabled for the patch step. Inside that image, the planner's SHA-256 was `6abd1175bd1c0ccb3b235b1e111d39cc1b5ac596316c97822ced9868a3470758`, identical to the screened overlay. A new pair of empty caches gave the following results.

| Metric | v2 | v3 |
| --- | ---: | ---: |
| Launch to ready | 154 s | 141 s |
| Reported shared KV tokens | 389,690 | 389,879 |
| First sweep | 64.851 s | 19.418 s |
| First sweep p95 | 6,717 ms | 5,284 ms |
| First tokens taking over 1 s | 19/20 | 3/20 |
| Repeated sweep | 1.380 s | 1.362 s |
| First tokens taking over 1 s on repeat | 0/20 | 0/20 |
| 3,882–3,919 tokens, first token | 268 ms (256–3,434) | 258 ms (255–264) |
| 31,194–31,326 tokens, first token | 4,664 ms (4,583–4,685) | 2,284 ms (2,274–2,287) |
| Four 31K requests, wall time | 11.86 s | 9.51 s |

We sent the same 20 prompts in each sweep, with 128 to 1,024 input tokens and one generated token per request. All 80 requests reported zero prefix hits. The first pass saved 45.43 seconds in total on v3. This measures a sequence of new prompt sizes after startup. Individual requests can still stall for several seconds.

Retrieval values are medians with ranges over five scored requests per size. Each server returned all ten exact answers and all four concurrent answers, with zero prefix hits. The four-request row is one batch per build. One warmup per size did not cover every compiled shape. With the compiler cache reused, the original v2 launch already reached 2,296 ms (2,288–2,305) at 31K.

Single-stream decode was similar across the two builds. Each of five samples per task reached the 1,024-token limit. Median client estimates were 224.2 versus 224.1 tokens/s on prose and 386.3 versus 386.2 on code. Using the same 1,023 intervals and the server's generation duration gave 223.8 versus 223.7 and 385.2 versus 385.0. The mean accepted length reported per request had medians of 2.24 for prose and 3.96 for code on both builds. These capped samples include reasoning and cannot score answer completeness.

### After restart

The same builds restarted with their respective caches. Over the same five retrievals at 31K, median time to first token was 2,303 ms on v2 (2,297–2,313) and 2,288 ms on grouped (2,282–2,298). The corresponding 4K medians were 265 and 258 ms. Prose decode was 223.9 and 223.8 tokens/s. Code decode was 386.0 on both. The large first-use advantage disappeared for these serial requests.

The four-client batch still took 11.66 seconds versus 9.52. On the final request the server reported 4.63 versus 2.50 seconds to the first token. That observation motivated the [repeated batches](../../EXPERIMENTS.md#e8--concurrent-retrieval-after-restart).

### Four concurrent requests

After another restart, we warmed each server once with four simultaneous 31K requests. We then timed five groups of four new prompts and repeated all five with fresh salts. Both planners returned **40/40 exact answers** with zero prefix hits. Input lengths ranged from 31,215 to 31,347 tokens. The grouped arm used the verified planner overlay.

| Batch wall time, median and range | v2 | Grouped |
| --- | ---: | ---: |
| First five groups | 9.593 s (9.528–11.710) | 9.506 s (9.481–9.560) |
| Same five groups again | 9.598 s (9.548–11.753) | 9.534 s (9.516–9.572) |

Most of the difference came from three slow batches on v2. The last requests in those batches waited 6.76–6.78 seconds in the queue, then took another 4.64–4.73 seconds to the first token. The last grouped requests spent at most 2.53 seconds after queueing. The order of concurrent requests varied. The same final prompt (918) figured in two of the slow batches, including one repeat. This sample supports fewer stalls on mixed lengths. It cannot establish a typical two-second saving or identify compilation as the cause of every stall.

## Output agreement

We detected **no change in the selected tokens or reported top-five log probabilities at 2,400 positions** between v2 and the grouped planner. The checkpoint, quantization and sampling settings stayed fixed. All completions reached the 96-token cap. This measures agreement on short continuations. It cannot measure answer correctness or rule out differences on other workloads.

| Greedy raw completions | Prompt count | Positions compared once | Observations per prompt |
| --- | ---: | ---: | ---: |
| Packaged image versus v2, fresh and restarted | 5 | 480 | 8 |
| Byte-identical planner overlay versus v2, restarted | 20 | 1,920 | 4 |

Two passes on each server used fresh salts and zero cached tokens. All 120 observations matched the v2 fingerprints. The arithmetic, code, translation, prose, formatting and retrieval examples form a small synthetic sample. The separate 1,024-token capped chat probes also matched on the hashes of visible output and reasoning, with two distinct tasks repeated five times per launch.

To compare your own prompts, send identical text to each runtime at `/v1/completions` with `temperature=0`, `max_tokens=96` and `logprobs=5`. Add a fresh UUID as `cache_salt` on each request. Require matching prompt lengths, zero prefix hits, one choice, 96 generated tokens and a length stop. Compare the signatures of the two `logprobs` objects.

```python
import hashlib
import json

def signature(logprobs):
    def digest(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    tokens = [digest(token) for token in logprobs["tokens"]]
    top = [{digest(token): value for token, value in group.items()}
           for group in logprobs["top_logprobs"]]
    data = [tokens, logprobs["token_logprobs"], top]
    return digest(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False))
```

## Expert operators

The test ran the real GPU routing and projection kernels on synthetic tensors, with top-8 routing to 128 experts. It covered both NVFP4 and MXFP8, both projections (`N=2304`, `K=2304` or `1152`), random routing and routing biased toward eight experts, and 8, 384, 385, 768, 769 and 1,024 input tokens. It compared each routed row with its original token and top-k position so that physical row allocation order could vary.

- Both grouped planners preserved all expert IDs, routing weights and projection output bytes in 48/48 cases each. Across all 1,024 sizes, both retained the original tile and sufficient output rows. Each had nine possible (tile, block count) pairs per format compared with 203 for v2. These counts describe the planner's choices. Actual compiler activity also depends on other kernel arguments.
- [#70465](https://github.com/vllm-project/vllm/pull/70465) matched v2 in 24/24 NVFP4 cases and only 1/24 MXFP8 cases. At 1,024 input tokens the two MXFP8 projections took a median 467 and 244 µs, down from 1,152 and 585 µs. At eight tokens the corresponding times went from 178 and 89 µs to 175 and 87 µs. These are isolated CUDA event measurements with resident random inputs, six samples per version, 20 calls per sample in repeated ABBA order.
- [#77357](https://github.com/vllm-project/vllm/pull/77357) on top of #70465 matched the latter in 48/48 cases. Its median projection changes at eight and 1,024 tokens were all within 2% in either direction.

The native MXFP8 operator failed both cold requests for history 56 on **each of two completed launches**. All four stopped at 4,096 generated tokens, with 7,910 input tokens and zero prefix hits. The second release fixture caught this regression. History 55 still passed, as did a separate greedy comparison of five 96-token raw completions. All 480 chosen tokens matched v2, but the mean absolute change in chosen-token log probability was 0.00125 and the maximum was 0.02247. Both grouped planners instead matched the chosen tokens and reported top-five log probabilities at all 480 positions. This small screen cannot establish general quality or BF16 parity.

## Gateway validation

We tested `inkling-2-mini` through llama-swap v263 (`e33e97b`) at `http://127.0.0.1:8000/v1`. Both runtimes used the same 14 verified checkpoint files, launch flags, GPU and 1,024-token prefill budget. We checked the running image, mounted cache and installed planner hash. The local grouped image ID was `sha256:d3d5466b6774b0d54cba8aaeed872679698d3a31de64479f14906dff1270fc3c`.

- **Output agreement.** Stock v2 matched all [25 reference fingerprints](#output-agreement) once and grouped matched all 25 twice. Each pass covered the same 2,400 generated positions, including chosen tokens and top-five log probabilities at temperature zero. Both runtimes answered all five exact-answer questions correctly at both low and high effort. These samples cannot rule out other quality differences. Both builds still have the [two known tool failures](#prefill-and-tool-replay) outside the release suite.
- **Uncached requests.** Grouped passed all ten scored retrievals at roughly 4K and 31K tokens plus two warmups. Median server time to first token was 252 ms and 2,271 ms respectively. The 20-size sweep took 19.351 s on first use and 1.405 s on repeat. Stock already had a warm compiler cache, so use the [isolated comparison](#first-use-compilation) for first-use differences.
- **Release suite.** Grouped passed [14/14 checks](../../README.md#validation). Both tool histories started with zero cached tokens and reused 7,808 of 7,879 and 7,808 of 7,910 on replay. Uncached retrieval succeeded at 251,734 input tokens. Four concurrent streams returned the correct codes. The mixed test answered 251,697-token and 31,317-token lookups and identified the image quadrants in 51.38 s, with 3.64 s of client overlap. Peak GPU usage was 29,370 MiB across 99 samples with zero sampling errors. All four speed samples reached the 1,024-token cap and count only as throughput probes.

The first validation process was interrupted after the output, retrieval and shape probes. We retained those completed measurements, verified and unloaded the idle instance, and ran all 14 release checks from scratch on a fresh instance of the same image. The partial suite contributes no checks to the total.

The grouped runtime reported 389,879 shared KV tokens on all three launches. Time from the first gateway request to a correct arithmetic answer was 140.70 s with an empty compiler cache and 28.56 s on each of two subsequent launches. Stock v2 reported 389,690 tokens and took 28.56 s with its existing cache. These times include model loading and answer generation.

After a targeted unload, grouped passed arithmetic and both tool replays again. We kept `v3` as the [gateway default](../../examples/llama-swap.yaml), verified the model was unloaded and retained both images and caches for [rollback](../../README.md#switching-runtimes).

## v3 release benchmark

With warm compiler caches, **median decode changed by less than 0.1%** for all three workloads. The [first-use comparison](#packaged-build) measures a different cost, the time spent serving new prompt sizes after a fresh install.

### Protocol

We ran v2 and v3 through llama-swap v263 on the same RTX 5090. Both used the same pinned checkpoint, vLLM build and launch settings, each with its own warm compiler cache. We verified the running image, planner, tokenizer and server arguments. A single client sent one request at a time. Every request reported zero cached prompt tokens.

We used the [generation default](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/generation_config.json) of temperature 1.0 and the [template default](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/chat_template.jinja) of high reasoning effort (0.9). Each build completed a separate pilot with different seeds. We restarted each server before its measured run, verified readiness, then excluded three 192-token warmups per build. We used the same prompts, schemas, seeds and cache salts in both measured runs, with a different salt for every trial.

Each category covers five distinct tasks with one matched seed per task. Values are medians, with the observed minimum and maximum in parentheses. The ranges show how much tasks differ. One seed per task cannot establish repeatability. All 30 full responses stopped naturally within 50,000 generated tokens, including reasoning. We verified strict JSON types and values. The prose and code checks cover output shape only. We did not execute generated code.

### Single-stream generation

The tasks cover technical and creative writing, schema-constrained records and coding tasks such as implementations with tests. All 15 pairs had byte-identical visible answers. One task per build fell outside the 500 to 1,500 visible token target. We kept both 398-token SQL answers in the results.

| Workload | v2 all, tok/s | v3 all, tok/s | v2 visible, tok/s | v3 visible, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Prose | 292.9 (235.6 to 384.2) | 293.0 (235.6 to 384.3) | 448.9 (217.9 to 639.2) | 449.3 (218.0 to 640.6) |
| Structured JSON | 594.1 (561.1 to 689.5) | 594.3 (561.1 to 689.5) | 718.2 (711.2 to 728.3) | 718.4 (711.3 to 729.3) |
| Code | 437.3 (327.4 to 458.9) | 437.4 (327.4 to 459.1) | 573.8 (493.5 to 679.2) | 574.1 (493.7 to 680.0) |

We estimate the rate for all generated tokens, including reasoning, as `(completion tokens - 1) / (stream end - first generated output)`. For the visible rate we retokenize the complete answer with the served tokenizer, without special tokens, and use the same formula starting at the first visible text. Stream chunks can contain multiple tokens. First visible time includes the wait for reasoning. Total time runs from the client request to stream completion.

| Workload | v2 first visible, s | v3 first visible, s | v2 total, s | v3 total, s |
| --- | ---: | ---: | ---: | ---: |
| Prose | 7.39 (3.84 to 41.10) | 7.39 (3.83 to 41.08) | 8.83 (7.02 to 42.05) | 8.82 (7.01 to 42.03) |
| Structured JSON | 1.57 (1.22 to 2.12) | 1.57 (1.22 to 2.11) | 2.91 (2.57 to 3.38) | 2.90 (2.58 to 3.37) |
| Code | 3.82 (1.51 to 17.79) | 3.82 (1.50 to 17.78) | 5.31 (2.09 to 19.57) | 5.31 (2.09 to 19.56) |

The longest prose response generated 16,124 tokens, including 15,504 reasoning tokens, for 613 visible tokens. That answer first appeared after 41.10 seconds on v2 and 41.08 seconds on v3. Generated totals include control tokens. Across the five tasks in each category, both versions had the same lengths.

| Workload | Generated tokens | Visible tokens | Reasoning tokens |
| --- | ---: | ---: | ---: |
| Prose | 2,553 (1,632 to 16,124) | 712 (613 to 837) | 1,903 (890 to 15,504) |
| Structured JSON | 1,704 (1,628 to 1,835) | 932 (737 to 1,086) | 782 (610 to 960) |
| Code | 2,304 (874 to 7,409) | 872 (398 to 1,133) | 1,443 (469 to 6,366) |

The change in the category median and the median of the five individual percentage changes are separate calculations. We used unrounded rates for both. Changes this small cannot establish a practical speed advantage.

| Workload | Change in median decode | Median paired change | Tasks faster on v3 |
| --- | ---: | ---: | ---: |
| Prose | +0.04% | +0.04% | 5/5 |
| Structured JSON | +0.05% | +0.03% | 5/5 |
| Code | +0.02% | +0.02% | 5/5 |

DSpark accepted the same mean lengths on the paired tasks. The table shows median values as v2 → v3. We estimate round time by dividing the elapsed generation time by the number of speculative steps reported by the server.

| Workload | Reasoning, tok/s | Tokens per draft round | Client ms per round |
| --- | ---: | ---: | ---: |
| Prose | 261.3 → 261.4 | 3.03 → 3.03 | 10.36 → 10.36 |
| Structured JSON | 486.4 → 486.6 | 6.30 → 6.30 | 10.65 → 10.65 |
| Code | 359.8 → 359.9 | 4.58 → 4.58 | 10.44 → 10.44 |

### Uncached prefill

Every lookup returned its exact code, with zero cached tokens and a natural stop within the 4,096-token allowance. Effective prefill divides the prompt token count by the client wait for the first generated reasoning or answer text. An empty stream event does not count.

| Input tokens | Runs per build | v2 prompt tok/s | v3 prompt tok/s |
| --- | ---: | ---: | ---: |
| 3,887 to 3,906 | 3 | 13,520 (13,000 to 14,605) | 14,362 (14,003 to 14,368) |
| 31,136 to 31,309 | 3 | 13,378 (13,323 to 13,442) | 13,427 (13,388 to 13,516) |
| 127,689 | 1 | 8,174 | 8,171 |
| 251,720 | 1 | 5,355 | 5,357 |

At 4K the median rose by 6.2% with overlapping ranges. Each of the two longest rows represents a single observation per build. Startup reported 389,690 shared KV tokens on v2 and 389,879 on v3. The 189-token difference is negligible. The context limit remains 262,144 tokens per request.

## Reproduction

- Read the [experiment plan](../../EXPERIMENTS.md). Use one server at a time and the exact installed checkpoint and digest. Warm the frontend with one short arithmetic request before the shape sweep.
- Run `python3 scripts/diagnose.py shapes` before other requests on the new server. Calibration accounts for the template. Both passes cover the same 20 prompt lengths from 128 to 1,024 with zero cached tokens and exactly one generated token. The first pass can include compilation. Report total client wall time over the individual requests and the nearest-rank p95 of server time to first token.
- Run `python3 scripts/diagnose.py prefill` for the two scored retrieval sizes. The 31K inputs use [haystack](../../scripts/smoke.py), 19,000 words, seeds 500–504, and the code `LINK-{seed}-RSS`. Seed 444 warms up each size. The screen uses low effort, temperature zero, 1,024 maximum generated tokens and fresh salts. Require a natural stop, the exact code and no cached prompt tokens. The original measurements interleaved the pairs with two decode samples. The standalone command runs retrieval alone.
- For single-stream decode use the two [speed prompts](../../scripts/smoke.py) at temperature zero and low effort with a fresh salt and a cap of 1,024 completion tokens. Use one warmup, then five measurements per task. The rate estimate uses the first through last generated client event and includes reasoning. Capped samples measure throughput only.
- Each measured launch records its actual image, arguments, cache, source hashes and reported shared KV. Raw logs remain outside the repository. Two foreground jobs were interrupted. We excluded the partial MXFP8 timing run. The second interruption happened before the 2,048-token server received any scored requests. The final run reused the verified private caches. No startup or first-use estimate comes from that interrupted server.
- We audited 15 completed server launches, separately checked the packaged launcher and verified removal of the temporary containers, derived image and private compiler caches. These isolated runs left the installed gateway configuration unchanged.
