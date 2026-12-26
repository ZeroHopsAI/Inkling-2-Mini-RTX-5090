# RTX 5090 experiment log

## December 25, 2026 | First evaluation plan

The initial control and rollback was [stock v2](config.sh). Use a single 32 GB RTX 5090, TP/PP/DP 1, the pinned checkpoint, Rust frontend, four slots, 262,144 cap, 1,024 prefill, FP8 target KV, BF16 draft KV and probabilistic DSpark-7 unless specified. Isolate direct test launches and caches. No changes to the gateway. The [December 22 validation](validation/2026-12-22/README.md) is historical context. Collect a fresh control for each comparison.

| ID | Change and prediction | What would rule it out |
| --- | --- | --- |
| E1 | Retest the original Oslo replay and two other histories. Compare immediate replay with auto, required, named, auto. A failure immediately after auto would rule out a required or named turn as a necessary cause. | No reproduced failure at 2,048 makes attribution inconclusive. Record cache boundaries and first differing reasoning byte. Change only prefill, draft or prefix caching per comparison. |
| E2 | Low effort reduces time to first visible text on five short, exact-answer tasks. Pair by task, alternate order, temperature 0, private cold prefixes, 4,096 generated tokens including reasoning. | Any lost correct completion or slower median. Count missing answers and cutoffs as failures. No claims about open-ended writing or long reasoning. |
| E3 | [#70465](https://github.com/vllm-project/vllm/pull/70465) alone reduces uncached time to first token at about 31K. Compare the pinned image with only the SM120 expert operator changed. | Inconsistent gain on repeat launches, loss of correctness, or a new replay failure. Also check shorter prompts, single-stream decode, startup, capacity and mixed traffic. |
| E4 | [#69288](https://github.com/vllm-project/vllm/pull/69288) and the [192-block variant](IMPROVEMENTS.md#planner-calculation) reduce new-shape stalls. Test each independently against v2. | Similar first-sweep latency, smaller cache pool, wrong answers or a slower repeated sweep. Keep first-use and warmed tests separate. |
| E5 | 1,280 or 1,536 prefill may preserve replay where 2,048 failed. Compare 1,024 and 2,048 without a draft, and the failing profile without prefix reuse. | Any invalid turn, thin cache hit on an exact repeat with caching on, or reduced long-context reliability. A diagnostic control is insufficient for promotion. |
| E6 | Screen [#77357](https://github.com/vllm-project/vllm/pull/77357) on top of E3 and [#70466](https://github.com/vllm-project/vllm/pull/70466) on v2 if compatible. | No consistent prefill or decode improvement, or evidence of quality or memory regression. Require operator-level verification before adoption. |

Use [diagnose.py](scripts/diagnose.py) for E1 and E2. Each history has its own salt per sequence. Each turn must produce exactly one valid call. Require zero cold tokens served from cache and at least 90% reuse on repeats with caching on. Cache-off runs must report zero reuse. Preserve failures, stop reasons and observed token counts. Never run generated code or call tools.

For performance, use fixed prompt IDs and matching observed lengths. Record pilot, new-shape, repeated and scored trials separately. Keep the 1,024-token capped decode probes separate from completed answers. Alternate launches for confirmation, collect at least five observations per side, report medians and ranges, and treat small differences within variation as inconclusive. Save compact findings here or in the linked validation report. Keep raw logs outside the repository.

Stop on unexpected ownership, storage pressure, an unusable control, completion of the planned screen or the bounded research budget. Use existing weights and local digest only. Allow 40 GiB of free Docker storage and 10 GiB of workspace headroom before launch. Remove only experiment-owned containers and temporary caches, then verify release. Keep all defaults until a finalist passes the [promotion rule](IMPROVEMENTS.md).

## December 26 | Initial control and screening

- E1 passed on v2 across all six sequences. For the original history, immediate replay and the policy-changing sequence each reused 7,808 of 7,879 prompt tokens. The [release check](scripts/smoke.py) now also covers history 56.
- E2 supported for this screen. The bounded client produced visible text earlier in all 15 pairs over three launches, with every answer correct at both effort levels. See [measurements and limits](validation/2026-12-26/README.md#short-answers).
- E3 ruled out for default use. The original replay passed but both cold requests for history 56 exhausted the cap. A second launch was interrupted during timing and excluded. Cleanup of the original containers and temporary volumes was verified before resuming the remaining work.
- E4 retained as an opt-in build. The power-of-two planner gave up 3,219 reported shared KV tokens. The 192-block variant recovered that capacity, preserved projection bytes in 48/48 cases and reduced the fresh sweep from 64.851 to 19.418 seconds on confirmation. Both builds passed 14/14 but shared two additional tool failures. [Measurements and limitations](validation/2026-12-26/README.md#packaged-build).
- The full no-draft plan in E5 includes five repeats of each capped decode task, a quadrant image and one 251K cold retrieval per prefill budget. The bounded follow-up below covers replay only. A replay result alone cannot qualify a fallback.

### Confirmation plan

The 192-block planner passed the initial projection, serving and replay screens. Build it from the pinned image and verify the installed module against the tested overlay. Repeat the fresh-cache sweep, default release suite and scored probes against a new v2 control. Compare both again after restarting with their own compiler caches. Also run immediate cold and cached calls on five additional histories, seeds 100–104, on both fresh servers. These are new histories for the same task. Count failures on either turn and keep this result separate from the original three histories.

### E7 | Additional history failures

The second v2 control passed the full release check, yet only 3/5 extra immediate sequences passed. History 102 was correct cold and hit the limit on replay. History 104 ended with an unexpected `stop` on its first auto turn. The grouped build had started loading when this extension was specified.

- Carry the five extra histories into the prefill, no-draft and cache-off controls. Add a 1,024-token cache-off control. An error on the first cold turn cannot be attributed to a preceding cache hit.
- On the same eight histories, compare immediate auto at low, minimal and no reasoning effort. Separately test required and named at low effort. Keep all other inputs fixed, including the 4,096-token cap. A forced call is useful only when the application requires it.
- On v2, carry the better of minimal and no effort for auto, and the better of required and named at low effort, into fresh histories 200–209 alongside auto at low effort. Rank by completed pairs, then fewer total generated tokens on those pairs. Rotate request order by history. Count all failures without retry. A sequence passes only if both calls satisfy the exact contract. Preserve the original approval criteria for a default change.

Both planners produced matching results across the 40 initial pairs. On the ten new v2 histories, auto at low effort passed 6/10, auto at `none` passed 10/10 and named at low effort passed 10/10. Keep tool choice under application control. The [full breakdown](validation/2026-12-26/README.md#tool-choice-and-effort) records what each failure rules out.

### E8 | Concurrent retrieval after restart

The first four-client batch still differed across restarts even though serial 31K latency converged. The final request had a longer server processing time on v2. Reuse each planner's own compiler cache and restart the workers, using the byte-identical tested overlay for the 192-block build. Warm once with seeds 800–803. Score five synchronized groups of four 19,000-word retrievals, seeds 900–919. Repeat those five groups with fresh salts. Require exact answers and zero prefix hits. Compare full batch wall times, queue time and last-finishing server TTFT. Inspect dispatch order because concurrent arrivals can produce different shapes even for identical prompts. A gap that disappears after reuse supports a first-use benefit only.

Both servers returned 40/40 exact answers. The [matched batches](validation/2026-12-26/README.md#four-concurrent-requests) had similar medians. Three v2 batches took over 11.6 seconds. All grouped batches finished within 9.58 seconds.

### E9 | Output agreement

After an interruption during the 2,048-token server startup, prioritize output agreement, the E8 batches and the three 2,048 replay controls. The interrupted server sent no scored requests. The final run has a 15-minute window to start comparisons and a 20-minute overall limit.

Use the same two servers as E8. On each, compare 20 new raw completion prefixes at temperature zero, capped at 96 generated tokens with the top five log probabilities. Include arithmetic, code, short retrieval, translation, prose and structured formats. Repeat each once. Check identical inputs, zero cache hits, stop reasons and repeatability before comparing the chosen tokens and log probabilities. Count repeats separately. Exact agreement is evidence against a change on the tested inputs. It cannot establish whether the completion is correct.

All 20 additional completions and all five original completions agreed at every position. The [agreement report](validation/2026-12-26/README.md#output-agreement) explains the test settings, fingerprint calculation and limits.

### Results and remaining work

The [replay controls](validation/2026-12-26/README.md#prefill-and-tool-replay) completed E1. At 2,048, immediate repeats reproduced the failure. Disabling either prefix caching or DSpark cleared four repeat cutoffs. Both controls still failed two sequences. Keep 1,024 prefill and DSpark-7.

E5 has replay data only for 2,048 without a draft. The 1,024 cache-off and no-draft controls, intermediate budgets and full fallback qualification remain open. E6 reached the operator comparison for #77357. The serving comparisons for #77357 and #70466 and the text-only profile remain open. Prioritizing E8 and E9 kept the final run within the time limit. These were isolated comparisons. The [subsequent gateway validation](validation/2026-12-26/README.md#gateway-validation) qualified `v3` as the default with stock v2 retained for rollback.
