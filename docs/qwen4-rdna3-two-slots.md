# Qwen4 two-slot experiment on the RX 7800 XT

Linux, gfx1101, ROCm 10.2, one 16 GB GPU, Qwen4-35B-A3B Avalon IQ4K, Q8_0 MTP. Base [2d0c982a46](https://github.com/freriadoc/Avalon/commit/2d0c982a46b944f021ef7b414eb073f3ff7f57e0). These are single-host results from synthetic English and code-like archive continuations. Code and measurements were developed with Codex.

## One active client, asymmetric work and handoff

Additional synthetic tests on [d3d333d](https://github.com/Mittyman2001/Avalon/commit/d3d333dbf9f695be40450467c771914d93628d43), using the full Q8 profile below. Direct loopback, two independent histories, split caches, 131,072 tokens per slot. The same-fork one-slot control has 131,072 total context and otherwise the same draft depth 3, prompt batch 4,096, Q8 target and draft, shared head, 256 draft suffix and QSA gather. The optimized single comparison uses base 2d0c982a46 at 163,840 with an 8,192 batch and adaptive depth 4. Two consecutive warm 1,024-token replies per point, only slot 0 generating. No model or serving settings outside the test processes were changed.

| Input | Optimized single | Same fork, one slot | Same fork, two slots with one idle |
|---:|---:|---:|---:|
| 4,096 | 182.3 | 164.6 | 160.0 |
| 8,192 | 181.9 | 167.0 | 163.2 |
| 16,384 | 179.5 | 163.9 | 153.8 |
| 32,768 | 178.4 | 164.0 | 140.6 |
| 65,536 | 175.7 | 158.8 | 154.7 |
| 98,304 | 169.7 | 159.5 | 146.8 |
| 125,600 | 172.2 | 129.1 | 148.2 |

The one-slot control at 125,600 had a 114.1 tokens/s reply with 53.7% acceptance. The apparent reversal there needs a larger sample. A restart at 32K gave 176.1 on optimized single and 136.7 on dual with one idle.

On nine combinations from 16K+4K to 125,600+125,600, slot 0 retained 49–57% of optimized single speed while both clients generated. One warm 1,024-token pair per combination. At 32K+8K it gave 100.8 and 100.1 during common generation. A cold 8K arriving 1.25 s into the primary's 2,048-token reply took 3.19 s to first output. The primary managed only 6.6 tokens/s during that prefill, despite the steady 200.9 combined rate when warm. With a 2,048 prefill slice, the nine active-primary trials gave a median 5.3 primary tokens/s during prefill and a worst output gap of 0.98 s. After the helper's 128th commit the primary took a median 0.95 s for its next 128-token window. Steady decode, prefill contention and full request time give different answers.

In two runs of 20 consecutive background stream cancellations, the primary finished all 12,288 tokens and recalled the right marker with 45,055 of 45,093 transcript tokens reused. Plain SSE, no conversation header, wait for slot 1 to become idle on /slots, replace the interrupted request with an unrelated short prompt. Median release was 85–86 ms with a 96 ms worst observation across these runs. Median disconnect-to-first-replacement-output was 561–562 ms, p95 820–835 ms, worst 845 ms. The replacement mix was half ~63-token and half 2K input. Replaying the interrupted 4K requests after that used zero prefix tokens. No foreign marker was observed. Markers do not establish general isolation. Original unconstrained answers often added formatting and missed strict grading. The separate shape-constrained run passed 20/20 replacement responses and 10/10 research restarts. API-level cancellation completion keyed by task and an optional active-decode budget during prefill would help scheduling.

### Secondary admission and structured work

The same full dual profile ran a 3,072-token primary stream with repeated short JSON verifications on slot 1. At 32K+8K, the two idle controls both measured 141.6 tokens/s for slot 0. With about 8,140 prompt tokens reused per helper request, slot 0 ran at 82.0 tokens/s with no delay, 118.9 with a 2 s wait after each response, 129.8 at 5 s, and 136.5 at 10 s. The helper finished 39, 9, 4 and 2 correct requests during those primary streams. Reprocessing a cold 8K every time left the primary at 21.2 tokens/s. At 125,600+8K the analogous warm and cold back-to-back numbers were 76.8 and 20.9. The client applied all admission delays.

Testing adaptive draft depth four on the two-slot server raised the 32K idle-builder midpoint to 148.4 but a single paired run fell to 140.9 combined in overlap. Reducing the context to 81,920 each did not rescue adaptive four (143.0 combined). Fixed three at that smaller context reached 208.1. Start with fixed three for this hardware and concurrent decode. These are exploratory points.

On a separate strict synthetic agent exercise with explicit system instructions, no prompt reuse and temperature zero, the two-slot engine scored 12/32 versus 13/32 serial. Fifteen of the dual failures contained correct JSON wrapped in a fenced block. Constraining the answer shape with JSON Schema, leaving tool selection unconstrained, raised this to 28/32 dual and 27/32 single. With low reasoning effort and a larger reply budget, both passed the same 30/32. This was two runs of 16 correlated checks including two-call chains, independent instructions and ~19K retrievals. The result cannot establish general quality parity. No grader was relaxed.

## Short conversations

Start with 163,840 total context and split KV. The following uses a draft with two duplicated weights omitted and 127,947 enabled draft IDs. The full target vocabulary remains available. Both omitted weights matched the target byte for byte. See below for the conversion and digests. The 200 tokens/s observation is **combined**. It does not describe long input, arbitrary requests or the throughput of each client.

```sh
GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256 ./llama-server \
  -m models/Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf \
  -md models/q1-shared.gguf --spec-draft-vocab models/english-code.bin \
  --parallel 2 --no-kv-unified -c 163840 -b 4096 -ub 4096 -fa on --jinja --cache-ram 0 \
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -ubd 1024 --spec-type draft-mtp \
  --spec-draft-n-max 3 --host 127.0.0.1 --port 18087
```

Use two different histories of 4,096 tokens each after templating. Prime each pinned slot with one generated token and resubmit both together. Use temperature 1, top-p 0.95, top-k 20, min-p 0, repeat penalty 1, no thinking, seed 934615 plus slot number, prompt reuse on, EOS suppressed, 1,024 generated tokens each. Divide 2,048 final completion tokens by the time from the first submission until both responses finish. Reconcile usage against predicted counts. Results vary with the text and acceptance rate.

| Draft | Combined wall tokens/s |
|---|---:|
| Full Q8_0 head on upstream | 172.0 |
| Shared embeddings and head on upstream | 187.3 |
| Shared with 127,947 draft IDs on upstream | 201.9 |
| Same smaller vocabulary on the experimental build, three rounds | 196.6, 206.1, 205.1 |

The first three are individual screening runs. One 57,344-ID selection using early tokenizer merges reduced acceptance enough to lose throughput. The experimental build at [5cc9ca4](https://github.com/Mittyman2001/Avalon/commit/5cc9ca4a4ccabd8c6da78a0c223bc7a9e66e0aa0) includes the opt-in experiments below. Replay and split gathers were off in this table. In a separate run with generation tracing, two client pairs through a local role-aware proxy achieved 207.5 and 205.1 tokens/s in the common generation interval. Those corresponding wall rates were 205.1 and 203.2.

## Two one-hour Q8 runs

Two independent engine starts, each with 45 cycles. Same fixed depth 3, 256-row draft prefill suffix, [Q/K correction](https://github.com/Mittyman2001/Avalon/commit/d3d333dbf9f695be40450467c771914d93628d43), split Q8 caches and dual replay disabled. Input rotated between 4,096, 32,768 and 125,600 tokens per client. Each cycle primed both histories separately, ran one direct and one proxied concurrent pair at 1,024 outputs each, then checked short histories, tools and 4,096-token retrievals. The 32K cycles also introduced a cold history while a peer was generating, in both directions. Every third cycle tested cancellation during prefill and decode. Engine startup was about 13 seconds. These are diagnostics. **Both runs missed the strict answer-quality requirement.**

| Input each | Warm pairs | Pair wall median | Wall ≥200 | Overlap median | Overlap ≥200 | Slower overlap median | Worst overlap | Median warm TTFT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 60 | 202.75 | 47 | 204.57 | 49 | 101.59 | 163.37 | 58 ms |
| 32,768 | 60 | 199.72 | 23 | 202.22 | 56 | 100.38 | 199.54 | 83 ms |
| 125,600 | 60 | 186.76 | 0 | 189.61 | 0 | 94.21 | 161.78 | 127 ms |

During 60 mixed arrivals the new 32K client took a median 12.59 seconds to first output. The largest peer output gap was 0.89 seconds. With no active peer the cold medians were 1.26 / 10.04 / 41.66 seconds. Median prompt rates were 3,268 / 3,268 / 3,019 tokens/s at the three depths.

All 60 cancellation-and-replacement checks, 360 tool checks and 180 lookups passed. No foreign marker was observed. Of 720 short exact-code questions, 27 missed one particular code (27/360 for that prompt, 0/360 for the other). The 27 misses remain failures. They included 20 with zero cached tokens and seven with 66 cached tokens. One-slot and non-speculative controls also missed that short prompt. No guard stopped either run and the host reported no swap writes. Both lifetimes were excluded from the qualifying tables. This sample cannot establish application quality or isolation beyond the tested cases.

## Two full Q8 caches with the corrected Q/K mapping

Use the fixed-depth command below on [d3d333d](https://github.com/Mittyman2001/Avalon/commit/d3d333dbf9f695be40450467c771914d93628d43) with `-ctk q8_0 -ctv q8_0`. Leave dual replay off. This keeps 131,072 tokens per slot, full target vocabulary, Q8_0 target and draft KV, and the same IQ4K model. I enabled generation tracing, speculative timing and hosted-expert counters for measurement. Two direct pairs followed by one through a local role-aware proxy per depth, 1,024 outputs each, one engine start. Rates in tokens/s. Cold requests prime one slot at a time, then warm requests reuse both histories.

| Input each | Pair wall | Combined in overlap | Slower client in overlap | Cold tokens/s | Cold TTFT | Warm TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 202.5–204.9 | 204.7–207.1 | 102.0–102.6 | 2,738–3,291 | 1.25–1.50 s | 42–133 ms |
| 32,768 | 197.6–202.1 | 200.9–204.4 | 98.7–102.2 | 3,262–3,270 | 10.03–10.06 s | 54–115 ms |
| 125,600 | 134.1–188.7 | 145.8–192.3 | 53.5–95.6 | 2,975–3,040 | 41.37–42.28 s | 89–173 ms |

At 125,600 the three wall rates were 188.7, 134.1 and 184.5. In the low round one stream accepted only 592/1,289 draft tokens while the other accepted 743/837. When a new 32,768-token history arrived during generation, first output took 12.57–12.59 s. The active peer's longest output gap was 0.87 s, with p95 up to 0.80 s **during** prompt processing.

This start passed 14/14 synthetic checks including independent 125,600-token retrievals, history swaps, automatic placement, and direct and proxied tool calls. After a disconnect the engine released the slot in 0.15 s during decode and 1.38 s during prefill. A replacement finished with the peer still generating. Earlier Q8 and Q4 starts occasionally missed a separate short exact-code request. This also occurred with the old one-slot setup and with speculation disabled. None of those misses contained the other session's marker.

I compared only cache precision with speculation disabled and the same IQ4K weights on five 1,000-token samples. Across 2,495 scored positions Q8_0 repeated exactly. Q4_0 keys and values changed 127 top choices (94.91% agreement), with perplexity 2.7123 vs 2.7007 for Q8_0. A top choice changing does not establish whether a task succeeds.

## Fixed depth 3 with a shorter draft history

This run kept the [ordered cache writes](https://github.com/Mittyman2001/Avalon/commit/e457ad35e5534ee405c908f14bfd8c52cd5378f3), the target's full history and its full output vocabulary. It used 2 × 131,072 context, Q4_0 target and Q8_0 draft KV, split KV, fixed depth 3, shared Q1 and 127,947 proposal IDs. Set `LLAMA_MTP_WINDOW=256`. On this revision the [prompt path](https://github.com/freriadoc/Avalon/blob/2d0c982a46/common/speculative.cpp#L2594-L2606) takes a suffix of **each eligible prompt batch** for the draft. It does not cap the entire draft history at 256. This is separate from the mixed prompt limit and the target KV precision.

```sh
LLAMA_MTP_ADAPT=0 LLAMA_MTP_WINDOW=256 LLAMA_QSA_SPLIT_GATHER=1 \
LLAMA_QSA_SPLIT_MARGIN=3 LLAMA_SERVER_PREFILL_SLICE=2048 \
GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256 build/bin/llama-server \
  -m models/Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf \
  -c 262144 -b 4096 -ub 4096 -fa on -ctk q4_0 -ctv q4_0 \
  --parallel 2 --no-kv-unified --cache-ram 0 --jinja --host 127.0.0.1 --port 19055 --metrics \
  -md models/q1-shared.gguf --spec-type draft-mtp --spec-draft-n-max 3 \
  --spec-draft-p-min 0 -ubd 1024 -ctkd q8_0 -ctvd q8_0 --spec-draft-vocab models/english-code.bin
```

Two direct rounds and one through a private role-aware proxy at each depth on the same process. Each warm request generated 1,024 tokens with the forced-length sampler above. Common-window rates use per-sequence generation traces. Per-client cold prefill is the server's prompt rate in two successive zero-cache primes. Warm time to first output is the minimum and maximum across both clients. Rates are tokens/s.

| Input each | Pair wall | Simultaneous | Slower client during overlap | Cold prefill | Warm first output |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 201.6–205.4 | 204.7–207.3 | 101.1–102.6 | 2,710–3,275 | 39–135 ms |
| 32,768 | 203.6–204.1 | 206.2–206.8 | 102.5–102.9 | 3,260–3,280 | 53–111 ms |
| 125,600 | 187.1–189.1 | 189.5–192.3 | 94.6–95.8 | 2,995–3,061 | 89–164 ms |

A separate untraced start without the mixed limit gave 187.5, 186.3 and 191.9 wall tokens/s at 125,600. During a cold 32K arrival with the 2,048-row limit the active stream had a worst gap of 0.86 s and the arriving client's first output took 12.39 and 12.49 s. The main process passed 14 checks including 125,600-token independent retrieval, direct and proxied tools, history swaps and automatic placement. Cancelling a request during generation or prefill let a replacement finish alongside the peer.

## Results with the recurrent cache ordering fix

These runs use [e457ad3](https://github.com/Mittyman2001/Avalon/commit/e457ad35e5534ee405c908f14bfd8c52cd5378f3), shared Q1, 127,947 draft IDs, fixed depth 3, split KV, draft Q8_0 and a split gather margin of 3. Use the short recipe above, set `LLAMA_QSA_SPLIT_GATHER=1 LLAMA_QSA_SPLIT_MARGIN=3 LLAMA_MTP_ADAPT=0`, and add `--spec-draft-p-min 0`. Keep dual replay off. For the long profile change total context to 262,144 and both target KV types to `q4_0`. The short build also used `LLAMA_SERVER_PREFILL_SLICE=2048`. The long run below left the prefill limit unset. Each pair generated 1,024 tokens per client with the same test settings. The first round at each depth was direct, followed by one or two pairs through the private proxy. Ranges cover all those rounds in one process per profile.

| Context per client | Target KV | Input each | Pairs | Wall tokens/s | Simultaneous tokens/s | Slower client in overlap |
|---:|---|---:|---:|---:|---:|---:|
| 81,920 | Q8 | 4,096 | 3 | 203.2–207.1 | 206.0–208.5 | 99.8–103.9 |
| 81,920 | Q8 | 32,768 | 3 | 193.0–196.7 | 196.3–198.4 | 96.1–98.9 |
| 131,072 | Q4 | 4,096 | 3 | 188.2–206.8 | 191.9–208.6 | 89.3–103.4 |
| 131,072 | Q4 | 32,768 | 3 | 192.0–196.6 | 194.0–198.7 | 95.9–98.9 |
| 131,072 | Q4 | 125,600 | 3 | 150.5–165.9 | 154.1–171.0 | 71.0–82.8 |

The two profiles each passed 14 short-fact, remapping, automatic placement, direct and proxied tool, and independent retrieval checks. Retrieval depth was 32,768 and 125,600 respectively. Both profiles also passed replacement during active peer generation after a client disconnected during decode and during a 32,768-token prefill. These are synthetic checks. The 200 figure is aggregate throughput on short, warm histories. Draft acceptance can change considerably even in repeated trials.

## Long conversations

At 125,600 input tokens per client, 1,024 generated each, Q4_0 target KV, Q8_0 draft KV, full Q8_0 draft, depth 1 and 262,144 total context, the unmodified base gave 78.7 and 79.4 combined wall tokens/s with split KV, versus 124.9 and 137.6 with `--kv-unified --kv-unified-per-slot 131072`. One fresh start per layout, two measured rounds each. See [#135](https://github.com/freriadoc/Avalon/issues/135#issuecomment-7643069684) for the first-client Q4_0 performance cliff and GPU support fix.

On the experimental build with split KV and `LLAMA_QSA_SPLIT_GATHER=1`, keeping that full head and depth 1, a diagnostic round reached **139.6 wall** and 141.5 combined during overlap, 70.5 on the slower stream. All 523 paired target calls logged the gather path. Switching to shared Q1, 127,947 draft IDs and depth 3 gave **159.2, 167.8, 165.9** wall tokens/s in three untraced rounds. This last comparison changes multiple factors. These long-context measurements remain below 200 combined.

### Standalone numerical check

From this checkout with the HIP build in `build/` and the ROCm runtime on the library path, run the following on a free GPU. The optional HIP mode requires ROCm0. It executes the sparse graph on that backend, checks each gathered K and V value and compares attention against a dense CPU reference. The 32 cases cover Q4_0 and Q8_0, one and two streams, unequal live lengths and padding. All passed on gfx1101 with maximum absolute difference 0.000971. Thresholds were 0.0005 for gathered values and 0.002 for attention output.

```sh
c++ -std=c++17 -O2 -Isrc -Iggml/include tests/test-qwen4-split-qsa.cpp \
  -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lggml -lggml-cpu -lggml-base \
  -o build/bin/test-qwen4-split-qsa
build/bin/test-qwen4-split-qsa
ROCR_VISIBLE_DEVICES=0 build/bin/test-qwen4-split-qsa --hip
```

## Why 32K can miss the split path

Four queries per client and 2,304 selected cells per query cost 9,216 gathered cells per stream. With the usual factor of four to account for scattered reads, the split test requires more than **36,864** KV cells. That leaves a 32K history on the dense path for the largest verification batches. The [split-only cost control](https://github.com/Mittyman2001/Avalon/commit/c080012) changes this crossover. It leaves the model's attention budget, top-k selection and one-stream policy intact.

On the same experimental binary, enable `LLAMA_QSA_SPLIT_GATHER=1` and vary `LLAMA_QSA_SPLIT_MARGIN`. These runs used Q8_0 target and draft KV, 81,920 per slot, shared Q1 with 127,947 proposal IDs, adaptive depth 3 and 32,768 warm input tokens per client. Each round generated 1,024 tokens per client. One fresh start per setting with tracing.

| Margin | Full pair wall tokens/s | Combined during overlap | Slower stream during overlap | 8-row paired target calls using gather |
|---|---:|---:|---:|---:|
| 4 (default) | 160.5, 161.3 | 162.7, 162.4 | 80.4, 81.1 | 0 / 510 |
| 3 | 182.7, 189.3 | 185.5, 191.6 | 92.1, 95.5 | 507 / 507 |

Counters cover KV lengths 32,768 through 33,792 in each process. The second process passed 12 isolation, tool and retrieval checks. Each 32K lookup had distinct expected values. The cutoff is a performance heuristic. This result does not establish an optimum for another GPU or geometry.

## When one client arrives during another reply

For each row, prime two independent 32,768-token histories and start one warm stream. After its first content, submit a second request with prompt reuse disabled. Reverse the roles, with 768 generated tokens apiece each time. All cold requests reported zero cached tokens. The active request continued throughout. The table uses the slower direction for each metric. A stream event can contain multiple tokens.

| Mixed prompt limit | New client to first output | Active stream p95 gap during wait | Longest gap | Both finished by |
|---|---:|---:|---:|---:|
| Default | 11.54 s | 1.44 s | 1.55 s | 21.32 s |
| 2,048 | 12.62 s | 0.80 s | 0.86 s | 22.20 s |
| 1,024 | 17.82 s | 0.56 s | 0.60 s | 27.26 s |
| 512 | 27.36 s | 0.44 s | 0.46 s | 36.09 s |
| 256 | 64.44 s | 0.52 s | 0.55 s | 72.58 s |

These are Q8_0 split KV, 81,920 context per slot, shared Q1, 127,947 draft IDs, adaptive depth 3, target batch and microbatch 4,096. Generation and speculative timing were enabled. The default gave the fastest time to finish both requests. A 2,048-row limit cut the longest observed pause by 44% for about one extra second of first-output wait. The 1,024 setting reduced the longest observed pause by 61%. The 256 setting lost on both measures against 512. The limit applies only to eligible text prompts that share a scheduling turn with an active decode.

With the larger Q4 profile, a separate test at **125,600** input and 1,024 output per client used a 2,048-row mixed prefill limit. The active stream's longest gap fell from 1.73 s to 0.95 s. The cold client waited 52.15 and 52.21 seconds to first output, up from 47.53 and 47.00. Both replies completed in 62.95 and 63.41 seconds, up from 59.92 and 58.90. The cold prompts had zero cache reuse. The separate warm direct and proxy runs in this process reached 167.0 and 168.5 combined during overlap, 163.5 and 165.8 across whole requests.

## Ordering recurrent cache writes across sequences

On gfx1101 I found a separate correctness problem in a small `GET_ROWS → GATED_DELTA_NET → CPY` graph. With a folded read the GPU kernel reads the source rows from the original cache. A fused copy writes its results to that cache in the same launch. If both sequences use row zero or the mapping is a swap, one block can write a row before a different block has read it. This is independent of the CPU checkpoint layout.

[The guard and reproducer](https://github.com/Mittyman2001/Avalon/commit/e457ad35e5534ee405c908f14bfd8c52cd5378f3) keep a separate copy whenever multiple sequences read a folded gather. Single-sequence fusion stays available. Compile the standalone test against the matching checkout and run it on a free GPU with the ROCm runtime on the library path.

```sh
c++ -O2 -std=c++17 -Iggml/include tests/test-gdn-cache-alias.cpp \
  -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lggml -lggml-cpu -lggml-base \
  -o build/bin/test-gdn-cache-alias
build/bin/test-gdn-cache-alias
ROCR_VISIBLE_DEVICES=0 build/bin/test-gdn-cache-alias --hip
```

Each case checks three runs with analytic expected values. With the experimental replay support and the original fusion policy, the separate-copy controls passed. All four default cases failed. There were 196,608 mismatched floats for shared row IDs and 12,582,912 for swapped IDs, each in both the deferred and immediate cases. With the guard, HIP passed all eight cases, as did CPU. The exaggerated head count makes scheduling differences easier to observe.

The model test is a separate question. With dual experimental replay enabled and one GDN slice, pinned and remapped short facts worked but both tool calls, their proxy retries and two uncached 32K lookups produced repeated digit 3. The matched control with replay off passed 14/14. The logged ROCm recurrent buffer fell from 504.75 MiB to 156.12 MiB. Leave experimental replay off. A small graph passing cannot establish model correctness. See [#129](https://github.com/freriadoc/Avalon/issues/129#issuecomment-7643051152) for the workload.

### Plain upstream regression and an optional copy reduction

The [same test with --plain](https://github.com/Mittyman2001/Avalon/blob/c6bfd63/tests/test-gdn-cache-alias.cpp) does not attach any replay inputs. I ran the binary with the unmodified 2d0c982a46 libraries on gfx1101. At both one and two tokens, all four separate-copy controls passed and all four fused shared-row or swap cases failed. For a shared source row the first value for the second sequence was −0.5 instead of −1. The guarded build passed all eight. These are synthetic graph results. Both controls and the guarded cases passed on CPU.

A [second, opt-in change](https://github.com/Mittyman2001/Avalon/commit/f05ef1810b21da5d777c313a8d0c2eb690416999) materializes the input gather when there are multiple sequences, more than one token each and multiple rollback slots. This keeps a kernel boundary between cache reads and writes. When a sequence reads one state and writes four snapshots, copying the input instead of all outputs reduces memory traffic. Set `GGML_CUDA_GDN_GATHER_FIRST=1` on a fresh process. To check the graph compile `tests/test-gdn-snapshot-gather.cpp` in place of the source above, and run it on CPU and with `--hip` for both switch settings. The tests check eight combinations of sequence length and cache stride, with five sets of row IDs per graph. All 40 checks passed in each run.

At 2 × 32,768 prompt tokens with the fixed-depth Q8_0 recipe, the median time for an eight-row verify call was 28.535 ms for the ordered control (551 calls), 27.921 ms with the new switch (550), and 28.039 ms with the switch plus `GGML_CUDA_MOE_GROUP_GRID=32` (548). These are server-side call times. The corresponding median aggregate wall rates were 196.5, 198.0 and 198.6 tokens/s. Each used two warm 1,024-token pairs in one process. This small difference needs more repeats. A separate trial combining the switch with 8,192 batch and microbatch missed one short remapping check, with 13/14 correct. It did not return another client's marker. This does not isolate the cause. The switch stays experimental.

## Reused Q/K mappings in GDN

With the write-ordering fix alone I could still reproduce the six repeated-digit failures on my experimental two-sequence replay branch. A different GPU-side change resolved this reproduction.

In [the convolution path](https://github.com/freriadoc/Avalon/blob/2d0c982a46/ggml/src/ggml-cuda/ggml-cuda.cu) a prompt convolution can write normalized queries and keys into its own output. The backend records a mapping from the omitted SCALE tensor to that output. A later graph can reuse a tensor address even though its queries and keys are separate. A pointer lookup alone then accepts an unrelated mapping. The producer requires a single sequence and a row tail. Both failing tool requests ran in a two-sequence batch.

For the diagnostic I compared the recorded output pointer with the current V view's source, checking that the live tensor had a row tail. I used the short recipe at the top with the shared draft, 127,947 proposal IDs, adaptive depth 3, 81,920 per slot, split Q8_0, `-lv 4` and `LLAMA_GDN_REPLAY_MULTI=1 LLAMA_GDN_SLICES=1`. I enabled server generation tracing and speculative timing. Start a new engine for each trial.

1. Prime slots 0 and 1 separately with different 4,096-token histories, one generated token each. Then run two paired 1,024-token continuations as described above. Repeat at 32,768.
2. At temperature zero submit two 70-token exact-code requests together, exchange their slots, restore their original slots and repeat using automatic placement. The last pair reused 66 tokens per request.
3. Submit two independent 205-token tool prompts together. Each asks for one function call with a synthetic order code followed by a receipt-only answer. Allow up to 128 generated tokens per call. Repeat through a private proxy and finish with two independent 32,768-token retrievals.

Switching only the diagnostic check in one binary changed the result from 8/14 to 14/14. A second fresh start with the check also passed 14/14. Both checked runs bypassed five mismatched mappings, once with two sequences of 201 tokens and four times with two sequences of 129. All four direct and proxied tool cases and both retrievals had failed in the unchecked run.

With the diagnostic **off**, setting only `GGML_CUDA_CONV_QK_INPLACE=0` to keep the norm allocated also gave 14/14. With two-sequence replay off and the diagnostic enabled there were no rejections and 14/14 passed. This reproduction used my own changes to two-sequence replay. I have not reproduced repeated digits on unmodified upstream or the patch attached to #129.

[The focused change](https://github.com/Mittyman2001/Avalon/commit/d3d333dbf9f695be40450467c771914d93628d43) checks for the same live V source, a row tail, and an elided Q/K norm without a separate allocation. It leaves valid convolution reuse enabled and preserves the existing assertion for a missing result. This build passed the same 14 checks and both cancellations. The six two-slot HIP operator comparisons and eight standalone cache-ordering cases in each mode (plain and replay) also passed. The [one-file version based directly on 2d0c982](https://github.com/Mittyman2001/Avalon/commit/e8391d5c056dcad4fc909903b3890c39c40d8c49) has the same added and removed lines. Model and operator runs used the experimental branch. The upstream-only cherry-pick has not been built separately. Keep dual replay experimental pending broader tests.

## Opt-in changes for investigation

* [Two-sequence GDN replay](https://github.com/Mittyman2001/Avalon/commit/8b4112d348948c5fb7a8090e2fdcab8ac9464b16) uses `LLAMA_GDN_REPLAY_MULTI=1`. Use separate snapshot files. See [#129](https://github.com/freriadoc/Avalon/issues/129#issuecomment-7643051152) for state isolation and test scope.
* [Split KV gathering](https://github.com/Mittyman2001/Avalon/commit/7d58d36b7364cf1a2631d8d787772b411084b973) uses `LLAMA_QSA_SPLIT_GATHER=1`. Enable `LLAMA_QSA_SPLIT_TRACE=1` and `-lv 4` to inspect which batches take the path. Unsupported shapes use the existing attention path.
* [Request measurements and mixed prefill](https://github.com/Mittyman2001/Avalon/commit/6b44cf9527fbb81c9d061ba892569bc684a55103) use `LLAMA_SERVER_TRACE_GENERATION=1` to log the cumulative commits per sequence. For a common interval, subtract counts at the later first commit from counts at the earlier last commit. Divide by that interval. Set `LLAMA_SERVER_PREFILL_SLICE` to a positive row limit to test a latency tradeoff when a text prompt arrives during generation. No limit by default.

## Single-slot comparison

The control used upstream 3b5432edd with the original Q8_0 MTP file and adaptive depth 2. The candidate used unmodified 2d0c982a46 with the shared Q1 file, 127,947 proposal IDs and adaptive depth 4. Both used one slot, 163,840 context, batch and microbatch 8,192, draft microbatch 1,024, flash attention, Q8_0 target and draft KV and no RAM prompt cache. Use the short command with those settings and omit the dual flags. These results combine an engine update, draft preparation and depth change.

| Prompt | Control decode | Candidate decode | Control wall | Candidate wall | Candidate cold TTFT |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 137.8 | 174.6 | 137.2 | 173.6 | 1.46 s |
| 32,768 | 137.8 | 177.0 | 136.9 | 175.4 | 8.85–8.87 s |
| 125,600 | 134.6 | 172.2 | 133.1 | 169.7 | 34.72–34.73 s |

Descriptive medians of three warm 1,024-token runs per depth across two process starts. Includes the repeat processes that later missed short sampled answers. Cold prefill and first output barely changed. Each setup finished all 24 natural tasks correctly across those starts. A separate seed comparison over five short prompts, ten seeds, twice, gave 98/100 for the control and 99/100 for the candidate. The missed cases involved a short operator answer. These are repeated prompts with variable sampling. The difference is too small to establish an accuracy advantage.

Pooled natural generation rose from 123.6–129.1 to 132.7–134.1 tokens/s, yet the twelve-task run took 64.38–64.62 s versus 63.43–63.53 s on the control. Output length varies and prompt processing dominates. The faster decode is most relevant when generating longer replies.

## Make the two draft files

This Python 3 experiment assumes trusted copies of precisely the three IQ4K shards and the Q8_0 draft in a new `models/` directory. Check SHA-256 before running. It checks the GGUF layout, tokenizer and weights, and creates two new files exclusively. No weights are distributed here. It only supports this specific layout.

| File | SHA-256 |
|---|---|
| Original mtp-Qwen4-35B-A3B-Q8_0.gguf | `26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2` |
| q1-shared.gguf | `3d98565b20e6bb75ac8b2909a72e06e6b100efbd264738ab40dc6091fd33ffda` |
| english-code.bin | `546c8fd35d0398e1be48a9600909ff1bc0cf2a1f73b78ed9817e83a64d0cb9af` |

```python
import hashlib
import struct
from pathlib import Path

models = Path("models")
draft = models / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
parts = sorted(models.glob("Qwen4-35B-A3B-Avalon-IQ4K-0000?-of-00003.gguf"))
io = {"token_embd.weight", "output.weight"}


def parse(path):
    with path.open("rb") as f:
        def value(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(value("Q"))

        def field(t):
            if t == 8:
                return string()
            if t == 9:
                item = value("I")
                return [field(item) for _ in range(value("Q"))]
            return value("BbHhIif?xxQqd"[t])

        assert f.read(4) == b"GGUF" and value("I") == 3
        count = value("Q")
        metadata = {}
        for _ in range(value("Q")):
            key = string().decode()
            metadata[key] = field(value("I"))
        end = f.tell()
        tensors = {}
        for _ in range(count):
            start = f.tell()
            name = string().decode()
            shape = tuple(value("Q") for _ in range(value("I")))
            dtype = value("I")
            offset = value("Q")
            assert name not in tensors
            tensors[name] = (shape, dtype, offset, start, f.tell())
        alignment = metadata.get("general.alignment", 32)
        data = f.tell() + (-f.tell() % alignment)
        return metadata, end, tensors, data

def digest(path, start=0, size=None):
    with path.open("rb") as f:
        f.seek(start)
        left = path.stat().st_size - start if size is None else size
        h = hashlib.sha256()
        while left > 0:
            chunk = f.read(min(left, 2**22))
            if not chunk:
                raise EOFError(path)
            h.update(chunk)
            left -= len(chunk)
        return h.hexdigest()


def vocabulary(m):
    # Invert GPT-2 byte-to-Unicode encoding (including space, tab and newline).
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    inverse = {chr(b): b for b in visible}
    inverse.update({chr(256+i): b for i, b in enumerate(sorted(set(range(256))-visible))})
    tokens = m["tokenizer.ggml.tokens"]
    types = m["tokenizer.ggml.token_type"]
    assert len(tokens) == len(types) == 248320 and set(types) == {1, 3, 5}
    single = set()
    ids = []
    for i, (token, kind) in enumerate(zip(tokens, types)):
        if kind == 3:
            ids.append(i)
        elif kind == 1:
            raw = bytes(inverse[c] for c in token.decode())
            if len(raw) == 1:
                single.add(raw[0])
            if len(raw) == 1 or raw.isascii():
                ids.append(i)
    assert len(single) == 256 and m["tokenizer.ggml.eos_token_id"] in ids
    assert len(ids) < len(tokens)
    return ids


def main():
    if not __debug__:
        raise RuntimeError("Run Python without optimization to enable validation")
    assert len(parts) == 3
    shared = models / "q1-shared.gguf"
    vocab = models / "english-code.bin"
    assert all(p.is_file() and not p.is_symlink() for p in [draft, parts[0]])
    assert not models.is_symlink() and not shared.exists() and not vocab.exists()
    a, _, target, data = parse(parts[0])
    b, end, tensors, base = parse(draft)
    for m in (a, b):
        assert m["general.architecture"] == b"qwen4exp"
        assert m["qwen4exp.embedding_length"] == 2048
        assert m["tokenizer.ggml.model"] == b"gpt2"
    assert all(a.get(k) == b.get(k) for k in a.keys() | b.keys() if k.startswith("tokenizer.ggml."))
    assert not any(k.startswith("split.") for k in b)
    assert len(tensors) == 32 and "d2t" not in tensors
    ids = vocabulary(a)
    size = 2048 * 248320 // 32 * 34  # Q8_0
    for i, name in enumerate(sorted(io)):
        assert tensors[name][:2] == target[name][:2] == ((2048, 248320), 8)
        assert tensors[name][2] == i * size
        sha = digest(draft, base + i * size, size)
        assert sha == digest(parts[0], data + target[name][2], size)
        print(name, size, sha)
    kept = {k: v for k, v in tensors.items() if k not in io}
    skip = 2 * size
    assert min(v[2] for v in kept.values()) == skip
    assert all(k.startswith("blk.40.") for k in kept)
    alignment = b.get("general.alignment", 32)
    with draft.open("rb") as src, shared.open("xb") as dst:
        header = bytearray(src.read(end))
        struct.pack_into("<Q", header, 8, len(kept))
        dst.write(header)
        for _, _, offset, start, stop in kept.values():
            src.seek(start)
            dst.write(src.read(stop - start - 8))
            dst.write(struct.pack("<Q", offset - skip))
        dst.write(bytes(-dst.tell() % alignment))
        src.seek(base + skip)
        while chunk := src.read(2**22):
            dst.write(chunk)
    meta, _, result, newbase = parse(shared)
    assert meta == b and result.keys() == kept.keys()
    for k, (shape, dtype, offset, _, _) in kept.items():
        assert result[k][:3] == (shape, dtype, offset - skip)
    payload = digest(draft, base + skip)
    assert payload == digest(shared, newbase)
    print("retained-payload", shared.stat().st_size - newbase, payload)
    with vocab.open("xb") as f:
        f.write(struct.pack(f"<{len(ids)}i", *ids))
    assert list(struct.unpack(f"<{len(ids)}i", vocab.read_bytes())) == ids
    print("IDs", len(ids), "Q8_0 bytes", len(ids) * 2176)
    for path in (draft, shared, vocab):
        print(path.name, path.stat().st_size, digest(path))


if __name__ == "__main__":
    main()
```
