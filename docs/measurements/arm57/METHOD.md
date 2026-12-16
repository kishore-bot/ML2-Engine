# Phone comparison protocol

## Question

For a fresh Android CPU process, how quickly does each engine open a particular GGUF, produce its first token and generate the rest? Do the four new ML2 controls preserve its predictions? Are the visible answers the same as the optimized llama.cpp runner on the same device?

## Inputs and controls

- Nothing Phone (3a) Pro, SM7635. The [timed metadata](run/meta.json) records the Android API, initial battery, power source and SHA-256 hashes of all five files. The harness verifies those hashes on the device before each session.
- Three GGUF Q4_K_M checkpoints. The new one is [Unsloth Qwen3-1.7B](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/blob/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf). The other two are the SmolLM2-135M-Instruct and LFM2.5-1.2B-Instruct files from the [earlier comparison](../arm20/REPORT.md). All three configurations in a group read the same file.
- The reference is the existing local ml-engine CPU I8MM runner linked against llama.cpp. Its SHA-256 matches the [prior binary](../arm20/meta.json). Fixed CPU mode, one run, top-k one. No claim that this represents every build or configuration of llama.cpp.
- ML2 is the ARM64 release CPU executable built with the new Qwen digest. Baseline and candidate share the same file, CPU backend, greedy sampling, split decode, multi-token projections, exact attention reuse, attention blocking and query tile cap eight. Profiling is enabled on both. The candidate additionally sets `ML2_ARM_ATTN_PAIR=1`, `ML2_ARM_Q5PAIR=1`, `ML2_LAST_ONLY=1` and `ML2_ARM_LAYOUT=1`. Each switch requests an optimization when the tensor shape and hardware allow it. This experiment cannot attribute a result to an individual switch.
- Each engine requests four CPU threads, a prompt batch cap of 32 and 1,024 context positions. The harness checks reference settings and rejects ML2 timings if its final thread count changes. ML2 retains its governor. Both runtimes retain their own loading, scheduling and memory behavior. OS page cache, clocks and core placement are uncontrolled.
- The [preflight](preflight/trials.jsonl) is separate. Every timed request starts a new process. No page-cache flush or process reuse. This measures a mixture of storage and file-cache states. Results do not predict repeated requests within one live app session.

## Procedure

The [phone harness](../../../scripts/arm57-phone.py) rotates through eight fixed model and prompt combinations. Each group runs all three configurations sequentially in rotating order. Across six complete cycles, each workload visits every permutation once. Prompt strings come from the earlier comparison. The board prompt allows 12 generated tokens. The counting and library prompts allow 32 each. The earlier counting limit was 64. LFM counting stopped early in the earlier study and is outside this run. There are no simultaneous inferences.

The 1,200-second wall clock includes startup, output, guard sampling, waits and ADB overhead. The on-device guard samples battery temperature before, during and after each command. It stops on a missing reading, 42 C battery temperature or a command deadline. The host also checks Android thermal status before each group and stops at status 3 or higher. The device watchdog uses integer seconds. A request interrupted near the end of the window is excluded. Temperature describes the whole mixed workload. No inference about per-engine power or energy follows.

## Interpretation

- **Load** is the engine's model-open time. **TTFT** runs from request start until the first token according to that runtime. **Open plus first** adds both per request before aggregation. A runtime can defer work until the request. This is why the combined latency matters. None of these includes the host ADB guard or application rendering.
- **Decode** is (generated tokens - 1) / (elapsed seconds - first-token seconds). The [analysis](../../../scripts/arm57-report.py) pairs by group, checks full budget, no early stop, equal prompt lengths and SHA-256 of visible bytes after line-ending normalization. It also checks both score hashes when comparing the two ML2 modes. An exact text match across engines does not prove token-ID or logit equality. A difference does not identify which answer is better.
- Medians in a row use the same eligible pairs on both sides. Percent changes are medians of per-pair changes. Repetitions measure timing variability on fixed prompts. Keep model and workload separate. No aggregate win rate across unlike models, no claim of statistical significance and no long-context qualification.
- The memo deliberately uses raw completion. It reveals factual and numerical weaknesses. It does not invoke the document summarizer, citations or validation. Quality requires independent source documents and human review.

## Evidence

The raw file stores normalized generated text, hashes, durations, temperature samples and ML2 counters. Rebuild the local tables from the ML2-Engine root with `python scripts/arm57-report.py docs/measurements/arm57/run`. Repeating the physical test requires separate staging, an authorized phone and a fresh output path. The harness checks exact binary and model hashes before starting. Use a new manifest for a new build.
