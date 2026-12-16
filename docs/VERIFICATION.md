# WSL release verification

Rust 1.100.1, Linux x86_64. The all-features release suite passed 69 tests including real-model integration and the attention microbenchmark. See [phase 07-12 review](RELEASE_07_12.md) for current measurements and [CPU comparison](PERFORMANCE.md) for earlier trials. Formatting and release Clippy passed with warnings denied. NDK r30 produced an ARM64 API 30 binary. Its direct dynamic dependencies are libandroid, libdl, libm and libc. No phone inference was performed.

## Earlier functional checks before optimization

| Checkpoint | Input / output tokens | Threads | Load | First token after open | Request | Retained bytes |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct Q4_K_M | 4 / 8 | 2 | 305 ms | 157 ms | 311 ms | 105594976 |
| LFM2.5-1.2B-Instruct Q4_K_M | 16 / 9 | 4 | 1507 ms | 2006 ms | 2981 ms | 731414336 |

Single observations using the README commands. OS caches may be warm. These are functional checks. No comparative speedup is claimed.

- SmolLM2 model SHA-256 `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`. The eight-token continuation matched the original comparison recorded in Ml Engine at d078868. Its SHA-256 excluding the CLI newline was `c6a0f80e7f4d77164f1b98a2985c5a021815778a490e4b0e43ea2fbaa655f382`. Cancellation, oversize input, repeated generation and trimming were exercised.
- LFM2.5 model SHA-256 `b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5`. The answer contained Paris and ended naturally. This checks one chat response only.
