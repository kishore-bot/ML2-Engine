# Settings

The defaults are the fastest settings measured. The environment variables below are read once per process, so start a new process for each comparison. Settings not listed here are for development and may change.

## Everyday

| Variable | Effect |
|---|---|
| `ML2_PREFILL_THREADS`, `ML2_DECODE_THREADS` | Threads for the prompt and for the reply, up to the thread count of the run |
| `ML2_BATCH` | Prompt tokens per batch |
| `ML2_SPEC_NGRAM` | Most guess-ahead tokens per step. 15 by default, 0 turns it off. Whether a pass is worth it uses costs measured during calibration on the device, or built-in defaults when calibration did not run |
| `ML2_PROFILE=1` | Prints timings and kernel counts as JSON. Slower, so do not time with it |
| `ML2_PROGRESS=1` | Prints the thread count and batch of every step |
| `ML2_AUTO_PLAN=1` | C and Kotlin only. Chooses threads from battery, heat and memory before each request |

## Comparisons and fallbacks

| Variable | Effect |
|---|---|
| `ML2_ATTN_HALF=0` | Widens the FP16 history to FP32 before attention. Slower on long prompts, scores differ slightly |
| `ML2_ATTN_TILED=0` or `1` | Turns tiled attention off or on. It is the default on ARM64 only |
| `ML2_HEAD_SCREEN=0` | Always scores the full output matrix. Same tokens, slower |
| `ML2_ARM_REPACK=0` | Keeps the weight layout of the file |
| `ML2_ARM_ISA` | `auto`, `neon`, `dotprod` or `i8mm`, the highest instruction set to use |
| `ML2_SCHEDULE` | `dynamic` or `static` division of work |
| `ML2_PLACEMENT` | `os`, `fast` or `pinned` worker threads |
| `ML2_STREAM=1` | Reads weights from the file while running, for models that do not fit in memory. Much slower |

## Experiments

| Variable | Effect |
|---|---|
| `ML2_KV_BITS=4` or `2` | Compressed history. Lossy: 2 bits changed a reply in a small test |
| `ML2_TMAC=1` | Q4_K lookup tables after [T-MAC](https://github.com/microsoft/T-MAC). No speed gain is claimed |

## Choosing the processor

Without `ML2_BACKEND` the CPU runs the model, and on a Snapdragon SM7675 and [some other chips](ADRENO_RUNTIME.md#which-chips) the GPU computes [part of the rows](ADRENO_RUNTIME.md#rows-of-a-reply-beside-the-cpu) of Q4_0, Q8_0 and Q4_K_M replies. `ML2_BACKEND=cpu` turns that off. ML2 tries a few shares and thread counts during replies and keeps the best. `ML2_ADAPT=0` keeps the first guess of both, for comparisons. The text is the same. The share of the GPU that was fastest is [saved for seven days](ADRENO_RUNTIME.md#which-chips) in the folder `ML2_ROUTE_CACHE`, or else in the temporary folder of the app or shell. `auto` runs the same way as leaving it unset, and can also reuse saved CPU settings: `ML2_BACKEND=auto ML2_CALIBRATE=1` measures them, saves them in the private folder named by `ML2_ROUTE_CACHE` and exits without a reply. `adreno` returns an error, because the [GPU experiment](ADRENO_RUNTIME.md) runs as a separate program.

## SmolLM2 Hexagon

The [QNN runner](../native/hexagon/README.md) supports one specific incremental graph layout for SmolLM2 135M. Supply the matching converted model, trusted binary and vendor libraries. The expected context digest must come from the trusted conversion manifest. Set both digests independently of the runtime inputs. Only the verified SmolLM2 GGUF digest is currently accepted by the Rust bridge.

~~~sh
export ML2_HTP_RUNNER="$RUNTIME_DIR/ml2-htp"
export ML2_HTP_CONTEXT="$MODEL_CONTEXT"
export ML2_HTP_GRAPH="$GRAPH_NAME"
export ML2_HTP_GGUF_SHA256=2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d
export ML2_HTP_CONTEXT_SHA256="$TRUSTED_CONTEXT_DIGEST"
ML2_BACKEND=htp ./ml2 "$SMOL_GGUF" complete "The board voted to" 16 2 256
~~~

The explicit HTP command fails on missing or incompatible artifacts. It skips the CPU quality probe. The Rust process validates the prompt and output budget, reclaims resident weights, supplies little-endian token IDs via stdin and passes all checkpoint stop IDs. The C++ loop retains graph and cache state throughout generation. The parent accepts bounded token IDs only after successful child termination. It decodes the full sequence through the same vocabulary. The runner reports internal first-prediction latency. The user sees the response after generation completes. On the tested device, all three complete HTP answers differed from the CPU reference. Keep this route experimental. No arbitrary GGUF conversion or LFM HTP graph is included.
