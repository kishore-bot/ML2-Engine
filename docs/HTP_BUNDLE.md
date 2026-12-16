# Phase 67 offline evidence bundle

Run the [auditor](../scripts/htp_qualify.py) with Python 3.11 or newer. It runs no model or device code. Supply a trusted digest from a separately reviewed record of the build and capture.

~~~sh
python3 -B scripts/htp_qualify.py "$BUNDLE" --manifest-sha256 "$TRUSTED_DIGEST" > result.json
python3 -B scripts/test_htp_qualify.py
~~~

Exit 0 means the evidence met the consistency checks. Exit 1 includes exclusions such as a changed artifact, a missing boundary run, clipping or a score fingerprint mismatch. Automatic routing and hardware qualification stay false in both cases. A matching bundle alone cannot prove the original conversion, inspect the embedded AR128 mask, establish physical execution or qualify sustained speed. The synthetic tests replace real model weights and calibration tensor reads with fixtures.

## Bundle layout

Use only public diagnostic token histories. Keep separate stdout and stderr files for each invocation. The SHA-256 map in manifest.json covers every file below except the manifest itself. Expand all sets into individual filenames. Paths use forward slashes relative to the bundle root. Hash raw bytes, including the original line endings.

~~~text
manifest.json
source.safetensors
tokenizer.json
smol.gguf
ml2
ml2-htp
ids.json
ar1/{model.onnx,model.bin,compile.json,prefill.json,input_list.txt}
ar1/{tokens,position,mask,past}-{0..10}.raw
ar128/{model.onnx,model.bin,compile.json}
{127,128,129}/{cpu,compare,compare128,decode,decode128}.{out,err}
~~~

Example manifest structure with a shortened digest map follows. Replace all placeholders and add the remaining file digests. The GGUF digest must match the deployed SmolLM2 135M Q4_K_M checkpoint. The source and tokenizer digests tied to the GGUF must come from trusted conversion records. Exclude the candidate if these records are unavailable.

~~~json
{
  "version": 1,
  "device": "SM7635 with exact Android build identifier",
  "driver": "HTP architecture and firmware revision",
  "runtime": "QAIRT build and runtime library revision",
  "precision": "W8A16",
  "gguf_source_sha256": "<source digest>",
  "gguf_tokenizer_sha256": "<tokenizer digest>",
  "sha256": {
    "source.safetensors": "<source digest>",
    "tokenizer.json": "<tokenizer digest>",
    "smol.gguf": "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
    "ar1/model.bin": "<AR1 context digest>",
    "129/compare128.err": "<captured stderr digest>"
  }
}
~~~

Use the [8K calibration procedure](../native/hexagon/README.md#calibrate-with-actual-long-prefixes) for AR1. Place its original files under ar1. Both compile.json records need the following normalized fields from verified build metadata. Older compiler manifests can lack provenance fields. Preserve those originals separately and copy additional values only from independent export and calibration records. Do not infer weight identity from matching graph shapes or filenames.

~~~json
{
  "ar": 1,
  "graph": "model",
  "context": 8192,
  "precision": "W8A16",
  "calibration_source": "document",
  "snapshot_model": null,
  "calibration_positions": [0, 31, 2047, 2048, 4095, 4096, 6143, 6144, 7167, 7168, 8191],
  "source_sha256": "<source digest>",
  "tokenizer_sha256": "<tokenizer digest>",
  "model_sha256": "<this graph's ONNX digest>",
  "context_sha256": "<this graph's QNN model.bin digest>",
  "ids_sha256": "<SHA-256 of 8192 little-endian 32-bit token IDs>"
}
~~~

For AR128 set ar to 128 and use its own graph name, ONNX and context digests. Supply the actual ascending, distinct, 128-aligned calibration chunk starts including 0 and 8064. Both builds must use the same 8,192 IDs, source weights, tokenizer and precision. The ids.json file is a JSON integer array. Its file hash differs from the digest of the packed IDs. The auditor validates AR1 reference snapshots, causal masks and sampled KV rows with the [existing checker](../scripts/htp_calibration.py). AR128 calibration lineage relies on trusted build records.

## Collect matching histories

For each N in 127, 128 and 129, choose a held-out prefix tokenizing to exactly N IDs. Run the archived CPU CLI on that prefix. Use a continuation that does not reach a stop token within the chosen output budget K, from 2 through 1,024. Keep the raw files under the corresponding N directory.

~~~sh
ML2_REPLAY=1 ML2_BATCH=1 ML2_BACKEND=cpu "$ML2" "$GGUF" complete @stdin "$K" 1 8192 \
  < "$PREFIX" > "$N/cpu.out" 2> "$N/cpu.err"
~~~

Take the prompt_ids array from cpu.err and the second field of every cpu.out line as the greedy continuation. Encode the prompt alone as PROMPT and the prompt followed by the continuation as HISTORY. Each file contains consecutive little-endian unsigned 32-bit IDs without a header. Use the same runner, contexts, graph names and versioned runtime for all device commands. Capture commands in a provisioned environment with the device paths already set.

~~~sh
export ML2_HTP_TRACE=1
"$HTP" compare "$AR1" "$G1" "$HISTORY" "$N" > compare.out 2> compare.err
"$HTP" compare128 "$AR1" "$G1" "$AR128" "$G128" "$HISTORY" "$N" > compare128.out 2> compare128.err
"$HTP" decode "$AR1" "$G1" "$PROMPT" "$K" > decode.out 2> decode.err
"$HTP" decode128 "$AR1" "$G1" "$AR128" "$G128" "$PROMPT" "$K" > decode128.out 2> decode128.err
~~~

Keep native failures for diagnosis. A comparison exit of 3 records a disagreement. Other failed calls cannot supply complete evidence. Never substitute a CPU result for an HTP capture. Preserve the ten files per N and verify their provenance before pinning the manifest.

The 127-token chunked path uses only AR1. At 128 it consumes one full block. At 129 it consumes one block and one AR1 tail. Each evaluation then checks the first generated token and at least one further AR1 prediction. The auditor reconstructs the external mask fingerprint from the reported blocked value and absolute position. It compares top-two predictions, logits fingerprints, deltas and committed KV fingerprints across the HTP paths. CPU comparison checks greedy choices and reports maximum top-score differences. The 64-bit fingerprints detect drift but cannot quantify the underlying full-vector errors.

Setup, transition, TTFT, synchronous graph execution, full inference and total process work through release are reported separately in milliseconds. Execution and transition already contribute to inference time. Tensor byte counts sum declared input and output sizes. They do not measure physical bus traffic. Tracing itself adds overhead. Run separate uninstrumented controls before using timing results to make routing decisions.
