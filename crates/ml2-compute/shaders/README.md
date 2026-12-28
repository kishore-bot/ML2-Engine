# Portable Vulkan 1.1 Row-Dot Compute Shaders

GLSL 4.50 / Vulkan 1.1 compute shaders for ML2's 8-row interleaved repacked weight layouts.
No vendor-specific extensions are used so the compiled SPIR-V runs across Arm Mali/Immortalis,
Imagination PowerVR, AMD/Samsung Xclipse, and Qualcomm Adreno GPUs.

## Dispatch & Buffer Contract

- Workgroup size: `local_size_x = 64, local_size_y = 1, local_size_z = 1`
- One invocation computes one output row: `row = gl_GlobalInvocationID.x` (guarded by `if (row >= params.rows) return;`).
- Group/lane mapping: `group = row / 8`, `lane = row % 8`.
- Buffers (`set = 0`, `std430`):
  - `binding = 0`: `readonly buffer Weights { uint data[]; } weights;` — little-endian repacked weight buffer, indexed by 32-bit word offsets.
  - `binding = 1`: `readonly buffer Activations { float x[]; } act;` — contiguous FP32 input activations (identical across all 4 shaders: `blocks * 32` floats for Q4_0/Q8_0, `blocks * 256` floats for Q4_K/Q6_K).
  - `binding = 2`: `writeonly buffer Output { float out_data[]; } result;` — FP32 output rows written at `out_data[params.output_offset + row]`.
- Push constants (16 bytes, matching `RowPushConstants` in `vulkan.rs`):
  ```glsl
  layout(push_constant) uniform Params {
      uint rows;
      uint blocks;
      uint weight_offset_words;
      uint output_offset;
  } params;
  ```
- FP16 scales are decoded with core `unpackHalf2x16`. Weight word indices are kept in `uint` word units (addressing up to 16 GiB). Blocks are accumulated in ascending order `0..params.blocks` with `fma`.

## Exact Byte-Offset Mapping (per 8-row group-block)

Each group-block size is an exact multiple of 4 bytes (`uint`-aligned):

| Shader | Source Struct | Block Cols | Group Bytes | Group Words | Field Offsets (bytes from group-block start) |
|---|---|---:|---:|---:|---|
| `rows_q4_0.comp` | `Wide4` (`repack32.rs`) | 32 | 144 | 36 | `d[lane]`: `2*lane` (FP16). `w[half][lane][0..8]`: `16 + 64*half + 8*lane` (XOR `0x88`; low nibble = chunk `half`, high nibble = chunk `half + 2`, signed `[-8, 7]`). |
| `rows_q8_0.comp` | `Wide8` (`repack32.rs`) | 32 | 272 | 68 | `d[lane]`: `2*lane` (FP16). `w[chunk][lane][0..8]`: `16 + 64*chunk + 8*lane` (signed `i8`). |
| `rows_q4_k.comp` | `Wide` (`q4_repack.rs`) | 256 | 1152 | 288 | `d[lane]`: `2*lane` (FP16). `dmin[lane]`: `16 + 2*lane` (FP16). `scales[g][lane]` (bits `0..6`): `32 + 8*g + lane`. `min` bits `0..2`: `scales` byte `32 + (8*lane + g)` `>> 6`. `min` bits `2..6`: `mins` byte `96 + ((8*lane + g) & 31)` shifted by `4*((8*lane + g) >> 5)`. `w[g][chunk][lane&3][0..8]`: `128 + ((4*g + chunk)*4 + (lane&3))*8` (low nibble for `lane < 4`, high nibble for `lane >= 4`). Accumulates `acc` and `offset_acc` separately and writes `acc - offset_acc`. |
| `rows_q6_k.comp` | `Wide6` (`q6_repack.rs`) | 256 | 1680 | 420 | `d[lane]`: `2*lane` (FP16). `scales[s][lane]`: `16 + 8*s + lane` (signed `i8`, `s in 0..16`). `ql[tile][chunk][which][lane][0..8]`: `144 + 512*tile + 128*chunk + 64*which + 8*lane`. `qh[tile][chunk][lane][0..8]`: `1168 + 256*tile + 64*chunk + 8*lane`. Sub-block `s` maps to `grp=s/2`, `tile=grp/4`, `g=grp%4`, `which=g%2`, `ql_shift=4*(g/2)`, `qh_shift=2*g`, `chunk=(s%2)*2+c` (`c in 0..2`). Centered quant is `((ql >> ql_shift) & 15) \| (((qh >> qh_shift) & 3) << 4) - 32`. Single per-block `fma` matches ARM64 `fuse_q6`. |

## Activation Precision Note

These shaders consume FP32 activations (`act.x[]`) directly rather than CPU-quantized `Q8_0`/`Q8_K` activation blocks, so outputs will differ slightly from integer-quantized CPU dot products (and from x86's 8-lane `fuse_q6` reduction).

## Build & Runtime

```bash
./scripts/build-vulkan-shaders.sh [OUT_DIR]
```

Default `OUT_DIR` is `target/vulkan-shaders`. The script requires either `glslc` or `glslangValidator`, targets `vulkan1.1`, and runs `spirv-val --target-env vulkan1.1` when available.

Point the runtime at the compiled `.spv` directory via:

```bash
export ML2_VK_SHADER_DIR=/path/to/vulkan-shaders
```

## Verification Status

These shaders were written and checked by careful source audit against `repack32.rs`, `q4_repack.rs`, `q6_repack.rs`, and `packed.rs`. They have **not yet been compiled** with `glslc`/`glslangValidator`, validated with `spirv-val`, or executed on Mali/Immortalis, PowerVR, Xclipse, or Adreno hardware in this environment.
