# fp8 (e4m3) block-format benchmarks

Reproducible measurements behind the CPU fp8 quant type in
[ggml-org/llama.cpp#25336](https://github.com/ggml-org/llama.cpp/pull/25336): how much native fp8
matmul beats f16, and what block alignment actually costs, on CPU, AMD RDNA4, and NVIDIA Blackwell.

The block is `q8_0`-shaped: one fp16 scale + 32 e4m3 bytes per 32-value block, 34 bytes packed.
Run these to get the same ratios on your own hardware. No verdict is drawn here; the numbers
include the memory each layout costs, so the tradeoff is explicit and the choice is yours.

## The three ways to handle alignment

Alignment isn't one question. There are three distinct strategies, and they trade off differently:

1. **Packed storage, packed load** — 34 bytes/block, no waste; global loads are narrow/misaligned.
2. **Pre-padded storage, aligned load** — grow the block to 36/48/64/128 bytes so the quants land on
   a 4/16-byte/cache-line boundary and wide aligned loads apply. Costs memory and global bandwidth.
3. **Packed storage, repack to aligned on-chip** — load the packed 34-byte block from global,
   dequant into aligned shared memory/registers, run the matmul from there. No memory cost, and the
   compute still sees aligned data.

The sweeps below measure (1) and (2). Strategy (3) is what a real matmul kernel already does (load
packed, stage into shared, mma from shared); the production AMD matmul takes a 2-byte pad for free
but still pays for the larger strides, because each block is pulled from global at its padded size
regardless of the on-chip repack. The padding here is **pre-padded storage read with a normal load**
— not alignment synthesized during the load; there is no such thing without moving the bytes, which
is exactly what strategy (3) does on-chip.

## Hardware / toolchain

- CPU: AMD EPYC 7313 (Zen3, x86_64) and GB10 Grace (aarch64), single thread, `gcc -O3 -march=native`.
- AMD GPU: Radeon AI PRO R9700 (gfx1201, RDNA4), RADV (Mesa), Vulkan.
- NVIDIA GPU: GB10 (Blackwell, sm_121), CUDA 13.

Absolute TFLOPS/GB/s vary by GPU and driver; the ratios carry across setups. Raw logs in `data/`.

## Results

### fp8 vs f16 acceleration

NVIDIA Blackwell (GB10, cuBLASLt, per-tensor fp8 — reflects the hardware, not this block format);
raw: `data/cuda-gb10-fp8-vs-f16.txt`:

| shape | f16 | e4m3 | speedup |
|-------|----:|-----:|--------:|
| 4096x512x14336 (prefill) | 74.4 | 148.9 TFLOPS | 2.00x |
| 4096x4096x4096 (square)  | 95.6 | 183.2 TFLOPS | 1.92x |

AMD RDNA4: the e4m3 Vulkan matmul in llama.cpp runs ~1.57x f16 (integrated; a tuned standalone
kernel measured 2.19x). Native fp8 is roughly 2x f16 on both vendors.

### Block alignment sweep — strategy (2), pre-padded storage + aligned load

GB10, weight streaming, each layout with its widest aligned load, output identical across all;
raw: `data/cuda-gb10-align-sweep.txt`:

| layout | vs 34B | memory vs 34B |
|--------|-------:|--------------:|
| 34B packed (2-byte loads) | baseline | +0% |
| 36B, quants 4-byte-aligned | +3.7% | +6% |
| 48B, quants 16-byte-aligned (uint4) | +15.6% | +41% |
| 64B, cache-line aligned (uint4) | +36.8% | +88% |
| 128B (uint4) | +20.4% | +276% |
| SoA (scale + quant planes, uint4, no padding) | +9.5% | +0% |

Reading it:
- The wide aligned load matters: a naive narrow load of 48B was +48%; the uint4 load it can support
  brings it to +16%. So it's a fair comparison, not a strawman.
- This is a **streaming** (bandwidth-bound) test that reads every weight once, so it over-weights the
  per-block byte cost.
- 64B (one cache line) is reproducibly slower than 128B, consistent with partition camping at the
  power-of-2 stride.

### The production matmul — strategy (3), packed storage + on-chip repack

AMD RDNA4 (R9700), the actual Vulkan e4m3 matmul, from-scratch build per layout, one process at a
time, first R9700 (`GGML_VK_VISIBLE_DEVICES=1`), 3 reps each; raw: `data/vulkan-r9700-align-sweep.txt`:

| block | e4m3 | vs 34B | memory vs 34B |
|-------|-----:|-------:|--------------:|
| 34B packed | 79.9 TFLOPS | baseline | +0% |
| 36B | 79.7 TFLOPS | -0.2% | +6% |
| 48B | 76.0 TFLOPS | -4.8% | +41% |
| 64B | 66.8 TFLOPS | -16.4% | +88% |
| 128B | 40.4 TFLOPS | -49.5% | +276% |

f16 stayed at ~51.1 TFLOPS across every layout (control). The kernel repacks into aligned shared, so
a 2-byte pad (36B) is free, but the larger strides still cost real throughput because each block is
pulled from global at its padded size. Padding buys nothing here and gets expensive as it grows.

### The same matmul, written badly — a hand kernel that reads quants straight from global

A tiled e4m3 GEMM that dequants during the global load instead of staging raw bytes into shared. It
is load-bound (~11 TFLOPS, well under the fp8 peak), which is what makes it sensitive; GB10, output
identical across layouts; raw: `data/cuda-gb10-realmatmul.txt`:

| layout | vs 34B | memory vs 34B |
|--------|-------:|--------------:|
| 34B packed (forced 2-byte loads) | baseline | +0% |
| 36B, quants 4-byte-aligned | -17.9% | +6% |
| 48B, quants 16-byte-aligned | -21.2% | +41% |
| 64B, cache-line aligned | -17.9% | +88% |
| 128B | -18.6% | +276% |

Here padding *helps*, but not because of its size. The packed 34-byte block forces a 2-byte quant
load; any layout that lets the quants take a 4-byte-or-wider aligned load is ~18% faster, and 36B
already captures all of it. So the recoverable cost is the narrow load, not the packing, and the
production kernel above recovers it by staging into shared without paying the memory.

### CPU vec_dot

Single thread, e4m3 row dotted against an f32 activation, LUT decode; raw: `data/cpu-grace-align.txt`
(aarch64), `data/cpu-zen3-align.txt` (x86_64):

| layout | Grace (aarch64) vs 34B | Zen3 (x86_64) vs 34B | memory vs 34B |
|--------|-----------------------:|---------------------:|--------------:|
| 34B packed | baseline | baseline | +0% |
| 36B | +0.1% | +0.0% | +6% |
| 48B | +1.5% | +0.4% | +41% |
| 64B | -1.2% | +0.4% | +88% |
| 128B | +2.9% | +1.4% | +276% |

CPU is decode-bound (the LUT lookups and FMAs dominate), so the block stride barely registers on
either architecture; padding costs a little memory bandwidth at the wide end and buys nothing.

### Across the regimes

Four places to spend the block, four different answers. Streaming pays for every padded byte.
The production matmul is free at a 2-byte pad and then loses throughput as the stride grows, down to
half at 128B. CPU is nearly flat, with a small cost at the wide end. The one regime where padding
helped is a hand kernel that dequants straight from global, and there the win is really about
escaping a 2-byte load, which the production kernel already avoids by staging into shared. The
memory column is the constant across all four: more padding always costs memory. What it buys
depends entirely on the kernel, and in the kernel that ships (the production matmul) it buys nothing.
The numbers are here; the call is yours.

## Build and run

CUDA (set your arch):

    nvcc -O3 -arch=sm_121 cuda/fp8_align_sweep.cu  -o fp8_align_sweep
    nvcc -O3 -arch=sm_121 cuda/fp8_real_matmul.cu  -o fp8_real_matmul
    nvcc -O3 -arch=sm_121 cuda/fp8_gemm_speed.cu   -o fp8_gemm_speed -lcublasLt -lcublas
    ./fp8_align_sweep 80
    ./fp8_real_matmul 100
    ./fp8_gemm_speed 4096 512 14336

CPU:

    gcc -O3 -march=native cpu/fp8_cpu_align.c -o fp8_cpu_align -lm
    ./fp8_cpu_align 12

AMD Vulkan runs through the llama.cpp fp8 branch; commands and the padding-A/B recipe are in
`llama-cpp/README.md`. The e4m3 Vulkan block struct and load are excerpted in
`vulkan/e4m3_shader_excerpt.glsl`; the padding edit used for the sweep is `vulkan/pad-block.patch`.
