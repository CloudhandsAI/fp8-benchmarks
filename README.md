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

The sweep below measures (1) and (2). Strategy (3) is what a real matmul kernel already does
(load packed, stage into shared, mma from shared), which is why the real matmul barely reacts to
block padding at all (see the AMD number). The padding data here is **pre-padded storage read with
a normal load** — not alignment synthesized during the load; there is no such thing without moving
the bytes, which is exactly what strategy (3) does on-chip.

## Hardware / toolchain

- CPU: AMD Threadripper 3970X (Zen2), 64 threads, Linux, GCC.
- AMD GPU: Radeon AI PRO R9700 (gfx1201, RDNA4), Mesa RADV 25.2.8, Vulkan.
- NVIDIA GPU: GB10 (Blackwell, sm_121), CUDA 13, clocks locked to max.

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

### The real matmul — strategy (3), packed storage + on-chip repack

AMD RDNA4 (R9700), the actual Vulkan e4m3 matmul, 34-byte vs 36-byte block, from-scratch builds,
one process at a time; raw: `data/vulkan-r9700-34vs36-realmatmul.txt`:

| block | e4m3 | f16 |
|-------|-----:|----:|
| 34B | ~80.0 TFLOPS | ~51.2 |
| 36B | ~79.7 TFLOPS | ~51.2 |

`-0.4%` — within noise. The matmul loads packed blocks and stages them into aligned shared memory,
so padding the stored block buys almost nothing there. That is the case that matters for inference.

## Build and run

CUDA (set your arch):

    nvcc -O3 -arch=sm_121 cuda/fp8_align_sweep.cu -o fp8_align_sweep
    nvcc -O3 -arch=sm_121 cuda/fp8_gemm_speed.cu  -o fp8_gemm_speed -lcublasLt -lcublas
    ./fp8_align_sweep 80
    ./fp8_gemm_speed 4096 512 14336

CPU + AMD Vulkan run through the llama.cpp fp8 branch; commands and the padding-A/B recipe are in
`llama-cpp/README.md`. The e4m3 Vulkan block struct and load are excerpted in
`vulkan/e4m3_shader_excerpt.glsl`; the padding edit used for the A/B is `vulkan/pad-block.patch`.
