# fp8 (e4m3) block-format benchmarks

Reproducible measurements behind the CPU fp8 quant type in
[ggml-org/llama.cpp#25336](https://github.com/ggml-org/llama.cpp/pull/25336): fp8 acceleration
vs f16, and the cost of block alignment/padding, on CPU, AMD RDNA4, and NVIDIA Blackwell.

The block is `q8_0`-shaped: one fp16 scale + 32 e4m3 bytes per 32-value block (34 bytes packed).
These benchmarks let you run the same tests and get the same ratios on your own hardware.

This repo draws no conclusion about the "right" block size. It reports numbers, including the
memory each layout costs, so the tradeoff is explicit.

## What's measured

1. **fp8 vs f16 acceleration** — how much native fp8 matmul beats f16 (`cuda/fp8_gemm_speed.cu`,
   cuBLASLt; and the Vulkan path in llama.cpp for AMD).
2. **Block alignment / padding cost** — packing the 34-byte block up to a 4/16-byte or cache-line
   aligned size lets wider aligned loads run, but grows the per-block stride (more bytes). The
   sweep gives each layout its widest aligned load, so it's a fair comparison
   (`cuda/fp8_align_sweep.cu`).

## Hardware / toolchain the numbers below were taken on

- CPU: AMD Threadripper 3970X (Zen2), 64 threads, Linux, GCC.
- AMD GPU: Radeon AI PRO R9700 (gfx1201, RDNA4), Mesa RADV 25.2.8, Vulkan.
- NVIDIA GPU: GB10 (Blackwell, sm_121), CUDA 13, clocks locked to 3003 MHz.

Absolute TFLOPS/GB/s vary by GPU and driver; the **ratios** are what carry across setups.

## Results

### fp8 vs f16 (cuBLASLt, GB10 Blackwell)

| shape | f16 | e4m3 | fp8 speedup |
|-------|----:|-----:|------------:|
| 4096x512x14336 (prefill) | 74.4 | 148.9 TFLOPS | 2.00x |
| 4096x4096x4096 (square)  | 95.6 | 183.2 TFLOPS | 1.92x |

For AMD RDNA4 the e4m3 Vulkan matmul in llama.cpp runs ~1.57x f16 (integrated, untuned warptile;
a tuned standalone kernel measured 2.19x). So native fp8 is roughly 2x f16 on both vendors.

Note: the cuBLASLt figure uses per-tensor fp8 scaling (generic fp8), so it reflects the Blackwell
hardware capability, not this specific block-scaled format.

### Block alignment sweep (GB10, weight streaming, clocks locked)

Each layout uses the widest aligned load its quant offset allows; output is identical across all.

| layout | vs 34B | memory vs 34B |
|--------|-------:|--------------:|
| 34B packed (2-byte loads) | baseline | +0% |
| 36B, quants 4-byte-aligned (4-byte loads) | +2.6% | +6% |
| 48B, quants 16-byte-aligned (uint4) | +15% | +41% |
| 64B, cache-line aligned (uint4) | +36% | +88% |
| 128B (uint4) | +21% | +276% |
| SoA (scale + quant planes, uint4, no padding) | +9% | +0% |

Two things to read carefully:
- The wide aligned load matters: a naive (narrow) load of the 48B layout was +48%; giving it the
  uint4 load it can support brings it to +15%.
- This is a **streaming** (bandwidth-bound) test that reads every weight once. In a real matmul the
  weights are reused across the output columns, so the per-block byte cost matters far less: the
  Vulkan real matmul measured 34B vs 36B at -0.4% (within noise). Read both, not one.
- 64B (one cache line) is slower than 128B here, reproducibly — looks like partition camping at the
  power-of-2 stride.

## Build and run

CUDA (Blackwell / Ada / Hopper):

    nvcc -O3 -arch=sm_121 cuda/fp8_align_sweep.cu -o fp8_align_sweep   # use your arch
    nvcc -O3 -arch=sm_121 cuda/fp8_gemm_speed.cu  -o fp8_gemm_speed -lcublasLt -lcublas
    ./fp8_align_sweep 80
    ./fp8_gemm_speed 4096 512 14336

CPU + AMD Vulkan use the fp8 branch of llama.cpp; see `llama-cpp/README.md` for the exact
`llama-quantize` / `llama-perplexity` / `llama-bench` and `test-backend-ops` commands.
