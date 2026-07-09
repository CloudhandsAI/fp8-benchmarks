# CPU and AMD-Vulkan reproduction

The CPU quant and the AMD RDNA4 Vulkan matmul are measured through llama.cpp on the fp8 branch
(`RapidMark/llama.cpp`, branch `cloudhands/fp8-cpu` for the CPU type; the Vulkan e4m3 matmul lives
on `CloudhandsAI/ggml:cloudhands/fp8-mul_mm-wip`). Build llama.cpp / ggml from those and run:

## CPU: perplexity, KL-divergence, throughput

Quant a small model, then compare e4m3 against f16 and the similar-size q8_0:

    llama-quantize qwen2.5-1.5b-f16.gguf qwen2.5-1.5b-q8_0.gguf Q8_0
    llama-quantize qwen2.5-1.5b-f16.gguf qwen2.5-1.5b-e4m3.gguf E4M3

    # perplexity + KL-divergence vs f16 (the base logits file is reusable, keep it)
    llama-perplexity -m qwen2.5-1.5b-f16.gguf  -f wiki.test.raw --kl-divergence-base base.dat -t 64
    llama-perplexity -m qwen2.5-1.5b-e4m3.gguf -f wiki.test.raw --kl-divergence --kl-divergence-base base.dat -t 64

    llama-bench -m qwen2.5-1.5b-f16.gguf -m qwen2.5-1.5b-q8_0.gguf -m qwen2.5-1.5b-e4m3.gguf -t 64 -p 512 -n 128

Test model on HuggingFace: https://huggingface.co/RapidMark/Qwen2.5-1.5B-E4M3-GGUF

## AMD RDNA4 (R9700, RADV): Vulkan e4m3 matmul

Build ggml Vulkan (fp8 shaders need a glslc/glslang with `GL_EXT_float_e4m3`; recent Vulkan SDKs
have it), then time the e4m3 matmul against f16 on the R9700:

    GGML_VK_VISIBLE_DEVICES=<r9700-index> ./test-backend-ops perf -o MUL_MAT

Look for the `type_a=e4m3` and `type_a=f16` rows at `m=4096,n=512,k=14336`.

## Block-padding sweep (production matmul)

To reproduce the alignment sweep in the real matmul: change `block_e4m3` in `ggml-common.h` and its
GLSL twin in `types.glsl` to add padding (`../vulkan/pad-block.patch` gives the pad counts for
36/48/64/128), from-scratch rebuild (the Vulkan shaders are embedded at build time; `rm -rf build`
to force regeneration), and re-run the perf above. Run one benchmark process at a time and let it
finish; overlapping runs contend for the GPU and skew the numbers.
