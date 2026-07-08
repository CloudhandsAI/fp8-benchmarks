// fp8 (e4m3) block-alignment sweep, CUDA. Streams a weight tensor (M*K, 32-value blocks with an
// fp16 per-block scale), dequants, reduces, times it. Each AoS layout uses the widest aligned load
// its qs offset allows; SoA keeps scales and quants in separate planes (aligned, no padding).
// Reports time, memory overhead, and ratio vs the packed 34-byte block. Data only, no verdict.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("cuda %d %s\n",__LINE__,cudaGetErrorString(e));exit(3);}}while(0)

static const int M = 4096, K = 14336, QK = 32;

__device__ __forceinline__ float deq(uint8_t b){ return float(*reinterpret_cast<__nv_fp8_e4m3*>(&b)); }
__device__ __forceinline__ float sum16(const uint8_t* p, float d){
    float a = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) a += d * deq(p[j]);
    return a;
}

template<int STRIDE, int QSOFF, int LW>
__global__ void stream_aos(const uint8_t* __restrict__ A, long nblk, float* __restrict__ out){
    long i = (long)blockIdx.x*blockDim.x + threadIdx.x, step = (long)gridDim.x*blockDim.x;
    float acc = 0.f;
    for (long b = i; b < nblk; b += step){
        const uint8_t* blk = A + b*STRIDE;
        float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const uint8_t* qs = blk + QSOFF;
        if (LW == 16){ uint4 v0 = *reinterpret_cast<const uint4*>(qs), v1 = *reinterpret_cast<const uint4*>(qs+16);
            acc += sum16(reinterpret_cast<const uint8_t*>(&v0), d) + sum16(reinterpret_cast<const uint8_t*>(&v1), d); }
        else if (LW == 4){ for (int c = 0; c < 8; ++c){ uint v = *reinterpret_cast<const uint*>(qs+c*4);
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); acc += (deq(p[0])+deq(p[1])+deq(p[2])+deq(p[3]))*d; } }
        else { for (int c = 0; c < 16; ++c){ unsigned short v = *reinterpret_cast<const unsigned short*>(qs+c*2);
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); acc += (deq(p[0])+deq(p[1]))*d; } }
    }
    atomicAdd(out, acc);
}

// scales and quants in separate planes; quants contiguous and 16-aligned, no padding.
__global__ void stream_soa(const __half* __restrict__ S, const uint8_t* __restrict__ Q, long nblk, float* __restrict__ out){
    long i = (long)blockIdx.x*blockDim.x + threadIdx.x, step = (long)gridDim.x*blockDim.x;
    float acc = 0.f;
    for (long b = i; b < nblk; b += step){
        float d = __half2float(S[b]);
        const uint8_t* qs = Q + b*QK;
        uint4 v0 = *reinterpret_cast<const uint4*>(qs), v1 = *reinterpret_cast<const uint4*>(qs+16);
        acc += sum16(reinterpret_cast<const uint8_t*>(&v0), d) + sum16(reinterpret_cast<const uint8_t*>(&v1), d);
    }
    atomicAdd(out, acc);
}

int main(int argc, char** argv){
    int reps = argc > 1 ? atoi(argv[1]) : 80;
    const long nblk = (long)M*(K/QK);
    const int TPB = 256, GB = 2048;

    std::vector<__half> scal(nblk);
    std::vector<uint8_t> q(nblk*QK);
    for (long b = 0; b < nblk; ++b){
        scal[b] = __float2half(0.05f + 0.0001f*(b%97));
        for (int j = 0; j < QK; ++j){ __nv_fp8_e4m3 e = __nv_fp8_e4m3(float((j%15)-7)); q[b*QK+j] = *reinterpret_cast<uint8_t*>(&e); }
    }

    float* dO; CK(cudaMalloc(&dO, 4));
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    printf("M=%d K=%d, %ld blocks, %d reps\n%-32s %8s %9s %9s\n", M, K, nblk, reps, "layout", "ms", "mem+%", "vs34B");

    auto timed = [&](auto launch, int stride_bytes, const char* name, float& base){
        launch(); CK(cudaDeviceSynchronize());
        float chk = 0; CK(cudaMemcpy(&chk, dO, 4, cudaMemcpyDeviceToHost));
        for (int w = 0; w < 5; ++w) launch();
        CK(cudaDeviceSynchronize()); cudaEventRecord(t0);
        for (int i = 0; i < reps; ++i) launch();
        cudaEventRecord(t1); CK(cudaEventSynchronize(t1));
        float ms = 0; cudaEventElapsedTime(&ms, t0, t1); ms /= reps;
        if (base < 0) base = ms;
        printf("%-32s %8.3f %8.0f%% %+8.1f%%  (sum=%.0f)\n", name, ms, 100.0*(stride_bytes-34)/34, 100.0*(ms-base)/base, chk);
    };

    float base = -1;
    struct A { int stride, qsoff, lw; const char* name; } aos[] = {
        {34,2,2,"34B  packed (2B loads)"}, {36,4,4,"36B  (4B loads)"},
        {48,16,16,"48B  (uint4)"}, {64,16,16,"64B  (uint4, cacheline)"}, {128,16,16,"128B (uint4)"} };
    for (auto& L : aos){
        size_t bytes = (size_t)nblk*L.stride;
        std::vector<uint8_t> h(bytes, 0);
        for (long b = 0; b < nblk; ++b){ uint8_t* p = h.data()+(size_t)b*L.stride; *reinterpret_cast<__half*>(p) = scal[b]; memcpy(p+L.qsoff, &q[b*QK], QK); }
        uint8_t* dA; CK(cudaMalloc(&dA, bytes)); CK(cudaMemcpy(dA, h.data(), bytes, cudaMemcpyHostToDevice));
        auto launch = [&](){ CK(cudaMemset(dO, 0, 4));
            switch(L.stride){ case 34: stream_aos<34,2,2><<<GB,TPB>>>(dA,nblk,dO); break; case 36: stream_aos<36,4,4><<<GB,TPB>>>(dA,nblk,dO); break;
            case 48: stream_aos<48,16,16><<<GB,TPB>>>(dA,nblk,dO); break; case 64: stream_aos<64,16,16><<<GB,TPB>>>(dA,nblk,dO); break; default: stream_aos<128,16,16><<<GB,TPB>>>(dA,nblk,dO);} };
        timed(launch, L.stride, L.name, base);
        cudaFree(dA);
    }
    // SoA: two planes, 34 useful bytes/block, no padding
    __half* dS; uint8_t* dQ; CK(cudaMalloc(&dS, nblk*2)); CK(cudaMalloc(&dQ, nblk*QK));
    CK(cudaMemcpy(dS, scal.data(), nblk*2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dQ, q.data(), nblk*QK, cudaMemcpyHostToDevice));
    auto launchSoA = [&](){ CK(cudaMemset(dO, 0, 4)); stream_soa<<<GB,TPB>>>(dS, dQ, nblk, dO); };
    timed(launchSoA, 34, "SoA  (planes, uint4, no pad)", base);
    return 0;
}
