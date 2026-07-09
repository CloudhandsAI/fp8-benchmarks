// fp8 (e4m3) real tiled matmul, CUDA. C[M,N] = A[M,K] * B[K,N], A is e4m3 blocks (fp16 scale + 32
// quants per 32-value block), B is f16. Loads packed blocks from global, dequants into shared, runs
// a register-blocked matmul from shared. Sweeps the block stride 34/36/48/64/128 so the padding's
// effect is measured in a kernel with real compute reuse, not a bandwidth stream. Output checksum is
// identical across layouts (correctness). Data only, no verdict.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("cuda %d %s\n",__LINE__,cudaGetErrorString(e));exit(3);}}while(0)

static const int M = 4096, N = 512, K = 14336, QK = 32;
static const int BM = 64, BN = 64, BK = 32, TM = 4, TN = 4;

__device__ __forceinline__ float deq(uint8_t b){ return float(*reinterpret_cast<__nv_fp8_e4m3*>(&b)); }

// A: [M, nkb] blocks of STRIDE bytes; scale at offset 0, quants at QSOFF. Scales loaded once per
// row; quants staged into shared with the widest aligned load the layout allows (LW bytes/load).
template<int STRIDE, int QSOFF, int LW>
__global__ void qgemm(const uint8_t* __restrict__ A, const half* __restrict__ B, float* __restrict__ C){
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];
    __shared__ float sc[BM];
    int tx = threadIdx.x, trow = tx / 16, tcol = tx % 16;
    int brow = blockIdx.y * BM, bcol = blockIdx.x * BN;
    int nkb = K / BK;
    float acc[TM][TN] = {};
    for (int kt = 0; kt < nkb; ++kt){
        if (tx < BM) sc[tx] = __half2float(*reinterpret_cast<const half*>(A + ((long)(brow + tx) * nkb + kt) * STRIDE));
        __syncthreads();
        const int PL = QK / LW;                 // vectorized loads per row
        for (int idx = tx; idx < BM * PL; idx += 256){
            int r = idx / PL, c = idx % PL;
            const uint8_t* qs = A + ((long)(brow + r) * nkb + kt) * STRIDE + QSOFF + c * LW;
            float d = sc[r];
            if (LW == 16){ uint4 v = *reinterpret_cast<const uint4*>(qs); const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
                #pragma unroll
                for (int j = 0; j < 16; ++j) As[r][c*16+j] = d * deq(p[j]); }
            else if (LW == 4){ uint v = *reinterpret_cast<const uint*>(qs); const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) As[r][c*4+j] = d * deq(p[j]); }
            else { unsigned short v = *reinterpret_cast<const unsigned short*>(qs); const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
                As[r][c*2] = d * deq(p[0]); As[r][c*2+1] = d * deq(p[1]); }
        }
        for (int idx = tx; idx < BK * BN; idx += 256){
            int r = idx / BN, c = idx % BN;
            Bs[r][c] = __half2float(B[(long)(kt * BK + r) * N + bcol + c]);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k){
            float ar[TM], br[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[trow * TM + i][k];
            #pragma unroll
            for (int j = 0; j < TN; ++j) br[j] = Bs[k][tcol * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j){
            int r = brow + trow * TM + i, c = bcol + tcol * TN + j;
            if (r < M && c < N) C[(long)r * N + c] = acc[i][j];
        }
}

int main(int argc, char** argv){
    int reps = argc > 1 ? atoi(argv[1]) : 50;
    int nkb = K / QK;
    long nblk = (long)M * nkb;

    std::vector<__half> scal(nblk);
    std::vector<uint8_t> q(nblk * QK);
    for (long b = 0; b < nblk; ++b){
        scal[b] = __float2half(0.02f + 0.0001f * (b % 97));
        for (int j = 0; j < QK; ++j){ __nv_fp8_e4m3 e = __nv_fp8_e4m3(float((j % 15) - 7)); q[b*QK+j] = *reinterpret_cast<uint8_t*>(&e); }
    }
    std::vector<__half> hB((long)K * N);
    for (long i = 0; i < (long)K * N; ++i) hB[i] = __float2half(0.01f * ((i % 63) - 31));

    half* dB; float* dC;
    CK(cudaMalloc(&dB, (long)K*N*2)); CK(cudaMemcpy(dB, hB.data(), (long)K*N*2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dC, (long)M*N*4));
    dim3 grid(N/BN, M/BM), block(256);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);

    double flops = 2.0 * M * N * K;
    printf("M=%d N=%d K=%d, %d reps\n%-28s %8s %9s %9s %8s\n", M, N, K, reps, "layout", "ms", "TFLOPS", "vs34B", "mem+%");

    float base = -1;
    auto run = [&](auto kernel, int stride, const char* name){
        std::vector<uint8_t> h((size_t)nblk * stride, 0);
        for (long b = 0; b < nblk; ++b){ uint8_t* p = h.data()+(size_t)b*stride; *reinterpret_cast<__half*>(p)=scal[b]; int qoff = (stride==34?2:(stride==36?4:16)); memcpy(p+qoff, &q[b*QK], QK); }
        uint8_t* dA; CK(cudaMalloc(&dA, h.size())); CK(cudaMemcpy(dA, h.data(), h.size(), cudaMemcpyHostToDevice));
        kernel<<<grid, block>>>(dA, dB, dC); CK(cudaDeviceSynchronize());
        std::vector<float> hC((long)M*N); CK(cudaMemcpy(hC.data(), dC, (long)M*N*4, cudaMemcpyDeviceToHost));
        double sum = 0; for (long i = 0; i < (long)M*N; ++i) sum += hC[i];
        for (int w = 0; w < 3; ++w) kernel<<<grid, block>>>(dA, dB, dC);
        CK(cudaDeviceSynchronize()); cudaEventRecord(t0);
        for (int i = 0; i < reps; ++i) kernel<<<grid, block>>>(dA, dB, dC);
        cudaEventRecord(t1); CK(cudaEventSynchronize(t1));
        float ms = 0; cudaEventElapsedTime(&ms, t0, t1); ms /= reps;
        if (base < 0) base = ms;
        printf("%-28s %8.3f %9.1f %+8.1f%% %7.0f%%  (sum=%.3e)\n", name, ms, flops/(ms*1e9), 100.0*(ms-base)/base, 100.0*(stride-34)/34, sum);
        cudaFree(dA);
    };

    run(qgemm<34,2,2>,   34, "34B  packed (2B loads)");
    run(qgemm<36,4,4>,   36, "36B  quants 4-aligned");
    run(qgemm<48,16,16>, 48, "48B  quants 16-aligned");
    run(qgemm<64,16,16>, 64, "64B  cacheline");
    run(qgemm<128,16,16>,128,"128B");
    return 0;
}
