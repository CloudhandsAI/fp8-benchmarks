// fp8 (e4m3) vs f16 GEMM speed on Blackwell (GB10) via cuBLASLt — "how much does native fp8 accelerate".
// D[M,N] = A[M,K] * B[K,N]. cuBLASLt fp8 requires the TN layout (A^T, K-contiguous) + fp32 scales.
// Build: nvcc -O3 -arch=sm_121 fp8_gemm_speed.cu -o fp8_gemm_speed -lcublasLt -lcublas
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#define CK(x) do{cudaError_t e=(x); if(e){printf("CUDA %d %s\n",__LINE__,cudaGetErrorString(e));exit(3);}}while(0)
#define CB(x) do{cublasStatus_t s=(x); if(s){printf("cuBLAS %d status %d\n",__LINE__,(int)s);exit(4);}}while(0)

static cublasLtHandle_t lt;

// C[M,N] col-major. A is MxK, B is KxN. fp8 path: A^T (opA=T), B (opB=N), both K-major (TN).
double bench(cudaDataType_t abType, cudaDataType_t cType, cublasComputeType_t comp,
             int M,int N,int K, const void*dA,const void*dB,void*dC, float*dScale, const char*tag){
    cublasLtMatmulDesc_t op; CB(cublasLtMatmulDescCreate(&op, comp, CUDA_R_32F));
    cublasOperation_t opT=CUBLAS_OP_T, opN=CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA,&opT,sizeof(opT)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB,&opN,sizeof(opN)));
    if(abType==CUDA_R_8F_E4M3){
        CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&dScale,sizeof(dScale)));
        CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&dScale,sizeof(dScale)));
    }
    // layouts: A is KxM (because opA=T means stored K-major MxK -> present as MxK), lda=K; B KxN, ldb=K; C MxN, ldc=M
    cublasLtMatrixLayout_t la,lb,lc;
    CB(cublasLtMatrixLayoutCreate(&la, abType, K, M, K));
    CB(cublasLtMatrixLayoutCreate(&lb, abType, K, N, K));
    CB(cublasLtMatrixLayoutCreate(&lc, cType, M, N, M));
    float alpha=1.f, beta=0.f;
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws=64ull*1024*1024; void*dWs; CK(cudaMalloc(&dWs,ws));
    CB(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws)));
    cublasLtMatmulHeuristicResult_t heur; int nres=0;
    CB(cublasLtMatmulAlgoGetHeuristic(lt,op,la,lb,lc,lc,pref,1,&heur,&nres));
    if(nres==0){ printf("%s: NO ALGO\n",tag); return -1; }
    auto run=[&](){ CB(cublasLtMatmul(lt,op,&alpha,dA,la,dB,lb,&beta,dC,lc,dC,lc,&heur.algo,dWs,ws,0)); };
    run(); CK(cudaDeviceSynchronize());
    cudaEvent_t a,b; cudaEventCreate(&a);cudaEventCreate(&b);
    for(int w=0;w<5;++w) run(); CK(cudaDeviceSynchronize());
    int it=50; cudaEventRecord(a); for(int i=0;i<it;++i) run(); cudaEventRecord(b); CK(cudaEventSynchronize(b));
    float ms=0; cudaEventElapsedTime(&ms,a,b); ms/=it;
    double tflops=2.0*M*N*K/(ms*1e-3)/1e12;
    printf("%s: %.3f ms  %.1f TFLOPS\n", tag, ms, tflops);
    cudaFree(dWs);
    return tflops;
}

int main(int argc,char**argv){
    int M=argc>1?atoi(argv[1]):4096, N=argc>2?atoi(argv[2]):512, K=argc>3?atoi(argv[3]):14336;
    printf("GEMM M=%d N=%d K=%d (GB10, cuBLASLt)\n",M,N,K);
    CB(cublasLtCreate(&lt));
    // fp8 buffers (K-major): A KxM, B KxN
    size_t aE=(size_t)K*M, bE=(size_t)K*N, cE=(size_t)M*N;
    std::vector<__nv_fp8_e4m3> hA8(aE), hB8(bE); std::vector<__half> hA16(aE),hB16(bE);
    for(size_t i=0;i<aE;++i){ float v=0.02f*float(i%11-5); hA8[i]=__nv_fp8_e4m3(v); hA16[i]=__float2half(v);}
    for(size_t i=0;i<bE;++i){ float v=0.02f*float(i%13-6); hB8[i]=__nv_fp8_e4m3(v); hB16[i]=__float2half(v);}
    void *dA8,*dB8,*dA16,*dB16; float*dScale; __half*dC;
    CK(cudaMalloc(&dA8,aE)); CK(cudaMalloc(&dB8,bE)); CK(cudaMalloc(&dA16,aE*2)); CK(cudaMalloc(&dB16,bE*2));
    CK(cudaMalloc(&dC,cE*2)); CK(cudaMalloc(&dScale,4));
    CK(cudaMemcpy(dA8,hA8.data(),aE,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB8,hB8.data(),bE,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dA16,hA16.data(),aE*2,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB16,hB16.data(),bE*2,cudaMemcpyHostToDevice));
    float one=1.f; CK(cudaMemcpy(dScale,&one,4,cudaMemcpyHostToDevice));
    double f16=bench(CUDA_R_16F,CUDA_R_16F,CUBLAS_COMPUTE_32F,M,N,K,dA16,dB16,dC,dScale,"f16 ");
    double f8 =bench(CUDA_R_8F_E4M3,CUDA_R_16F,CUBLAS_COMPUTE_32F,M,N,K,dA8,dB8,dC,dScale,"e4m3");
    if(f16>0&&f8>0) printf("--> fp8 speedup vs f16: %.2fx\n", f8/f16);
    return 0;
}
