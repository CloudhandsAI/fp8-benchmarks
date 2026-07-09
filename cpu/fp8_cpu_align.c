// fp8 (e4m3) block-alignment sweep, CPU. Mirrors the vec_dot hot path: a weight row stored as e4m3
// blocks (fp16 scale + 32 quants per 32-value block) dotted against an f32 activation, repeated over
// M rows. e4m3 decoded through a 256-entry LUT, the same non-SIMD hot path the CPU kernel uses.
// Sweeps the block stride 34/36/48/64/128; reports time, throughput, memory overhead, ratio vs the
// packed 34-byte block. Checksum identical across layouts (correctness). Data only, no verdict.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define QK 32
static const int M = 4096, K = 14336;
static float LUT[256];

static float e4m3_to_f32(uint8_t v){
    uint32_t s = (v >> 7) & 1, e = (v >> 3) & 0xF, m = v & 0x7;
    if (e == 0xF && m == 0x7) return NAN;            // e4m3fn: only 0x7F/0xFF are NaN, no inf
    float mag;
    if (e == 0) mag = ldexpf((float)m, -9);          // subnormal: (m/8) * 2^-6
    else        mag = ldexpf(1.0f + m / 8.0f, (int)e - 7);
    return s ? -mag : mag;
}
static float half_to_f32(uint16_t h){
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF, out;
    if (e == 0){ if (m == 0) out = s << 31; else { e = 127 - 15 + 1; while(!(m & 0x400)){ m <<= 1; e--; } m &= 0x3FF; out = (s<<31)|(e<<23)|(m<<13); } }
    else if (e == 0x1F) out = (s<<31)|(0xFF<<23)|(m<<13);
    else out = (s<<31)|((e - 15 + 127)<<23)|(m<<13);
    float f; memcpy(&f, &out, 4); return f;
}

static double now(){ struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }

static double dot_pass(const uint8_t* W, int stride, int qsoff, const float* act, int nkb, double* chk){
    double acc = 0;
    for (int r = 0; r < M; ++r){
        const uint8_t* row = W + (size_t)r * nkb * stride;
        float rowsum = 0;
        for (int kb = 0; kb < nkb; ++kb){
            const uint8_t* blk = row + (size_t)kb * stride;
            uint16_t hs; memcpy(&hs, blk, 2);
            float d = half_to_f32(hs);
            const uint8_t* qs = blk + qsoff;
            const float* a = act + kb * QK;
            for (int j = 0; j < QK; ++j) rowsum += d * LUT[qs[j]] * a[j];
        }
        acc += rowsum;
    }
    *chk = acc; return acc;
}

int main(int argc, char** argv){
    int reps = argc > 1 ? atoi(argv[1]) : 8;
    for (int i = 0; i < 256; ++i) LUT[i] = e4m3_to_f32((uint8_t)i);
    int nkb = K / QK;
    long nblk = (long)M * nkb;

    uint16_t* scal = malloc(nblk * 2);
    uint8_t* q = malloc(nblk * QK);
    float* act = malloc((size_t)K * 4);
    for (long b = 0; b < nblk; ++b){ float d = 0.02f + 0.0001f*(b%97); uint32_t u; memcpy(&u,&d,4);
        uint16_t h = ((u>>16)&0x8000) | ((((u>>23)&0xFF)-127+15)<<10) | ((u>>13)&0x3FF); scal[b]=h;
        for (int j = 0; j < QK; ++j){ uint8_t e; float target=(float)((j%15)-7); /*nearest e4m3*/ int best=0; float bd=1e9; for(int c=0;c<256;++c){ float d2=fabsf(LUT[c]-target); if(d2<bd){bd=d2;best=c;} } e=best; q[b*QK+j]=e; } }
    for (int k = 0; k < K; ++k) act[k] = 0.01f*((k%63)-31);

    printf("M=%d K=%d, %d reps\n%-28s %9s %10s %9s %8s\n", M, K, reps, "layout", "ms", "GFLOP/s", "vs34B", "mem+%");
    double gflop = 2.0 * M * K / 1e9;
    struct L { int stride, qsoff; const char* name; } layouts[] = {
        {34,2,"34B  packed"}, {36,4,"36B  quants 4-aligned"}, {48,16,"48B  quants 16-aligned"},
        {64,16,"64B  cacheline"}, {128,16,"128B"} };
    double base = -1;
    for (int li = 0; li < 5; ++li){
        struct L L = layouts[li];
        uint8_t* W = calloc((size_t)nblk * L.stride, 1);
        for (long b = 0; b < nblk; ++b){ uint8_t* p = W + (size_t)b*L.stride; memcpy(p, &scal[b], 2); memcpy(p+L.qsoff, &q[b*QK], QK); }
        double chk; dot_pass(W, L.stride, L.qsoff, act, nkb, &chk);
        double t0 = now(); for (int r = 0; r < reps; ++r) dot_pass(W, L.stride, L.qsoff, act, nkb, &chk);
        double ms = (now()-t0)/reps*1e3;
        if (base < 0) base = ms;
        printf("%-28s %9.2f %10.2f %+8.1f%% %7.0f%%  (chk=%.3e)\n", L.name, ms, gflop/(ms/1e3), 100.0*(ms-base)/base, 100.0*(L.stride-34)/34, chk);
        free(W);
    }
    return 0;
}
