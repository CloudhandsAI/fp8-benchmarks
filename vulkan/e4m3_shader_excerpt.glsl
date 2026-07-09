// block_e4m3 (types.glsl):
struct block_e4m3
{
    float16_t   d;
    floate4m3_t qs[32];
};

// e4m3 load_a_to_shmem (mul_mm_funcs.glsl):
#if defined(DATA_A_E4M3)
// decode an e4m3 (OCP e4m3fn) byte to float: 1 sign, 4 exp (bias 7), 3 mantissa.
float e4m3_decode(uint b) {
    const uint s   = (b >> 7) & 0x1u;
    const int  exp = int((b >> 3) & 0xFu);
    const int  man = int(b & 0x7u);
    float v;
    if (exp == 0) {
        v = float(man) * exp2(-9.0);                       // subnormal: man * 2^-9
    } else if (exp == 0xF && man == 0x7) {
        v = 0.0;                                           // e4m3fn NaN (weights won't hit this)
    } else {
        v = (1.0 + float(man) / 8.0) * exp2(float(exp - 7));
    }
    return (s != 0u) ? -v : v;
}
#endif

void load_a_to_shmem(const uint pos_a, const uint row, const uint col, const uint idx_m, const uint block, const uint end_k) {
#if defined(DATA_A_F32) || defined(DATA_A_F16)
#if LOAD_VEC_A == 8
            const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
            const uint buf_idx = col * SHMEM_STRIDE + row * LOAD_VEC_A / 2;
            FLOAT_TYPEV8 aa = FLOAT_TYPEV8(data_a[idx]);
            buf_a[buf_idx    ] = aa[0].xy;
            buf_a[buf_idx + 1] = aa[0].zw;
            buf_a[buf_idx + 2] = aa[1].xy;
            buf_a[buf_idx + 3] = aa[1].zw;
#elif LOAD_VEC_A == 4
            const uint idx = pos_a + col * p.stride_a / LOAD_VEC_A + row;
