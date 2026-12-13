// T32 (memo-23 B16): GPU column-strip kernel for served Q4_0 weights, one activation column (decode), probe only.
// Layout (re-laid from the served row blocks, same nibbles and scales):
//   q[c * (M/8) + p8]  : uint, nibble r (bits 4r..4r+3) = served unsigned nibble of row 8*p8 + r, input column c
//   d[s * M + row]     : half scale of row `row`, input strip s (columns 32s .. 32s+31) = the served block scale
// Kept list: col[0..n) ascending input columns that pass the threshold; xk[i] = x[col[i]] (gathered by the selector);
// soff[s] .. soff[s+1] = the kept entries of strip s (K/32 + 1 ints). Only kept columns' nibbles are read.
// Work item: 8 output rows. Subgroup g = get_local_id(1) of 4 takes strips s = g, g+4, ... (the row kernel's K split),
// columns in ascending order inside a strip, then g0 adds g1, g2, g3 in that order (the row kernel's reduction).
// Per weight: w = (half)(q - 8) * scale (half product, as the row kernel), acc = fma((float) w, x, acc).
// HOST_SHIM: OpenCL without cl_khr_fp16 (host check): scales as ushort, the half product rounded with vstore_half_rte.
#pragma OPENCL FP_CONTRACT OFF
#ifdef HOST_SHIM
#define SCALE_T ushort
static inline float8 load_sc(global const ushort * d, uint i) { return vload_half8(0, (global const half *)(d + i)); }
static inline float hprod(int qm8, float s) { ushort h; float p = (float) qm8 * s; vstore_half_rte(p, 0, (half *) &h); return vload_half(0, (half *) &h); }
#define W(r) hprod((int)((u >> (4 * r)) & 15u) - 8, sc.s##r)
#else
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SCALE_T half
static inline half8 load_sc(global const half * d, uint i) { return vload8(0, d + i); }
#define W(r) (float)((half)((int)((u >> (4 * r)) & 15u) - 8) * sc.s##r)
#endif

__kernel void kernel_gemv_strip_q4_0_f32(
        global const uint    * q,
        global const SCALE_T * d,
        global const float   * xk,
        global const int     * col,
        global const int     * soff,
        global float         * dst,
        int K, int M)
{
    const uint g  = get_local_id(1);
    const uint gid = get_global_id(0);
    const uint lid = get_local_id(0);
    const uint NP = (uint) M / 8;
    const uint p  = min(gid, NP - 1);
    float8 acc = (float8)(0.0f);
    for (uint s = g; s < (uint) K / 32; s += 4) {
        const int a = soff[s], b = soff[s + 1];
        if (a == b) continue;                       // no kept column in this strip: its scales are not read either
#ifdef HOST_SHIM
        const float8 sc = load_sc(d, s * (uint) M + 8 * p);
#else
        const half8 sc = load_sc(d, s * (uint) M + 8 * p);
#endif
        for (int i = a; i < b; i++) {
            const uint u = q[(uint) col[i] * NP + p];
            const float xv = xk[i];
            acc.s0 = fma(W(0), xv, acc.s0); acc.s1 = fma(W(1), xv, acc.s1);
            acc.s2 = fma(W(2), xv, acc.s2); acc.s3 = fma(W(3), xv, acc.s3);
            acc.s4 = fma(W(4), xv, acc.s4); acc.s5 = fma(W(5), xv, acc.s5);
            acc.s6 = fma(W(6), xv, acc.s6); acc.s7 = fma(W(7), xv, acc.s7);
        }
    }
    __local float8 red[64 * 3];
    if (g > 0) red[64 * (g - 1) + lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (g == 0) {
        acc += red[64 * 0 + lid];
        acc += red[64 * 1 + lid];
        acc += red[64 * 2 + lid];
        if (gid < NP) vstore8(acc, gid, dst);
    }
}
