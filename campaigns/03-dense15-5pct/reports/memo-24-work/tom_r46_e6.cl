// Kit r46 (R83 cell A-E6, memo-23 B17 / memo-20 ED2): T32's strip kernel (memo-23-work/tom_t32_strip.cl) with each 32-column
// strip's fp16 scale read through E6's 11-bit index into the tensor's table of distinct fp16 scales (at most 2,048).
// Layout: as T32's, except d[] is replaced by
//   ix[]  : little-endian bit stream, entry i = s * M + row (strip s, output row) at bits 11 i .. 11 i + 10 (patch 0025's packing,
//           in T32's strip-major order). A work item's 8 rows start at entry s * M + 8 p, i.e. at byte 11 (s * M / 8 + p): 11 bytes.
//   tab[] : the table (fp16), tab[ix entry] = the served scale of (row, strip s)
// Everything else (kept list, work split, half product, fma order, reduction) is T32's, so the result equals T32's bit for bit.
#pragma OPENCL FP_CONTRACT OFF
#ifdef HOST_SHIM
#define SCALE_T ushort
static inline float sc1(global const ushort * t, uint i) { return vload_half(i, (global const half *) t); }
static inline float hprod(int qm8, float s) { ushort h; float p = (float) qm8 * s; vstore_half_rte(p, 0, (half *) &h); return vload_half(0, (half *) &h); }
#define W(r) hprod((int)((u >> (4 * r)) & 15u) - 8, sc.s##r)
#define SC8_T float8
#else
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SCALE_T half
static inline half sc1(global const half * t, uint i) { return t[i]; }
#define W(r) (float)((half)((int)((u >> (4 * r)) & 15u) - 8) * sc.s##r)
#define SC8_T half8
#endif

__kernel void kernel_gemv_strip_e6_q4_0_f32(
        global const uint    * q,
        global const uchar   * ix,
        global const SCALE_T * tab,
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
        if (a == b) continue;                       // no kept column in this strip: its indices are not read either
        global const uchar * pb = ix + 11 * (s * ((uint) M / 8) + p);
        const uchar8 c0 = vload8(0, pb); const uchar3 c1 = vload3(0, pb + 8);
        const uint w0 = (uint) c0.s0 | (uint) c0.s1 << 8 | (uint) c0.s2 << 16 | (uint) c0.s3 << 24;
        const uint w1 = (uint) c0.s4 | (uint) c0.s5 << 8 | (uint) c0.s6 << 16 | (uint) c0.s7 << 24;
        const uint w2 = (uint) c1.s0 | (uint) c1.s1 << 8 | (uint) c1.s2 << 16;
        SC8_T sc;
        sc.s0 = sc1(tab, w0 & 0x7FFu);                  sc.s1 = sc1(tab, (w0 >> 11) & 0x7FFu);
        sc.s2 = sc1(tab, ((w0 >> 22) | (w1 << 10)) & 0x7FFu); sc.s3 = sc1(tab, (w1 >> 1) & 0x7FFu);
        sc.s4 = sc1(tab, (w1 >> 12) & 0x7FFu);          sc.s5 = sc1(tab, ((w1 >> 23) | (w2 << 9)) & 0x7FFu);
        sc.s6 = sc1(tab, (w2 >> 2) & 0x7FFu);           sc.s7 = sc1(tab, (w2 >> 13) & 0x7FFu);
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
